use super::backing::PageBacking;
use super::device_page::{fence_for_drop, DevicePage};
use crate::gpu::device::Device;
use crate::gpu::driver::{Buffer, HostBuffer};
use crate::gpu::model::{HD, NKV, N_SLOT};
use crate::gpu::Result;
use std::{io, ops::Range, path::PathBuf};

#[cfg(feature = "serve")]
mod checkpoint;
#[cfg(feature = "iq3")]
mod promotion;
mod v8;
#[cfg(feature = "rocm")]
pub(in crate::gpu) mod wht;
#[cfg(feature = "serve")]
pub(in crate::gpu) use v8::V8_WORDS;

pub(in crate::gpu) const TILE_ROWS: usize = 1024;
pub(in crate::gpu) const ROW_WORDS: usize = 2 * NKV * HD;
pub(super) const TILE_WORDS: usize = TILE_ROWS * ROW_WORDS;
pub(super) const TILE_BYTES: usize = TILE_WORDS * size_of::<u16>();

#[derive(Default)]
pub(in crate::gpu) struct Traffic {
    pub gpu_pages: usize,
    pub ram_pages: usize,
    pub disk_pages: usize,
    pub h2d: u64,
    pub d2h: u64,
    pub disk_read: u64,
    pub disk_written: u64,
    #[cfg(all(test, feature = "serve"))]
    pub first_device: Option<(usize, usize, usize)>,
    #[cfg(all(test, feature = "serve"))]
    pub first_host: Option<(usize, usize, usize)>,
}

struct Page {
    rows: usize,
    storage: Storage,
}

enum Storage {
    Device(DevicePage),
    V8(DevicePage),
    Ram(u64),
    Disk(u64),
}

struct Visit {
    pages: Vec<Page>,
    rows: usize,
    device_pages: usize,
    packed_pages: usize,
    table: Option<Buffer<u64>>,
    ram: PageBacking,
    disk: Option<PageBacking>,
}

struct Staging {
    host: [HostBuffer<u16>; 2],
    device: [Buffer<u16>; 2],
    commit: Vec<u16>,
}

impl Staging {
    fn new(device: &Device, tile_words: usize) -> Result<Self> {
        let stream = &device.stream;
        let host = || -> Result<_> {
            let mut buf =
                unsafe { crate::gpu::driver::alloc_pinned::<u16>(stream.context(), tile_words)? };
            unsafe { buf.as_mut_ptr()?.write_bytes(0, tile_words) };
            Ok(buf)
        };
        Ok(Self {
            host: [host()?, host()?],
            device: [
                stream.alloc_zeros(tile_words)?,
                stream.alloc_zeros(tile_words)?,
            ],
            commit: vec![0; tile_words],
        })
    }
}

pub(in crate::gpu) struct Pager {
    pub resident_rows: usize,
    encoding: super::Encoding,
    pub current: Buffer<u16>,
    fold: Buffer<f32>,
    empty_table: Buffer<u64>,
    pub traffic: Traffic,
    visits: [Option<Visit>; N_SLOT],
    max_bytes: u64,
    staging: Option<Staging>,
    device_closed: bool,
    disk_dir: Option<PathBuf>,
    device_page_cap: Option<usize>,
    v8: v8::Packing,
    #[cfg(feature = "rocm")]
    pub(in crate::gpu) wht: Option<wht::Pool>,
}

impl Pager {
    pub fn new(
        device: &Device,
        origin: usize,
        limit: usize,
        width: usize,
        encoding: super::Encoding,
        full: impl Fn(usize) -> bool,
        device_page_cap: Option<usize>,
    ) -> Result<Self> {
        let max_bytes = row_offset(
            limit
                .checked_sub(origin)
                .ok_or("KV origin exceeds context")?,
            encoding.row_words(),
        )?;
        let visits = std::array::from_fn(|slot| {
            full(slot).then(|| Visit {
                pages: Vec::new(),
                rows: 0,
                device_pages: 0,
                packed_pages: 0,
                table: None,
                ram: PageBacking::ram(max_bytes),
                disk: None,
            })
        });
        Ok(Self {
            resident_rows: origin,
            encoding,
            current: device.stream.alloc_zeros(width * encoding.row_words())?,
            fold: device.stream.alloc_zeros(Self::fold_words())?,
            empty_table: device.stream.alloc_zeros(1)?,
            traffic: Traffic::default(),
            visits,
            max_bytes,
            staging: None,
            device_closed: false,
            disk_dir: None,
            device_page_cap,
            v8: v8::Packing::default(),
            #[cfg(feature = "rocm")]
            wht: None,
        })
    }

    const fn fold_words() -> usize {
        crate::gpu::paged_attention::WINDOW_PAGES * crate::gpu::paged_attention::STATE_WORDS
    }

    const fn tile_words(&self) -> usize {
        TILE_ROWS * self.encoding.row_words()
    }

    const fn tile_bytes(&self) -> usize {
        self.tile_words() * size_of::<u16>()
    }

    pub const fn device_workspace_bytes(width: usize, encoding: super::Encoding) -> usize {
        (width + 2 * TILE_ROWS) * encoding.row_words() * size_of::<u16>()
            + Self::fold_words() * size_of::<f32>()
            + size_of::<u64>()
    }

    pub fn window(&mut self, slot: usize) -> (&Buffer<u64>, &mut Buffer<f32>) {
        let table = self.visits[slot]
            .as_ref()
            .unwrap()
            .table
            .as_ref()
            .unwrap_or(&self.empty_table);
        (table, &mut self.fold)
    }

    #[cfg(all(test, feature = "serve"))]
    pub fn rows_by_tier(&self, slot: usize) -> [usize; 3] {
        let mut rows = [0; 3];
        for p in &self.visit(slot).pages {
            rows[match p.storage {
                Storage::Device(_) | Storage::V8(_) => 0,
                Storage::Ram(_) => 1,
                Storage::Disk(_) => 2,
            }] += p.rows;
        }
        rows
    }

    pub fn allocated_workspace(&self) -> (usize, usize) {
        let tables = self
            .visits
            .iter()
            .flatten()
            .filter_map(|v| v.table.as_ref())
            .map(|t| t.len() * size_of::<u64>())
            .sum::<usize>();
        let device = self.current.len() * size_of::<u16>()
            + self.fold.len() * size_of::<f32>()
            + size_of::<u64>()
            + tables;
        match &self.staging {
            Some(_) => (device + 2 * self.tile_bytes(), 3 * self.tile_bytes()),
            None => (device, 0),
        }
    }

    pub(in crate::gpu) fn allocated_device_bytes(&self) -> usize {
        let bytes = self.allocated_workspace().0 + self.device_payload();
        #[cfg(feature = "rocm")]
        let bytes = bytes + self.wht.as_ref().map_or(0, wht::Pool::allocation);
        bytes
    }

    #[cfg(feature = "serve")]
    pub(in crate::gpu) fn serving_memory(&self) -> (usize, usize, usize, usize) {
        let mut ram = 0;
        let mut disk = 0;
        let mut rows = 0;
        for visit in self.visits.iter().flatten() {
            ram += visit.ram.retained_ram_bytes();
            disk += visit.disk.as_ref().map_or(0, PageBacking::len_bytes) as usize;
            rows += visit.rows;
        }
        (self.device_payload(), ram, disk, rows)
    }

    #[cfg(feature = "serve")]
    pub(in crate::gpu) fn total_packed_pages(&self) -> usize {
        self.visits
            .iter()
            .flatten()
            .map(|visit| visit.packed_pages)
            .sum()
    }

    fn visit(&self, slot: usize) -> &Visit {
        self.visits[slot]
            .as_ref()
            .expect("paged full-attention visit")
    }

    pub fn page_count(&self, slot: usize) -> usize {
        self.visit(slot).pages.len()
    }
    pub fn device_pages(&self, slot: usize) -> usize {
        self.visit(slot).device_pages
    }

    pub fn check_start(&self, slot: usize, start: usize) -> Result<()> {
        let expected = self.resident_rows + self.visit(slot).rows;
        if expected != start {
            return Err(format!(
                "KV cache discontinuity at slot {slot}: expected {expected}, received {start}"
            )
            .into());
        }
        Ok(())
    }

    pub fn page(
        &mut self,
        device: &Device,
        slot: usize,
        index: usize,
        stage: usize,
    ) -> Result<(&mut Buffer<u16>, usize, bool)> {
        let tile_bytes = self.tile_bytes();
        let row_words = self.encoding.row_words();
        let visit = self.visits[slot]
            .as_mut()
            .expect("paged full-attention visit");
        let page = &mut visit.pages[index];
        let (on_disk, offset) = match &mut page.storage {
            Storage::Device(d) => return Ok((d.buffer_mut(), page.rows, false)),
            Storage::V8(d) => return Ok((d.buffer_mut(), page.rows, true)),
            Storage::Ram(offset) => (false, *offset),
            Storage::Disk(offset) => (true, *offset),
        };
        let io = self
            .staging
            .as_mut()
            .expect("host staging allocated before spill");
        let host = &mut io.host[stage];
        let words = page.rows * row_words;
        let dst = host.as_mut_slice()?;
        if on_disk {
            visit
                .disk
                .as_ref()
                .expect("live disk backing")
                .read(offset, &mut dst[..words])?;
            self.traffic.disk_read += row_offset(page.rows, row_words)?;
        } else {
            visit.ram.read(offset, &mut dst[..words])?;
        }
        dst[words..].fill(0);
        device.stream.memcpy_htod(host, &mut io.device[stage])?;
        self.traffic.h2d += tile_bytes as u64;
        Ok((&mut io.device[stage], page.rows, false))
    }

    fn ensure_table(visit: &mut Visit, device: &Device, index: usize) -> Result<()> {
        let required = index.checked_add(1).ok_or("page table index overflow")?;
        let old = visit.table.as_ref();
        if old.is_some_and(|table| table.len() >= required) {
            return Ok(());
        }
        let mut table = device.stream.alloc_zeros(table_capacity(required)?)?;
        if let Some(old) = old {
            // All table readers and publishers are on this stream. The tracked
            // allocation keeps the source alive until the copy retires.
            device
                .stream
                .memcpy_dtod(old, &mut table.slice_mut(..old.len()))?;
        }
        visit.table = Some(table);
        Ok(())
    }

    fn device_payload(&self) -> usize {
        self.traffic.gpu_pages * self.tile_bytes() - self.v8.savings()
    }

    fn page_allocation_reserve(&self, slot: usize) -> Result<usize> {
        let visit = self.visit(slot);
        let required = visit.device_pages + 1;
        let table_bytes = if visit.table.as_ref().is_some_and(|t| t.len() >= required) {
            0
        } else {
            // Allow the full replacement while the old table is still live.
            table_capacity(required)? * size_of::<u64>()
        };
        Ok(table_bytes + 2 * self.tile_bytes())
    }

    fn try_device_page(
        &self,
        device: &Device,
        slot: usize,
        words: usize,
    ) -> Result<Option<DevicePage>> {
        let visit = self.visit(slot);
        if visit.pages.len() != visit.device_pages {
            return Ok(None);
        }
        let bytes = words * size_of::<u16>();
        let reserve = self.page_allocation_reserve(slot)?;
        let headroom = device.pager_headroom(self.allocated_device_bytes(), reserve)?;
        if self
            .device_page_cap
            .is_some_and(|cap| cap.saturating_sub(self.device_payload()) < bytes)
            || headroom.available() < bytes
        {
            return Ok(None);
        }
        if words == TILE_WORDS {
            Ok(DevicePage::allocate(
                &device.stream,
                #[cfg(test)]
                false,
            )?)
        } else {
            Ok(DevicePage::allocate_words(
                &device.stream,
                words,
                #[cfg(test)]
                false,
            )?)
        }
    }

    fn publish_new_page(
        &mut self,
        device: &Device,
        slot: usize,
        page: &DevicePage,
        packed: bool,
    ) -> Result<()> {
        let visit = self.visits[slot].as_mut().unwrap();
        let index = visit.device_pages;
        Self::ensure_table(visit, device, index)?;
        device.publish_page_encoding(
            page.buffer(),
            visit.table.as_mut().unwrap(),
            visit.device_pages,
            packed,
        )?;
        self.traffic.gpu_pages += 1;
        Ok(())
    }

    fn allocate_page(&mut self, device: &Device, slot: usize) -> Result<Storage> {
        if !self.device_closed {
            let mut page = self.try_device_page(device, slot, self.tile_words())?;
            if page.is_none() && self.v8.enabled && !self.v8.active && self.activate_v8(device)? {
                page = self.try_device_page(device, slot, self.tile_words())?;
            }
            if let Some(page) = page {
                self.publish_new_page(device, slot, &page, false)?;
                return Ok(Storage::Device(page));
            }
            self.device_closed = true;
        }
        if self.staging.is_none() {
            self.staging = Some(Staging::new(device, self.tile_words())?);
        }
        let tile_bytes = self.tile_bytes();
        let visit = self.visits[slot].as_mut().unwrap();
        if visit.disk.is_none() && !host_fits_page(tile_bytes).unwrap_or(false) {
            visit.disk = Some(open_disk(&mut self.disk_dir, self.max_bytes)?);
        }
        Ok(if let Some(disk) = &visit.disk {
            Storage::Disk(disk.len_bytes())
        } else {
            Storage::Ram(visit.ram.len_bytes())
        })
    }

    pub fn commit(&mut self, device: &Device, slot: usize, positions: Range<usize>) -> Result<()> {
        self.append_rows(device, slot, positions, None)
    }

    fn append_rows(
        &mut self,
        device: &Device,
        slot: usize,
        positions: Range<usize>,
        host_source: Option<&[u16]>,
    ) -> Result<()> {
        self.check_start(slot, positions.start)?;
        let row_words = self.encoding.row_words();
        let mut copied = 0;
        while copied < positions.len() {
            if self
                .visit(slot)
                .pages
                .last()
                .is_none_or(|p| p.rows == TILE_ROWS)
            {
                let storage = self.allocate_page(device, slot)?;
                let visit = self.visits[slot].as_mut().unwrap();
                match storage {
                    Storage::Device(_) => visit.device_pages += 1,
                    Storage::V8(_) => unreachable!("sealed V8 pages cannot be appended"),
                    Storage::Ram(_) => self.traffic.ram_pages += 1,
                    Storage::Disk(_) => self.traffic.disk_pages += 1,
                }
                #[cfg(all(test, feature = "serve"))]
                {
                    let event = (positions.start, self.resident_rows + visit.rows, slot);
                    match storage {
                        Storage::Device(_) | Storage::V8(_) => {
                            self.traffic.first_device.get_or_insert(event)
                        }
                        _ => self.traffic.first_host.get_or_insert(event),
                    };
                }
                visit.pages.push(Page { rows: 0, storage });
            }
            let visit = self.visits[slot].as_mut().unwrap();
            let page = visit.pages.last_mut().unwrap();
            let count = (TILE_ROWS - page.rows).min(positions.len() - copied);
            let words = count * row_words;
            let source = copied * row_words..copied * row_words + words;
            match &mut page.storage {
                Storage::Device(d) => {
                    let offset = page.rows * row_words;
                    let mut dst = d.buffer_mut().slice_mut(offset..offset + words);
                    if let Some(host) = host_source {
                        device.stream.memcpy_htod(&host[source], &mut dst)?;
                        device.stream.synchronize()?;
                        self.traffic.h2d += row_offset(count, row_words)?;
                    } else {
                        device
                            .stream
                            .memcpy_dtod(&self.current.slice(source), &mut dst)?;
                    }
                }
                storage => {
                    let io = self.staging.as_mut().unwrap();
                    let host = if let Some(host) = host_source {
                        &host[source]
                    } else {
                        let host = &mut io.commit[..words];
                        device
                            .stream
                            .memcpy_dtoh(&self.current.slice(source), host)?;
                        device.stream.synchronize()?;
                        self.traffic.d2h += row_offset(count, row_words)?;
                        host
                    };
                    match *storage {
                        Storage::Ram(offset) => {
                            debug_assert_eq!(
                                visit.ram.len_bytes(),
                                offset + row_offset(page.rows, row_words)?
                            );
                            if let Err(error) = visit.ram.append(host) {
                                if error.kind() != io::ErrorKind::OutOfMemory {
                                    return Err(error.into());
                                }
                                let mut disk = open_disk(&mut self.disk_dir, self.max_bytes)?;
                                let previous =
                                    &mut io.host[0].as_mut_slice()?[..page.rows * row_words];
                                if !previous.is_empty() {
                                    visit.ram.read(offset, previous)?;
                                    disk.append(previous)?;
                                }
                                disk.append(host)?;
                                visit.ram.truncate(offset)?;
                                self.traffic.ram_pages -= 1;
                                self.traffic.disk_pages += 1;
                                self.traffic.disk_written +=
                                    row_offset(page.rows + count, row_words)?;
                                visit.disk = Some(disk);
                                *storage = Storage::Disk(0);
                            }
                        }
                        Storage::Disk(offset) => {
                            let disk = visit.disk.as_mut().unwrap();
                            debug_assert_eq!(
                                disk.len_bytes(),
                                offset + row_offset(page.rows, row_words)?
                            );
                            disk.append(host)?;
                            self.traffic.disk_written += row_offset(count, row_words)?;
                        }
                        Storage::Device(_) | Storage::V8(_) => {
                            unreachable!("sealed V8 pages cannot be appended")
                        }
                    }
                }
            }
            page.rows += count;
            visit.rows += count;
            if self.v8.active && page.rows == TILE_ROWS {
                self.seal_oldest(device, slot)?;
            }
            copied += count;
        }
        Ok(())
    }
}

impl Drop for Pager {
    fn drop(&mut self) {
        fence_for_drop(self.current.stream());
    }
}

fn row_offset(rows: usize, row_words: usize) -> Result<u64> {
    u64::try_from(rows)?
        .checked_mul((row_words * size_of::<u16>()) as u64)
        .ok_or_else(|| "KV cache row offset overflow".into())
}

fn host_fits_page(tile_bytes: usize) -> io::Result<bool> {
    // Linux can overcommit successful heap reservations. Check tier placement before
    // touching another page; low available RAM selects disk, not request rejection.
    let info = std::fs::read_to_string("/proc/meminfo")?;
    let kib = info
        .lines()
        .find_map(|line| {
            line.strip_prefix("MemAvailable:")
                .and_then(|v| v.split_whitespace().next())
        })
        .and_then(|v| v.parse::<u64>().ok())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing MemAvailable"))?;
    Ok(kib >= tile_bytes.div_ceil(1024) as u64)
}

fn open_disk(dir: &mut Option<PathBuf>, limit: u64) -> io::Result<PageBacking> {
    let dir = dir.get_or_insert_with(spill_directory);
    std::fs::create_dir_all(&*dir)?;
    PageBacking::temporary(dir, limit)
}

fn spill_directory() -> PathBuf {
    std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache")))
        .unwrap_or_else(std::env::temp_dir)
        .join("erisinky")
}

fn table_capacity(required: usize) -> Result<usize> {
    Ok(required
        .checked_next_power_of_two()
        .ok_or("page table capacity overflow")?)
}

#[cfg(test)]
#[test]
fn pointer_table_tracks_page_count() {
    for (required, cap) in [
        (1, 1),
        (2, 2),
        (3, 4),
        (1024, 1024),
        (1025, 2048),
        (1075, 2048),
    ] {
        assert_eq!(table_capacity(required).unwrap(), cap);
    }
    assert!(table_capacity(usize::MAX).is_err());
}
