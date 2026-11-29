use super::backing::PageBacking;
use super::device_page::{fence_for_drop, DevicePage};
use crate::device::Device;
use crate::driver::{Buffer, HostBuffer};
use crate::model::{HD, NKV, N_SLOT};
use crate::Result;
use std::{io, ops::Range, path::PathBuf};

#[cfg(feature = "serve")]
mod checkpoint;
#[cfg(feature = "iq3")]
mod promotion;
mod v8;
pub(crate) mod wht;
#[cfg(feature = "serve")]
pub(crate) use v8::V8_WORDS;

pub(crate) const TILE_ROWS: usize = 1024;
pub(crate) const ROW_WORDS: usize = 2 * NKV * HD;
pub(super) const TILE_WORDS: usize = TILE_ROWS * ROW_WORDS;
pub(super) const TILE_BYTES: usize = TILE_WORDS * size_of::<u16>();

/// Rows one deferred trial may stage per Full visit. Mirrors the dense W4
/// whole-step verify width; the pager itself stays independent of that path.
const TRIAL_ROWS: usize = 8;

#[derive(Default)]
pub(crate) struct Traffic {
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
                unsafe { crate::driver::alloc_pinned::<u16>(stream.context(), tile_words)? };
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

/// One deferred write trial: the staged rows of a speculative chunk that no
/// page, backing, page table or traffic state observes until publication.
struct Trial {
    start: usize,
    rows: usize,
    staged: [usize; N_SLOT],
    /// Full-visit slots in first-stage order: publication replays them in the
    /// order the visits would have committed directly, so device-page
    /// allocation, host spill and V8 sealing keep their chronology.
    order: Vec<usize>,
    /// TRIAL_ROWS-sized slab region base in words per slot.
    bases: [usize; N_SLOT],
}

/// Where `append_rows` reads one commit range from: the rows packed into
/// `current`, caller-owned host words, or a trial slab region (row `i` of the
/// range sits at `base + i * row_words`).
#[derive(Clone, Copy)]
enum Rows<'a> {
    Current,
    Host(&'a [u16]),
    Trial(usize),
}

/// Pre-publish lengths of one visit, for rolling a failed publication back.
#[derive(Clone, Copy)]
struct VisitMark {
    rows: usize,
    pages: usize,
    last_rows: usize,
    device_pages: usize,
}

pub(crate) struct Pager {
    pub resident_rows: usize,
    encoding: super::Encoding,
    pub current: Buffer<u16>,
    fold: Buffer<f32>,
    empty_table: Buffer<u64>,
    pub traffic: Traffic,
    visits: [Option<Visit>; N_SLOT],
    max_bytes: u64,
    staging: Option<Staging>,
    /// Persistent device staging for trials: one TRIAL_ROWS region per Full
    /// visit, allocated at the first `begin_trial` and reused afterwards.
    slab: Option<Buffer<u16>>,
    trial: Option<Trial>,
    device_closed: bool,
    disk_dir: Option<PathBuf>,
    device_page_cap: Option<usize>,
    v8: v8::Packing,
    pub(crate) wht: Option<wht::Pool>,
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
                .ok_or(crate::CacheError::OriginExceedsContext)?,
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
            slab: None,
            trial: None,
            device_closed: false,
            disk_dir: None,
            device_page_cap,
            v8: v8::Packing::default(),
            wht: None,
        })
    }

    const fn fold_words() -> usize {
        crate::cache::paged_attention::WINDOW_PAGES * crate::cache::paged_attention::STATE_WORDS
    }

    const fn tile_words(&self) -> usize {
        TILE_ROWS * self.encoding.row_words()
    }

    const fn tile_bytes(&self) -> usize {
        self.tile_words() * size_of::<u16>()
    }

    pub const fn device_workspace_bytes(width: usize, encoding: super::Encoding) -> usize {
        Self::base_workspace_bytes(width, encoding)
            + 2 * TILE_ROWS * encoding.row_words() * size_of::<u16>()
    }

    pub const fn base_workspace_bytes(width: usize, encoding: super::Encoding) -> usize {
        width * encoding.row_words() * size_of::<u16>()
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
            + tables
            + self
                .slab
                .as_ref()
                .map_or(0, |slab| slab.len() * size_of::<u16>());
        match &self.staging {
            Some(_) => (device + 2 * self.tile_bytes(), 3 * self.tile_bytes()),
            None => (device, 0),
        }
    }

    pub(crate) fn allocated_device_bytes(&self) -> usize {
        let bytes = self.allocated_workspace().0 + self.device_payload();
        let bytes = bytes + self.wht.as_ref().map_or(0, wht::Pool::allocation);
        bytes
    }

    #[cfg(feature = "serve")]
    pub(crate) fn serving_memory(&self) -> (usize, usize, usize, usize) {
        if let Some(pool) = &self.wht {
            return pool.serving_memory();
        }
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
    pub(crate) fn serving_host_bytes(&self) -> usize {
        let (_, ram, disk, _) = self.serving_memory();
        ram + disk + self.allocated_workspace().1
            + self.wht.as_ref().map_or(0, wht::Pool::host_workspace)
    }

    #[cfg(feature = "serve")]
    pub(crate) fn total_packed_pages(&self) -> usize {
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
            return Err(crate::CacheError::Discontinuity {
                slot,
                expected,
                received: start,
            }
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
        let required = index
            .checked_add(1)
            .ok_or(crate::CacheError::PageTableOverflow)?;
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
        Ok(DevicePage::allocate_words(&device.stream, words)?)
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

    /// Commit the rows the caller packed into `current` for `positions`. While
    /// a trial is in flight the rows stage to its private slab region instead:
    /// nothing but the slab changes until `commit_trial`.
    pub fn commit(&mut self, device: &Device, slot: usize, positions: Range<usize>) -> Result<()> {
        if self.trial.is_some() {
            return self.stage_rows(device, slot, positions);
        }
        self.append_rows(device, slot, positions, Rows::Current)
    }

    /// Begin a bounded deferred trial of `rows` new rows at `start`. While it
    /// is in flight, `commit` stages each Full visit's packed rows into a
    /// per-visit region of the pager's private device slab; pages, backings,
    /// page tables, traffic and the lengths `page` and `check_start` observe
    /// stay at their committed values. Independent of the WHT pool: this
    /// touches only pager state, and with a WHT pool attached the Full visits
    /// never stage, so `commit_trial` reports them as not ready.
    pub(crate) fn begin_trial(
        &mut self,
        device: &Device,
        start: usize,
        rows: usize,
    ) -> Result<()> {
        if self.trial.is_some() {
            return Err(crate::CacheError::TrialAlreadyInFlight.into());
        }
        if rows > TRIAL_ROWS {
            return Err(crate::CacheError::TrialRowsExceedBound {
                rows,
                limit: TRIAL_ROWS,
            }
            .into());
        }
        let mut full = [false; N_SLOT];
        let mut count = 0;
        for slot in 0..N_SLOT {
            full[slot] = self.visits[slot].is_some();
            count += usize::from(full[slot]);
        }
        if rows > 0 && count == 0 {
            return Err(crate::CacheError::TrialNoFullVisits.into());
        }
        for slot in 0..N_SLOT {
            if full[slot] {
                self.check_start(slot, start)?;
            }
        }
        let row_words = self.encoding.row_words();
        if self.slab.is_none() {
            self.slab = Some(
                device
                    .stream
                    .alloc_zeros((count * TRIAL_ROWS * row_words).max(1))?,
            );
        }
        let mut bases = [0; N_SLOT];
        for (rank, slot) in (0..N_SLOT).filter(|&slot| full[slot]).enumerate() {
            bases[slot] = rank * TRIAL_ROWS * row_words;
        }
        self.trial = Some(Trial {
            start,
            rows,
            staged: [0; N_SLOT],
            order: Vec::new(),
            bases,
        });
        Ok(())
    }

    /// Publish the first `keep` staged rows, or discard the trial when `keep`
    /// is zero. Publication waits until every Full visit staged the full trial
    /// width, then replays the staged prefix through the ordinary append path
    /// in staging order. If the publish I/O fails, every visit rolls back to
    /// its pre-trial marks — `PageBacking::truncate` drops half-written tails —
    /// while relocations pressure made of committed terrain (host spill, V8
    /// sealing) stay; the trial itself remains in flight for an explicit
    /// discard or retry.
    pub(crate) fn commit_trial(&mut self, device: &Device, keep: usize) -> Result<()> {
        let (start, order, bases) = {
            let Some(trial) = self.trial.as_ref() else {
                return Err(crate::CacheError::CommitWithoutTrial.into());
            };
            if keep > trial.rows {
                return Err(crate::CacheError::TrialKeepExceedsBound {
                    keep,
                    bound: trial.rows,
                }
                .into());
            }
            if keep > 0 {
                for slot in 0..N_SLOT {
                    if self.visits[slot].is_some() && trial.staged[slot] != trial.rows {
                        return Err(crate::CacheError::TrialIncompleteSlot {
                            slot,
                            staged: trial.staged[slot],
                            bound: trial.rows,
                        }
                        .into());
                    }
                }
            }
            (trial.start, trial.order.clone(), trial.bases)
        };
        if keep == 0 {
            self.trial = None;
            return Ok(());
        }
        let marks = self.visit_marks();
        let gpu_pages = self.traffic.gpu_pages;
        for &slot in &order {
            if let Err(error) =
                self.append_rows(device, slot, start..start + keep, Rows::Trial(bases[slot]))
            {
                if let Err(failed) = self.rollback_publish(&marks, gpu_pages) {
                    eprintln!("[inkspren] pager trial publish rollback failed: {failed}");
                    return Err(failed);
                }
                return Err(error);
            }
        }
        self.trial = None;
        Ok(())
    }

    fn visit_marks(&self) -> [Option<VisitMark>; N_SLOT] {
        std::array::from_fn(|slot| {
            self.visits[slot].as_ref().map(|visit| VisitMark {
                rows: visit.rows,
                pages: visit.pages.len(),
                last_rows: visit.pages.last().map_or(0, |page| page.rows),
                device_pages: visit.device_pages,
            })
        })
    }

    /// Restore every visit to its pre-publish marks and the live device-page
    /// count behind `device_payload`. Byte and page-placement traffic stays:
    /// the reported I/O really happened and pressure relocations of committed
    /// terrain survive the rollback.
    fn rollback_publish(
        &mut self,
        marks: &[Option<VisitMark>; N_SLOT],
        gpu_pages: usize,
    ) -> Result<()> {
        let row_words = self.encoding.row_words();
        for (slot, mark) in marks.iter().enumerate() {
            if let Some(mark) = mark {
                rollback_visit(self.visits[slot].as_mut().unwrap(), *mark, row_words)?;
            }
        }
        self.traffic.gpu_pages = gpu_pages;
        Ok(())
    }

    /// Stage one Full visit's packed `current` rows into its slab region.
    fn stage_rows(&mut self, device: &Device, slot: usize, positions: Range<usize>) -> Result<()> {
        self.visit(slot);
        let row_words = self.encoding.row_words();
        let trial = self.trial.as_ref().unwrap();
        let staged = trial.staged[slot];
        let expected = trial.start + staged;
        let bound = trial.rows;
        let base = trial.bases[slot];
        if positions.start != expected {
            return Err(crate::CacheError::Discontinuity {
                slot,
                expected,
                received: positions.start,
            }
            .into());
        }
        if staged + positions.len() > bound {
            return Err(crate::CacheError::TrialStagingOverflow {
                slot,
                staged,
                additional: positions.len(),
                bound,
            }
            .into());
        }
        let words = positions.len() * row_words;
        if words > 0 {
            let from = base + staged * row_words;
            let mut dst = self.slab.as_mut().unwrap().slice_mut(from..from + words);
            device
                .stream
                .memcpy_dtod(&self.current.slice(..words), &mut dst)?;
        }
        let trial = self.trial.as_mut().unwrap();
        trial.staged[slot] += positions.len();
        if !trial.order.contains(&slot) {
            trial.order.push(slot);
        }
        Ok(())
    }

    fn append_rows(
        &mut self,
        device: &Device,
        slot: usize,
        positions: Range<usize>,
        rows: Rows<'_>,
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
                    match rows {
                        Rows::Host(host) => {
                            device.stream.memcpy_htod(&host[source], &mut dst)?;
                            device.stream.synchronize()?;
                            self.traffic.h2d += row_offset(count, row_words)?;
                        }
                        Rows::Current => {
                            device
                                .stream
                                .memcpy_dtod(&self.current.slice(source), &mut dst)?;
                        }
                        Rows::Trial(base) => {
                            let slab = self.slab.as_ref().unwrap();
                            device.stream.memcpy_dtod(
                                &slab.slice(base + source.start..base + source.end),
                                &mut dst,
                            )?;
                        }
                    }
                }
                storage => {
                    let io = self.staging.as_mut().unwrap();
                    let host = match rows {
                        Rows::Host(host) => &host[source],
                        Rows::Current => {
                            let host = &mut io.commit[..words];
                            device
                                .stream
                                .memcpy_dtoh(&self.current.slice(source), host)?;
                            device.stream.synchronize()?;
                            self.traffic.d2h += row_offset(count, row_words)?;
                            host
                        }
                        Rows::Trial(base) => {
                            let host = &mut io.commit[..words];
                            let slab = self.slab.as_ref().unwrap();
                            device.stream.memcpy_dtoh(
                                &slab.slice(base + source.start..base + source.end),
                                host,
                            )?;
                            device.stream.synchronize()?;
                            self.traffic.d2h += row_offset(count, row_words)?;
                            host
                        }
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

/// Roll one visit back to its pre-publish `mark`. Pages the failed publish
/// created are dropped and half-written backing tails truncated, so the
/// accepted prefix stays exactly readable. Relocations pressure performed on
/// committed terrain during the publish (a RAM page spilled to a fresh disk
/// backing, a sealed V8 replacement) cannot be undone and stay: they hold
/// only accepted rows. V8 sealing protects the newest complete page and the
/// open tail, and a trial publishes at most `TRIAL_ROWS` rows, so the page
/// whose rows this restores was never sealed during the publish.
fn rollback_visit(visit: &mut Visit, mark: VisitMark, row_words: usize) -> Result<()> {
    visit.pages.truncate(mark.pages);
    if let Some(page) = visit.pages.last_mut() {
        page.rows = mark.last_rows;
    }
    visit.rows = mark.rows;
    visit.device_pages = mark.device_pages;
    let mut ram = 0;
    let mut disk = 0;
    for page in &visit.pages {
        match page.storage {
            Storage::Ram(offset) => ram = ram.max(offset + row_offset(page.rows, row_words)?),
            Storage::Disk(offset) => disk = disk.max(offset + row_offset(page.rows, row_words)?),
            Storage::Device(_) | Storage::V8(_) => {}
        }
    }
    // A relocation may already have shrunk a backing below its extent; only
    // trailing speculative bytes are removed.
    if visit.ram.len_bytes() > ram {
        visit.ram.truncate(ram)?;
    }
    if let Some(backing) = visit.disk.as_mut() {
        if backing.len_bytes() > disk {
            backing.truncate(disk)?;
        }
    }
    Ok(())
}

fn row_offset(rows: usize, row_words: usize) -> Result<u64> {
    u64::try_from(rows)?
        .checked_mul((row_words * size_of::<u16>()) as u64)
        .ok_or_else(|| crate::CacheError::RowOffsetOverflow.into())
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
        .ok_or(crate::CacheError::PageTableOverflow)?)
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

#[cfg(test)]
mod trial_tests {
    use super::*;

    const WORDS: usize = 8;

    fn off(rows: usize) -> u64 {
        row_offset(rows, WORDS).unwrap()
    }

    fn ram_page(rows: usize, offset: u64) -> Page {
        Page {
            rows,
            storage: Storage::Ram(offset),
        }
    }

    fn disk_page(rows: usize, offset: u64) -> Page {
        Page {
            rows,
            storage: Storage::Disk(offset),
        }
    }

    fn mark(rows: usize, pages: usize, last_rows: usize) -> VisitMark {
        VisitMark {
            rows,
            pages,
            last_rows,
            device_pages: 0,
        }
    }

    fn visit(pages: Vec<Page>, rows: usize) -> Visit {
        Visit {
            pages,
            rows,
            device_pages: 0,
            packed_pages: 0,
            table: None,
            ram: PageBacking::ram(off(16)),
            disk: None,
        }
    }

    fn disk_backing() -> PageBacking {
        PageBacking::temporary(&std::env::temp_dir(), off(16)).unwrap()
    }

    #[test]
    fn failed_publish_trims_the_ram_tail_and_drops_new_pages() {
        let mut visit = visit(vec![ram_page(3, 0)], 3);
        visit.ram.append(&[0x1111; WORDS * 3]).unwrap();
        // The publish appended two rows to the open page and opened a new one.
        visit.ram.append(&[0x2222; WORDS * 2]).unwrap();
        visit.pages[0].rows = 5;
        visit.pages.push(ram_page(2, off(3)));
        visit.rows = 5;
        rollback_visit(&mut visit, mark(3, 1, 3), WORDS).unwrap();
        assert_eq!(visit.pages.len(), 1);
        assert_eq!(visit.pages[0].rows, 3);
        assert_eq!(visit.rows, 3);
        let mut words = [0; WORDS * 3];
        visit.ram.read(0, &mut words).unwrap();
        assert_eq!(&words[..WORDS], &[0x1111; WORDS]);
        assert_eq!(visit.ram.len_bytes(), off(3));
        assert_eq!(
            visit.ram.read(off(3), &mut [0]).unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );
    }

    #[test]
    fn failed_publish_keeps_a_relocated_page_and_truncates_its_disk_tail() {
        let mut visit = visit(vec![ram_page(3, 0)], 3);
        visit.ram.append(&[0x3333; WORDS * 3]).unwrap();
        // Pressure spilled the open page to a fresh disk backing, then the
        // publish appended two rows to it and opened a trailing new page.
        let mut disk = disk_backing();
        disk.append(&[0x3333; WORDS * 3]).unwrap();
        disk.append(&[0x4444; WORDS * 2]).unwrap();
        disk.append(&[0x5555; WORDS * 2]).unwrap();
        visit.ram.truncate(0).unwrap();
        visit.pages[0].storage = Storage::Disk(0);
        visit.pages[0].rows = 5;
        visit.pages.push(disk_page(2, off(5)));
        visit.rows = 5;
        visit.disk = Some(disk);
        rollback_visit(&mut visit, mark(3, 1, 3), WORDS).unwrap();
        assert_eq!(visit.pages.len(), 1);
        assert_eq!(visit.pages[0].rows, 3);
        assert_eq!(visit.rows, 3);
        assert_eq!(visit.ram.len_bytes(), 0);
        let disk = visit.disk.as_ref().unwrap();
        assert_eq!(disk.len_bytes(), off(3));
        let mut words = [0; WORDS * 3];
        disk.read(0, &mut words).unwrap();
        assert_eq!(&words[..WORDS], &[0x3333; WORDS]);
        assert_eq!(
            disk.read(off(3), &mut [0]).unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );
    }

    #[test]
    fn rollback_of_an_untouched_visit_is_a_no_op() {
        let mut disk = disk_backing();
        disk.append(&[0x6666; WORDS * 5]).unwrap();
        let mut visit = visit(vec![disk_page(5, 0)], 5);
        visit.disk = Some(disk);
        rollback_visit(&mut visit, mark(5, 1, 5), WORDS).unwrap();
        assert_eq!(visit.pages.len(), 1);
        assert_eq!(visit.pages[0].rows, 5);
        assert_eq!(visit.rows, 5);
        assert_eq!(visit.disk.as_ref().unwrap().len_bytes(), off(5));
    }

    #[test]
    fn failed_publish_of_an_empty_visit_clears_the_first_page() {
        let mut visit = visit(vec![], 0);
        visit.ram.append(&[0x7777; WORDS * 2]).unwrap();
        visit.pages.push(ram_page(2, 0));
        visit.rows = 2;
        rollback_visit(&mut visit, mark(0, 0, 0), WORDS).unwrap();
        assert!(visit.pages.is_empty());
        assert_eq!(visit.rows, 0);
        assert_eq!(visit.ram.len_bytes(), 0);
    }
}
