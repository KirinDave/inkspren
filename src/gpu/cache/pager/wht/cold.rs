use super::super::{PageBacking, host_fits_page, open_disk};
use super::Result;
use crate::gpu::driver::{
    Buffer, DevicePtr, DeviceRepr, HostBuffer, HostPrefix, Stream, ValidAsZeroBits, alloc_pinned,
};
use std::{
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

#[derive(Clone, Copy)]
pub(in crate::gpu) enum Location {
    Ram(u64),
    File(u64),
}

#[derive(Default)]
pub struct Traffic {
    pub d2h: u64,
    pub h2d_calls: u64,
    pub table_h2d: u64,
    pub table_uploads: u64,
    pub pinned_reuse_wait: Duration,
    pub spill_copy_wait: Duration,
    pub h2d: u64,
    pub ram_read: u64,
    pub disk_read: u64,
    pub disk_written: u64,
    pub skipped_cold: u64,
    pub selector_readback: u64,
    pub selector_wait: Duration,
}

pub(super) struct Backing {
    page_bytes: usize,
    ram_limit: u64,
    file_limit: u64,
    directory: Option<PathBuf>,
    ram: PageBacking,
    file: Option<PageBacking>,
}

impl Backing {
    pub(super) fn new(
        page_bytes: usize,
        ram_limit: u64,
        file_limit: u64,
        directory: Option<PathBuf>,
    ) -> Self {
        Self {
            page_bytes,
            ram_limit,
            file_limit,
            directory,
            ram: PageBacking::ram(ram_limit),
            file: None,
        }
    }

    pub(super) fn bytes(&self) -> [u64; 2] {
        [
            self.ram.len_bytes(),
            self.file.as_ref().map_or(0, PageBacking::len_bytes),
        ]
    }

    fn reserve(&mut self) -> Result<()> {
        let size = self.page_bytes as u64;
        if self.file.is_none()
            && self.ram.len_bytes() + size <= self.ram_limit
            && host_fits_page(self.page_bytes).unwrap_or(false)
        {
            return Ok(());
        }
        self.reserve_file()
    }

    fn reserve_file(&mut self) -> Result<()> {
        if self.file.as_ref().map_or(0, PageBacking::len_bytes) + self.page_bytes as u64
            > self.file_limit
        {
            return Err("WHT private backing limit reached".into());
        }
        if self.file.is_none() {
            self.file = Some(open_disk(&mut self.directory, self.file_limit)?);
        }
        Ok(())
    }

    fn append(&mut self, words: &[u16]) -> Result<Location> {
        assert_eq!(size_of_val(words), self.page_bytes);
        if self.file.is_none() {
            match self.ram.append(words) {
                Ok(offset) => return Ok(Location::Ram(offset)),
                Err(err) if err.kind() == std::io::ErrorKind::OutOfMemory => self.reserve_file()?,
                Err(err) => return Err(err.into()),
            }
        }
        Ok(Location::File(self.file.as_mut().unwrap().append(words)?))
    }

    fn read(&self, place: Location, dest: &mut [u16]) -> Result<()> {
        assert_eq!(size_of_val(dest), self.page_bytes);
        match place {
            Location::Ram(offset) => self.ram.read(offset, dest)?,
            Location::File(offset) => self
                .file
                .as_ref()
                .expect("committed private file")
                .read(offset, dest)?,
        }
        Ok(())
    }
}

pub(in crate::gpu) const FETCH_PAGES: usize = 32;

struct Stage {
    host: HostBuffer<u16>,
    payload: Buffer<u16>,
    host_table: HostBuffer<u64>,
    table: Buffer<u64>,
}

fn pinned<T: ValidAsZeroBits + DeviceRepr>(
    stream: &Arc<Stream>,
    words: usize,
) -> Result<HostBuffer<T>> {
    // SAFETY: the fresh allocation is initialized before exposing a safe slice.
    let mut buffer = unsafe { alloc_pinned::<T>(stream.context(), words)? };
    unsafe { buffer.as_mut_ptr()?.write_bytes(0, words) };
    Ok(buffer)
}

impl Stage {
    fn new(stream: &Arc<Stream>, page_words: usize) -> Result<Self> {
        let words = FETCH_PAGES * page_words;
        Ok(Self {
            host: pinned(stream, words)?,
            payload: stream.alloc_zeros(words)?,
            host_table: pinned(stream, FETCH_PAGES)?,
            table: stream.alloc_zeros(FETCH_PAGES)?,
        })
    }
}

pub(in crate::gpu) struct Cold {
    stages: Option<[Stage; 2]>,
    backing: Backing,
    pub(in crate::gpu) traffic: Traffic,
}

impl Cold {
    pub(super) fn new(backing: Backing) -> Self {
        Self {
            stages: None,
            backing,
            traffic: Traffic::default(),
        }
    }

    pub(super) fn bytes(&self) -> [u64; 2] {
        self.backing.bytes()
    }

    #[cfg(all(test, feature = "rocm"))]
    pub(super) fn restrict_backing(&mut self, ram: Option<u64>, file: Option<u64>) {
        assert_eq!(self.bytes(), [0, 0]);
        if let Some(bytes) = ram {
            self.backing.ram_limit = bytes;
            self.backing.ram = PageBacking::ram(bytes);
        }
        if let Some(bytes) = file {
            self.backing.file_limit = bytes;
        }
    }

    pub(in crate::gpu) fn staging_pending_bytes(&self) -> usize {
        if self.stages.is_none() {
            2 * FETCH_PAGES * (self.backing.page_bytes + size_of::<u64>())
        } else {
            0
        }
    }

    pub(super) fn workspace(&self) -> [usize; 2] {
        let staged = self.stages.as_ref().map_or(0, |_| self.stage_bytes());
        [staged, staged]
    }

    fn stage_bytes(&self) -> usize {
        2 * FETCH_PAGES * (self.backing.page_bytes + size_of::<u64>())
    }

    pub(super) fn read_page(&self, place: Location) -> Result<Vec<u16>> {
        let mut out = vec![0u16; self.backing.page_bytes / size_of::<u16>()];
        self.backing.read(place, &mut out)?;
        Ok(out)
    }

    pub(super) fn spill_host(
        &mut self,
        stream: &Arc<Stream>,
        words: &[u16],
        admit_stages: impl FnOnce(usize) -> Result<()>,
    ) -> Result<Location> {
        self.backing.reserve()?;
        if self.stages.is_none() {
            admit_stages(self.stage_bytes())?;
            let page_words = self.backing.page_bytes / size_of::<u16>();
            self.stages = Some([Stage::new(stream, page_words)?, Stage::new(stream, page_words)?]);
        }
        let place = self.backing.append(words)?;
        if matches!(place, Location::File(_)) {
            self.traffic.disk_written += self.backing.page_bytes as u64;
        }
        Ok(place)
    }

    pub(super) fn spill(
        &mut self,
        stream: &Arc<Stream>,
        page: &Buffer<u16>,
        admit_stages: impl FnOnce(usize) -> Result<()>,
    ) -> Result<Location> {
        self.backing.reserve()?;
        if self.stages.is_none() {
            admit_stages(self.stage_bytes())?;
            let words = self.backing.page_bytes / size_of::<u16>();
            self.stages = Some([Stage::new(stream, words)?, Stage::new(stream, words)?]);
        }
        let n = self.backing.page_bytes;
        let host = &mut self.stages.as_mut().unwrap()[0].host;
        let words = n / size_of::<u16>();
        let started = Instant::now();
        stream.memcpy_dtoh(page, &mut HostPrefix(host, words))?;
        // Borrowing the pinned buffer waits on its DMA event on either backend.
        let payload = &host.as_slice()?[..words];
        self.traffic.spill_copy_wait += started.elapsed();
        self.traffic.d2h += n as u64;
        let place = self.backing.append(payload)?;
        if matches!(place, Location::File(_)) {
            self.traffic.disk_written += n as u64;
        }
        Ok(place)
    }

    /// Logical entries correspond to the caller's contiguous window; holes remain zero.
    /// All readers must run on `stream` before reusing the same stage.
    pub(in crate::gpu) fn fetch_batch(
        &mut self,
        stream: &Arc<Stream>,
        places: &[Option<Location>],
        stage: usize,
    ) -> Result<&Buffer<u64>> {
        assert!(!places.is_empty() && places.len() <= FETCH_PAGES);
        let io = &mut self.stages.as_mut().expect("cold pages have staging")[stage];
        let n = self.backing.page_bytes;
        let (base, access) = io.payload.device_ptr(stream);
        drop(access);
        let started = Instant::now();
        let pointers = io.host_table.as_mut_slice()?;
        let words = io.host.as_mut_slice()?;
        self.traffic.pinned_reuse_wait += started.elapsed();
        let count = fill_batch(places, pointers, words, base as u64, n, |place, dest| {
            self.backing.read(place, dest)?;
            match place {
                Location::Ram(_) => self.traffic.ram_read += n as u64,
                Location::File(_) => self.traffic.disk_read += n as u64,
            }
            Ok(())
        })?;
        self.traffic.skipped_cold += (places.len() - count) as u64;
        if count != 0 {
            let words = count * (n / size_of::<u16>());
            stream.memcpy_htod(&HostPrefix(&mut io.host, words), &mut io.payload)?;
            self.traffic.h2d += (count * n) as u64;
            self.traffic.h2d_calls += 1;
        }
        stream.memcpy_htod(&HostPrefix(&mut io.host_table, places.len()), &mut io.table)?;
        self.traffic.table_h2d += (places.len() * size_of::<u64>()) as u64;
        self.traffic.table_uploads += 1;
        Ok(&io.table)
    }
}

fn fill_batch(
    places: &[Option<Location>],
    pointers: &mut [u64],
    out: &mut [u16],
    base: u64,
    page_bytes: usize,
    mut read: impl FnMut(Location, &mut [u16]) -> Result<()>,
) -> Result<usize> {
    let words = page_bytes / size_of::<u16>();
    let mut packed = 0;
    for (&entry, pointer) in places.iter().zip(&mut pointers[..places.len()]) {
        *pointer = if let Some(place) = entry {
            let start = packed * words;
            read(place, &mut out[start..start + words])?;
            packed += 1;
            base + (start * size_of::<u16>()) as u64
        } else {
            0
        };
    }
    Ok(packed)
}

#[test]
fn sparse_batch_compacts_payload_and_clears_holes_on_stage_reuse() -> Result<()> {
    use Location::Ram;
    let mut table = [u64::MAX; FETCH_PAGES];
    let mut data = [0xffff; FETCH_PAGES * 4];
    let fill = |place, out: &mut [u16]| -> Result<()> {
        let Ram(value) = place else {
            panic!("wrong tier")
        };
        out.fill(value as u16);
        Ok(())
    };
    let places = [None, Some(Ram(0x1234)), None, Some(Ram(0xabcd))];
    assert_eq!(
        fill_batch(&places, &mut table, &mut data, 1024, 8, fill)?,
        2
    );
    assert_eq!(&table[..4], &[0, 1024, 0, 1032]);
    assert_eq!(
        &data[..12],
        &[
            0x1234, 0x1234, 0x1234, 0x1234, 0xabcd, 0xabcd, 0xabcd, 0xabcd, 0xffff, 0xffff, 0xffff,
            0xffff
        ]
    );
    let places = [Some(Ram(7)), None];
    assert_eq!(
        fill_batch(&places, &mut table, &mut data, 1024, 8, fill)?,
        1
    );
    assert_eq!(&table[..2], &[1024, 0]);
    assert_eq!(&data[..4], &[7; 4]);
    assert_eq!(
        fill_batch(
            &[None; FETCH_PAGES],
            &mut table,
            &mut data,
            1024,
            8,
            |_, _| panic!("read a hole")
        )?,
        0
    );
    assert_eq!(table, [0; FETCH_PAGES]);
    Ok(())
}

#[test]
fn backing_moves_from_ram_to_private_file_without_reencoding() -> Result<()> {
    let dir = std::env::temp_dir();
    let mut store = Backing::new(8, 8, 16, Some(dir));
    let mut receipts = Vec::new();
    for input in [
        [0xffff, 0x7e00, 0xa111, 0xbb33],
        [0xad01, 0x4321, 0x9012, 0x0987],
        [0, 1, 2, 3],
    ] {
        store.reserve()?;
        receipts.push((store.append(&input)?, input));
    }
    assert!(matches!(receipts[0].0, Location::Ram(0)));
    assert!(matches!(receipts[1].0, Location::File(0)));
    assert!(matches!(receipts[2].0, Location::File(8)));
    assert!(store.reserve().is_err());
    assert_eq!(store.bytes(), [8, 16]);
    for (place, input) in receipts.into_iter().rev() {
        let mut words = [0; 4];
        store.read(place, &mut words)?;
        assert_eq!(words, input);
    }
    Ok(())
}
