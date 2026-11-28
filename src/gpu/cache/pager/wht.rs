use super::{Device, DevicePage, Result};
use crate::gpu::abi::Argument;
use crate::gpu::cache::DedicatedBuffer;
use crate::gpu::driver::{DevicePtr, DevicePtrMut};
use crate::gpu::model::{EXT, NKV, N_SLOT};
use crate::gpu::paged_attention::PagedArgs;

pub(in crate::gpu) const PAGE_ROWS: usize = 128;
pub(in crate::gpu) const QUERY_GROUP: usize = 16;

const SUMMARY_PAGE_BYTES: usize = NKV * 416;

#[derive(Clone, Copy)]
#[repr(C)]
pub(in crate::gpu) struct SparseArgs {
    pub base: WhtArgs,
    summary: [u32; 2],
    work: [u32; 2],
    pins: [u32; 2],
    counters: [u32; 2],
    style: u32,
    pub far: u32,
    pub top: u32,
    words: u32,
}
const _: () = assert!(size_of::<SparseArgs>() == 772 && align_of::<SparseArgs>() == 4);
// Pointers are serialized as two initialized words; owners live on the same stream.
unsafe impl Argument for SparseArgs {}

fn address(p: usize) -> [u32; 2] {
    [p as u32, (p >> 32) as u32]
}

pub(in crate::gpu) struct Selection {
    top: usize,
    capacity: usize,
    summaries: [Option<DedicatedBuffer<u32>>; N_SLOT],
    work: DedicatedBuffer<u32>,
    pins: DedicatedBuffer<u32>,
}

impl Selection {
    pub fn new(
        device: &Device,
        top: Option<usize>,
        limit: usize,
        anchors: &[usize],
    ) -> Result<Self> {
        let capacity = limit.div_ceil(PAGE_ROWS);
        if capacity == 0 || limit > 256 * 1024 || top.is_some_and(|k| k > 128 || anchors.len() > k)
        {
            return Err("invalid WHT sparse cap, retrieval budget or anchor count".into());
        }
        let mut pin = vec![0u32; capacity.div_ceil(32)];
        for &page in anchors {
            if page >= capacity || (pin[page / 32] & (1 << (page % 32))) != 0 {
                return Err("duplicate or out-of-range WHT anchor page".into());
            }
            pin[page / 32] |= 1 << (page % 32);
        }
        let work_words = NKV
            * (super::super::super::paged_attention::MAX_QUERIES / QUERY_GROUP)
            * (capacity + capacity.div_ceil(32));
        let charge = (work_words + pin.len()) * size_of::<u32>();
        if device.pager_headroom(0, 0)?.available() < charge {
            return Err("WHT selector scratch does not fit".into());
        }
        let alloc = |n| -> Result<DedicatedBuffer<u32>> {
            Ok(DedicatedBuffer::allocate_words(
                &device.stream,
                n,
                #[cfg(test)]
                false,
            )?
            .ok_or("WHT selector allocation failed")?)
        };
        let mut pins = alloc(pin.len())?;
        device.stream.memcpy_htod(&pin, pins.buffer_mut())?;
        Ok(Self {
            top: top.unwrap_or(capacity),
            capacity,
            summaries: std::array::from_fn(|_| None),
            work: alloc(work_words)?,
            pins,
        })
    }

    fn bytes(&self) -> usize {
        (self.work.buffer().len()
            + self.pins.buffer().len()
            + self
                .summaries
                .iter()
                .flatten()
                .map(|b| b.buffer().len())
                .sum::<usize>())
            * size_of::<u32>()
    }

    fn grow(&mut self, device: &Device, overhead: usize, slot: usize, pages: usize) -> Result<()> {
        let words = SUMMARY_PAGE_BYTES / size_of::<u32>();
        let need = pages.max(1);
        assert!(need <= self.capacity);
        let bound = need.next_power_of_two().min(self.capacity) * words;
        let owner = &mut self.summaries[slot];
        if owner
            .as_ref()
            .is_some_and(|a| a.buffer().len() >= need * words)
        {
            return Ok(());
        }
        if device.pager_headroom(overhead, 0)?.available() < bound * size_of::<u32>() {
            return Err("WHT summary slab does not fit".into());
        }
        let mut next = DedicatedBuffer::allocate_words(
            &device.stream,
            bound,
            #[cfg(test)]
            false,
        )?
        .ok_or("WHT summary allocation failed")?;
        if let Some(old) = owner.take() {
            let len = old.buffer().len();
            let copied = device
                .stream
                .memcpy_dtod(old.buffer(), &mut next.buffer_mut().slice_mut(..len));
            let drained = device.stream.synchronize();
            // Both summary readers and copy share this stream. Retire only after the drain.
            if copied.is_err() || drained.is_err() {
                *owner = Some(old);
                copied?;
                drained?;
            } else {
                old.retire()?;
            }
        }
        *owner = Some(next);
        Ok(())
    }

    pub fn dispatch<T>(
        &mut self,
        device: &mut Device,
        slot: usize,
        first: usize,
        base: WhtArgs,
        issue: impl FnOnce(&mut Device, SparseArgs) -> Result<T>,
    ) -> Result<T> {
        let far = first.saturating_add(1).saturating_sub(EXT) / PAGE_ROWS;
        let stream = device.stream.clone();
        let summary = self.summaries[slot]
            .as_mut()
            .expect("reserved sparse summary owner");
        let (summary, sw) = summary.buffer_mut().device_ptr_mut(&stream);
        let (work, ww) = self.work.buffer_mut().device_ptr_mut(&stream);
        let (pins, pr) = self.pins.buffer().device_ptr(&stream);
        let args = SparseArgs {
            base,
            summary: address(summary as usize),
            work: address(work as usize),
            pins: address(pins as usize),
            counters: [0, 0],
            style: 1,
            far: far as u32,
            top: self.top as u32,
            words: far.div_ceil(32) as u32,
        };
        let result = issue(device, args);
        drop((sw, ww, pr));
        result
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(in crate::gpu) enum Mode {
    #[cfg(test)]
    K3V2 = 3,
    Kv4 = 4,
}

impl Mode {
    pub(in crate::gpu) const fn page_bytes(self) -> usize {
        (match self {
            #[cfg(test)]
            Self::K3V2 => 84,
            Self::Kv4 => 132,
        }) * NKV
            * PAGE_ROWS
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
pub(in crate::gpu) struct WhtArgs {
    pub chunk: PagedArgs,
    pub visit: u32,
    pub mode: Mode,
    pub page_start: u32,
    pub valid_rows: u32,
    pub first_row: u32,
    pub row_count: u32,
}
const _: () = assert!(size_of::<WhtArgs>() == 724 && align_of::<WhtArgs>() == 4);
// The layout consists of initialized 32-bit words and contains no pointers.
unsafe impl Argument for WhtArgs {}

#[derive(Default)]
pub(in crate::gpu) struct Visit {
    pub(in crate::gpu) rows: usize,
    pub(in crate::gpu) pages: Vec<DevicePage>,
}

pub(in crate::gpu) struct Pool {
    pub(in crate::gpu) mode: Mode,
    pub(in crate::gpu) visits: [Visit; N_SLOT],
    pages: usize,
    pub selection: Option<Selection>,
}

impl Pool {
    pub fn new(mode: Mode) -> Self {
        Self {
            mode,
            visits: std::array::from_fn(|_| Visit::default()),
            pages: 0,
            selection: None,
        }
    }

    pub fn bytes(&self) -> usize {
        self.pages * self.mode.page_bytes()
    }

    pub fn allocation(&self) -> usize {
        self.bytes() + self.selection.as_ref().map_or(0, Selection::bytes)
    }

    pub fn reserve(
        &mut self,
        device: &Device,
        overhead: usize,
        slot: usize,
        end: usize,
    ) -> Result<()> {
        let charge = overhead + self.allocation();
        if let Some(s) = &mut self.selection {
            s.grow(device, charge, slot, end / PAGE_ROWS)?;
        }
        let count = end
            .div_ceil(PAGE_ROWS)
            .saturating_sub(self.visits[slot].pages.len());
        if count == 0 {
            return Ok(());
        }
        let page_bytes = self.mode.page_bytes();
        let required = count * page_bytes;
        if device
            .pager_headroom(overhead + self.allocation(), 0)?
            .available()
            < required
        {
            return Err("WHT device-only witness cannot fit its next full-attention pages".into());
        }
        for _ in 0..count {
            let page = DevicePage::allocate_words(
                &device.stream,
                page_bytes / size_of::<u16>(),
                #[cfg(test)]
                false,
            )?
            .ok_or("WHT page allocation failed")?;
            self.visits[slot].pages.push(page);
            self.pages += 1;
        }
        Ok(())
    }
}

#[test]
fn payload_matches_pinned_pool_without_shared_slab_padding() {
    assert_eq!(Mode::K3V2.page_bytes(), 86_016);
    assert_eq!(Mode::Kv4.page_bytes(), 135_168);
    assert_eq!(Mode::K3V2.page_bytes() * 16, 1_376_256);
}
