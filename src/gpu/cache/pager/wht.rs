use super::{table_capacity, Device, DevicePage, Result};
use crate::gpu::abi::Argument;
use crate::gpu::cache::DedicatedBuffer;
use crate::gpu::driver::{Buffer, DevicePtrMut};
use crate::gpu::model::{EXT, HD, NH, NKV, N_SLOT};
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

const B1_MAX_TILES: usize = 64;
const B1_PAGES_PER_TILE: usize = 4;
const PARTIAL_WORDS: usize = NH * (HD + 2);
const B1_PARTIAL_WORDS: usize = B1_MAX_TILES * PARTIAL_WORDS;

pub(in crate::gpu) fn fold_shape(pages: usize, rows: usize) -> (usize, usize) {
    assert!(pages > 0 && rows > 0);
    let width = if rows == 1 {
        B1_PAGES_PER_TILE.max(pages.div_ceil(B1_MAX_TILES))
    } else {
        pages
    };
    (width, pages.div_ceil(width))
}

#[derive(Clone, Copy)]
#[repr(C)]
pub(in crate::gpu) struct FoldArgs {
    sparse: SparseArgs,
    table: [u32; 2],
    partial: [u32; 2],
    page_width: u32,
    tiles: u32,
    begin: u32,
    end: u32,
    emit: u32,
}
const _: () = assert!(size_of::<FoldArgs>() == 808 && align_of::<FoldArgs>() == 4);
// Matches the HIP struct; included buffers and the page owners live on the same stream.
unsafe impl Argument for FoldArgs {}

impl FoldArgs {
    pub fn new(
        base: WhtArgs,
        sparse: Option<SparseArgs>,
        table: usize,
        partial: usize,
        range: std::ops::Range<usize>,
        rows: usize,
        emit: bool,
    ) -> Self {
        let (page_width, tiles) = fold_shape(range.len(), rows);
        let sparse = sparse.unwrap_or(SparseArgs {
            base,
            summary: [0; 2],
            work: [0; 2],
            pins: [0; 2],
            counters: [0; 2],
            style: 0,
            far: 0,
            top: 0,
            words: 0,
        });
        Self {
            sparse: SparseArgs { base, ..sparse },
            table: address(table),
            partial: address(partial),
            page_width: page_width as u32,
            tiles: tiles as u32,
            begin: range.start as u32,
            end: range.end as u32,
            emit: u32::from(emit),
        }
    }
}

fn address(p: usize) -> [u32; 2] {
    [p as u32, (p >> 32) as u32]
}

const SUMMARY_WORDS: usize = SUMMARY_PAGE_BYTES / size_of::<u32>();
const SELECT_GROUPS: usize =
    super::super::super::paged_attention::MAX_QUERIES.div_ceil(QUERY_GROUP);

fn allocation_pages(need: usize, capacity: usize) -> usize {
    assert!(need <= capacity);
    need.next_power_of_two().min(capacity)
}

fn summary_prefix(rows: usize) -> std::ops::Range<usize> {
    0..rows / PAGE_ROWS * SUMMARY_WORDS
}

struct ScratchLayout {
    work: usize,
    pins: usize,
}

impl ScratchLayout {
    fn new(pages: usize, has_anchors: bool) -> Self {
        let mask = pages.div_ceil(32);
        Self {
            work: NKV * SELECT_GROUPS * (pages + mask),
            pins: if has_anchors { mask } else { 0 },
        }
    }

    fn words(&self) -> usize {
        self.work + self.pins
    }

    fn pin_words(&self, pages: usize, anchors: &[usize]) -> Vec<u32> {
        let mut mask = vec![0; self.pins];
        for &page in anchors.iter().take_while(|&&page| page < pages) {
            mask[page / 32] |= 1 << (page % 32);
        }
        mask
    }
}

struct Scratch {
    buffer: DedicatedBuffer<u32>,
    pages: usize,
    layout: ScratchLayout,
}

pub(in crate::gpu) struct Selection {
    top: usize,
    capacity: usize,
    anchors: Box<[usize]>,
    summaries: [Option<DedicatedBuffer<u32>>; N_SLOT],
    scratch: Option<Scratch>,
}

impl Selection {
    pub fn new(
        _device: &Device,
        top: Option<usize>,
        limit: usize,
        anchors: &[usize],
    ) -> Result<Self> {
        let capacity = limit.div_ceil(PAGE_ROWS);
        if !(1..=super::super::super::MAX_POSITION_ROWS).contains(&limit)
            || top.is_some_and(|k| k > 128 || anchors.len() > k)
        {
            return Err("invalid WHT sparse cap, retrieval budget or anchor count".into());
        }
        let mut anchors = anchors.to_vec();
        anchors.sort_unstable();
        if anchors.last().is_some_and(|&page| page >= capacity)
            || anchors.windows(2).any(|pages| pages[0] == pages[1])
        {
            return Err("duplicate or out-of-range WHT anchor page".into());
        }
        Ok(Self {
            top: top.unwrap_or(capacity),
            capacity,
            anchors: anchors.into_boxed_slice(),
            summaries: std::array::from_fn(|_| None),
            scratch: None,
        })
    }

    fn bytes(&self) -> usize {
        self.scratch
            .as_ref()
            .map_or(0, |s| s.buffer.buffer().num_bytes())
            + self
                .summaries
                .iter()
                .flatten()
                .map(|b| b.buffer().num_bytes())
                .sum::<usize>()
    }

    fn allocate(
        device: &Device,
        words: usize,
        error: &'static str,
    ) -> Result<DedicatedBuffer<u32>> {
        Ok(DedicatedBuffer::allocate_words(
            &device.stream,
            words,
            #[cfg(test)]
            false,
        )?
        .ok_or(error)?)
    }

    fn grow(
        &mut self,
        device: &Device,
        mut occupied: usize,
        slot: usize,
        previous_rows: usize,
        end: usize,
    ) -> Result<()> {
        let logical = end.div_ceil(PAGE_ROWS);
        assert!(logical <= self.capacity);
        if self.top > 0
            && logical > self.top
            && self.scratch.as_ref().is_none_or(|s| s.pages < logical)
        {
            let pages = allocation_pages(logical, self.capacity);
            let layout = ScratchLayout::new(pages, !self.anchors.is_empty());
            let bytes = layout.words() * size_of::<u32>();
            device.check_required_kv(occupied, bytes)?;
            let mut buffer =
                Self::allocate(device, layout.words(), "WHT selector allocation failed")?;
            if layout.pins != 0 {
                let mask = layout.pin_words(pages, &self.anchors);
                let uploaded = device
                    .stream
                    .memcpy_htod(&mask, &mut buffer.buffer_mut().slice_mut(layout.work..));
                let drained = device.stream.synchronize();
                uploaded?;
                drained?;
            } else if self.scratch.is_some() {
                device.stream.synchronize()?;
            }
            if let Some(old) = self.scratch.replace(Scratch {
                buffer,
                pages,
                layout,
            }) {
                occupied -= old.buffer.buffer().num_bytes();
                old.buffer.retire()?;
            }
            occupied += bytes;
        }

        let complete = end / PAGE_ROWS;
        if complete == 0 {
            return Ok(());
        }
        let owner = &mut self.summaries[slot];
        if owner
            .as_ref()
            .is_some_and(|a| a.buffer().len() >= complete * SUMMARY_WORDS)
        {
            return Ok(());
        }
        let bound = allocation_pages(complete, self.capacity) * SUMMARY_WORDS;
        device.check_required_kv(occupied, bound * size_of::<u32>())?;
        let mut next = Self::allocate(device, bound, "WHT summary allocation failed")?;
        if let Some(old) = owner.as_ref() {
            let prefix = summary_prefix(previous_rows);
            let copied = if prefix.is_empty() {
                Ok(())
            } else {
                device.stream.memcpy_dtod(
                    &old.buffer().slice(prefix.clone()),
                    &mut next.buffer_mut().slice_mut(prefix),
                )
            };
            let drained = device.stream.synchronize();
            copied?;
            drained?;
        }
        if let Some(old) = owner.replace(next) {
            old.retire()?;
        }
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
        let (summary, sw) = self.summaries[slot].as_mut().map_or((0, None), |owner| {
            let (ptr, guard) = owner.buffer_mut().device_ptr_mut(&stream);
            (ptr as usize, Some(guard))
        });
        let (work, pins, ww) = if self.top > 0 && self.top < far {
            let scratch = self
                .scratch
                .as_mut()
                .expect("reserved sparse selector scratch");
            assert!(far <= scratch.pages);
            let (ptr, guard) = scratch.buffer.buffer_mut().device_ptr_mut(&stream);
            let work = ptr as usize;
            let pins = if scratch.layout.pins == 0 {
                0
            } else {
                work + scratch.layout.work * size_of::<u32>()
            };
            (work, pins, Some(guard))
        } else {
            (0, 0, None)
        };
        let args = SparseArgs {
            base,
            summary: address(summary),
            work: address(work),
            pins: address(pins),
            counters: [0, 0],
            style: 1,
            far: far as u32,
            top: self.top as u32,
            words: far.div_ceil(32) as u32,
        };
        let result = issue(device, args);
        drop((sw, ww));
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
    pub(in crate::gpu) table: Option<Buffer<u64>>,
}

pub(in crate::gpu) struct Pool {
    pub(in crate::gpu) mode: Mode,
    pub(in crate::gpu) visits: [Visit; N_SLOT],
    pages: usize,
    pub partial: Option<Buffer<f32>>,
    pub selection: Option<Selection>,
}

impl Pool {
    pub fn new(mode: Mode) -> Self {
        Self {
            mode,
            visits: std::array::from_fn(|_| Visit::default()),
            pages: 0,
            partial: None,
            selection: None,
        }
    }

    pub fn bytes(&self) -> usize {
        self.pages * self.mode.page_bytes()
    }

    pub fn allocation(&self) -> usize {
        self.bytes()
            + self.selection.as_ref().map_or(0, Selection::bytes)
            + self.partial.as_ref().map_or(0, Buffer::num_bytes)
            + self
                .visits
                .iter()
                .filter_map(|v| v.table.as_ref())
                .map(Buffer::num_bytes)
                .sum::<usize>()
    }

    pub fn reserve_decode_partial(
        &mut self,
        device: &Device,
        overhead: usize,
        end: usize,
    ) -> Result<()> {
        if self.partial.is_none() && fold_shape(end.div_ceil(PAGE_ROWS), 1).1 > 1 {
            device.check_required_kv(
                overhead + self.allocation(),
                B1_PARTIAL_WORDS * size_of::<f32>(),
            )?;
            self.partial = Some(device.stream.alloc_zeros(B1_PARTIAL_WORDS).map_err(|err| {
                format!(
                    "HIP WHT B1 partial allocation ({} bytes) failed: {err}",
                    B1_PARTIAL_WORDS * size_of::<f32>()
                )
            })?);
        }
        Ok(())
    }

    pub fn reserve(
        &mut self,
        device: &Device,
        overhead: usize,
        slot: usize,
        end: usize,
    ) -> Result<()> {
        let rows = end - self.visits[slot].rows;
        if rows == 1 {
            self.reserve_decode_partial(device, overhead, end)?;
        }
        let occupied = overhead + self.allocation();
        if let Some(s) = &mut self.selection {
            s.grow(device, occupied, slot, self.visits[slot].rows, end)?;
        }
        let logical = end.div_ceil(PAGE_ROWS);
        let count = logical.saturating_sub(self.visits[slot].pages.len());
        if count == 0 {
            return Ok(());
        }
        let table = &self.visits[slot].table;
        let need_table = table.as_ref().map_or(true, |t| t.len() < logical);
        let table_len = if need_table {
            table_capacity(logical)?
        } else {
            0
        };
        let page_bytes = self.mode.page_bytes();
        device.check_required_kv(
            overhead + self.allocation(),
            count * page_bytes + table_len * size_of::<u64>(),
        )?;
        let visit = &mut self.visits[slot];
        if need_table {
            let mut next = device.stream.alloc_zeros(table_len)?;
            if let Some(previous) = &visit.table {
                device
                    .stream
                    .memcpy_dtod(previous, &mut next.slice_mut(..previous.len()))?;
            }
            visit.table = Some(next);
        }
        let table = visit
            .table
            .as_mut()
            .expect("WHT table initialized by reserve");
        for _ in 0..count {
            let page = DevicePage::allocate_words(
                &device.stream,
                page_bytes / size_of::<u16>(),
                #[cfg(test)]
                false,
            )?
            .ok_or("WHT page allocation failed")?;
            // Keep the owner even if same-stream publication fails after submission.
            let index = visit.pages.len();
            visit.pages.push(page);
            self.pages += 1;
            device.publish_page_encoding(visit.pages[index].buffer(), table, index, false)?;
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

#[test]
fn selector_workspace_tracks_reserved_pages_across_old_cap() {
    let limit = super::super::super::MAX_POSITION_ROWS.div_ceil(PAGE_ROWS);
    let anchors = [0, 31, 2047, 2048, 8593, 16384];
    let mut previous = Vec::new();
    for (rows, logical, pages, work, pins) in [
        (262_144usize, 2048, 2048, 135_168, 64),
        (262_145, 2049, 4096, 270_336, 128),
        (1_099_999, 8594, 16384, 1_081_344, 512),
    ] {
        assert_eq!(rows.div_ceil(PAGE_ROWS), logical);
        assert_eq!(allocation_pages(logical, limit), pages);
        let layout = ScratchLayout::new(pages, true);
        assert_eq!((layout.work, layout.pins), (work, pins));
        assert_eq!(ScratchLayout::new(pages, false).words(), work);
        let mask = layout.pin_words(pages, &anchors);
        assert_eq!(&mask[..previous.len()], &previous);
        for p in 0..pages {
            assert_eq!(mask[p / 32] & (1 << (p % 32)) != 0, anchors.contains(&p));
        }
        previous = mask;
    }
    assert_eq!(allocation_pages(2049, 2049), 2049);
}

#[test]
fn summary_growth_copies_only_initialized_complete_pages() {
    let limit = super::super::super::MAX_POSITION_ROWS.div_ceil(PAGE_ROWS);
    for (old_rows, new_rows, sealed, allocated) in [
        (262_143, 262_144, 2047, 2048),
        (262_144, 262_145, 2048, 2048),
        (524_289, 1_099_999, 4096, 16384),
    ] {
        let prefix = summary_prefix(old_rows);
        assert_eq!(prefix, 0..sealed * SUMMARY_WORDS);
        assert_eq!(allocation_pages(new_rows / PAGE_ROWS, limit), allocated);
        let previous: Vec<_> = (0..prefix.end).map(|i| i as u32).collect();
        let mut next = vec![u32::MAX; allocated * SUMMARY_WORDS];
        next[prefix.clone()].copy_from_slice(&previous[prefix.clone()]);
        assert_eq!(&next[..prefix.end], &previous);
        assert!(next[prefix.end..].iter().all(|&v| v == u32::MAX));
    }
}
