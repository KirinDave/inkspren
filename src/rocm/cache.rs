use super::device::Device;
use super::model::{RuntimeModel, EXT, HD, NKV, N_SLOT};
use super::Result;
use crate::traversal::physical_layer;
use rocmrc::{HipSlice, HipStream};
use std::sync::Arc;

const HEAD_ROWS: usize = 2 * NKV;
const MIN_CAP: usize = 64;
const EXACT_CTX: usize = 65_536;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Layout {
    Elastic,
    Exact64k,
}

impl Layout {
    pub fn select(max_ctx: usize, private_prefix: bool) -> Self {
        if max_ctx == EXACT_CTX && !private_prefix {
            Self::Exact64k
        } else {
            Self::Elastic
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct PrefixLayout {
    layout: Layout,
    slots: [(usize, usize); N_SLOT],
}

#[derive(Clone, Copy)]
pub(super) struct PrefixPlane {
    pub(super) heads: usize,
    pub(super) pitch: usize,
    pub(super) width: usize,
}

impl PrefixPlane {
    pub(super) fn words(self) -> usize {
        self.heads * self.width
    }

    pub(super) fn ranges(self) -> impl Iterator<Item = std::ops::Range<usize>> {
        (0..self.heads).map(move |head| head * self.pitch..head * self.pitch + self.width)
    }
}

pub(super) struct Geometry {
    layout: Layout,
    cap: [usize; 2],
    count: [usize; 2],
    slots: [(usize, usize); N_SLOT],
}

impl Geometry {
    pub fn new(model: &RuntimeModel, max_ctx: usize, layout: Layout) -> Self {
        Self::for_layers(max_ctx, layout, |layer| model.layers[layer].swa)
    }

    fn for_layers(max_ctx: usize, layout: Layout, mut is_swa: impl FnMut(usize) -> bool) -> Self {
        let mut count = [0, 0];
        let slots = std::array::from_fn(|slot| {
            let kind = usize::from(!is_swa(physical_layer(slot)));
            let index = count[kind];
            count[kind] += 1;
            (kind, index)
        });
        Self {
            layout,
            cap: match layout {
                Layout::Elastic => [max_ctx.min(MIN_CAP); 2],
                Layout::Exact64k => Self::capacities(max_ctx),
            },
            count,
            slots,
        }
    }

    pub fn slot(&self, index: usize) -> (u32, u32, u32) {
        let (kind, slot) = self.slots[index];
        let cap = self.cap[kind];
        let plane = NKV * HD * cap;
        (
            (2 * slot * plane) as u32,
            ((2 * slot + 1) * plane) as u32,
            cap as u32,
        )
    }

    fn capacities(n: usize) -> [usize; 2] {
        [n.min(EXT), n]
    }

    fn elements(&self, cap: [usize; 2]) -> [usize; 2] {
        std::array::from_fn(|kind| self.count[kind] * HEAD_ROWS * HD * cap[kind])
    }

    pub(super) fn prefix_layout(&self) -> PrefixLayout {
        PrefixLayout {
            layout: self.layout,
            slots: self.slots,
        }
    }

    pub(super) fn prefix_planes(&self, pos: usize) -> [PrefixPlane; 2] {
        let rows = Self::capacities(pos);
        std::array::from_fn(|i| PrefixPlane {
            heads: self.count[i] * HEAD_ROWS,
            pitch: self.cap[i] * HD,
            width: rows[i] * HD,
        })
    }

    pub(super) fn has_prefix_room(&self, pos: usize) -> bool {
        let rows = Self::capacities(pos);
        // A wrapped SWA prefix needs its entire physical ring. For a prefix
        // shorter than the ring, the live rows begin at zero at either pitch.
        rows[0] <= self.cap[0] && rows[1] <= self.cap[1]
    }

    #[cfg(feature = "serve")]
    pub(super) fn full_cap(&self) -> usize {
        self.cap[1]
    }

    pub fn allocation(&self) -> [usize; 2] {
        self.elements(self.cap)
    }

    pub fn workspace_bytes(&self, max_ctx: usize) -> Result<usize> {
        let elements = match self.layout {
            Layout::Elastic => self.elements(Self::capacities(max_ctx)),
            Layout::Exact64k => self.allocation(),
        };
        if elements.iter().any(|&n| n > u32::MAX as usize) {
            return Err("context too large for device cache offsets".into());
        }
        let bytes = elements.iter().sum::<usize>() * size_of::<u16>();
        // Elastic growth holds both the old and new buffers until copying finishes.
        Ok(match self.layout {
            Layout::Elastic => 2 * bytes,
            Layout::Exact64k => bytes,
        })
    }

    pub fn reserve(&mut self, required: usize, max_ctx: usize, device: &mut Device) -> Result<()> {
        if self.layout == Layout::Exact64k {
            return Ok(());
        }
        let n = (required + required / 16)
            .next_multiple_of(MIN_CAP)
            .min(max_ctx);
        let min_caps = Self::capacities(required);
        let headroom = Self::capacities(n);
        let new = std::array::from_fn(|kind| {
            if self.cap[kind] < min_caps[kind] {
                headroom[kind]
            } else {
                self.cap[kind]
            }
        });
        let extra: usize = (0..2)
            .filter(|&kind| new[kind] > self.cap[kind])
            .map(|kind| new[kind] * self.count[kind] * HEAD_ROWS * HD * size_of::<u16>())
            .sum();
        if extra == 0 {
            return Ok(());
        }
        device.require_vram(extra)?;
        let stream = &device.stream;
        let swa = grow(stream, &device.swa, self.cap[0], new[0], self.count[0])?;
        let full = grow(stream, &device.full, self.cap[1], new[1], self.count[1])?;
        stream.synchronize()?;
        if let Some(swa) = swa {
            device.swa = swa;
        }
        if let Some(full) = full {
            device.full = full;
        }
        self.cap = new;
        Ok(())
    }
}

fn grow(
    stream: &Arc<HipStream>,
    old: &HipSlice<u16>,
    from: usize,
    to: usize,
    slots: usize,
) -> Result<Option<HipSlice<u16>>> {
    if from == to {
        return Ok(None);
    }
    let heads = slots * HEAD_ROWS;
    let mut new = stream.alloc_zeros(heads * to * HD)?;
    for row in 0..heads {
        let begin = row * to * HD;
        let slice = old.slice(row * from * HD..(row + 1) * from * HD);
        stream.memcpy_dtod(&slice, &mut new.slice_mut(begin..begin + slice.len()))?;
    }
    Ok(Some(new))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_ordinary_64k_sessions_use_the_fixed_layout() {
        assert_eq!(Layout::select(EXACT_CTX, false), Layout::Exact64k);
        assert_eq!(Layout::select(EXACT_CTX, true), Layout::Elastic);
        for ctx in [MIN_CAP, EXT, EXACT_CTX - 1, EXACT_CTX + 1, 131_072] {
            assert_eq!(Layout::select(ctx, false), Layout::Elastic);
        }
    }

    #[test]
    fn exact_64k_starts_at_maximum_without_a_second_workspace_copy() {
        let geometry = |layout| Geometry::for_layers(EXACT_CTX, layout, |layer| layer % 2 == 0);
        let fixed = geometry(Layout::Exact64k);
        let elastic = geometry(Layout::Elastic);
        let plane = |cap| cap * NKV * HD;
        let per_kind = N_SLOT / 2;
        let [swa, full] = [plane(EXT), plane(EXACT_CTX)];
        assert_eq!(fixed.allocation(), [swa, full].map(|n| per_kind * 2 * n));
        assert_eq!(
            fixed.slot(N_SLOT - 2),
            (
                (2 * (per_kind - 1) * swa) as u32,
                ((2 * per_kind - 1) * swa) as u32,
                EXT as u32,
            )
        );
        assert_eq!(
            fixed.slot(N_SLOT - 1),
            (
                (2 * (per_kind - 1) * full) as u32,
                ((2 * per_kind - 1) * full) as u32,
                EXACT_CTX as u32,
            )
        );
        assert_eq!(elastic.allocation(), [per_kind * 2 * plane(MIN_CAP); 2]);
        let max_bytes = (swa + full) * per_kind * 2 * size_of::<u16>();
        assert_eq!(fixed.workspace_bytes(EXACT_CTX).unwrap(), max_bytes);
        assert_eq!(elastic.workspace_bytes(EXACT_CTX).unwrap(), 2 * max_bytes);
    }

    #[test]
    fn small_context_keeps_the_elastic_workspace() {
        let max_ctx = 512;
        let cache = Geometry::for_layers(max_ctx, Layout::select(max_ctx, false), |_| true);
        let elements_per_token = N_SLOT * HEAD_ROWS * HD;
        assert_eq!(cache.allocation(), [MIN_CAP * elements_per_token, 0]);
        assert_eq!(
            cache.workspace_bytes(max_ctx).unwrap(),
            2 * max_ctx * elements_per_token * size_of::<u16>(),
        );
    }

    #[test]
    fn compact_prefix_restrides_grown_full_heads_without_rotating_wrapped_swa() {
        let mut cache = Geometry::for_layers(16_384, Layout::Elastic, |layer| layer % 2 == 0);
        let pos = EXT + 512;
        assert!(!cache.has_prefix_room(pos));
        cache.cap = [EXT, 1_600];
        assert!(cache.has_prefix_room(pos));
        let [swa, old_full] = cache.prefix_planes(pos);
        let layout = cache.prefix_layout();
        cache.cap[1] = 2_112;
        let [wrapped, full] = cache.prefix_planes(pos);
        assert_eq!(cache.prefix_layout(), layout);
        assert_eq!(
            swa.ranges().collect::<Vec<_>>(),
            wrapped.ranges().collect::<Vec<_>>()
        );
        assert_eq!(wrapped.width, EXT * HD);
        assert_eq!(wrapped.pitch, wrapped.width);
        assert_eq!(old_full.words(), full.words());
        assert_eq!(full.ranges().nth(1), Some(2_112 * HD..(2_112 + pos) * HD));
        assert_ne!(old_full.ranges().nth(1), full.ranges().nth(1));
    }

    #[test]
    fn unwrapped_swa_packs_only_written_rows_at_either_pitch() {
        let mut cache = Geometry::for_layers(4_096, Layout::Elastic, |layer| layer % 2 == 0);
        let pos = 512;
        cache.cap = [576, 576];
        assert!(cache.has_prefix_room(pos));
        let [first, _] = cache.prefix_planes(pos);
        cache.cap = [EXT, 1_088];
        let [grown, _] = cache.prefix_planes(pos);
        assert_eq!(first.words(), grown.words());
        assert_eq!(grown.width, pos * HD);
        assert_ne!(first.ranges().nth(1), grown.ranges().nth(1));
    }

    #[test]
    fn full_slots_grow_past_the_sliding_window() {
        assert_eq!(Geometry::capacities(1), [1, 1]);
        assert_eq!(Geometry::capacities(EXT), [EXT, EXT]);
        assert_eq!(Geometry::capacities(EXT + 1), [EXT, EXT + 1]);
    }
}
