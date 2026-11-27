use super::{Step, Visit, TENSOR_QUERY_TILE};
use crate::traversal::N_PHYS;
use std::ops::Range;

impl Step<'_> {
    pub(super) fn final_tail_start(
        &self,
        visit: Visit,
        positions: &Range<usize>,
        first_readout: Option<usize>,
    ) -> usize {
        // IQ3's indexed MMQ can change its reduction with the group shape.
        if !self.prefill.is_fast()
            || visit.layer != N_PHYS - 1
            || visit.slot != N_PHYS - 1
            || self.model.layers[visit.layer].swa
            || self.pager.is_some()
            || self.model.is_iq3()
            || positions.end > self.cache.slot(visit.slot).2 as usize
        {
            return positions.start;
        }
        first_query(positions, first_readout)
    }
}

fn first_query(positions: &Range<usize>, first_readout: Option<usize>) -> usize {
    // Three raw taps precede each branch output. The FFN reads the attention
    // output, so six predecessor rows make any requested final row exact.
    // Preserve both the projection tile geometry and the query tensor choice.
    let first = first_readout
        .unwrap_or(positions.end)
        .min(positions.end - 1);
    let needed = (first.max(positions.start) - positions.start).saturating_sub(6);
    let max_skip = positions.len().saturating_sub(TENSOR_QUERY_TILE);
    positions.start + needed.min(max_skip) / TENSOR_QUERY_TILE * TENSOR_QUERY_TILE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intermediate_heads_widen_the_suffix_for_both_convolutions() {
        assert_eq!(first_query(&(0..256), None), 240);
        assert_eq!(first_query(&(0..256), Some(253)), 240);
        assert_eq!(first_query(&(0..256), Some(237)), 224);
        assert_eq!(first_query(&(0..256), Some(5)), 0);
        assert_eq!(first_query(&(256..261), Some(237)), 256);
        assert_eq!(first_query(&(256..261), None), 256);
    }

    #[test]
    fn ragged_and_retained_spans_keep_the_original_tensor_partition() {
        const SPAN: usize = crate::rocm::prefill::ATTENTION_PREFILL_WIDTH;
        let origin = 7835;
        for rows in 1..=256 {
            let positions = origin..origin + rows;
            for first in [None, Some(origin - 1), Some(origin + rows / 2)] {
                let start = first_query(&positions, first);
                assert!((start - origin).is_multiple_of(TENSOR_QUERY_TILE));
                let requested = first.unwrap_or(positions.end - 1).max(origin);
                assert!(start <= requested.saturating_sub(6).max(origin));
                for old in (origin..positions.end).step_by(SPAN) {
                    let end = (old + SPAN).min(positions.end);
                    let keep = old.max(start);
                    if keep < end && keep != old {
                        assert!(end - keep >= TENSOR_QUERY_TILE);
                        assert!((keep - old).is_multiple_of(TENSOR_QUERY_TILE));
                    }
                }
            }
        }
    }
}
