use super::model::{E, NEXP, QW, TOPK};
use super::Result;
use crate::gguf::type_block;
use std::ops::Range;

const GUARD_WIDTH: usize = 512;

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct PostOffsets {
    pub history: u32,
    pub convw: u32,
    pub residual: u32,
    pub out: u32,
}

// Matches the 16-byte kernel parameter in routed_gu.hip.
unsafe impl crate::gpu::driver::DeviceRepr for PostOffsets {}

/// F32 element offsets for the oldest token in the native arena.
#[derive(Clone, Copy)]
pub(super) struct ExpertRows {
    pub x: usize,
    pub routes: usize,
    pub y: usize,
    pub stride: i32,
    pub tokens: usize,
    pub sibling_independent: bool,
}

impl ExpertRows {
    pub(super) fn validate(self, len: usize, capacity: usize) -> Result<()> {
        let invalid = "invalid IQ3 activation arena rows";
        if !(1..=capacity).contains(&self.tokens) {
            return Err(format!(
                "{invalid}: {} tokens exceed capacity {capacity}",
                self.tokens
            )
            .into());
        }
        let mut spans = [
            self.x..self.x.checked_add(E).ok_or(invalid)?,
            self.routes..self.routes.checked_add(2 * TOPK).ok_or(invalid)?,
            self.y..self.y.checked_add(E).ok_or(invalid)?,
        ];
        spans.sort_unstable_by_key(|r| r.start);
        let first = spans[0].start;
        let end = spans[2].end;
        let stride = self.stride as isize;
        let last = stride * (self.tokens as isize - 1);
        if spans.windows(2).any(|pair| pair[0].end > pair[1].start)
            || (self.tokens > 1 && end - first > stride.unsigned_abs())
            || first.checked_add_signed(last.min(0)).is_none()
            || !end
                .checked_add_signed(last.max(0))
                .is_some_and(|e| e <= len)
        {
            return Err(invalid.into());
        }
        Ok(())
    }
}

pub(super) fn stack_span(w: QW, k: usize, len: usize) -> Result<Range<usize>> {
    let invalid = "invalid guarded IQ3 expert stack";
    let start = usize::try_from(w.off)?;
    let (bytes, block) = type_block(w.ty);
    let row = k / block * bytes;
    let expert = row * E;
    let guard = (GUARD_WIDTH - k % GUARD_WIDTH) / block * bytes;
    let end = start.checked_add(expert * NEXP + guard).ok_or(invalid)?;
    if w.k as usize != k
        || w.rows as usize != E
        || w.row_bytes as usize != row
        || w.expert_bytes != expert as u64
        || start % 128 != 0
        || end > len
    {
        return Err(invalid.into());
    }
    Ok(start..end)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::arena::Arena;
    use crate::gpu::prefill::PrefillPolicy;

    #[test]
    fn reversed_fast_rows_fit_the_native_arena() {
        let count = PrefillPolicy::Fast.width();
        for guidance in [
            crate::guidance::Guidance::Off,
            crate::guidance::Guidance::Hidden,
        ] {
            let arena = Arena::new(8, 200_064, count, guidance);
            let stride = arena.stride as usize;
            let oldest = (count - 1) * stride;
            let rows = ExpertRows {
                x: oldest + arena.finc as usize,
                routes: oldest + arena.sel_log as usize + 47 * 2 * TOPK,
                y: oldest + arena.part as usize,
                stride: -(stride as i32),
                tokens: count,
                sibling_independent: false,
            };
            assert!(rows.validate(count * stride, count).is_ok());
            assert!(rows.validate(count * stride, 32).is_err());
            assert!(rows.validate((count - 1) * stride, count).is_err());
            assert!(ExpertRows {
                stride: 2 * rows.stride,
                ..rows
            }
            .validate(count * stride, count)
            .is_err());
            assert!(ExpertRows {
                y: rows.x + E - 1,
                ..rows
            }
            .validate(count * stride, count)
            .is_err());
        }
    }
}
