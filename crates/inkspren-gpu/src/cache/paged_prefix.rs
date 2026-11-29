use crate::cache::{
    backing::PageBacking,
    pager::{TILE_ROWS, V8_WORDS},
    Encoding,
};
use crate::device::{PrefixShape, PrefixState};
use crate::model::N_SLOT;
use crate::{Engine, Result};
use std::{io, ops::Range};

pub(crate) struct CheckpointShape {
    pub(crate) dense: PrefixShape,
    packed_pages: [u32; N_SLOT],
}

/// Host-only checkpoint. Tail offsets follow the sequence encoding. Sealed
/// V8 tiles retain their original bytes at the front of the FP16 tile envelope.
pub(crate) struct Checkpoint {
    dense: PrefixState,
    pages: Box<[u16]>,
}

impl Checkpoint {
    pub(crate) fn bytes(&self) -> usize {
        self.dense.bytes() + size_of_val(&*self.pages)
    }

    pub(crate) fn write_parked(&self, out: &mut PageBacking) -> io::Result<()> {
        self.dense.write_parked(out)?;
        out.append(&self.pages)?;
        Ok(())
    }
}

pub(crate) enum Restore<'a> {
    Ram(&'a Checkpoint),
    Disk(&'a PageBacking),
}

#[derive(Debug, Eq, PartialEq)]
pub(crate) enum Restored {
    Ready,
    NoRoom,
    Incompatible,
    Unreadable,
    Cancelled,
}

fn tail_range(visit: usize, rows: usize, encoding: Encoding) -> Range<usize> {
    let words = rows * encoding.row_words();
    visit * words..(visit + 1) * words
}

impl Engine {
    pub(crate) fn can_capture_checkpoint(&self) -> bool {
        // The exact checkpoint format has no representation for WHT summaries or the recent ring.
        !self.device.implants.prefill_mutates_signal_state()
            && self.pager.as_ref().is_none_or(|pager| pager.wht.is_none())
    }

    pub(crate) fn checkpoint_size(&self, pos: usize) -> usize {
        // Every full visit saves the same logical rows regardless of placement.
        self.device.prefix_state_bytes(&self.cache, pos)
    }

    pub(crate) fn capture_checkpoint(
        &self,
        pos: usize,
        cancelled: &impl Fn() -> bool,
    ) -> Result<Option<(CheckpointShape, Checkpoint)>> {
        if !self.can_capture_checkpoint() {
            return Ok(None);
        }
        let mut shape = self.device.prefix_shape(&self.cache, pos);
        if let Some(pager) = &self.pager {
            shape.dense_rows = pager.resident_rows;
        }
        let rows = shape.pos - shape.dense_rows;
        let encoding = self.cache.encoding();
        let visits = (0..N_SLOT).filter(|&s| self.cache.is_full(s));
        let mut pages =
            vec![0; tail_range(visits.clone().count(), rows, encoding).start].into_boxed_slice();
        let mut packed_pages = [0; N_SLOT];
        if let Some(pager) = &self.pager {
            for (visit, slot) in visits.enumerate() {
                packed_pages[slot] = pager.packed_pages(slot) as u32;
                pager.check_start(slot, pos)?;
                if !pager.export_rows(
                    &self.device,
                    slot,
                    &mut pages[tail_range(visit, rows, encoding)],
                    cancelled,
                )? {
                    return Ok(None);
                }
            }
        }
        if cancelled() {
            return Ok(None);
        }
        let dense = self.device.capture_prefix_at(&self.cache, shape)?;
        if cancelled() {
            return Ok(None);
        }
        Ok(Some((
            CheckpointShape {
                dense: shape,
                packed_pages,
            },
            Checkpoint { dense, pages },
        )))
    }

    pub(crate) fn checkpoint_compatible(&self, checkpoint: &CheckpointShape) -> bool {
        let policy = self.pager_policy;
        let shape = &checkpoint.dense;
        !self.device.implants.prefill_mutates_signal_state()
            && shape.encoding() == self.cache.encoding()
            && (!policy.contiguous_only || shape.pos == shape.dense_rows)
            && policy
                .contiguous_cap
                .is_none_or(|cap| shape.dense_rows <= cap)
            && (policy.v8_on_spill || checkpoint.packed_pages.iter().all(|&n| n == 0))
    }

    pub(crate) fn restore_checkpoint(
        &mut self,
        checkpoint: &CheckpointShape,
        source: Restore<'_>,
        cancelled: &impl Fn() -> bool,
    ) -> Result<Restored> {
        assert!(self.pager.is_none());
        let shape = &checkpoint.dense;
        if !self.checkpoint_compatible(checkpoint) {
            return Ok(Restored::Incompatible);
        }
        let encoding = self.cache.encoding();
        let rows = shape.pos - shape.dense_rows;
        // Restore a dense image even if the request's total extent won't fit.
        // For a page-bearing image reserve only the original logical origin;
        // normal pager placement owns all history after that boundary.
        self.reserve(shape.dense_rows)?;
        if shape.dense_rows > self.cache.full_cap() {
            return Ok(Restored::NoRoom);
        }
        self.cache.reserve_swa(shape.pos, &mut self.device)?;
        self.reserve_token_tape(shape.pos)?;
        if !self.device.prefix_shape_fits(&self.cache, shape) {
            return Ok(Restored::Incompatible);
        }
        if cancelled() {
            return Ok(Restored::Cancelled);
        }
        let visits = (0..N_SLOT).filter(|&s| self.cache.is_full(s)).count();
        let total = self.checkpoint_size(shape.pos);
        let page_bytes = tail_range(visits, rows, encoding).start * size_of::<u16>();
        let dense_bytes = total - page_bytes;
        match source {
            Restore::Ram(state) => self
                .device
                .restore_prefix_state(&self.cache, &state.dense)?,
            Restore::Disk(file) => {
                if file.len_bytes() != total as u64
                    || !self
                        .device
                        .restore_parked_prefix(&self.cache, shape, file, cancelled)?
                {
                    return Ok(if cancelled() {
                        Restored::Cancelled
                    } else {
                        Restored::Unreadable
                    });
                }
            }
        }
        if rows == 0 {
            return Ok(Restored::Ready);
        }
        let mut pager = self.start_pager(shape.dense_rows)?;
        let mut scratch = match source {
            Restore::Ram(_) => Vec::new(),
            Restore::Disk(_) => vec![0; rows.min(TILE_ROWS) * encoding.row_words()],
        };
        for (visit, slot) in (0..N_SLOT).filter(|&s| self.cache.is_full(s)).enumerate() {
            let words = tail_range(visit, rows, encoding);
            for (index, offset) in (0..rows).step_by(TILE_ROWS).enumerate() {
                if cancelled() {
                    return Ok(Restored::Cancelled);
                }
                let packed = index < checkpoint.packed_pages[slot] as usize;
                let count = if packed {
                    V8_WORDS
                } else {
                    (rows - offset).min(TILE_ROWS) * encoding.row_words()
                };
                let start = words.start + offset * encoding.row_words();
                let tile = match source {
                    Restore::Ram(state) => &state.pages[start..start + count],
                    Restore::Disk(file) => {
                        let scratch = &mut scratch[..count];
                        if file
                            .read((dense_bytes + start * size_of::<u16>()) as u64, scratch)
                            .is_err()
                        {
                            return Ok(Restored::Unreadable);
                        }
                        scratch
                    }
                };
                let position = shape.dense_rows + offset;
                if packed {
                    if !pager.import_v8(&self.device, slot, position, tile)? {
                        drop(pager);
                        self.reset()?;
                        return Ok(Restored::NoRoom);
                    }
                } else {
                    pager.import_rows(&self.device, slot, position, tile)?;
                }
            }
            pager.check_start(slot, shape.pos)?;
        }
        if self.pager_policy.v8_on_spill {
            pager.enable_v8();
        }
        self.pager = Some(pager);
        Ok(Restored::Ready)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visit_tail_ranges_never_include_padding_or_dense_rows() {
        let rows = TILE_ROWS + 17;
        for encoding in [Encoding::Fp16, Encoding::Kv8] {
            for visit in 0..8 {
                let range = tail_range(visit, rows, encoding);
                assert_eq!(range.len(), rows * encoding.row_words());
                assert_eq!(range.end, tail_range(visit + 1, rows, encoding).start);
                assert_eq!(tail_range(visit, 0, encoding), 0..0);
            }
        }
    }
}
