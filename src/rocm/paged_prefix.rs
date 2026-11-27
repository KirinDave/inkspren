use super::cache::{
    backing::PageBacking,
    pager::{ROW_WORDS, TILE_ROWS},
};
use super::device::{PrefixShape, PrefixState};
use super::model::N_SLOT;
use super::{Engine, Result};
use std::{io, ops::Range};

/// Host-only checkpoint. The dense stride is recreated from the target
/// allocation; `shape.dense_rows` preserves the logical pager origin.
/// The packed tail is ordered by full-attention visit, then logical row.
pub(super) struct Checkpoint {
    dense: PrefixState,
    pages: Box<[u16]>,
}

impl Checkpoint {
    pub(super) fn bytes(&self) -> usize {
        self.dense.bytes() + size_of_val(&*self.pages)
    }

    pub(super) fn write_parked(&self, out: &mut PageBacking) -> io::Result<()> {
        self.dense.write_parked(out)?;
        out.append(&self.pages)?;
        Ok(())
    }
}

pub(super) enum Restore<'a> {
    Ram(&'a Checkpoint),
    Disk(&'a PageBacking),
}

#[derive(Debug, Eq, PartialEq)]
pub(super) enum Restored {
    Ready,
    NoRoom,
    Incompatible,
    Unreadable,
    Cancelled,
}

fn tail_range(visit: usize, rows: usize) -> Range<usize> {
    let words = rows * ROW_WORDS;
    visit * words..(visit + 1) * words
}

impl Engine {
    pub(super) fn checkpoint_size(&self, pos: usize) -> usize {
        // Every full visit saves the same logical rows regardless of placement.
        self.device.prefix_state_bytes(&self.cache, pos)
    }

    pub(super) fn capture_checkpoint(
        &self,
        pos: usize,
        cancelled: &impl Fn() -> bool,
    ) -> Result<Option<(PrefixShape, Checkpoint)>> {
        let mut shape = self.device.prefix_shape(&self.cache, pos);
        if let Some(pager) = &self.pager {
            shape.dense_rows = pager.resident_rows;
        }
        let rows = shape.pos - shape.dense_rows;
        let visits = (0..N_SLOT).filter(|&s| self.cache.is_full(s));
        let mut pages = vec![0; tail_range(visits.clone().count(), rows).start].into_boxed_slice();
        if let Some(pager) = &self.pager {
            for (visit, slot) in visits.enumerate() {
                pager.check_start(slot, pos)?;
                if !pager.export_rows(
                    &self.device,
                    slot,
                    &mut pages[tail_range(visit, rows)],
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
        Ok(Some((shape, Checkpoint { dense, pages })))
    }

    pub(super) fn restore_checkpoint(
        &mut self,
        shape: &PrefixShape,
        source: Restore<'_>,
        cancelled: &impl Fn() -> bool,
    ) -> Result<Restored> {
        assert!(self.pager.is_none());
        let rows = shape.pos - shape.dense_rows;
        // Restore a dense image even if the request's total extent won't fit.
        // For a page-bearing image reserve only the original logical origin;
        // normal pager placement owns all history after that boundary.
        self.reserve(shape.dense_rows)?;
        if shape.dense_rows > self.cache.full_cap()
            || (rows != 0 && self.pager_policy.contiguous_only)
        {
            return Ok(Restored::NoRoom);
        }
        self.cache.reserve_swa(shape.pos, &mut self.device)?;
        self.device
            .reserve_tokens(shape.pos + 1, self.max_ctx + 1)?;
        if !self.device.prefix_shape_fits(&self.cache, shape) {
            return Ok(Restored::Incompatible);
        }
        if cancelled() {
            return Ok(Restored::Cancelled);
        }
        let visits = (0..N_SLOT).filter(|&s| self.cache.is_full(s)).count();
        let total = self.checkpoint_size(shape.pos);
        let page_bytes = tail_range(visits, rows).start * size_of::<u16>();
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
            Restore::Disk(_) => vec![0; rows.min(TILE_ROWS) * ROW_WORDS],
        };
        for (visit, slot) in (0..N_SLOT).filter(|&s| self.cache.is_full(s)).enumerate() {
            let words = tail_range(visit, rows);
            for offset in (0..rows).step_by(TILE_ROWS) {
                if cancelled() {
                    return Ok(Restored::Cancelled);
                }
                let count = (rows - offset).min(TILE_ROWS) * ROW_WORDS;
                let start = words.start + offset * ROW_WORDS;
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
                pager.import_rows(&self.device, slot, shape.dense_rows + offset, tile)?;
            }
            pager.check_start(slot, shape.pos)?;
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
        for visit in 0..8 {
            let range = tail_range(visit, rows);
            assert_eq!(range.len(), TILE_ROWS * ROW_WORDS + 17 * ROW_WORDS);
            assert_eq!(range.end, tail_range(visit + 1, rows).start);
            assert_eq!(tail_range(visit, 0), 0..0);
        }
    }
}
