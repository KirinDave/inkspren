use super::{
    model::{RuntimeModel, EMBED_SET},
    Result,
};
use rocmrc::{HipSlice, HipStream, PinnedHostSlice};
use std::sync::Arc;

pub(super) struct EmbeddingStage {
    scalar: PinnedHostSlice<u8>,
    batch: PinnedHostSlice<u8>,
    pub(super) tile: HipSlice<u8>,
}

impl EmbeddingStage {
    pub(super) fn new(
        stream: &Arc<HipStream>,
        batch_bytes: usize,
        row_bytes: usize,
    ) -> Result<Self> {
        let pinned = |bytes| -> Result<_> {
            let mut buffer = unsafe { stream.context().alloc_pinned::<u8>(bytes)? };
            // A short chunk fills only the prefix of its pinned allocation.
            unsafe { buffer.as_mut_ptr()?.write_bytes(0, bytes) };
            Ok(buffer)
        };
        Ok(Self {
            scalar: pinned(row_bytes)?,
            batch: pinned(batch_bytes)?,
            tile: stream.alloc_zeros(batch_bytes)?,
        })
    }

    pub(super) fn upload(
        &mut self,
        stream: &Arc<HipStream>,
        model: &RuntimeModel,
        ids: &[u32],
    ) -> Result<()> {
        let stride = model.tok_embd.row_bytes as usize;
        let table = model.weights[EMBED_SET].packed_span(
            &model.g,
            model.tok_embd.off as usize,
            model.tok_embd.rows as usize * stride,
        );
        let host = if ids.len() == 1 {
            &mut self.scalar
        } else {
            &mut self.batch
        };
        gather(table, stride, ids, host.as_mut_slice()?);
        stream.memcpy_htod(&*host, &mut self.tile)?;
        Ok(())
    }
}

fn gather(table: &[u8], stride: usize, ids: &[u32], dst: &mut [u8]) {
    for (&id, row) in ids
        .iter()
        .zip(dst[..ids.len() * stride].chunks_exact_mut(stride))
    {
        let first = id as usize * stride;
        row.copy_from_slice(&table[first..first + stride]);
    }
}

#[cfg(test)]
mod tests {
    use super::gather;

    #[test]
    fn gathers_first_last_and_repeated_packed_rows_without_touching_tail() {
        let table = [0, 128, 255, 1, 129, 254, 2, 130, 253];
        let mut tile = [7; 12];
        gather(&table, 3, &[2, 0, 2], &mut tile);
        assert_eq!(tile, [2, 130, 253, 0, 128, 255, 2, 130, 253, 7, 7, 7]);
        gather(&table, 3, &[1], &mut tile[..3]);
        assert_eq!(&tile[..6], &[1, 129, 254, 0, 128, 255]);
    }
}
