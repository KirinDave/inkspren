use super::{
    cache::DedicatedBuffer,
    model::{RuntimeModel, EMBED_SET},
    Result,
};
use crate::gpu::driver::{Buffer, HostBuffer, HostPrefix, Stream};
use std::sync::Arc;

enum Tile {
    Ordinary(Buffer<u8>),
    Dedicated(DedicatedBuffer<u8>),
}

pub(super) struct EmbeddingStage {
    scalar: HostBuffer<u8>,
    batch: HostBuffer<u8>,
    tile: Tile,
}

impl EmbeddingStage {
    pub(super) fn new(stream: &Arc<Stream>, batch_bytes: usize, row_bytes: usize) -> Result<Self> {
        Self::with_tile(stream, batch_bytes, row_bytes, || {
            Ok(Tile::Ordinary(stream.alloc_zeros(batch_bytes)?))
        })
    }

    pub(super) fn dedicated(
        stream: &Arc<Stream>,
        batch_bytes: usize,
        row_bytes: usize,
        tile: DedicatedBuffer<u8>,
    ) -> Result<Self> {
        Self::with_tile(stream, batch_bytes, row_bytes, || Ok(Tile::Dedicated(tile)))
    }

    fn with_tile(
        stream: &Arc<Stream>,
        batch_bytes: usize,
        row_bytes: usize,
        tile: impl FnOnce() -> Result<Tile>,
    ) -> Result<Self> {
        let pinned = |bytes| -> Result<_> {
            let mut buffer =
                unsafe { crate::gpu::driver::alloc_pinned::<u8>(stream.context(), bytes)? };
            // A short chunk fills only the prefix of its pinned allocation.
            unsafe { buffer.as_mut_ptr()?.write_bytes(0, bytes) };
            Ok(buffer)
        };
        Ok(Self {
            scalar: pinned(row_bytes)?,
            batch: pinned(batch_bytes)?,
            tile: tile()?,
        })
    }

    pub(super) fn tile(&self) -> &Buffer<u8> {
        match &self.tile {
            Tile::Ordinary(tile) => tile,
            Tile::Dedicated(tile) => tile.buffer(),
        }
    }

    pub(super) fn retire(self) -> Result<()> {
        if let Tile::Dedicated(tile) = self.tile {
            tile.retire()?;
        }
        Ok(())
    }

    pub(super) fn upload(
        &mut self,
        stream: &Arc<Stream>,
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
        let tile = match &mut self.tile {
            Tile::Ordinary(tile) => tile,
            Tile::Dedicated(tile) => tile.buffer_mut(),
        };
        // Only the gathered rows travel; no kernel reads the tile past this chunk.
        stream.memcpy_htod(&HostPrefix(host, ids.len() * stride), tile)?;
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
