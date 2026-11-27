use super::*;

impl Pager {
    /// Copy precisely the requested chronological tail for this visit. No
    /// staging of RAM/disk pages to the device and no padded rows in the snapshot.
    pub(in crate::rocm) fn export_rows(
        &self,
        device: &Device,
        slot: usize,
        dst: &mut [u16],
        cancelled: &impl Fn() -> bool,
    ) -> Result<bool> {
        let visit = self.visit(slot);
        assert!(dst.len().is_multiple_of(ROW_WORDS));
        assert!(dst.len() / ROW_WORDS <= visit.rows);
        for (page, words) in visit.pages.iter().zip(dst.chunks_mut(TILE_WORDS)) {
            if cancelled() {
                return Ok(false);
            }
            assert!(words.len() <= page.rows * ROW_WORDS);
            match &page.storage {
                Storage::Device(buffer) => {
                    device
                        .stream
                        .memcpy_dtoh(&buffer.buffer().slice(..words.len()), words)?;
                    device.stream.synchronize()?;
                }
                Storage::Ram(offset) => visit.ram.read(*offset, words)?,
                Storage::Disk(offset) => visit.disk.as_ref().unwrap().read(*offset, words)?,
            }
        }
        Ok(true)
    }

    /// Restore from exact row-interleaved host data. Allocation, page-table
    /// publication, host spill and ragged tail ownership all use normal commit.
    pub(in crate::rocm) fn import_rows(
        &mut self,
        device: &Device,
        slot: usize,
        start: usize,
        words: &[u16],
    ) -> Result<()> {
        assert!(words.len().is_multiple_of(ROW_WORDS));
        self.append_rows(
            device,
            slot,
            start..start + words.len() / ROW_WORDS,
            Some(words),
        )
    }
}
