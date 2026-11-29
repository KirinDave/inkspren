use super::*;

impl Pager {
    pub(in crate::gpu) fn packed_pages(&self, slot: usize) -> usize {
        self.visit(slot).packed_pages
    }

    pub(in crate::gpu) fn import_v8(
        &mut self,
        device: &Device,
        slot: usize,
        start: usize,
        words: &[u16],
    ) -> Result<bool> {
        if self.trial.is_some() {
            return Err("paged V8 import during an active trial".into());
        }
        self.check_start(slot, start)?;
        assert_eq!(words.len(), V8_WORDS);
        let visit = self.visit(slot);
        assert_eq!(visit.packed_pages, visit.pages.len());
        let Some(mut page) = self.try_device_page(device, slot, V8_WORDS)? else {
            return Ok(false);
        };
        device.stream.memcpy_htod(words, page.buffer_mut())?;
        device.stream.synchronize()?;
        self.publish_new_page(device, slot, &page, true)?;
        let visit = self.visits[slot].as_mut().unwrap();
        visit.pages.push(Page {
            rows: TILE_ROWS,
            storage: Storage::V8(page),
        });
        visit.rows += TILE_ROWS;
        visit.device_pages += 1;
        visit.packed_pages += 1;
        self.v8.pages += 1;
        self.traffic.h2d += size_of_val(words) as u64;
        Ok(true)
    }

    /// Copy precisely the requested chronological tail for this visit. No
    /// staging of RAM/disk pages to the device and no padded rows in the snapshot.
    pub(in crate::gpu) fn export_rows(
        &self,
        device: &Device,
        slot: usize,
        dst: &mut [u16],
        cancelled: &impl Fn() -> bool,
    ) -> Result<bool> {
        let visit = self.visit(slot);
        let row_words = self.encoding.row_words();
        assert!(dst.len().is_multiple_of(row_words));
        assert!(dst.len() / row_words <= visit.rows);
        for (page, words) in visit.pages.iter().zip(dst.chunks_mut(self.tile_words())) {
            if cancelled() {
                return Ok(false);
            }
            assert!(words.len() <= page.rows * row_words);
            match &page.storage {
                Storage::Device(buffer) => {
                    device
                        .stream
                        .memcpy_dtoh(&buffer.buffer().slice(..words.len()), words)?;
                    device.stream.synchronize()?;
                }
                Storage::V8(page) => {
                    assert_eq!(words.len(), self.tile_words());
                    device
                        .stream
                        .memcpy_dtoh(page.buffer(), &mut words[..V8_WORDS])?;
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
    pub(in crate::gpu) fn import_rows(
        &mut self,
        device: &Device,
        slot: usize,
        start: usize,
        words: &[u16],
    ) -> Result<()> {
        let row_words = self.encoding.row_words();
        assert!(words.len().is_multiple_of(row_words));
        if self.trial.is_some() {
            return Err("paged import during an active trial".into());
        }
        self.append_rows(
            device,
            slot,
            start..start + words.len() / row_words,
            Rows::Host(words),
        )
    }
}
