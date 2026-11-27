use super::*;
use rocmrc::hip::result;
use std::num::NonZeroUsize;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PromotionStop {
    Complete,
    Headroom,
    AllocationOom,
}

impl Visit {
    fn promotion(&self) -> Option<(usize, u64)> {
        let index = self.device_pages;
        match self.pages.get(index)? {
            Page {
                rows: TILE_ROWS,
                storage: Storage::Ram(offset),
            } => Some((index, *offset)),
            _ => None,
        }
    }
}

impl Pager {
    fn remaining_device_pages(&self) -> usize {
        self.device_page_cap.map_or(usize::MAX, |bytes| {
            bytes.saturating_sub(self.device_payload()) / self.tile_bytes()
        })
    }

    fn next_promotion(&self) -> Option<(usize, usize, u64)> {
        if self.remaining_device_pages() == 0 {
            return None;
        }
        self.visits
            .iter()
            .enumerate()
            .filter_map(|(slot, visit)| {
                let (index, offset) = visit.as_ref()?.promotion()?;
                Some((slot, index, offset))
            })
            .min_by_key(|&(slot, index, _)| (index, slot))
    }

    pub(in crate::rocm) fn promote_for_decode(&mut self, device: &Device) -> Result<()> {
        let (count, stop) = self.promote_spare(device)?;
        if count > 0 {
            eprintln!(
                "[inkling] paged decode: promoted {count} sealed RAM pages to spare VRAM ({stop:?})"
            );
        }
        Ok(())
    }

    fn promote_spare(&mut self, device: &Device) -> Result<(usize, PromotionStop)> {
        let mut promoted = 0;
        while let Some(candidate) = self.next_promotion() {
            let headroom = device.pager_headroom(
                self.allocated_device_bytes(),
                self.page_allocation_reserve(candidate.0)?,
            )?;
            if headroom.gpu_pages(NonZeroUsize::new(self.tile_bytes()).unwrap(), 1) == 0 {
                return Ok((promoted, PromotionStop::Headroom));
            }
            let Some(page) = DevicePage::allocate_words(
                &device.stream,
                self.tile_words(),
                #[cfg(test)]
                false,
            )?
            else {
                return Ok((promoted, PromotionStop::AllocationOom));
            };
            self.promote(device, candidate, page)?;
            promoted += 1;
        }
        Ok((promoted, PromotionStop::Complete))
    }

    fn promote(
        &mut self,
        device: &Device,
        (slot, index, offset): (usize, usize, u64),
        mut dst: DevicePage,
    ) -> Result<()> {
        let tile_bytes = self.tile_bytes() as u64;
        let visit = self.visits[slot].as_mut().unwrap();
        let host = &mut self
            .staging
            .as_mut()
            .expect("RAM history uses staging")
            .host[0];
        visit.ram.read(offset, host.as_mut_slice()?)?;
        let stream = &device.stream;
        let transfer = (|| -> Result<()> {
            Self::ensure_table(visit, device, index)?;
            stream.memcpy_htod(host, dst.buffer_mut())?;
            device.publish_page(dst.buffer(), visit.table.as_mut().unwrap(), index)
        })();
        // Drain even if publication failed after an upload. The old RAM record
        // remains readable until both the data and the table are committed.
        let retired = result::stream::synchronize(stream.hip_stream());
        transfer?;
        retired?;
        visit.pages[index].storage = Storage::Device(dst);
        visit.device_pages += 1;
        visit.ram.discard_ram_prefix(offset + tile_bytes);
        self.traffic.gpu_pages += 1;
        self.traffic.ram_pages -= 1;
        self.traffic.h2d += tile_bytes;
        Ok(())
    }
}
