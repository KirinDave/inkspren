use super::*;

pub(in crate::gpu) const V8_WORDS: usize = (3 * NKV * HD + 2 * NKV) * TILE_ROWS / 2;
const V8_BYTES: usize = V8_WORDS * size_of::<u16>();

#[derive(Default)]
pub(super) struct Packing {
    pub(super) enabled: bool,
    pub(super) active: bool,
    pub(super) pages: usize,
}

impl Packing {
    pub(super) fn savings(&self) -> usize {
        self.pages * (TILE_BYTES - V8_BYTES)
    }
}

fn old_complete_pages(pages: usize, open_tail: bool) -> usize {
    pages.saturating_sub(1 + usize::from(open_tail))
}

impl Pager {
    pub(in crate::gpu) fn enable_v8(&mut self) {
        assert_eq!(self.encoding, super::super::Encoding::Fp16);
        self.v8.enabled = true;
        self.v8.active = self.v8.pages != 0;
    }

    pub fn has_v8_pages(&self, slot: usize) -> bool {
        self.visit(slot).packed_pages != 0
    }

    pub(super) fn activate_v8(&mut self, device: &Device) -> Result<bool> {
        let start = std::time::Instant::now();
        let before = self.v8.pages;
        'visits: for slot in 0..self.visits.len() {
            if self.visits[slot].is_none() {
                continue;
            }
            while self.oldest_sealable(slot).is_some() {
                if !self.seal_oldest(device, slot)? {
                    break 'visits;
                }
            }
        }
        let packed = self.v8.pages - before;
        self.v8.active = packed != 0;
        eprintln!(
            "[inkspren] KV V8 at page pressure: packed={packed} saved_bytes={} elapsed_ms={:.3}",
            packed * (TILE_BYTES - V8_BYTES),
            start.elapsed().as_secs_f64() * 1000.
        );
        Ok(self.v8.active)
    }

    fn oldest_sealable(&self, slot: usize) -> Option<usize> {
        let visit = self.visit(slot);
        let open_tail = visit.pages.last().is_some_and(|p| p.rows < TILE_ROWS);
        let allowed = old_complete_pages(visit.pages.len(), open_tail).min(visit.device_pages);
        (visit.packed_pages < allowed).then_some(visit.packed_pages)
    }

    pub(super) fn seal_oldest(&mut self, device: &Device, slot: usize) -> Result<bool> {
        let Some(index) = self.oldest_sealable(slot) else {
            return Ok(false);
        };
        // Encoding replaces an existing table entry; only staging needs a reserve.
        if device
            .pager_headroom(
                self.allocated_device_bytes(),
                2 * TILE_BYTES,
            )?
            .available()
            < V8_BYTES
        {
            return Ok(false);
        }
        let Some(mut packed) = DevicePage::allocate_words(
            &device.stream,
            V8_WORDS,
                    )?
        else {
            return Ok(false);
        };
        let visit = self.visits[slot].as_mut().unwrap();
        let page = &mut visit.pages[index];
        let Storage::Device(raw) = &page.storage else {
            unreachable!()
        };
        assert_eq!(page.rows, TILE_ROWS);
        if let Err(error) = device.pack_v8_page(
            raw.buffer(),
            packed.buffer_mut(),
            visit.table.as_mut().unwrap(),
            index,
        ) {
            fence_for_drop(&device.stream);
            return Err(error);
        }
        // Publish on the same stream. Keep the new owner attached even if a
        // deferred error surfaces during the fence and the session aborts.
        let Storage::Device(raw) = std::mem::replace(&mut page.storage, Storage::V8(packed)) else {
            unreachable!()
        };
        visit.packed_pages += 1;
        self.v8.pages += 1;
        let fenced = device.stream.synchronize();
        let retired = raw.retire();
        fenced?;
        retired?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_newest_complete_and_open_page() {
        for n in 0..8 {
            assert_eq!(old_complete_pages(n, false), n.saturating_sub(1));
            assert_eq!(old_complete_pages(n, true), n.saturating_sub(2));
        }
    }

    #[test]
    fn trial_publish_width_keeps_the_originally_open_page_unsealable() {
        // A deferred trial publishes at most TRIAL_ROWS rows, far below one
        // tile. The page that was open before the publish either stays open
        // or fills to become the newest complete page; sealing excludes both,
        // so a publish rollback never meets a sealed V8 page it would have
        // to truncate.
        for pages in 1..8 {
            for open in 0..TILE_ROWS {
                for keep in 1..=TRIAL_ROWS {
                    let filled = open + keep;
                    if filled < TILE_ROWS {
                        // Still the open tail.
                        assert!(old_complete_pages(pages, true) <= pages - 1);
                    } else {
                        // Filled to the newest complete page, with at most one
                        // trailing new open page of fewer than TILE_ROWS rows.
                        let grew = filled > TILE_ROWS;
                        let count = pages + usize::from(grew);
                        assert!(old_complete_pages(count, grew) <= pages - 1);
                    }
                }
            }
        }
    }
}
