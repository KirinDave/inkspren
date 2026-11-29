use super::Device;
use crate::gpu::{
    driver::{Buffer, DevicePtr, DevicePtrMut, Stream},
    model::E,
    Result,
};
use std::sync::Arc;

pub(in crate::gpu) const TAP_ROW_WORDS: usize = 4 * E;

/// Implementations enqueue the complete read on the producer's stream before
/// returning. The lease is reused there by the next chunk or B1 step.
pub(in crate::gpu) type Consume =
    dyn FnMut(&Arc<Stream>, usize, &[u32], &Buffer<u16>) -> Result<()> + Send;

pub(in crate::gpu) struct DraftTaps {
    rows: Buffer<u16>,
    next: usize,
    consume: Box<Consume>,
}

impl DraftTaps {
    pub(in crate::gpu) fn new(stream: &Arc<Stream>, capacity: usize, start: usize, consume: Box<Consume>) -> Result<Self> {
        let words = capacity.checked_mul(TAP_ROW_WORDS).filter(|&n| n > 0)
            .ok_or("invalid drafter feature capacity")?;
        let rows = stream.alloc_zeros(words)?;
        Ok(Self { rows, next: start, consume })
    }
}

impl Device {
    // Experimental attachment seam for a same-stream native drafter. `start`
    // may be nonzero only when the consumer already owns that exact history.
    #[allow(dead_code)]
    pub(in crate::gpu) fn attach_draft_taps(
        &mut self,
        capacity: usize,
        start: usize,
        consume: Box<Consume>,
    ) -> Result<()> {
        let taps = DraftTaps::new(&self.stream, capacity, start, consume)?;
        self.remove_draft_taps()?;
        self.draft_taps = Some(taps);
        Ok(())
    }

    #[allow(dead_code)]
    pub(in crate::gpu) fn remove_draft_taps(&mut self) -> Result<()> {
        if self.draft_taps.is_some() {
            self.stream.synchronize()?;
            if let Some(graph) = self.prefill_graph_mut() {
                graph.invalidate();
            }
            self.whole_decode.graphs[2..].fill_with(|| None);
            #[cfg(feature = "rocm-iq3")]
            if let Some(v) = &mut self.whole_decode.verify {
                v.clear_graphs();
            }
            self.draft_taps = None;
        }
        Ok(())
    }

    // Rewind the retained frontier to zero after a producer reset, keeping the
    // lease and its consumer. `next` is host-side bookkeeping only: tap
    // kernels always write lease rows [0..chunk) on this stream and the
    // consumer reads them there before `next` advances. Captured graphs bake
    // the unchanged lease address, so no graph is invalidated here.
    #[allow(dead_code)]
    pub(in crate::gpu) fn align_draft_taps(&mut self, pos: usize) -> Result<()> {
        if let Some(tap) = &mut self.draft_taps {
            self.stream.synchronize()?;
            tap.next = pos;
        }
        Ok(())
    }

    pub(in crate::gpu) fn draft_capacity(&self) -> Option<usize> {
        self.draft_taps
            .as_ref()
            .map(|t| t.rows.len() / TAP_ROW_WORDS)
    }

    pub(in crate::gpu) fn check_draft_frontier(&self, start: usize) -> Result<()> {
        if self.draft_taps.as_ref().is_some_and(|t| t.next != start) {
            return Err("drafter needs the matching accepted history before target reuse".into());
        }
        Ok(())
    }

    pub(in crate::gpu) fn draft_taps_address(&self, rows: usize) -> [u32; 2] {
        self.draft_taps_address_at(0, rows)
    }

    pub(in crate::gpu) fn draft_taps_address_at(&self, row_offset: usize, rows: usize) -> [u32; 2] {
        let tap = self.draft_taps.as_ref().unwrap();
        assert!(rows > 0 && row_offset + rows <= tap.rows.len() / TAP_ROW_WORDS);
        let base = crate::gpu::driver::address(tap.rows.device_ptr(&self.stream).0);
        let address = base + (row_offset * TAP_ROW_WORDS * size_of::<u16>()) as u64;
        [address as u32, (address >> 32) as u32]
    }

    pub(in crate::gpu) fn publish_draft(&mut self, start: usize, ids: &[u32]) -> Result<()> {
        self.publish_draft_at(start, ids, 0)
    }

    pub(in crate::gpu) fn publish_draft_at(
        &mut self,
        start: usize,
        ids: &[u32],
        row_offset: usize,
    ) -> Result<()> {
        self.check_draft_frontier(start)?;
        if let Some(tap) = &mut self.draft_taps {
            if row_offset != 0 {
                let words = ids.len() * TAP_ROW_WORDS;
                let src_start = row_offset * TAP_ROW_WORDS;
                assert!(src_start >= words && src_start + words <= tap.rows.len());
                // Disjoint device-to-device copy via raw pointers on the same stream.
                let (ptr, _guard) = tap.rows.device_ptr_mut(&self.stream);
                let dst = crate::gpu::driver::address(ptr) as *mut std::ffi::c_void;
                let src = (crate::gpu::driver::address(ptr) + (src_start * size_of::<u16>()) as u64)
                    as *const std::ffi::c_void;
                let status = unsafe {
                    rocmrc::hip::sys::hipMemcpyAsync(
                        dst,
                        src,
                        words * size_of::<u16>(),
                        rocmrc::hip::sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                        self.stream.hip_stream(),
                    )
                };
                if status != rocmrc::hip::sys::hipError_t::hipSuccess {
                    return Err(crate::gpu::driver::Error(status).into());
                }
            }
            (tap.consume)(&self.stream, start, ids, &tap.rows)?;
            tap.next += ids.len();
        }
        Ok(())
    }
}
