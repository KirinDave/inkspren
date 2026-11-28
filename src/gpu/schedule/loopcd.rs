use crate::gpu::KernelId;
use super::{Arena, Argument, Result, Step, Visit, E, LOOP_END};

#[repr(C)]
#[derive(Clone, Copy)]
struct HiddenArgs {
    offsets: [u32; 2],
    reference: u32,
    stride: u32,
    alpha: f32,
}
const _: () = assert!(std::mem::size_of::<HiddenArgs>() == 20);
// repr(C) contains only 32-bit scalars and has no padding.
unsafe impl Argument for HiddenArgs {}

impl Step<'_> {
    pub(super) fn loopcd_before(
        &mut self,
        visit: Visit,
        rows: usize,
        blocks: &[usize],
        cur: usize,
    ) -> Result<()> {
        if visit.layer == LOOP_END {
            self.loopcd_apply(KernelId::LoopcdHidden, rows, blocks, cur)?;
        }
        Ok(())
    }

    pub(super) fn loopcd_after(
        &mut self,
        visit: Visit,
        rows: usize,
        blocks: &[usize],
        cur: usize,
    ) -> Result<()> {
        if visit.slot == LOOP_END - 1 {
            self.loopcd_apply(KernelId::LoopcdReference, rows, blocks, cur)?;
        }
        Ok(())
    }

    fn loopcd_apply(
        &mut self,
        kernel: KernelId,
        rows: usize,
        blocks: &[usize],
        cur: usize,
    ) -> Result<()> {
        let Some(reference) = self.ar.loopcd_reference else {
            return Ok(());
        };
        // The bank is [embedding, prelude, midpoint]; cur is the pass endpoint.
        let [_, _, mid] = blocks else {
            panic!("unexpected pass-end bank: {blocks:?}")
        };
        let stride = self.ar.stride;
        let args = HiddenArgs {
            offsets: [Arena::vec(*mid), Arena::vec(cur)],
            reference,
            stride,
            alpha: self.device.loopcd_alpha(),
        };
        self.go_in(
            kernel,
            &args,
            (E.div_ceil(256), 2, rows),
            256,
            self.ar.rows(0..rows),
            0,
        )
    }
}
