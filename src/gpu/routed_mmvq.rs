use super::iq3_bridge::PostOffsets;
use super::model::{E, FF, TOPK};
use super::Result;
use rocmrc::hiprtc::Hsaco;
use rocmrc::{HipFunction, HipSlice, HipStream, LaunchConfig, PushKernelArg};
use std::sync::Arc;

const GROUP_COLS: usize = 32;
const GROUP_WORDS: usize = 9;

pub(super) struct RoutedMmvq {
    quantize_x: HipFunction,
    quantize_situ: HipFunction,
    gu: [HipFunction; 4],
    down: [HipFunction; 2],
    down_post: [HipFunction; 2],
    // GU finishes reading before down replaces the groups on the same stream.
    scratch: HipSlice<u32>,
    stream: Arc<HipStream>,
}

#[derive(Clone, Copy)]
pub(super) struct MmvqWeights {
    pub stack: u64,
    pub table: u64,
    pub scale: u64,
}

impl RoutedMmvq {
    pub fn new(stream: &Arc<HipStream>) -> Result<Self> {
        let ctx = stream.context();
        let module = ctx.load_module(Hsaco::from_binary(
            include_bytes!(concat!(env!("OUT_DIR"), "/routed_mmvq.hsaco")).to_vec(),
            ctx.gfx_version()?,
        ))?;
        let load = |name| module.load_function(name);
        Ok(Self {
            quantize_x: load("k_mmvq_quantize_x")?,
            quantize_situ: load("k_mmvq_quantize_situ")?,
            gu: [
                load("k_mmvq_gu_iq2_xxs")?,
                load("k_mmvq_gu_iq2_xs")?,
                load("k_mmvq_gu_iq2_s")?,
                load("k_mmvq_gu_iq3_xxs")?,
            ],
            down: [load("k_mmvq_down_nvfp4")?, load("k_mmvq_down_iq4_nl")?],
            down_post: [
                load("k_mmvq_down_post_nvfp4")?,
                load("k_mmvq_down_post_iq4_nl")?,
            ],
            scratch: stream.alloc_zeros(TOPK * FF / GROUP_COLS * GROUP_WORDS)?,
            stream: stream.clone(),
        })
    }

    /// Uses the already-validated singleton offsets and weight/scale bindings from NativeExperts.
    /// The referenced pointers and activation spans must stay alive on this stream through launch retirement.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gate_up(
        &mut self,
        format: usize,
        weights: MmvqWeights,
        arena: &HipSlice<f32>,
        x: u32,
        routes: u32,
        act: &mut HipSlice<f32>,
        beta: f32,
        linear_beta: f32,
    ) -> Result<()> {
        let stream = &self.stream;
        unsafe {
            stream
                .launch_builder(&self.quantize_x)
                .arg(arena)
                .arg(&x)
                .arg(&mut self.scratch)
                .launch(grid((E / GROUP_COLS).div_ceil(16), 1))?;
            stream
                .launch_builder(&self.gu[format])
                .arg(&weights.stack)
                .arg(&weights.table)
                .arg(&weights.scale)
                .arg(arena)
                .arg(&routes)
                .arg(&self.scratch)
                .arg(act)
                .arg(&beta)
                .arg(&linear_beta)
                .arg(&beta.recip())
                .arg(&linear_beta.recip())
                .launch(grid(FF / 4, TOPK))?;
        }
        Ok(())
    }

    /// Uses the same original route slots and emits the layout expected by the unchanged reducer.
    /// The referenced pointers and activation spans must stay alive on this stream through launch retirement.
    pub unsafe fn down(
        &mut self,
        format: usize,
        weights: MmvqWeights,
        arena: &HipSlice<f32>,
        routes: u32,
        act: &HipSlice<f32>,
        out: &mut HipSlice<f32>,
    ) -> Result<()> {
        self.quantize_down(act)?;
        unsafe {
            self.stream
                .launch_builder(&self.down[format])
                .arg(&weights.stack)
                .arg(&weights.table)
                .arg(arena)
                .arg(&routes)
                .arg(&self.scratch)
                .arg(out)
                .launch(grid(E / 4, TOPK))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn down_post(
        &mut self,
        format: usize,
        weights: MmvqWeights,
        arena: &mut HipSlice<f32>,
        routes: u32,
        sum: u32,
        act: &HipSlice<f32>,
        failed: &mut HipSlice<u32>,
        pb: &HipSlice<u8>,
        cs: &mut HipSlice<f32>,
        post: PostOffsets,
    ) -> Result<()> {
        self.quantize_down(act)?;
        unsafe {
            self.stream
                .launch_builder(&self.down_post[format])
                .arg(&weights.stack)
                .arg(&weights.table)
                .arg(&weights.scale)
                .arg(arena)
                .arg(&routes)
                .arg(&sum)
                .arg(&self.scratch)
                .arg(failed)
                .arg(pb)
                .arg(cs)
                .arg(&post)
                .launch(LaunchConfig {
                    grid_dim: (E as u32, 1, 1),
                    block_dim: (TOPK as u32 * 32, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    fn quantize_down(&mut self, act: &HipSlice<f32>) -> Result<()> {
        unsafe {
            self.stream
                .launch_builder(&self.quantize_situ)
                .arg(act)
                .arg(&mut self.scratch)
                .launch(grid((FF / GROUP_COLS).div_ceil(16), TOPK))?;
        }
        Ok(())
    }
}

fn grid(rows: usize, slots: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (rows as u32, slots as u32, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    }
}

#[cfg(test)]
#[path = "routed_mmvq_tests.rs"]
mod tests;
