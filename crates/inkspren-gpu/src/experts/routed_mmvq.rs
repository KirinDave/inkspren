use crate::experts::dispatch::{load_formats, DownFormat, GuFormat, PostOffsets};
use crate::model::{E, FF, TOPK};
use crate::Result;
use crate::driver::{Buffer, Function, LaunchConfig, PushKernelArg, Stream};
use std::sync::Arc;

const GROUP_COLS: usize = 32;
const GROUP_WORDS: usize = 9;
pub(crate) const MAX_GROUPED_TOKENS: usize = 8;

pub(crate) struct RoutedMmvq {
    quantize_x: Function,
    quantize_x_batch: Function,
    quantize_situ: Function,
    gu: [Function; 5],
    grouped_gu: [Function; 5],
    down: [Function; 3],
    grouped_down: [Function; 3],
    down_post: [Function; 3],
    // GU finishes reading before down replaces the groups on the same stream.
    scratch: Buffer<u32>,
    stream: Arc<Stream>,
}

#[derive(Clone, Copy)]
pub(crate) struct MmvqWeights {
    pub stack: u64,
    pub table: u64,
    pub scale: u64,
}

impl RoutedMmvq {
    pub fn new(stream: &Arc<Stream>) -> Result<Self> {
        let ctx = stream.context();
        let module = crate::driver::load_module(
            ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/routed_mmvq.module")),
        )?;
        let load = |name: &str| -> Result<Function> { Ok(module.load_function(name)?) };
        Ok(Self {
            quantize_x: load("k_mmvq_quantize_x")?,
            quantize_x_batch: load("k_mmvq_quantize_x_batch")?,
            quantize_situ: load("k_mmvq_quantize_situ")?,
            gu: load_formats(GuFormat::ALL, |f| {
                load(&format!("k_mmvq_gu_{}", f.suffix()))
            })?,
            grouped_gu: load_formats(GuFormat::ALL, |f| {
                load(&format!("k_mmvq_grouped_gu_{}", f.suffix()))
            })?,
            down: load_formats(DownFormat::ALL, |f| {
                load(&format!("k_mmvq_down_{}", f.suffix()))
            })?,
            grouped_down: load_formats(DownFormat::ALL, |f| {
                load(&format!("k_mmvq_grouped_down_{}", f.suffix()))
            })?,
            down_post: load_formats(DownFormat::ALL, |f| {
                load(&format!("k_mmvq_down_post_{}", f.suffix()))
            })?,
            scratch: stream.alloc_zeros(MAX_GROUPED_TOKENS * TOPK * FF / GROUP_COLS * GROUP_WORDS)?,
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
        arena: &Buffer<f32>,
        x: u32,
        routes: u32,
        act: &mut Buffer<f32>,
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
        arena: &Buffer<f32>,
        routes: u32,
        act: &Buffer<f32>,
        out: &mut Buffer<f32>,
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
        arena: &mut Buffer<f32>,
        routes: u32,
        sum: u32,
        act: &Buffer<f32>,
        failed: &mut Buffer<u32>,
        pb: &Buffer<u8>,
        cs: &mut Buffer<f32>,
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

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn grouped_gate_up(
        &mut self,
        format: usize,
        weights: MmvqWeights,
        arena: &Buffer<f32>,
        x: u32,
        stride: i32,
        tokens: usize,
        proj_y: usize,
        act: &mut Buffer<f32>,
        perm: &Buffer<u32>,
        tiles: &Buffer<u32>,
        count: &Buffer<u32>,
        beta: f32,
        linear_beta: f32,
    ) -> Result<()> {
        debug_assert!((2..=MAX_GROUPED_TOKENS).contains(&tokens));
        let stream = &self.stream;
        unsafe {
            stream
                .launch_builder(&self.quantize_x_batch)
                .arg(arena)
                .arg(&x)
                .arg(&stride)
                .arg(&mut self.scratch)
                .launch(grid((E / GROUP_COLS).div_ceil(16), tokens))?;
            stream
                .launch_builder(&self.grouped_gu[format])
                .arg(&weights.stack)
                .arg(&weights.table)
                .arg(&weights.scale)
                .arg(&self.scratch)
                .arg(act)
                .arg(perm)
                .arg(tiles)
                .arg(count)
                .arg(&beta)
                .arg(&linear_beta)
                .arg(&beta.recip())
                .arg(&linear_beta.recip())
                .launch(grid(FF / 4, proj_y))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn grouped_down(
        &mut self,
        format: usize,
        weights: MmvqWeights,
        assignments: usize,
        proj_y: usize,
        act: &Buffer<f32>,
        out: &mut Buffer<f32>,
        perm: &Buffer<u32>,
        tiles: &Buffer<u32>,
        count: &Buffer<u32>,
    ) -> Result<()> {
        debug_assert!(assignments <= MAX_GROUPED_TOKENS * TOPK);
        unsafe {
            self.stream
                .launch_builder(&self.quantize_situ)
                .arg(act)
                .arg(&mut self.scratch)
                .launch(grid((FF / GROUP_COLS).div_ceil(16), assignments))?;
            self.stream
                .launch_builder(&self.grouped_down[format])
                .arg(&weights.stack)
                .arg(&weights.table)
                .arg(&self.scratch)
                .arg(out)
                .arg(perm)
                .arg(tiles)
                .arg(count)
                .launch(grid(E / 4, proj_y))?;
        }
        Ok(())
    }

    fn quantize_down(&mut self, act: &Buffer<f32>) -> Result<()> {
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
