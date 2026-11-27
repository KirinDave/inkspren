use std::{ffi::OsStr, sync::Arc};

use super::super::{
    abi::{HotArgs, MoeBatchArgs},
    model::{E, FF, TOPK},
    prefill::PrefillPolicy,
    Result,
};
use rocmrc::{
    hiprtc::Hsaco, HipContext, HipFunction, HipSlice, HipStream, LaunchConfig, PushKernelArg,
};

pub(super) fn q4_integer_enabled(
    iq3: bool,
    prefill: PrefillPolicy,
    selection: Option<&OsStr>,
) -> bool {
    !iq3 && prefill.is_fast() && selection.is_none_or(|value| value == "1")
}

pub(super) const fn q4_integer_words(width: usize) -> usize {
    // Two counters, two assignment lists, <=width three-word matrix tiles, and
    // E/32 packed activation groups with scale and signed sum per token.
    2 + width * (2 * TOPK + 3 + E / 32 * 10)
}

pub(super) struct Q4Integer {
    plan: HipFunction,
    pack: HipFunction,
    sparse: HipFunction,
    matrix: HipFunction,
    narrow: Option<HipSlice<u32>>,
    narrow_width: usize,
}

impl Q4Integer {
    pub(super) fn new(
        ctx: &Arc<HipContext>,
        sparse: &HipFunction,
        narrow_width: usize,
    ) -> Result<Self> {
        let module = ctx.load_module(Hsaco::from_binary(
            include_bytes!(concat!(env!("OUT_DIR"), "/routed_q4.hsaco")).to_vec(),
            ctx.gfx_version()?,
        ))?;
        Ok(Self {
            plan: module.load_function("k_q4_route_plan")?,
            pack: module.load_function("k_q4_route_quantize")?,
            sparse: sparse.clone(),
            matrix: module.load_function("k_q4_route_matrix")?,
            narrow: None,
            narrow_width,
        })
    }

    pub(super) fn submit(
        &mut self,
        stream: &Arc<HipStream>,
        weights: &HipSlice<u8>,
        act: &mut HipSlice<f32>,
        args: HotArgs<MoeBatchArgs>,
        wide: Option<&mut HipSlice<u32>>,
    ) -> Result<()> {
        let batch = args.moe;
        let count = batch.token_count as usize;
        let scratch = match wide {
            Some(wide) => wide,
            None => {
                if self.narrow.is_none() {
                    // The planner and packer publish every live word before it is read.
                    self.narrow =
                        Some(unsafe { stream.alloc(q4_integer_words(self.narrow_width))? });
                }
                self.narrow.as_mut().unwrap()
            }
        };
        assert!(q4_integer_words(count) <= scratch.len());
        assert!(batch.arena_base as usize + batch.arena_stride as usize <= act.len());
        let config = |x, y, threads| LaunchConfig {
            grid_dim: (x, y, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        // The unchanged staging path has already queued canonical slots on this stream.
        unsafe {
            stream
                .launch_builder(&self.plan)
                .arg(&mut *act)
                .arg(&batch)
                .arg(&mut *scratch)
                .launch(config(1, 1, 256))?;
            stream
                .launch_builder(&self.pack)
                .arg(&mut *act)
                .arg(&batch)
                .arg(&mut *scratch)
                .launch(config((E / 32).div_ceil(16) as u32, count as u32, 128))?;
            stream
                .launch_builder(&self.sparse)
                .arg(weights)
                .arg(&mut *act)
                .arg(&args)
                .arg(&mut *scratch)
                .launch(config((FF / 4) as u32, (count * TOPK).min(32) as u32, 128))?;
            stream
                .launch_builder(&self.matrix)
                .arg(weights)
                .arg(act)
                .arg(&args)
                .arg(scratch)
                .launch(config((FF / 64) as u32, count.min(128) as u32, 128))?;
        }
        Ok(())
    }
}

#[test]
fn busy_tiles_fit_the_width_bound() {
    for assignments in 8usize..=4096 * TOPK {
        assert!(assignments.div_ceil(16) <= assignments / TOPK);
    }
}

#[test]
fn q4_fast_defaults_to_integer_with_explicit_float_comparison() {
    for iq3 in [true, false] {
        for prefill in [
            PrefillPolicy::Fast,
            PrefillPolicy::Reference,
            PrefillPolicy::ReferenceWide,
        ] {
            let eligible = !iq3 && prefill == PrefillPolicy::Fast;
            assert_eq!(q4_integer_enabled(iq3, prefill, None), eligible);
            assert_eq!(
                q4_integer_enabled(iq3, prefill, Some(OsStr::new("1"))),
                eligible
            );
            assert!(!q4_integer_enabled(iq3, prefill, Some(OsStr::new("0"))));
        }
    }
}
