//! Portable ROCm/CUDA Dual-Persona LoRA runtime executor integrated into [`super::GpuPatchStack`].

use crate::gpu::driver::{Buffer, Function, LaunchConfig, PushKernelArg, Stream};
use crate::gpu::model::{RuntimeModel, E, FF, LOOP_END, LOOP_START, NEXP, N_PHYS};
use crate::Result;
use inkling::implant::persona::{LinPair, PersonaArchive, StructTarget};
use inkling::implant::PersonaPartMask;
use std::path::Path;
use std::sync::Arc;

const MAX_TMP_TOKENS: usize = 4096;

pub(crate) struct GpuPersona {
    ad0: PersonaArchive,
    ad1: PersonaArchive,
    buf0: Buffer<u8>,
    buf1: Buffer<u8>,
    pb_base: Option<Buffer<u8>>,
    tmp_lin: Buffer<f32>,
    tmp_moe: Buffer<f32>,
    lin_a_fn: Function,
    lin_b_fn: Function,
    moe_a2_fn: Function,
    moe_b2_fn: Function,
    merge_pb_fn: Function,
    pub(crate) mix: f32,
    pub(crate) strength: f32,
    pub(crate) parts: PersonaPartMask,
    pub(crate) fire_slot: u32,
}

impl GpuPersona {
    pub fn load(
        stream: &Arc<Stream>,
        eris_path: &str,
        ziz_path: &str,
        mix: f32,
        strength: f32,
        parts: PersonaPartMask,
        fire_slot: u32,
    ) -> Result<Self> {
        let ad0 = if eris_path.is_empty() {
            PersonaArchive::empty("empty0", N_PHYS)
        } else {
            PersonaArchive::load_file(Path::new(eris_path), N_PHYS, E, FF, NEXP)
                .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?
        };
        let ad1 = if ziz_path.is_empty() {
            PersonaArchive::empty("empty1", N_PHYS)
        } else {
            PersonaArchive::load_file(Path::new(ziz_path), N_PHYS, E, FF, NEXP)
                .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?
        };
        let ctx = stream.context();
        let module = crate::gpu::driver::load_module(
            &ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/persona_lora.module")),
        )?;
        let buf0 = stream.clone_htod(&ad0.payload)?;
        let buf1 = stream.clone_htod(&ad1.payload)?;
        Ok(Self {
            ad0,
            ad1,
            buf0,
            buf1,
            pb_base: None,
            tmp_lin: stream.alloc_zeros(MAX_TMP_TOKENS * 32)?,
            tmp_moe: stream.alloc_zeros(8 * 16)?,
            lin_a_fn: module.load_function("k_plora_lin_a")?,
            lin_b_fn: module.load_function("k_plora_lin_b")?,
            moe_a2_fn: module.load_function("k_plora_moe_a2")?,
            moe_b2_fn: module.load_function("k_plora_moe_b2")?,
            merge_pb_fn: module.load_function("k_plora_merge_pb")?,
            mix,
            strength,
            parts,
            fire_slot,
        })
    }

    /// Rebuilds the live parameter buffer `pb_live` from the immutable base `model.pb`:
    /// 1. applies `f32` structural deltas (`sconv`, `attn_res`, `msg_query`) weighted by `(w0, w1)` and `parts`,
    /// 2. merges BF16 `router` & `ctrl_{q,k,v,mlp}` LoRAs on the GPU via `k_plora_merge_pb`.
    pub fn sync_pb(
        &mut self,
        stream: &Arc<Stream>,
        model: &RuntimeModel,
        pb_live: &mut Buffer<u8>,
    ) -> Result<()> {
        let mut live_host = model.pb.clone();
        let w0 = (1.0 - self.mix).clamp(0.0, 1.0) * self.strength;
        let w1 = self.mix.clamp(0.0, 1.0) * self.strength;
        let kind_w = |kind: u8| -> (f32, f32) {
            match (self.parts, kind) {
                (PersonaPartMask::All, _) => (w0, w1),
                (PersonaPartMask::Attention, 0) => (w0, w1),
                (PersonaPartMask::Mlp, 1) => (w0, w1),
                _ => (0.0, 0.0),
            }
        };
        let target_off = |target: StructTarget| -> Option<usize> {
            match target {
                StructTarget::KConv(i) => Some(model.layers[i].k_conv as usize),
                StructTarget::VConv(i) => Some(model.layers[i].v_conv as usize),
                StructTarget::AttnPostConv(i) => Some(model.layers[i].attn_post_conv as usize),
                StructTarget::FfnPostConv(i) => Some(model.layers[i].ffn_post_conv as usize),
                StructTarget::FfnResQuery(i) => Some(model.layers[i].ffn_res_query as usize),
                StructTarget::AttnResQuery(i) => {
                    let q = model.layers[i].attn_res_query;
                    if q >= 0 { Some(q as usize) } else { None }
                }
                StructTarget::OutputResQuery => Some(model.output_res_query as usize),
                StructTarget::LoopMsgQuery(i) => model.loops.get(i).map(|l| l.msg_query as usize),
            }
        };
        if w0 != 0.0 || w1 != 0.0 {
            for (entries, is_second) in [(&self.ad0.structs, false), (&self.ad1.structs, true)] {
                for ent in entries {
                    let (ew0, ew1) = kind_w(ent.kind);
                    let w = if is_second { ew1 } else { ew0 };
                    if w == 0.0 {
                        continue;
                    }
                    let Some(off) = target_off(ent.target) else {
                        continue;
                    };
                    let nbytes = ent.vals.len() * 4;
                    if off + nbytes > live_host.len() || off + nbytes > model.pb.len() {
                        continue;
                    }
                    for (j, &tv) in ent.vals.iter().enumerate() {
                        let bo = off + j * 4;
                        let bv = f32::from_le_bytes(model.pb[bo..bo + 4].try_into().unwrap());
                        let cur = f32::from_le_bytes(live_host[bo..bo + 4].try_into().unwrap());
                        let next = cur + w * (tv - bv);
                        live_host[bo..bo + 4].copy_from_slice(&next.to_le_bytes());
                    }
                }
            }
        }
        stream.memcpy_htod(&live_host, pb_live)?;
        if w0 == 0.0 && w1 == 0.0 {
            return Ok(());
        }
        if self.pb_base.is_none() {
            self.pb_base = Some(stream.clone_htod(&model.pb)?);
        }
        let pb_base = self.pb_base.as_ref().unwrap();
        let (ls0, ls1, _, _) = self.scales();
        let (as0, as1) = if self.parts == PersonaPartMask::Mlp {
            (0.0, 0.0)
        } else {
            (ls0, ls1)
        };
        let (ms0, ms1) = if self.parts == PersonaPartMask::Attention {
            (0.0, 0.0)
        } else {
            (ls0, ls1)
        };

        let mut merge = |pb_off: u32, p0: LinPair, p1: LinPair, s0: f32, s1: f32| -> Result<()> {
            let eff0 = if p0.is_present() { s0 } else { 0.0 };
            let eff1 = if p1.is_present() { s1 } else { 0.0 };
            if eff0 == 0.0 && eff1 == 0.0 {
                return Ok(());
            }
            let (out_dim, in_dim) = if p0.is_present() {
                (p0.out_dim, p0.in_dim)
            } else {
                (p1.out_dim, p1.in_dim)
            };
            unsafe {
                stream
                    .launch_builder(&self.merge_pb_fn)
                    .arg(pb_base)
                    .arg(&mut *pb_live)
                    .arg(&self.buf0)
                    .arg(&self.buf1)
                    .arg(&pb_off)
                    .arg(&p0.a_off)
                    .arg(&p0.b_off)
                    .arg(&p1.a_off)
                    .arg(&p1.b_off)
                    .arg(&out_dim)
                    .arg(&in_dim)
                    .arg(&p0.rank)
                    .arg(&p1.rank)
                    .arg(&eff0)
                    .arg(&eff1)
                    .launch(LaunchConfig {
                        grid_dim: (in_dim.div_ceil(256), out_dim, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            Ok(())
        };

        for i in 0..N_PHYS {
            let l0 = &self.ad0.layers[i];
            let l1 = &self.ad1.layers[i];
            merge(model.layers[i].router, l0.router, l1.router, ms0, ms1)?;
            if (LOOP_START..LOOP_END).contains(&i) {
                let lw = &model.loops[i - LOOP_START];
                for c in 0..4 {
                    let (cs0, cs1) = if c == 3 { (ms0, ms1) } else { (as0, as1) };
                    merge(lw.down[c], l0.ctrl[c].down, l1.ctrl[c].down, cs0, cs1)?;
                    merge(lw.gain[c], l0.ctrl[c].gain, l1.ctrl[c].gain, cs0, cs1)?;
                    merge(lw.forget[c], l0.ctrl[c].forget, l1.ctrl[c].forget, cs0, cs1)?;
                }
            }
        }
        Ok(())
    }

    fn scales(&self) -> (f32, f32, f32, f32) {
        let w0 = (1.0 - self.mix).clamp(0.0, 1.0) * self.strength;
        let w1 = self.mix.clamp(0.0, 1.0) * self.strength;
        (
            w0 * self.ad0.linear_scale,
            w1 * self.ad1.linear_scale,
            w0 * self.ad0.moe_scale,
            w1 * self.ad1.moe_scale,
        )
    }

    pub fn has_attn_proj(&self, layer: usize) -> bool {
        self.strength != 0.0
            && matches!(self.parts, PersonaPartMask::All | PersonaPartMask::Attention)
            && (self.ad0.layers[layer].has_attn_proj() || self.ad1.layers[layer].has_attn_proj())
    }

    pub fn has_wo(&self, layer: usize) -> bool {
        self.strength != 0.0
            && matches!(self.parts, PersonaPartMask::All | PersonaPartMask::Attention)
            && (self.ad0.layers[layer].wo.is_present() || self.ad1.layers[layer].wo.is_present())
    }

    pub fn has_moe(&self, layer: usize) -> bool {
        self.strength != 0.0
            && matches!(self.parts, PersonaPartMask::All | PersonaPartMask::Mlp)
            && (self.ad0.layers[layer].moe.is_present() || self.ad1.layers[layer].moe.is_present())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn apply_linear(
        &mut self,
        stream: &Arc<Stream>,
        arena: &mut Buffer<f32>,
        fire_counter: &mut Buffer<u32>,
        p0: LinPair,
        p1: LinPair,
        x_base_off: u32,
        y_base_off: u32,
        row_stride: u32,
        tokens: u32,
    ) -> Result<()> {
        if (!p0.is_present() && !p1.is_present()) || tokens == 0 {
            return Ok(());
        }
        if (tokens as usize) > MAX_TMP_TOKENS {
            return Err(format!("persona LoRA tokens {tokens} exceeds {MAX_TMP_TOKENS}").into());
        }
        let (s0, s1, _, _) = self.scales();
        if s0 == 0.0 && s1 == 0.0 {
            return Ok(());
        }
        let in_dim = if p0.is_present() { p0.in_dim } else { p1.in_dim };
        let out_dim = if p0.is_present() { p0.out_dim } else { p1.out_dim };
        unsafe {
            stream
                .launch_builder(&self.lin_a_fn)
                .arg(&*arena)
                .arg(&self.buf0)
                .arg(&self.buf1)
                .arg(&mut self.tmp_lin)
                .arg(&x_base_off)
                .arg(&row_stride)
                .arg(&p0.a_off)
                .arg(&p1.a_off)
                .arg(&in_dim)
                .arg(&p0.rank)
                .arg(&p1.rank)
                .arg(&s0)
                .arg(&s1)
                .launch(LaunchConfig {
                    grid_dim: (tokens, 32, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            stream
                .launch_builder(&self.lin_b_fn)
                .arg(&mut *arena)
                .arg(&self.buf0)
                .arg(&self.buf1)
                .arg(&self.tmp_lin)
                .arg(&mut *fire_counter)
                .arg(&y_base_off)
                .arg(&row_stride)
                .arg(&p0.b_off)
                .arg(&p1.b_off)
                .arg(&out_dim)
                .arg(&p0.rank)
                .arg(&p1.rank)
                .arg(&s0)
                .arg(&s1)
                .arg(&self.fire_slot)
                .launch(LaunchConfig {
                    grid_dim: (out_dim.div_ceil(128), tokens, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn apply_attn_projs(
        &mut self,
        stream: &Arc<Stream>,
        arena: &mut Buffer<f32>,
        fire_counter: &mut Buffer<u32>,
        layer: usize,
        row_base: u32,
        row_stride: u32,
        tokens: u32,
        xin: [u32; 3],
        q_off: u32,
        gate_off: u32,
        rel_off: u32,
        sink_off: u32,
        k_off: u32,
        v_off: u32,
    ) -> Result<()> {
        if !self.has_attn_proj(layer) {
            return Ok(());
        }
        let pairs = [
            (self.ad0.layers[layer].wq, self.ad1.layers[layer].wq, xin[0], q_off),
            (self.ad0.layers[layer].wgate, self.ad1.layers[layer].wgate, xin[0], gate_off),
            (self.ad0.layers[layer].wrel, self.ad1.layers[layer].wrel, xin[0], rel_off),
            (self.ad0.layers[layer].wsink, self.ad1.layers[layer].wsink, xin[0], sink_off),
            (self.ad0.layers[layer].wk, self.ad1.layers[layer].wk, xin[1], k_off),
            (self.ad0.layers[layer].wv, self.ad1.layers[layer].wv, xin[2], v_off),
        ];
        for (p0, p1, x, y) in pairs {
            unsafe {
                self.apply_linear(
                    stream,
                    arena,
                    fire_counter,
                    p0,
                    p1,
                    row_base + x,
                    row_base + y,
                    row_stride,
                    tokens,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn apply_wo(
        &mut self,
        stream: &Arc<Stream>,
        arena: &mut Buffer<f32>,
        fire_counter: &mut Buffer<u32>,
        layer: usize,
        x_base_off: u32,
        y_base_off: u32,
        row_stride: u32,
        tokens: u32,
    ) -> Result<()> {
        if !self.has_wo(layer) {
            return Ok(());
        }
        let p0 = self.ad0.layers[layer].wo;
        let p1 = self.ad1.layers[layer].wo;
        unsafe {
            self.apply_linear(
                stream,
                arena,
                fire_counter,
                p0,
                p1,
                x_base_off,
                y_base_off,
                row_stride,
                tokens,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn apply_moe_down_decode(
        &mut self,
        stream: &Arc<Stream>,
        arena: &mut Buffer<f32>,
        act_buf: &Buffer<f32>,
        fire_counter: &mut Buffer<u32>,
        layer: usize,
        routes_off: u32,
        act_off: u32,
        y_off: u32,
    ) -> Result<()> {
        if !self.has_moe(layer) {
            return Ok(());
        }
        let (_, _, ms0, ms1) = self.scales();
        if ms0 == 0.0 && ms1 == 0.0 {
            return Ok(());
        }
        let m0 = self.ad0.layers[layer].moe;
        let m1 = self.ad1.layers[layer].moe;
        unsafe {
            stream
                .launch_builder(&self.moe_a2_fn)
                .arg(&*arena)
                .arg(act_buf)
                .arg(&self.buf0)
                .arg(&self.buf1)
                .arg(&mut self.tmp_moe)
                .arg(&routes_off)
                .arg(&act_off)
                .arg(&m0.a2_off)
                .arg(&m1.a2_off)
                .arg(&m0.a2_exp_bytes)
                .arg(&m1.a2_exp_bytes)
                .arg(&m0.rank)
                .arg(&m1.rank)
                .arg(&ms0)
                .arg(&ms1)
                .launch(LaunchConfig {
                    grid_dim: (8, 16, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            stream
                .launch_builder(&self.moe_b2_fn)
                .arg(&mut *arena)
                .arg(&self.buf0)
                .arg(&self.buf1)
                .arg(&self.tmp_moe)
                .arg(&mut *fire_counter)
                .arg(&routes_off)
                .arg(&y_off)
                .arg(&m0.b2_off)
                .arg(&m1.b2_off)
                .arg(&m0.b2_exp_bytes)
                .arg(&m1.b2_exp_bytes)
                .arg(&m0.rank)
                .arg(&m1.rank)
                .arg(&ms0)
                .arg(&ms1)
                .arg(&self.fire_slot)
                .launch(LaunchConfig {
                    grid_dim: ((E as u32).div_ceil(128), 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }
}
