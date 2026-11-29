//! Portable ROCm/CUDA Dual-Persona LoRA runtime executor integrated into [`super::GpuPatchStack`].

use crate::driver::{Buffer, Function, LaunchConfig, PushKernelArg, Stream};
use crate::model::{RuntimeModel, E, FF, LOOP_END, LOOP_START, NEXP, N_PHYS};
use crate::Result;
use inkspren_core::implant::persona::{LinPair, PersonaArchive, StructTarget};
use inkspren_core::implant::PersonaPartMask;
use std::path::Path;
use std::sync::Arc;

const MAX_TMP_TOKENS: usize = 4096;

/// Whole-step speculative trials replay at most this many rows; the grouped MoE
/// down twins are sized and bounded for them.
const MAX_TRIAL_ROWS: u32 = 8;

pub(crate) struct GpuPersona {
    ad0: PersonaArchive,
    ad1: PersonaArchive,
    buf0: Buffer<u8>,
    buf1: Buffer<u8>,
    tmp_lin: Buffer<f32>,
    tmp_moe: Buffer<f32>,
    lin_a_fn: Function,
    lin_b_fn: Function,
    lin_b_trial_fn: Function,
    moe_a2_fn: Function,
    moe_b2_fn: Function,
    moe_a2_g_fn: Function,
    moe_b2_g_fn: Function,
    merge_pb_fn: Function,
    pub(crate) mix: f32,
    pub(crate) strength: f32,
    pub(crate) parts: PersonaPartMask,
    pub(crate) fire_slot: u32,
}

/// One telemetry fire per counted launch: each `apply_linear` pair and the routed
/// MoE down application increment the persona actuator exactly once for a scalar
/// row when its adapters and scales allow the launch. The speculative trial
/// transaction folds these counts per accepted row, so this must stay in lockstep
/// with the launch gates in [`GpuPersona::apply_attn_projs`], [`GpuPersona::apply_wo`]
/// and [`GpuPersona::apply_moe_down_decode`].
fn counted_launches(
    ad0: &PersonaArchive,
    ad1: &PersonaArchive,
    mix: f32,
    strength: f32,
    parts: PersonaPartMask,
    layer: usize,
) -> u32 {
    let w0 = (1.0 - mix).clamp(0.0, 1.0) * strength;
    let w1 = mix.clamp(0.0, 1.0) * strength;
    let (ls0, ls1) = (w0 * ad0.linear_scale, w1 * ad1.linear_scale);
    let (ms0, ms1) = (w0 * ad0.moe_scale, w1 * ad1.moe_scale);
    let (Some(l0), Some(l1)) = (ad0.layers.get(layer), ad1.layers.get(layer)) else {
        return 0;
    };
    let mut fires = 0u32;
    if matches!(parts, PersonaPartMask::All | PersonaPartMask::Attention)
        && (ls0 != 0.0 || ls1 != 0.0)
    {
        for (p0, p1) in [
            (l0.wq, l1.wq),
            (l0.wgate, l1.wgate),
            (l0.wrel, l1.wrel),
            (l0.wsink, l1.wsink),
            (l0.wk, l1.wk),
            (l0.wv, l1.wv),
            (l0.wo, l1.wo),
        ] {
            if p0.is_present() || p1.is_present() {
                fires += 1;
            }
        }
    }
    if matches!(parts, PersonaPartMask::All | PersonaPartMask::Mlp)
        && (l0.moe.is_present() || l1.moe.is_present())
        && (ms0 != 0.0 || ms1 != 0.0)
    {
        fires += 1;
    }
    fires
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
                .map_err(|detail| crate::ImplantGpuError::PersonaArchive {
                    detail: detail.into(),
                })?
        };
        let ad1 = if ziz_path.is_empty() {
            PersonaArchive::empty("empty1", N_PHYS)
        } else {
            PersonaArchive::load_file(Path::new(ziz_path), N_PHYS, E, FF, NEXP)
                .map_err(|detail| crate::ImplantGpuError::PersonaArchive {
                    detail: detail.into(),
                })?
        };
        let ctx = stream.context();
        let module = crate::driver::load_module(
            ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/persona_lora.module")),
        )?;
        let buf0 = stream.clone_htod(&*ad0.payload)?;
        let buf1 = stream.clone_htod(&*ad1.payload)?;
        Ok(Self {
            ad0,
            ad1,
            buf0,
            buf1,
            tmp_lin: stream.alloc_zeros(MAX_TMP_TOKENS * 32)?,
            tmp_moe: stream.alloc_zeros(MAX_TRIAL_ROWS as usize * 8 * 16)?,
            lin_a_fn: module.load_function("k_plora_lin_a")?,
            lin_b_fn: module.load_function("k_plora_lin_b")?,
            lin_b_trial_fn: module.load_function("k_plora_lin_b_trial")?,
            moe_a2_fn: module.load_function("k_plora_moe_a2")?,
            moe_b2_fn: module.load_function("k_plora_moe_b2")?,
            moe_a2_g_fn: module.load_function("k_plora_moe_a2_g")?,
            moe_b2_g_fn: module.load_function("k_plora_moe_b2_g")?,
            merge_pb_fn: module.load_function("k_plora_merge_pb")?,
            mix,
            strength,
            parts,
            fire_slot,
        })
    }

    /// Applies `f32` structural deltas (`sconv`, `attn_res`, `msg_query`) weighted by `(w0, w1)`
    /// and `parts` in-place onto `live_host` (relative to immutable `model.pb`).
    pub fn apply_pb_host(&self, model: &RuntimeModel, live_host: &mut [u8]) {
        let w0 = (1.0 - self.mix).clamp(0.0, 1.0) * self.strength;
        let w1 = self.mix.clamp(0.0, 1.0) * self.strength;
        if w0 == 0.0 && w1 == 0.0 {
            return;
        }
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

    /// Merges BF16 `router` & `ctrl_{q,k,v,mlp}` LoRAs onto the already uploaded `pb_live`.
    /// The kernel adds to what is in those rows, so `.imsa` deltas composed earlier survive.
    pub fn merge_pb_bf16(
        &self,
        stream: &Arc<Stream>,
        model: &RuntimeModel,
        pb_live: &mut Buffer<u8>,
    ) -> Result<()> {
        let w0 = (1.0 - self.mix).clamp(0.0, 1.0) * self.strength;
        let w1 = self.mix.clamp(0.0, 1.0) * self.strength;
        if w0 == 0.0 && w1 == 0.0 {
            return Ok(());
        }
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

    /// Per-scalar-row telemetry contract at `layer`: `(fire_slot, counted
    /// launches)` when the persona hooks launch at least once for one decoded row
    /// there, `None` otherwise. Speculative trials fold these counts into
    /// accepted-only `FIRE` ops during patch installation; ordinary prefill and
    /// scalar decode keep the kernel-side counters.
    pub(crate) fn verify_fires(&self, layer: usize) -> Option<(u32, u32)> {
        let fires = counted_launches(&self.ad0, &self.ad1, self.mix, self.strength, self.parts, layer);
        (fires != 0).then_some((self.fire_slot, fires))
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

    /// `fire_counter` is `None` inside a speculative trial: the trial twin of the
    /// B kernel performs the identical arithmetic without touching the live bus,
    /// and the transaction folds accepted rows instead.
    #[allow(clippy::too_many_arguments)]
    unsafe fn apply_linear(
        &mut self,
        stream: &Arc<Stream>,
        arena: &mut Buffer<f32>,
        fire_counter: Option<&mut Buffer<u32>>,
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
            return Err(crate::ImplantGpuError::RowsExceedLimit {
                kind: "persona LoRA",
                rows: tokens as usize,
                limit: MAX_TMP_TOKENS,
            }
            .into());
        }
        let (s0, s1, _, _) = self.scales();
        if s0 == 0.0 && s1 == 0.0 {
            return Ok(());
        }
        let in_dim = if p0.is_present() { p0.in_dim } else { p1.in_dim };
        let out_dim = if p0.is_present() { p0.out_dim } else { p1.out_dim };
        let counted = fire_counter.is_some();
        let b_fn = if counted {
            &self.lin_b_fn
        } else {
            &self.lin_b_trial_fn
        };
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
            let mut b = stream.launch_builder(b_fn);
            b.arg(&mut *arena)
                .arg(&self.buf0)
                .arg(&self.buf1)
                .arg(&self.tmp_lin);
            if let Some(counter) = fire_counter {
                b.arg(counter);
            }
            b.arg(&y_base_off)
                .arg(&row_stride)
                .arg(&p0.b_off)
                .arg(&p1.b_off)
                .arg(&out_dim)
                .arg(&p0.rank)
                .arg(&p1.rank)
                .arg(&s0)
                .arg(&s1);
            if counted {
                b.arg(&self.fire_slot);
            }
            b.launch(LaunchConfig {
                grid_dim: (out_dim.div_ceil(128), tokens, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(())
    }

    /// `trial` selects the uncounted B twin for a speculative trial: identical
    /// per-row arithmetic, no live-bus counter writes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn apply_attn_projs(
        &mut self,
        stream: &Arc<Stream>,
        arena: &mut Buffer<f32>,
        mut fire_counter: Option<&mut Buffer<u32>>,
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
                    fire_counter.as_mut().map(|counter| &mut **counter),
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

    /// `trial` selects the uncounted B twin for a speculative trial.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn apply_wo(
        &mut self,
        stream: &Arc<Stream>,
        arena: &mut Buffer<f32>,
        fire_counter: Option<&mut Buffer<u32>>,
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

    /// Grouped speculative-trial twin of [`Self::apply_moe_down_decode`]: applies
    /// the routed `a2 -> b2` LoRA for every trial row between the native reduce
    /// and the post convolution. The kernels carry no counter: accepted rows are
    /// counted by folding [`Self::verify_fires`] in the trial transaction.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn apply_moe_down_trial(
        &mut self,
        stream: &Arc<Stream>,
        arena: &mut Buffer<f32>,
        act_buf: &Buffer<f32>,
        layer: usize,
        routes_off: u32,
        routes_stride: i32,
        y_off: u32,
        tokens: u32,
    ) -> Result<()> {
        if !self.has_moe(layer) || tokens == 0 {
            return Ok(());
        }
        if tokens > MAX_TRIAL_ROWS {
            return Err(crate::ImplantGpuError::RowsExceedLimit {
                kind: "persona trial",
                rows: tokens as usize,
                limit: MAX_TRIAL_ROWS as usize,
            }
            .into());
        }
        let (_, _, ms0, ms1) = self.scales();
        if ms0 == 0.0 && ms1 == 0.0 {
            return Ok(());
        }
        let m0 = self.ad0.layers[layer].moe;
        let m1 = self.ad1.layers[layer].moe;
        unsafe {
            stream
                .launch_builder(&self.moe_a2_g_fn)
                .arg(&*arena)
                .arg(act_buf)
                .arg(&self.buf0)
                .arg(&self.buf1)
                .arg(&mut self.tmp_moe)
                .arg(&routes_off)
                .arg(&routes_stride)
                .arg(&m0.a2_off)
                .arg(&m1.a2_off)
                .arg(&m0.a2_exp_bytes)
                .arg(&m1.a2_exp_bytes)
                .arg(&m0.rank)
                .arg(&m1.rank)
                .arg(&ms0)
                .arg(&ms1)
                .launch(LaunchConfig {
                    grid_dim: (8, 16, tokens),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            stream
                .launch_builder(&self.moe_b2_g_fn)
                .arg(&mut *arena)
                .arg(&self.buf0)
                .arg(&self.buf1)
                .arg(&self.tmp_moe)
                .arg(&routes_off)
                .arg(&routes_stride)
                .arg(&y_off)
                .arg(&m0.b2_off)
                .arg(&m1.b2_off)
                .arg(&m0.b2_exp_bytes)
                .arg(&m1.b2_exp_bytes)
                .arg(&m0.rank)
                .arg(&m1.rank)
                .arg(&ms0)
                .arg(&ms1)
                .launch(LaunchConfig {
                    grid_dim: ((E as u32).div_ceil(128), tokens, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inkspren_core::implant::persona::ILORA_MAGIC;
    use serde_json::{Value, json};

    /// Minimal `ILOR0001` archive: f16 tensors from `entries`, zero payload.
    fn archive(name: &str, scales: (f64, f64), entries: &[(String, Vec<usize>)]) -> PersonaArchive {
        let mut tensors = Vec::new();
        let mut payload = 0usize;
        for (tname, shape) in entries {
            let elements: usize = shape.iter().product();
            let nbytes = elements * 2;
            tensors.push(json!({
                "name": tname, "dtype": "f16",
                "shape": shape.iter().map(|&d| json!(d)).collect::<Vec<Value>>(),
                "offset": payload, "nbytes": nbytes,
            }));
            payload += nbytes;
        }
        let hdr = json!({
            "name": name,
            "linear_scale": scales.0,
            "moe_scale": scales.1,
            "tensors": tensors,
        })
        .to_string();
        let mut raw = Vec::new();
        raw.extend_from_slice(ILORA_MAGIC);
        raw.extend_from_slice(&(hdr.len() as u32).to_le_bytes());
        raw.extend_from_slice(hdr.as_bytes());
        raw.resize(raw.len() + payload, 0);
        PersonaArchive::parse(raw, name, N_PHYS, E, FF, NEXP).unwrap()
    }

    fn lin(layer: usize, proj: &str, rank: usize) -> Vec<(String, Vec<usize>)> {
        vec![
            (format!("layers.{layer}.{proj}.lora_a"), vec![rank, 16]),
            (format!("layers.{layer}.{proj}.lora_b"), vec![8, rank]),
        ]
    }

    fn moe(layer: usize, rank: usize) -> Vec<(String, Vec<usize>)> {
        let stem = format!("layers.{layer}.experts");
        ["lora_a13", "lora_b13", "lora_a2", "lora_b2"]
            .map(|suffix| (format!("{stem}.{suffix}"), vec![NEXP, rank]))
            .into_iter()
            .collect()
    }

    #[test]
    fn counted_launches_mirror_the_apply_gates() {
        let mut eris = lin(0, "wq", 2);
        eris.extend(lin(0, "wk", 2));
        eris.extend(lin(0, "wv", 2));
        eris.extend(lin(0, "wo", 2));
        // The archive spellings: `gate_attn`, `wr`, `attn_sink_proj` (implant/persona.rs).
        eris.extend(lin(0, "gate_attn", 2));
        eris.extend(lin(0, "wr", 2));
        eris.extend(lin(0, "attn_sink_proj", 2));
        eris.extend(moe(1, 2));
        let ad0 = archive("eris", (2.0, 2.0), &eris);
        let ad1 = archive("ziz", (2.0, 2.0), &lin(0, "wo", 2));

        // Attention parts: six projection pairs plus wo at layer 0; layer 1 only
        // carries the moe down, so Attention silences it and All counts it.
        for parts in [PersonaPartMask::All, PersonaPartMask::Attention] {
            assert_eq!(counted_launches(&ad0, &ad1, 0., 1., parts, 0), 7);
        }
        assert_eq!(counted_launches(&ad0, &ad1, 0., 1., PersonaPartMask::All, 1), 1);
        assert_eq!(counted_launches(&ad0, &ad1, 0., 1., PersonaPartMask::Attention, 1), 0);
        // Mlp parts: the moe down alone.
        assert_eq!(counted_launches(&ad0, &ad1, 0., 1., PersonaPartMask::Mlp, 0), 0);
        assert_eq!(counted_launches(&ad0, &ad1, 0., 1., PersonaPartMask::Mlp, 1), 1);
        // Full mix to ziz: launches still count — presence gates them, not which
        // adapter contributes (the kernel fires once per launch unconditionally).
        assert_eq!(counted_launches(&ad0, &ad1, 1., 1., PersonaPartMask::All, 0), 7);
        assert_eq!(counted_launches(&ad0, &ad1, 1., 1., PersonaPartMask::All, 1), 1);
        // Zero strength zeroes both weight planes.
        assert_eq!(counted_launches(&ad0, &ad1, 0., 0., PersonaPartMask::All, 0), 0);
        assert_eq!(counted_launches(&ad0, &ad1, 0., 0., PersonaPartMask::All, 1), 0);
        // Layers without entries and out-of-range layers stay silent.
        assert_eq!(counted_launches(&ad0, &ad1, 0., 1., PersonaPartMask::All, 2), 0);
        assert_eq!(counted_launches(&ad0, &ad1, 0., 1., PersonaPartMask::All, 99), 0);
    }

    #[test]
    fn zero_archive_scales_silence_their_part() {
        let mut entries = lin(0, "wq", 1);
        entries.extend(lin(0, "wo", 1));
        entries.extend(moe(0, 1));
        let ad1 = PersonaArchive::empty("ziz", N_PHYS);
        // linear_scale 0: no linear fires; the moe scale stays live.
        let ad0 = archive("eris", (0.0, 2.0), &entries);
        assert_eq!(counted_launches(&ad0, &ad1, 0., 1., PersonaPartMask::All, 0), 1);
        // moe_scale 0: the two linear pairs fire; the moe down does not.
        let ad0 = archive("eris", (2.0, 0.0), &entries);
        assert_eq!(counted_launches(&ad0, &ad1, 0., 1., PersonaPartMask::All, 0), 2);
        // An empty archive pair never fires.
        let empty0 = PersonaArchive::empty("e0", N_PHYS);
        let empty1 = PersonaArchive::empty("e1", N_PHYS);
        assert_eq!(counted_launches(&empty0, &empty1, 0., 1., PersonaPartMask::All, 0), 0);
    }
}
