#[cfg_attr(not(test), allow(unused_imports))]
use super::model::{E, FF, HD, NH, N_PHYS as NL, TOPK};
use super::wsp_tables::{AXIS_U, CHANNELS, COEFFS, EXPERTS, ORTH_V, TAU_ALL, TAU_P3, WSP_K, WSP_WIDTH};
use super::Result;
use crate::gpu::driver::{Buffer, Function, LaunchConfig, PushKernelArg, Stream};
use std::sync::Arc;

const MAX_AMP_TOKENS: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WspKind {
    /// Active on all visits of physical layers 16 & 17 (prompt prefill + decode passes 1..3), linear.
    /// Matches a pure static rank-1 masked weight edit in `blk.{16,17}.ffn_down_exps.weight`.
    Static,
    /// Active on decode (`generation`) visits of physical layers 16 & 17 (passes 1..3), linear.
    DecodeLinear,
    /// Active on decode (`generation`) visits of physical layers 16 & 17 (passes 1..3), ReLU(s_t - tau_all).
    RectAll,
    /// Active on decode (`generation`) Pass-3 visits only (`slot == 46` for L16, `slot == 47` for L17), ReLU(s_t - tau_p3).
    RectPass3,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum WspAttnMode {
    /// Active on all visits (prefill + decode, all passes). Equivalent to static `wo` column scaling.
    Static,
    /// Active on decode visits (`generation == true`), all passes.
    Decode,
    /// Active on decode Pass-3 visits only (`generation == true && slot >= 36`).
    Pass3,
    /// Closed-loop: L17 Pass-3 sparse detector updates `ema_buf[0]`; attention heads are scaled
    /// on decode visits only when `ema_buf[0] > ema_thresh` (bit-exact untouched otherwise).
    Triggered {
        ema_decay: f32,
        ema_thresh: f32,
        tau17: f32,
        pass3_only: bool,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum WspConfig {
    Off,
    Active {
        kind: WspKind,
        alpha: f32,
        orth: bool,
        tau_override: Option<[f32; 2]>,
    },
    AttnHeads {
        mode: WspAttnMode,
        /// `(layer, head, scale)` entries; all unlisted heads have scale `1.0`.
        entries: Vec<(u8, u8, f32)>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct WspVisit {
    pub layer_idx: usize,
    pub rectified: bool,
    pub alpha: f32,
    pub tau: f32,
    pub orth: bool,
    /// When `Some(decay)`, only run `k_wsp_sparse_amp` + `k_wsp_ema_update` (no FFN subtraction).
    pub ema_only_decay: Option<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct WspAttnVisit {
    pub layer: usize,
    pub use_ema_gate: bool,
    pub ema_thresh: f32,
}

#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct WspStats {
    pub calls: [u32; 2],
    pub triggers: [u32; 2],
    pub amp_abs_sum: [f32; 2],
    pub attn_triggers: u32,
    pub ema_final: f32,
}

fn parse_head_list(raw: &str, scale: f32) -> Result<Vec<(u8, u8, f32)>> {
    let mut entries = Vec::new();
    for item in raw.split(',').filter(|s| !s.trim().is_empty()) {
        let (l_str, h_str) = item
            .trim()
            .split_once('.')
            .ok_or_else(|| format!("expected <layer>.<head>, got {item:?}"))?;
        let layer: usize = l_str
            .parse()
            .map_err(|_| format!("invalid layer {l_str:?} in {item:?}"))?;
        let head: usize = h_str
            .parse()
            .map_err(|_| format!("invalid head {h_str:?} in {item:?}"))?;
        if layer >= NL {
            return Err(format!("layer {layer} out of range 0..{NL}").into());
        }
        if head >= NH {
            return Err(format!("head {head} out of range 0..{NH}").into());
        }
        entries.push((layer as u8, head as u8, scale));
    }
    if entries.is_empty() {
        return Err("head list must contain at least one <layer>.<head>".into());
    }
    Ok(entries)
}

impl WspConfig {
    pub fn from_env() -> Result<Self> {
        match std::env::var("INK_WSP_SPEC") {
            Ok(raw) => Self::parse(&raw),
            Err(std::env::VarError::NotPresent) => Ok(Self::Off),
            Err(err) => Err(format!("invalid INK_WSP_SPEC: {err}").into()),
        }
    }

    pub fn parse(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("off") {
            return Ok(Self::Off);
        }
        let parts: Vec<&str> = trimmed.split(':').collect();
        match parts[0] {
            "head_ablate" => {
                if parts.len() != 3 {
                    return Err(format!(
                        "invalid head_ablate spec {trimmed:?}; expected head_ablate:<layer>:<head>"
                    )
                    .into());
                }
                let layer: usize = parts[1]
                    .parse()
                    .map_err(|_| format!("invalid layer {:?}", parts[1]))?;
                let head: usize = parts[2]
                    .parse()
                    .map_err(|_| format!("invalid head {:?}", parts[2]))?;
                if layer >= NL || head >= NH {
                    return Err(format!("head ({layer}, {head}) out of range").into());
                }
                return Ok(Self::AttnHeads {
                    mode: WspAttnMode::Decode,
                    entries: vec![(layer as u8, head as u8, 0.0)],
                });
            }
            "heads_static" | "heads_decode" | "heads_p3" => {
                if parts.len() != 3 {
                    return Err(format!(
                        "invalid {} spec {trimmed:?}; expected {}:<scale>:<l.h,...>",
                        parts[0], parts[0]
                    )
                    .into());
                }
                let scale: f32 = parts[1]
                    .parse()
                    .map_err(|_| format!("invalid head scale {:?}", parts[1]))?;
                if !scale.is_finite() {
                    return Err("head scale must be finite".into());
                }
                let mode = match parts[0] {
                    "heads_static" => WspAttnMode::Static,
                    "heads_decode" => WspAttnMode::Decode,
                    "heads_p3" => WspAttnMode::Pass3,
                    _ => unreachable!(),
                };
                let entries = parse_head_list(parts[2], scale)?;
                return Ok(Self::AttnHeads { mode, entries });
            }
            "heads_trig" | "heads_trig_p3" => {
                if !(5..=6).contains(&parts.len()) {
                    return Err(format!(
                        "invalid {} spec {trimmed:?}; expected {}:<scale>:<decay>:<thresh>:<l.h,...>[:tau=<t17>]",
                        parts[0], parts[0]
                    )
                    .into());
                }
                let scale: f32 = parts[1]
                    .parse()
                    .map_err(|_| format!("invalid head scale {:?}", parts[1]))?;
                let ema_decay: f32 = parts[2]
                    .parse()
                    .map_err(|_| format!("invalid ema_decay {:?}", parts[2]))?;
                let ema_thresh: f32 = parts[3]
                    .parse()
                    .map_err(|_| format!("invalid ema_thresh {:?}", parts[3]))?;
                if !scale.is_finite()
                    || !ema_decay.is_finite()
                    || !(0.0..1.0).contains(&ema_decay)
                    || !ema_thresh.is_finite()
                {
                    return Err("invalid heads_trig numeric parameters".into());
                }
                let entries = parse_head_list(parts[4], scale)?;
                let tau17 = if parts.len() == 6 {
                    let body = parts[5]
                        .strip_prefix("tau=")
                        .ok_or_else(|| format!("expected tau=<t17>, got {:?}", parts[5]))?;
                    let t: f32 = body
                        .parse()
                        .map_err(|_| format!("invalid tau17 {body:?}"))?;
                    if !t.is_finite() {
                        return Err("tau17 must be finite".into());
                    }
                    t
                } else {
                    TAU_P3[1]
                };
                return Ok(Self::AttnHeads {
                    mode: WspAttnMode::Triggered {
                        ema_decay,
                        ema_thresh,
                        tau17,
                        pass3_only: parts[0] == "heads_trig_p3",
                    },
                    entries,
                });
            }
            _ => {}
        }

        if !(2..=3).contains(&parts.len()) {
            return Err(format!(
                "invalid WSP spec {trimmed:?}; expected off, FFN mode, or heads_* mode"
            )
            .into());
        }
        let (mode_name, orth) = if let Some(rest) = parts[0].strip_prefix("orth_") {
            (rest, true)
        } else {
            (parts[0], false)
        };
        let kind = match mode_name {
            "static" => WspKind::Static,
            "decode" => WspKind::DecodeLinear,
            "rect_all" => WspKind::RectAll,
            "rect_p3" => WspKind::RectPass3,
            _ => {
                return Err(format!(
                    "unknown WSP mode {mode_name:?}; expected static, decode, rect_all, rect_p3, head_ablate, or heads_*"
                )
                .into())
            }
        };
        let alpha: f32 = parts[1]
            .parse()
            .map_err(|_| format!("invalid WSP alpha {:?}", parts[1]))?;
        if !alpha.is_finite() {
            return Err("WSP alpha must be finite".into());
        }
        let tau_override = if parts.len() == 3 {
            let body = parts[2]
                .strip_prefix("tau=")
                .ok_or_else(|| format!("expected tau=<t16>,<t17>, got {:?}", parts[2]))?;
            let (a, b) = body
                .split_once(',')
                .ok_or_else(|| format!("expected two comma-separated taus in {:?}", parts[2]))?;
            let t16: f32 = a.parse().map_err(|_| format!("invalid tau16 {a:?}"))?;
            let t17: f32 = b.parse().map_err(|_| format!("invalid tau17 {b:?}"))?;
            if !t16.is_finite() || !t17.is_finite() {
                return Err("WSP tau overrides must be finite".into());
            }
            Some([t16, t17])
        } else {
            None
        };
        Ok(Self::Active {
            kind,
            alpha,
            orth,
            tau_override,
        })
    }

    pub(super) fn visit_params(
        &self,
        layer: usize,
        slot: usize,
        generation: bool,
    ) -> Option<WspVisit> {
        match self {
            Self::Off => None,
            Self::Active {
                kind,
                alpha,
                orth,
                tau_override,
            } => {
                let layer_idx = match layer {
                    16 => 0,
                    17 => 1,
                    _ => return None,
                };
                let eligible = match kind {
                    WspKind::Static => true,
                    WspKind::DecodeLinear | WspKind::RectAll => generation,
                    WspKind::RectPass3 => generation && (slot == 46 || slot == 47),
                };
                if !eligible {
                    return None;
                }
                let (rectified, default_taus) = match kind {
                    WspKind::Static | WspKind::DecodeLinear => (false, [0.0, 0.0]),
                    WspKind::RectAll => (true, TAU_ALL),
                    WspKind::RectPass3 => (true, TAU_P3),
                };
                let tau = tau_override.unwrap_or(default_taus)[layer_idx];
                Some(WspVisit {
                    layer_idx,
                    rectified,
                    alpha: *alpha,
                    tau,
                    orth: *orth,
                    ema_only_decay: None,
                })
            }
            Self::AttnHeads {
                mode:
                    WspAttnMode::Triggered {
                        ema_decay, tau17, ..
                    },
                ..
            } => {
                if generation && layer == 17 && slot == 47 {
                    Some(WspVisit {
                        layer_idx: 1,
                        rectified: true,
                        alpha: 1.0,
                        tau: *tau17,
                        orth: false,
                        ema_only_decay: Some(*ema_decay),
                    })
                } else {
                    None
                }
            }
            Self::AttnHeads { .. } => None,
        }
    }

    pub(super) fn attn_visit_params(
        &self,
        layer: usize,
        slot: usize,
        generation: bool,
    ) -> Option<WspAttnVisit> {
        let Self::AttnHeads { mode, .. } = self else {
            return None;
        };
        match *mode {
            WspAttnMode::Static => Some(WspAttnVisit {
                layer,
                use_ema_gate: false,
                ema_thresh: 0.0,
            }),
            WspAttnMode::Decode => generation.then_some(WspAttnVisit {
                layer,
                use_ema_gate: false,
                ema_thresh: 0.0,
            }),
            WspAttnMode::Pass3 => (generation && slot >= 36).then_some(WspAttnVisit {
                layer,
                use_ema_gate: false,
                ema_thresh: 0.0,
            }),
            WspAttnMode::Triggered {
                ema_thresh,
                pass3_only,
                ..
            } => (generation && (!pass3_only || slot >= 36)).then_some(WspAttnVisit {
                layer,
                use_ema_gate: true,
                ema_thresh,
            }),
        }
    }

    fn build_head_scales(&self) -> ([f32; NL * NH], [bool; NL]) {
        let mut scales = [1.0f32; NL * NH];
        let mut active_layers = [false; NL];
        if let Self::AttnHeads { entries, .. } = self {
            for &(l, h, s) in entries {
                let li = l as usize;
                let hi = h as usize;
                scales[li * NH + hi] = s;
                if s != 1.0 {
                    active_layers[li] = true;
                }
            }
        }
        (scales, active_layers)
    }
}

/// Exact CPU reference for unit testing `k_wsp_sparse_amp` + `k_wsp_sparse_sub`.
#[cfg(test)]
pub(super) fn host_sparse_amp(
    layer_idx: usize,
    routes_ids: &[f32; TOPK],
    routes_weights: &[f32; TOPK],
    act_tok: &[f32],
    rectified: bool,
    alpha: f32,
    tau: f32,
) -> (f32, f32) {
    assert_eq!(act_tok.len(), TOPK * FF);
    let mut partial = [0.0f32; WSP_K];
    for j in 0..WSP_K {
        let exp_j = EXPERTS[layer_idx][j];
        let ch_j = CHANNELS[layer_idx][j] as usize;
        let mut val = 0.0f32;
        for k in 0..TOPK {
            let r_id = routes_ids[k];
            if r_id >= 0.0 && r_id < 128.0 && (r_id as u32) == exp_j {
                val = COEFFS[layer_idx][j] * act_tok[k * FF + ch_j] * routes_weights[k];
            }
        }
        partial[j] = val;
    }
    let mut s = 32usize;
    while s > 0 {
        for j in 0..s {
            partial[j] += partial[j + s];
        }
        s >>= 1;
    }
    let s_t = partial[0];
    let eff = if rectified {
        (s_t - tau).max(0.0)
    } else {
        s_t
    };
    let amp = if eff.is_finite() { alpha * eff } else { 0.0 };
    (s_t, amp)
}

pub(super) struct WspState {
    config: WspConfig,
    amp_fn: Function,
    sub_fn: Function,
    ema_fn: Function,
    attn_scale_fn: Function,
    experts: [Buffer<u32>; 2],
    channels: [Buffer<u32>; 2],
    coeffs: [Buffer<f32>; 2],
    axis_u: [Buffer<f32>; 2],
    orth_v: [Buffer<f32>; 2],
    amp_buf: Buffer<f32>,
    stats_counts: Buffer<u32>,
    stats_amps: Buffer<f32>,
    head_scales: Buffer<f32>,
    layer_has_scales: [bool; NL],
    ema_buf: Buffer<f32>,
    attn_triggers: Buffer<u32>,
}

impl WspState {
    pub fn new(stream: &Arc<Stream>, config: WspConfig) -> Result<Self> {
        const _: () = assert!(WSP_WIDTH == E);
        const _: () = assert!(NH == 24 && HD == 128);
        let ctx = stream.context();
        let module = crate::gpu::driver::load_module(
            &ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/wsp_sparse.module")),
        )?;
        let (scales_host, layer_has_scales) = config.build_head_scales();
        Ok(Self {
            config,
            amp_fn: module.load_function("k_wsp_sparse_amp")?,
            sub_fn: module.load_function("k_wsp_sparse_sub")?,
            ema_fn: module.load_function("k_wsp_ema_update")?,
            attn_scale_fn: module.load_function("k_wsp_attn_scale")?,
            experts: [
                stream.clone_htod(&EXPERTS[0])?,
                stream.clone_htod(&EXPERTS[1])?,
            ],
            channels: [
                stream.clone_htod(&CHANNELS[0])?,
                stream.clone_htod(&CHANNELS[1])?,
            ],
            coeffs: [
                stream.clone_htod(&COEFFS[0])?,
                stream.clone_htod(&COEFFS[1])?,
            ],
            axis_u: [
                stream.clone_htod(&AXIS_U[0])?,
                stream.clone_htod(&AXIS_U[1])?,
            ],
            orth_v: [
                stream.clone_htod(&ORTH_V[0])?,
                stream.clone_htod(&ORTH_V[1])?,
            ],
            amp_buf: stream.alloc_zeros(MAX_AMP_TOKENS)?,
            stats_counts: stream.alloc_zeros(4)?,
            stats_amps: stream.alloc_zeros(2)?,
            head_scales: stream.clone_htod(&scales_host)?,
            layer_has_scales,
            ema_buf: stream.alloc_zeros(1)?,
            attn_triggers: stream.alloc_zeros(1)?,
        })
    }

    pub fn config(&self) -> &WspConfig {
        &self.config
    }

    #[allow(dead_code)]
    pub fn set_config(&mut self, stream: &Arc<Stream>, config: WspConfig) -> Result<()> {
        let (scales_host, layer_has_scales) = config.build_head_scales();
        stream.memcpy_htod(&scales_host, &mut self.head_scales)?;
        self.layer_has_scales = layer_has_scales;
        self.config = config;
        Ok(())
    }

    #[allow(dead_code)]
    pub fn reset_stats(&mut self, stream: &Arc<Stream>) -> Result<()> {
        stream.memset_zeros(&mut self.stats_counts)?;
        stream.memset_zeros(&mut self.stats_amps)?;
        stream.memset_zeros(&mut self.ema_buf)?;
        stream.memset_zeros(&mut self.attn_triggers)?;
        Ok(())
    }

    #[allow(dead_code)]
    pub fn read_stats(&self, stream: &Arc<Stream>) -> Result<WspStats> {
        let mut counts = [0u32; 4];
        let mut amps = [0.0f32; 2];
        let mut attn_trig = [0u32; 1];
        let mut ema = [0.0f32; 1];
        stream.memcpy_dtoh(&self.stats_counts, &mut counts)?;
        stream.memcpy_dtoh(&self.stats_amps, &mut amps)?;
        stream.memcpy_dtoh(&self.attn_triggers, &mut attn_trig)?;
        stream.memcpy_dtoh(&self.ema_buf, &mut ema)?;
        Ok(WspStats {
            calls: [counts[0], counts[2]],
            triggers: [counts[1], counts[3]],
            amp_abs_sum: amps,
            attn_triggers: attn_trig[0],
            ema_final: ema[0],
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn apply(
        &mut self,
        stream: &Arc<Stream>,
        arena: &mut Buffer<f32>,
        act: &Buffer<f32>,
        first: u32,
        post_rows: u32,
        routes_off: u32,
        y_off: u32,
        stride: i32,
        visit: WspVisit,
    ) -> Result<()> {
        if post_rows == 0 {
            return Ok(());
        }
        if (post_rows as usize) > MAX_AMP_TOKENS {
            return Err(format!("WSP post_rows {post_rows} exceeds {MAX_AMP_TOKENS}").into());
        }
        let li = visit.layer_idx;
        let li_u32 = li as u32;
        let rectified_u32 = u32::from(visit.rectified);
        unsafe {
            stream
                .launch_builder(&self.amp_fn)
                .arg(&*arena)
                .arg(act)
                .arg(&self.experts[li])
                .arg(&self.channels[li])
                .arg(&self.coeffs[li])
                .arg(&mut self.amp_buf)
                .arg(&mut self.stats_counts)
                .arg(&mut self.stats_amps)
                .arg(&first)
                .arg(&routes_off)
                .arg(&stride)
                .arg(&li_u32)
                .arg(&rectified_u32)
                .arg(&visit.alpha)
                .arg(&visit.tau)
                .launch(LaunchConfig {
                    grid_dim: (post_rows, 1, 1),
                    block_dim: (WSP_K as u32, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            if let Some(decay) = visit.ema_only_decay {
                stream
                    .launch_builder(&self.ema_fn)
                    .arg(&self.amp_buf)
                    .arg(&mut self.ema_buf)
                    .arg(&decay)
                    .launch(LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (32, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            } else {
                let dir = if visit.orth {
                    &self.orth_v[li]
                } else {
                    &self.axis_u[li]
                };
                stream
                    .launch_builder(&self.sub_fn)
                    .arg(arena)
                    .arg(&self.amp_buf)
                    .arg(dir)
                    .arg(&first)
                    .arg(&y_off)
                    .arg(&stride)
                    .launch(LaunchConfig {
                        grid_dim: ((E / 128) as u32, post_rows, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn apply_attn_heads(
        &mut self,
        stream: &Arc<Stream>,
        arena: &mut Buffer<f32>,
        layer: usize,
        slot: usize,
        generation: bool,
        base_off: u32,
        row_stride: u32,
        tokens: u32,
    ) -> Result<()> {
        if tokens == 0 || !self.layer_has_scales[layer] {
            return Ok(());
        }
        let Some(av) = self.config.attn_visit_params(layer, slot, generation) else {
            return Ok(());
        };
        let layer_u32 = av.layer as u32;
        let use_ema_u32 = u32::from(av.use_ema_gate);
        unsafe {
            stream
                .launch_builder(&self.attn_scale_fn)
                .arg(arena)
                .arg(&self.head_scales)
                .arg(&self.ema_buf)
                .arg(&mut self.attn_triggers)
                .arg(&layer_u32)
                .arg(&base_off)
                .arg(&row_stride)
                .arg(&use_ema_u32)
                .arg(&av.ema_thresh)
                .launch(LaunchConfig {
                    grid_dim: (NH as u32, tokens, 1),
                    block_dim: (HD as u32, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_wsp_specs_and_enforces_visit_gating() {
        assert_eq!(WspConfig::parse("").unwrap(), WspConfig::Off);
        assert_eq!(WspConfig::parse("off").unwrap(), WspConfig::Off);

        let s6 = WspConfig::parse("static:6.0").unwrap();
        assert!(s6.visit_params(15, 15, true).is_none());
        assert!(s6.visit_params(18, 18, true).is_none());
        assert!(s6.visit_params(16, 16, false).is_some());
        assert!(s6.visit_params(16, 34, false).is_some());
        assert!(s6.visit_params(17, 47, true).is_some());

        let r_all = WspConfig::parse("rect_all:6.0").unwrap();
        assert!(r_all.visit_params(16, 16, false).is_none());
        assert!(r_all.visit_params(16, 46, false).is_none());
        let vp16 = r_all.visit_params(16, 16, true).unwrap();
        assert!(vp16.rectified && !vp16.orth && (vp16.tau - TAU_ALL[0]).abs() < 1e-6);

        let r_p3 = WspConfig::parse("orth_rect_p3:6.0").unwrap();
        assert!(r_p3.visit_params(16, 16, true).is_none());
        assert!(r_p3.visit_params(16, 34, true).is_none());
        assert!(r_p3.visit_params(17, 35, true).is_none());
        assert!(r_p3.visit_params(16, 46, false).is_none());
        let vp46 = r_p3.visit_params(16, 46, true).unwrap();
        let vp47 = r_p3.visit_params(17, 47, true).unwrap();
        assert!(vp46.orth && vp46.rectified && (vp46.tau - TAU_P3[0]).abs() < 1e-6);
        assert!(vp47.orth && vp47.rectified && (vp47.tau - TAU_P3[1]).abs() < 1e-6);

        let ha = WspConfig::parse("head_ablate:12:7").unwrap();
        assert!(ha.visit_params(17, 47, true).is_none());
        assert!(ha.attn_visit_params(12, 12, false).is_none());
        assert!(ha.attn_visit_params(12, 12, true).is_some());

        let hs = WspConfig::parse("heads_static:0.25:12.7,15.3").unwrap();
        assert!(hs.attn_visit_params(12, 12, false).is_some());
        assert!(hs.attn_visit_params(15, 33, true).is_some());
        let (scales, active) = hs.build_head_scales();
        assert!(active[12] && active[15] && !active[0]);
        assert!((scales[12 * NH + 7] - 0.25).abs() < 1e-6);
        assert!((scales[12 * NH + 6] - 1.0).abs() < 1e-6);

        let ht = WspConfig::parse("heads_trig:0.0:0.8:2.0:12.7,15.3").unwrap();
        assert!(ht.visit_params(16, 46, true).is_none());
        let vp = ht.visit_params(17, 47, true).unwrap();
        assert_eq!(vp.ema_only_decay, Some(0.8));
        assert!(ht.attn_visit_params(12, 12, false).is_none());
        let av = ht.attn_visit_params(12, 12, true).unwrap();
        assert!(av.use_ema_gate && (av.ema_thresh - 2.0).abs() < 1e-6);
    }

    #[test]
    fn frozen_tables_are_unit_norm_orthogonal_and_rectifier_is_exact_zero_below_tau() {
        for li in 0..2 {
            let unorm: f64 = AXIS_U[li].iter().map(|&x| f64::from(x) * f64::from(x)).sum();
            let vnorm: f64 = ORTH_V[li].iter().map(|&x| f64::from(x) * f64::from(x)).sum();
            let dot: f64 = AXIS_U[li]
                .iter()
                .zip(&ORTH_V[li])
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            assert!((unorm.sqrt() - 1.0).abs() < 1e-5);
            assert!((vnorm.sqrt() - 1.0).abs() < 1e-5);
            assert!(dot.abs() < 1e-6);
            for j in 0..WSP_K {
                assert!((EXPERTS[li][j] as usize) < 128);
                assert!((CHANNELS[li][j] as usize) < FF);
            }
        }
        let routes_ids = [EXPERTS[1][0] as f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let routes_w = [0.25, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.15];
        let mut act = vec![0.0f32; TOPK * FF];
        act[CHANNELS[1][0] as usize] = 0.5 / COEFFS[1][0];
        let (s_t, amp_below) =
            host_sparse_amp(1, &routes_ids, &routes_w, &act, true, 6.0, TAU_P3[1]);
        assert!((s_t - 0.125).abs() < 1e-6);
        assert_eq!(amp_below.to_bits(), 0.0f32.to_bits());
    }
}
