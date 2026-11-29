//! Backend-neutral runtime model implant & patch specification, compatibility
//! validation, manifest parsing, and cache-identity hashing.
//!
//! Unifies all five runtime modification families (`loopcd`, `loop-escape` /
//! WSP attention-head damping & sparse MoE detectors/writers, compiled `policy`
//! state-machine circuits, `multistream` `.imsa` adapters, and `persona` LoRA
//! blends) under one composable runtime `PatchPlan` applied to unmodified GGUFs.

pub mod manifest;
pub mod persona;
pub mod presets;
pub mod tables;

use crate::gguf::{Gguf, Value, T_Q4_K, T_Q5_K, T_Q6_K};
use smol_str::SmolStr;
use std::collections::BTreeMap;
use std::fmt;

/// Canonical runtime hook sites in the looped-core forward pass.
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HookSite {
    Embed = 1 << 0,
    PreVisit = 1 << 1,
    PostAttnProj = 1 << 2,
    /// Right after attention combine / gate (`ar.attn_g`), before `wo` projection.
    /// Executes outside `DecodeGraph` so decode-graph replay stays intact.
    PreAttnOutProj = 1 << 3,
    /// After `wo` projection, before `k_attn_post_chunk`.
    PostAttnOutProj = 1 << 4,
    /// Right after routed MoE expert activations / down projection, before post-conv.
    PostMoeExperts = 1 << 5,
    PostVisit = 1 << 6,
    /// Pre-unembed residual (compiled policy state-machine steering & verification).
    PreOutputHead = 1 << 7,
    Unembed = 1 << 8,
}

/// Bitmask of subscribed [`HookSite`]s for zero-overhead fast-path skipping.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HookMask(pub u16);

impl HookMask {
    pub const EMPTY: Self = Self(0);

    pub const fn with(self, site: HookSite) -> Self {
        Self(self.0 | site as u16)
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn contains(self, site: HookSite) -> bool {
        (self.0 & site as u16) != 0
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// Structural fingerprint extracted from a loaded GGUF for compatibility checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelFingerprint {
    pub arch: String,
    pub n_phys: usize,
    pub n_slot: usize,
    pub embed_dim: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub ff_dim: usize,
    pub output_weight_ty: Option<u32>,
    pub expert_weight_ty: Option<u32>,
}

impl ModelFingerprint {
    pub fn from_gguf(g: &Gguf) -> Self {
        let arch = match g.kv.get("general.architecture") {
            Some(Value::S(s)) => s.to_string(),
            _ => String::new(),
        };
        let get_u = |suffix: &str| -> usize {
            let key = format!("{arch}.{suffix}");
            match g.kv.get(key.as_str()) {
                Some(Value::U(v)) => *v as usize,
                Some(Value::I(v)) if *v >= 0 => *v as usize,
                Some(Value::AI(v)) if !v.is_empty() && v.iter().all(|&x| x == v[0] && x >= 0) => {
                    v[0] as usize
                }
                _ => 0,
            }
        };
        let n_phys = get_u("block_count");
        let n_head = get_u("attention.head_count");
        let n_kv_head = get_u("attention.head_count_kv");
        let embed_dim = get_u("embedding_length");
        let head_dim = get_u("attention.key_length");
        let n_experts = get_u("expert_count");
        let top_k = get_u("expert_used_count");
        let ff_dim = get_u("expert_feed_forward_length");
        let loop_start = get_u("loop.start");
        let loop_end = get_u("loop.end");
        let loop_count = get_u("loop.count");
        let n_slot = if loop_count > 1 && loop_end > loop_start && loop_end <= n_phys {
            n_phys + (loop_count - 1) * (loop_end - loop_start)
        } else {
            n_phys
        };
        let output_weight_ty = g.opt("output.weight").map(|t| t.ty);
        let expert_weight_ty = g.opt("blk.0.ffn_down_exps.weight").map(|t| t.ty);
        Self {
            arch,
            n_phys,
            n_slot,
            embed_dim,
            n_head,
            n_kv_head,
            head_dim,
            n_experts,
            top_k,
            ff_dim,
            output_weight_ty,
            expert_weight_ty,
        }
    }

    /// Standard Inkling 2 Mini fingerprint (useful for unit tests and preset validation).
    pub fn inkling2_mini(output_weight_ty: u32, expert_weight_ty: u32) -> Self {
        Self {
            arch: "inkling2_loop".to_string(),
            n_phys: 24,
            n_slot: 48,
            embed_dim: 2304,
            n_head: 24,
            n_kv_head: 8,
            head_dim: 128,
            n_experts: 128,
            top_k: 8,
            ff_dim: 1152,
            output_weight_ty: Some(output_weight_ty),
            expert_weight_ty: Some(expert_weight_ty),
        }
    }
}

/// Action taken when a patch bundle is incompatible with the loaded GGUF.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OnIncompatible {
    #[default]
    Error,
    Skip,
}

/// Declarative compatibility constraints checked against [`ModelFingerprint`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompatRequirement {
    pub arch_prefix: Option<String>,
    pub n_phys: Option<usize>,
    pub n_slot: Option<usize>,
    pub embed_dim: Option<usize>,
    pub n_head: Option<usize>,
    pub head_dim: Option<usize>,
    pub n_experts: Option<usize>,
    pub top_k: Option<usize>,
    pub ff_dim: Option<usize>,
    pub output_weight_tys: Option<Vec<u32>>,
}

impl CompatRequirement {
    pub fn check(&self, fp: &ModelFingerprint) -> Result<(), String> {
        if let Some(prefix) = &self.arch_prefix {
            if !fp.arch.starts_with(prefix) {
                return Err(format!(
                    "architecture {:?} does not match required prefix {prefix:?}",
                    fp.arch
                ));
            }
        }
        let eq = |name: &str, req: Option<usize>, got: usize| -> Result<(), String> {
            if let Some(r) = req {
                if r != got {
                    return Err(format!("{name} mismatch: requires {r}, model has {got}"));
                }
            }
            Ok(())
        };
        eq("n_phys", self.n_phys, fp.n_phys)?;
        eq("n_slot", self.n_slot, fp.n_slot)?;
        eq("embed_dim", self.embed_dim, fp.embed_dim)?;
        eq("n_head", self.n_head, fp.n_head)?;
        eq("head_dim", self.head_dim, fp.head_dim)?;
        eq("n_experts", self.n_experts, fp.n_experts)?;
        eq("top_k", self.top_k, fp.top_k)?;
        eq("ff_dim", self.ff_dim, fp.ff_dim)?;
        if let Some(tys) = &self.output_weight_tys {
            match fp.output_weight_ty {
                Some(t) if tys.contains(&t) => {}
                other => {
                    return Err(format!(
                        "output.weight quant type {other:?} not in supported set {tys:?}"
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn policy_head_compat() -> Self {
        Self {
            embed_dim: Some(2304),
            output_weight_tys: Some(vec![T_Q4_K, T_Q5_K, T_Q6_K]),
            ..Self::default()
        }
    }
}

/// Which layer visits a hook fires on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisitFilter {
    /// Both prefill and decode, all passes.
    All,
    /// Decode (`generation == true`) only, all passes.
    Decode,
    /// Decode Pass 3 only (`generation == true && slot >= 36`).
    DecodePass3,
    /// Decode on a single exact execution slot (e.g. `slot == 47`).
    DecodeSlot(usize),
}

impl VisitFilter {
    pub fn matches(self, slot: usize, generation: bool) -> bool {
        match self {
            Self::All => true,
            Self::Decode => generation,
            Self::DecodePass3 => generation && slot >= 36,
            Self::DecodeSlot(s) => generation && slot == s,
        }
    }
}

/// Reference to a named `SignalBus` scalar gate (`signal > gt`).
#[derive(Clone, Debug, PartialEq)]
pub struct SignalGate {
    pub signal: String,
    pub gt: f32,
}

/// Component ablation mask for Dual-Persona LoRAs (shared across Metal and ROCm/CUDA).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PersonaPartMask {
    #[default]
    All,
    Mlp,
    Attention,
}

impl std::str::FromStr for PersonaPartMask {
    type Err = std::convert::Infallible;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(match s.trim().to_ascii_lowercase().as_str() {
            "mlp" => Self::Mlp,
            "attention" | "attn" => Self::Attention,
            _ => Self::All,
        })
    }
}

impl PersonaPartMask {

    pub fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Mlp => "mlp",
            Self::Attention => "attention",
        }
    }

    pub fn from_param(v: f32) -> Result<Self, String> {
        match v.round() as i32 {
            0 => Ok(Self::All),
            1 => Ok(Self::Mlp),
            2 => Ok(Self::Attention),
            other => Err(format!("invalid persona parts code {other} (expected 0=all, 1=mlp, 2=attn)")),
        }
    }
}

/// Declarative runtime patch primitives unified across all five implant families.
#[derive(Clone, Debug, PartialEq)]
pub enum PatchSpec {
    /// Pass-boundary LoopCD hidden residual guidance (`PreVisit` / `PostVisit`).
    LoopCd { alpha: f32 },
    /// Sparse MoE expert-channel loop detector updating a named `SignalBus` EMA slot.
    SparseMoeSensor {
        name: String,
        layer: usize,
        slot: usize,
        tau: f32,
        decay: f32,
        out_signal: String,
    },
    /// Sparse MoE expert-channel rank-1 residual writer (FFN WSP V2).
    SparseMoeWriter {
        name: String,
        visits: VisitFilter,
        alpha: f32,
        rectified: bool,
        orth: bool,
        tau_override: Option<[f32; 2]>,
    },
    /// Attention-head scaling on `ar.attn_g` (`PreAttnOutProj`), static or `SignalBus`-gated.
    AttnHeadScale {
        name: String,
        visits: VisitFilter,
        scale: f32,
        gate: Option<SignalGate>,
        /// `(layer, head)` pairs to scale by `scale`; all unlisted heads stay `1.0`.
        heads: Vec<(u8, u8)>,
    },
    /// Compiled ReLU state-machine policy circuit (`PreOutputHead`).
    PolicyCircuit { name: String, path: String },
    /// Multistream `.imsa` adapter (`Embed`, `PostAttnProj`, `PostAttnOutProj`, `Unembed`).
    MultistreamImsa { name: String, path: String },
    /// Dual-Persona blendable LoRA (`PostAttnProj`, `PostAttnOutProj`, `PostMoeExperts`).
    PersonaBlend {
        name: String,
        eris_path: String,
        ziz_path: String,
        mix: f32,
        strength: f32,
        parts: PersonaPartMask,
    },
}

impl PatchSpec {
    pub fn name(&self) -> &str {
        match self {
            Self::LoopCd { .. } => "loopcd",
            Self::SparseMoeSensor { name, .. }
            | Self::SparseMoeWriter { name, .. }
            | Self::AttnHeadScale { name, .. }
            | Self::PolicyCircuit { name, .. }
            | Self::MultistreamImsa { name, .. }
            | Self::PersonaBlend { name, .. } => name,
        }
    }

    pub fn hook_mask(&self) -> HookMask {
        match self {
            Self::LoopCd { .. } => HookMask::EMPTY
                .with(HookSite::PreVisit)
                .with(HookSite::PostVisit),
            Self::SparseMoeSensor { .. } | Self::SparseMoeWriter { .. } => {
                HookMask::EMPTY.with(HookSite::PostMoeExperts)
            }
            Self::AttnHeadScale { .. } => HookMask::EMPTY.with(HookSite::PreAttnOutProj),
            Self::PolicyCircuit { .. } => HookMask::EMPTY.with(HookSite::PreOutputHead),
            Self::MultistreamImsa { .. } => HookMask::EMPTY
                .with(HookSite::Embed)
                .with(HookSite::PostAttnProj)
                .with(HookSite::PostAttnOutProj)
                .with(HookSite::Unembed),
            Self::PersonaBlend { parts, .. } => {
                let mut m = HookMask::EMPTY;
                if matches!(parts, PersonaPartMask::All | PersonaPartMask::Attention) {
                    m = m
                        .with(HookSite::PostAttnProj)
                        .with(HookSite::PostAttnOutProj);
                }
                if matches!(parts, PersonaPartMask::All | PersonaPartMask::Mlp) {
                    m = m.with(HookSite::PostMoeExperts);
                }
                m
            }
        }
    }
}

/// A named, compatibility-guarded bundle of composable [`PatchSpec`] primitives.
#[derive(Clone, Debug, PartialEq)]
pub struct PatchBundle {
    pub name: String,
    pub on_incompatible: OnIncompatible,
    pub compat: CompatRequirement,
    pub patches: Vec<PatchSpec>,
}

/// Result of resolving a list of requested [`PatchBundle`]s against a live model.
#[derive(Clone, Debug, Default)]
pub struct PatchPlan {
    pub active: Vec<PatchBundle>,
    pub skipped: Vec<(String, String)>,
}

impl PatchPlan {
    pub fn resolve(
        bundles: Vec<PatchBundle>,
        fp: &ModelFingerprint,
    ) -> Result<Self, String> {
        let mut active = Vec::new();
        let mut skipped = Vec::new();
        for bundle in bundles {
            match bundle.compat.check(fp) {
                Ok(()) => active.push(bundle),
                Err(reason) => match bundle.on_incompatible {
                    OnIncompatible::Skip => skipped.push((bundle.name, reason)),
                    OnIncompatible::Error => {
                        return Err(format!(
                            "patch {:?} incompatible with loaded model: {reason}",
                            bundle.name
                        ));
                    }
                },
            }
        }
        Ok(Self { active, skipped })
    }

    pub fn patches(&self) -> impl Iterator<Item = &PatchSpec> {
        self.active.iter().flat_map(|b| b.patches.iter())
    }

    pub fn hook_mask(&self) -> HookMask {
        self.patches()
            .fold(HookMask::EMPTY, |acc, p| acc.union(p.hook_mask()))
    }

    pub fn is_empty(&self) -> bool {
        self.active.iter().all(|b| b.patches.is_empty())
    }

    /// Stable FNV-1a 64-bit cache identity over active bundles and live parameters.
    /// Returns `0` when no active patches are attached (bit-exact base model).
    pub fn cache_key(&self) -> u64 {
        if self.is_empty() {
            return 0;
        }
        fn mix_bytes(h: &mut u64, bytes: &[u8]) {
            for &b in bytes {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x100000001b3);
            }
        }
        fn mix_f32(h: &mut u64, v: f32) {
            let norm = if v == 0.0 { 0.0f32 } else { v };
            mix_bytes(h, &norm.to_bits().to_le_bytes());
        }
        let mut h: u64 = 0xcbf29ce484222325;
        for bundle in &self.active {
            mix_bytes(&mut h, b"B:");
            mix_bytes(&mut h, bundle.name.as_bytes());
            for p in &bundle.patches {
                mix_bytes(&mut h, b"|P:");
                mix_bytes(&mut h, p.name().as_bytes());
                match p {
                    PatchSpec::LoopCd { alpha } => {
                        mix_bytes(&mut h, b"loopcd");
                        mix_f32(&mut h, *alpha);
                    }
                    PatchSpec::SparseMoeSensor {
                        layer,
                        slot,
                        tau,
                        decay,
                        out_signal,
                        ..
                    } => {
                        mix_bytes(&mut h, b"sensor");
                        mix_bytes(&mut h, &(*layer as u64).to_le_bytes());
                        mix_bytes(&mut h, &(*slot as u64).to_le_bytes());
                        mix_f32(&mut h, *tau);
                        mix_f32(&mut h, *decay);
                        mix_bytes(&mut h, out_signal.as_bytes());
                    }
                    PatchSpec::SparseMoeWriter {
                        visits,
                        alpha,
                        rectified,
                        orth,
                        tau_override,
                        ..
                    } => {
                        mix_bytes(&mut h, b"writer");
                        mix_bytes(&mut h, format!("{visits:?}").as_bytes());
                        mix_f32(&mut h, *alpha);
                        mix_bytes(&mut h, &[u8::from(*rectified), u8::from(*orth)]);
                        if let Some([t0, t1]) = tau_override {
                            mix_f32(&mut h, *t0);
                            mix_f32(&mut h, *t1);
                        }
                    }
                    PatchSpec::AttnHeadScale {
                        visits,
                        scale,
                        gate,
                        heads,
                        ..
                    } => {
                        mix_bytes(&mut h, b"heads");
                        mix_bytes(&mut h, format!("{visits:?}").as_bytes());
                        mix_f32(&mut h, *scale);
                        if let Some(g) = gate {
                            mix_bytes(&mut h, g.signal.as_bytes());
                            mix_f32(&mut h, g.gt);
                        }
                        for &(l, hd) in heads {
                            mix_bytes(&mut h, &[l, hd]);
                        }
                    }
                    PatchSpec::PolicyCircuit { path, .. } => {
                        mix_bytes(&mut h, b"policy");
                        mix_bytes(&mut h, path.as_bytes());
                    }
                    PatchSpec::MultistreamImsa { path, .. } => {
                        mix_bytes(&mut h, b"imsa");
                        mix_bytes(&mut h, path.as_bytes());
                    }
                    PatchSpec::PersonaBlend {
                        eris_path,
                        ziz_path,
                        mix,
                        strength,
                        parts,
                        ..
                    } => {
                        mix_bytes(&mut h, b"persona");
                        mix_bytes(&mut h, eris_path.as_bytes());
                        mix_bytes(&mut h, b",");
                        mix_bytes(&mut h, ziz_path.as_bytes());
                        mix_f32(&mut h, *mix);
                        mix_f32(&mut h, *strength);
                        mix_bytes(&mut h, &[*parts as u8]);
                    }
                }
            }
        }
        if h == 0 {
            1
        } else {
            h
        }
    }

    pub fn summary(&self) -> String {
        if self.active.is_empty() {
            return "none".to_string();
        }
        self.active
            .iter()
            .map(|b| b.name.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// Resolve CLI `--patch` / `--no-patch` flags + legacy `INK_WSP_SPEC` + default-on
    /// presets consistently across all backends (ROCm, CUDA, Metal).
    pub fn resolve_for_cli(
        cmd: &str,
        raw_patches: &[String],
        no_patch: bool,
        fp: &ModelFingerprint,
    ) -> Result<Self, String> {
        let mut requested = raw_patches.to_vec();
        if let Ok(env_wsp) = std::env::var("INK_WSP_SPEC") {
            let trimmed = env_wsp.trim();
            if !trimmed.is_empty() && requested.is_empty() && !no_patch {
                requested.push(trimmed.to_string());
            }
        }
        let bundles = presets::default_bundles(cmd, &requested, no_patch)?;
        Self::resolve(bundles, fp)
    }

    /// Hot-update a live numeric parameter on matching patches without reloading the model.
    /// Returns `Ok(true)` if any patch matched and was updated, `Ok(false)` if no patch matched.
    pub fn set_param(&mut self, patch_name: &str, key: &str, value: f32) -> Result<bool, String> {
        if !value.is_finite() {
            return Err(format!("parameter {patch_name}.{key} must be finite"));
        }
        let mut updated = false;
        for bundle in &mut self.active {
            let bundle_match = bundle.name == patch_name;
            for p in &mut bundle.patches {
                if !bundle_match && p.name() != patch_name {
                    continue;
                }
                match (p, key) {
                    (PatchSpec::LoopCd { alpha }, "alpha") => {
                        *alpha = value;
                        updated = true;
                    }
                    (PatchSpec::SparseMoeSensor { tau, .. }, "tau") => {
                        *tau = value;
                        updated = true;
                    }
                    (PatchSpec::SparseMoeSensor { decay, .. }, "decay") => {
                        if !(0.0..=1.0).contains(&value) {
                            return Err(format!("decay {value} out of [0, 1]"));
                        }
                        *decay = value;
                        updated = true;
                    }
                    (PatchSpec::SparseMoeWriter { alpha, .. }, "alpha") => {
                        *alpha = value;
                        updated = true;
                    }
                    (PatchSpec::AttnHeadScale { scale, .. }, "scale") => {
                        *scale = value;
                        updated = true;
                    }
                    (PatchSpec::AttnHeadScale { gate: Some(g), .. }, "thresh" | "gt") => {
                        g.gt = value;
                        updated = true;
                    }
                    (PatchSpec::PersonaBlend { mix, .. }, "mix") => {
                        *mix = value.clamp(0.0, 1.0);
                        updated = true;
                    }
                    (PatchSpec::PersonaBlend { strength, .. }, "strength") => {
                        *strength = value.clamp(0.0, 3.0);
                        updated = true;
                    }
                    (PatchSpec::PersonaBlend { parts, .. }, "parts") => {
                        *parts = PersonaPartMask::from_param(value)?;
                        updated = true;
                    }
                    _ => {}
                }
            }
        }
        Ok(updated)
    }
}

/// Diagnostic trace returned after a turn whenever one or more implants fired.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FireTrace {
    pub signals: BTreeMap<SmolStr, f32>,
    pub sensor_triggers: BTreeMap<SmolStr, u32>,
    pub actuator_fires: BTreeMap<SmolStr, u32>,
    pub writer_triggers: [u32; 2],
}

impl FireTrace {
    pub fn any_fired(&self) -> bool {
        self.actuator_fires.values().any(|&n| n > 0)
            || self.writer_triggers.iter().any(|&n| n > 0)
    }
}

impl fmt::Display for FireTrace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut parts = Vec::new();
        for (name, &count) in &self.actuator_fires {
            if count > 0 {
                parts.push(format!("{name}={count} head-visits"));
            }
        }
        for (name, &count) in &self.sensor_triggers {
            if count > 0 {
                parts.push(format!("sensor:{name}={count} ticks"));
            }
        }
        if self.writer_triggers[0] > 0 || self.writer_triggers[1] > 0 {
            parts.push(format!(
                "ffn_writer=[L16:{}, L17:{}]",
                self.writer_triggers[0], self.writer_triggers[1]
            ));
        }
        for (sig, &val) in &self.signals {
            parts.push(format!("{sig}={val:.3}"));
        }
        write!(f, "{}", parts.join(", "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::T_Q6_K;

    #[test]
    fn compat_guard_accepts_compatible_and_respects_skip_vs_error() {
        let fp = ModelFingerprint::inkling2_mini(T_Q6_K, T_Q4_K);
        let le = presets::loop_escape_bundle(OnIncompatible::Skip);
        let plan = PatchPlan::resolve(vec![le.clone()], &fp).unwrap();
        assert_eq!(plan.active.len(), 1);
        assert!(plan.skipped.is_empty());
        assert!(plan.hook_mask().contains(HookSite::PreAttnOutProj));
        assert!(plan.hook_mask().contains(HookSite::PostMoeExperts));
        assert_ne!(plan.cache_key(), 0);

        let mut other = fp.clone();
        other.n_head = 32;
        let skipped = PatchPlan::resolve(vec![le], &other).unwrap();
        assert!(skipped.active.is_empty());
        assert_eq!(skipped.skipped.len(), 1);
        assert_eq!(skipped.cache_key(), 0);

        let strict = presets::loop_escape_bundle(OnIncompatible::Error);
        assert!(PatchPlan::resolve(vec![strict], &other).is_err());
    }

    #[test]
    fn policy_head_compat_supports_q4_q5_and_q6() {
        let req = CompatRequirement::policy_head_compat();
        for ty in [T_Q4_K, T_Q5_K, T_Q6_K] {
            let fp = ModelFingerprint::inkling2_mini(ty, T_Q4_K);
            assert!(req.check(&fp).is_ok(), "ty={ty} should be supported");
        }
        let fp_bad = ModelFingerprint::inkling2_mini(99, T_Q4_K);
        assert!(req.check(&fp_bad).is_err());
    }

    #[test]
    fn cache_key_changes_when_patch_parameters_change() {
        let fp = ModelFingerprint::inkling2_mini(T_Q6_K, T_Q4_K);
        let p1 = PatchPlan::resolve(
            vec![presets::loop_escape_bundle(OnIncompatible::Error)],
            &fp,
        )
        .unwrap();
        let p2 = PatchPlan::resolve(
            vec![presets::loop_escape_static_bundle(OnIncompatible::Error)],
            &fp,
        )
        .unwrap();
        assert_ne!(p1.cache_key(), p2.cache_key());
        assert_ne!(p1.cache_key(), 0);
    }

    #[test]
    fn fire_trace_formats_cleanly_when_implants_fire() {
        let mut t = FireTrace::default();
        assert!(!t.any_fired());
        t.actuator_fires.insert("loop-escape".into(), 910);
        t.signals.insert("loop.l17_ema".into(), 0.042);
        assert!(t.any_fired());
        let s = t.to_string();
        assert!(s.contains("loop-escape=910 head-visits"));
        assert!(s.contains("loop.l17_ema=0.042"));
    }

    #[test]
    fn multi_family_composition_and_live_set_param_updates_cache_key() {
        let fp = ModelFingerprint::inkling2_mini(T_Q4_K, T_Q4_K);
        let specs = vec![
            "loopcd:0.30".to_string(),
            "loop-escape".to_string(),
            "policy:/tmp/rules.json".to_string(),
            "imsa:/tmp/ms.imsa".to_string(),
            "persona:/tmp/eris.ilora,/tmp/ziz.ilora:mix=0.25:strength=1.0:parts=all".to_string(),
        ];
        let mut plan = PatchPlan::resolve_for_cli("run", &specs, false, &fp).unwrap();
        assert_eq!(plan.active.len(), 5);
        assert!(plan.skipped.is_empty());

        let mask = plan.hook_mask();
        for site in [
            HookSite::Embed,
            HookSite::PreVisit,
            HookSite::PostAttnProj,
            HookSite::PreAttnOutProj,
            HookSite::PostAttnOutProj,
            HookSite::PostMoeExperts,
            HookSite::PostVisit,
            HookSite::PreOutputHead,
            HookSite::Unembed,
        ] {
            assert!(mask.contains(site), "missing hook site {site:?}");
        }

        let key0 = plan.cache_key();
        assert_ne!(key0, 0);

        assert!(plan.set_param("persona", "mix", 0.75).unwrap());
        let key1 = plan.cache_key();
        assert_ne!(key1, key0);

        assert!(plan.set_param("persona", "parts", 1.0).unwrap());
        let key2 = plan.cache_key();
        assert_ne!(key2, key1);

        assert!(plan.set_param("loop-escape", "thresh", 1.5).unwrap());
        let key3 = plan.cache_key();
        assert_ne!(key3, key2);

        assert!(plan.set_param("loopcd", "alpha", 0.45).unwrap());
        let key4 = plan.cache_key();
        assert_ne!(key4, key3);

        assert!(plan.set_param("persona", "mix", f32::NAN).is_err());
        assert!(!plan.set_param("nonexistent", "mix", 0.5).unwrap());
    }
}
