//! Built-in verified runtime implant presets and default selection policy.

use super::{
    CompatRequirement, OnIncompatible, PatchBundle, PatchSpec, SignalGate, VisitFilter,
};

/// Top-16 causal loop-induction attention heads discovered on the Discovery split
/// (disjoint from `copy-repeated` and productive arithmetic; experiment #331).
pub const TOP16_LOOP_HEADS: [(u8, u8); 16] = [
    (23, 12),
    (23, 4),
    (23, 9),
    (20, 4),
    (23, 13),
    (23, 19),
    (16, 6),
    (22, 23),
    (16, 8),
    (23, 1),
    (21, 1),
    (22, 16),
    (17, 17),
    (22, 8),
    (16, 15),
    (15, 20),
];

/// Frozen Pass-3 Layer-17 sparse loop detector threshold (`lam = 4.0`).
pub const LOOP_ESCAPE_TAU17: f32 = 15.274_164;
pub const LOOP_ESCAPE_DECAY: f32 = 0.90;
pub const LOOP_ESCAPE_EMA_THRESH: f32 = 1.0;
pub const LOOP_ESCAPE_SIGNAL: &str = "loop.l17_ema";

/// Structural compatibility guard for Inkling 2 Mini looped-core GGUFs
/// (works across quantizations including `IQ3_XXS` and `Q4_K_M`).
pub fn inkling2_loop_compat() -> CompatRequirement {
    CompatRequirement {
        arch_prefix: Some("inkling".to_string()),
        n_phys: Some(24),
        n_slot: Some(48),
        embed_dim: Some(2304),
        n_head: Some(24),
        head_dim: Some(128),
        n_experts: Some(128),
        top_k: Some(8),
        ff_dim: Some(1152),
        output_weight_tys: None,
    }
}

/// Default closed-loop `loop-escape` implant (experiment #331):
/// Pass-3 Layer-17 sparse MoE EMA sensor -> `SignalBus("loop.l17_ema")` ->
/// hard `0.0x` zeroing of the 16 causal loop-induction attention heads only while looping.
pub fn loop_escape_bundle(on_incompatible: OnIncompatible) -> PatchBundle {
    PatchBundle {
        name: "loop-escape".to_string(),
        on_incompatible,
        compat: inkling2_loop_compat(),
        patches: vec![
            PatchSpec::SparseMoeSensor {
                name: "loop-escape-l17-sensor".to_string(),
                layer: 17,
                slot: 47,
                tau: LOOP_ESCAPE_TAU17,
                decay: LOOP_ESCAPE_DECAY,
                out_signal: LOOP_ESCAPE_SIGNAL.to_string(),
            },
            PatchSpec::AttnHeadScale {
                name: "loop-escape".to_string(),
                visits: VisitFilter::Decode,
                scale: 0.0,
                gate: Some(SignalGate {
                    signal: LOOP_ESCAPE_SIGNAL.to_string(),
                    gt: LOOP_ESCAPE_EMA_THRESH,
                }),
                heads: TOP16_LOOP_HEADS.to_vec(),
            },
        ],
    }
}

/// Unconditional `0.25x` decode damping variant of `loop-escape` (Wave A).
pub fn loop_escape_static_bundle(on_incompatible: OnIncompatible) -> PatchBundle {
    PatchBundle {
        name: "loop-escape:static".to_string(),
        on_incompatible,
        compat: inkling2_loop_compat(),
        patches: vec![PatchSpec::AttnHeadScale {
            name: "loop-escape:static".to_string(),
            visits: VisitFilter::Decode,
            scale: 0.25,
            gate: None,
            heads: TOP16_LOOP_HEADS.to_vec(),
        }],
    }
}

/// Built-in LoopCD hidden residual-bank guidance bundle.
pub fn loopcd_bundle(alpha: f32, on_incompatible: OnIncompatible) -> PatchBundle {
    PatchBundle {
        name: "loopcd".to_string(),
        on_incompatible,
        compat: CompatRequirement {
            n_phys: Some(24),
            n_slot: Some(48),
            embed_dim: Some(2304),
            ..CompatRequirement::default()
        },
        patches: vec![PatchSpec::LoopCd { alpha }],
    }
}

/// Selects default runtime patch bundles for a CLI command.
///
/// Mirrors [`crate::guidance::select`]: `loop-escape` defaults ON with
/// [`OnIncompatible::Skip`] for interactive generation (`run`, `chat`, `serve`),
/// and stays OFF for exactness/benchmark diagnostics (`check`, `bench`).
pub fn default_bundles(
    command: &str,
    explicit: &[String],
    no_patch: bool,
) -> Result<Vec<PatchBundle>, String> {
    if no_patch
        || explicit
            .iter()
            .any(|s| s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("none"))
    {
        return Ok(Vec::new());
    }
    let mut bundles = Vec::new();
    let has_loop_escape_override = explicit.iter().any(|s| {
        s.starts_with("loop-escape")
            || s.starts_with("wsp:")
            || s.ends_with(".json")
            || s.starts_with("manifest:")
    });
    if matches!(command, "run" | "chat" | "serve") && !has_loop_escape_override {
        bundles.push(loop_escape_bundle(OnIncompatible::Skip));
    }
    for spec in explicit {
        bundles.push(super::manifest::parse_cli_spec(spec)?);
    }
    Ok(bundles)
}
