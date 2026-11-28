//! JSON manifest (`inkling.patch.v1`) and CLI `--patch <SPEC>` parsers.

use super::presets::{
    inkling2_loop_compat, loop_escape_bundle, loop_escape_static_bundle, loopcd_bundle,
    LOOP_ESCAPE_SIGNAL, LOOP_ESCAPE_TAU17,
};
use super::{
    CompatRequirement, OnIncompatible, PatchBundle, PatchSpec, PersonaPartMask, SignalGate,
    VisitFilter,
};
use crate::gguf::{T_Q4_K, T_Q5_K, T_Q6_K};
use serde_json::Value;
use std::fs;
use std::path::Path;

pub const MANIFEST_SCHEMA: &str = "inkling.patch.v1";

/// Parse a CLI `--patch <SPEC>` string into a [`PatchBundle`].
pub fn parse_cli_spec(raw: &str) -> Result<PatchBundle, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("empty --patch specification".into());
    }
    if trimmed == "loop-escape" || trimmed == "auto:loop-escape" {
        let policy = if trimmed.starts_with("auto:") {
            OnIncompatible::Skip
        } else {
            OnIncompatible::Error
        };
        return Ok(loop_escape_bundle(policy));
    }
    if trimmed == "loop-escape:static" {
        return Ok(loop_escape_static_bundle(OnIncompatible::Error));
    }
    if trimmed == "loopcd" {
        return Ok(loopcd_bundle(0.30, OnIncompatible::Error));
    }
    if let Some(rest) = trimmed.strip_prefix("loopcd:") {
        let alpha: f32 = rest
            .parse()
            .map_err(|_| format!("invalid loopcd alpha {rest:?}"))?;
        if !alpha.is_finite() {
            return Err("loopcd alpha must be finite".into());
        }
        return Ok(loopcd_bundle(alpha, OnIncompatible::Error));
    }
    if let Some(path) = trimmed.strip_prefix("policy:") {
        return Ok(PatchBundle {
            name: format!("policy:{path}"),
            on_incompatible: OnIncompatible::Error,
            compat: CompatRequirement::policy_head_compat(),
            patches: vec![PatchSpec::PolicyCircuit {
                name: format!("policy:{path}"),
                path: path.to_string(),
            }],
        });
    }
    if let Some(path) = trimmed.strip_prefix("imsa:") {
        return Ok(PatchBundle {
            name: format!("imsa:{path}"),
            on_incompatible: OnIncompatible::Error,
            compat: CompatRequirement {
                embed_dim: Some(2304),
                n_phys: Some(24),
                ..CompatRequirement::default()
            },
            patches: vec![PatchSpec::MultistreamImsa {
                name: format!("imsa:{path}"),
                path: path.to_string(),
            }],
        });
    }
    if let Some(rest) = trimmed.strip_prefix("persona:") {
        return parse_persona_spec(rest);
    }
    if let Some(path) = trimmed.strip_prefix("manifest:") {
        return load_manifest_file(Path::new(path));
    }
    if trimmed.ends_with(".json") && Path::new(trimmed).exists() {
        return load_manifest_file(Path::new(trimmed));
    }
    if let Some(wsp) = trimmed.strip_prefix("wsp:") {
        return parse_legacy_wsp_spec(wsp);
    }
    // Accept raw legacy WSP specs directly (e.g. from INK_WSP_SPEC).
    if looks_like_legacy_wsp(trimmed) {
        return parse_legacy_wsp_spec(trimmed);
    }
    Err(format!(
        "unknown --patch spec {trimmed:?}; expected loop-escape, loop-escape:static, loopcd[:alpha], policy:<path>, imsa:<path>, persona:<p0>,<p1>, manifest:<path.json>, wsp:<spec>, or off"
    ))
}

fn looks_like_legacy_wsp(s: &str) -> bool {
    let first = s.split(':').next().unwrap_or("");
    matches!(
        first,
        "head_ablate"
            | "heads_static"
            | "heads_decode"
            | "heads_p3"
            | "heads_trig"
            | "heads_trig_p3"
            | "static"
            | "decode"
            | "rect_all"
            | "rect_p3"
            | "orth_static"
            | "orth_decode"
            | "orth_rect_all"
            | "orth_rect_p3"
    )
}

fn parse_persona_spec(rest: &str) -> Result<PatchBundle, String> {
    let mut parts_iter = rest.split(':');
    let paths = parts_iter
        .next()
        .ok_or("persona spec expects <eris_path>,<ziz_path>[:mix=M][:strength=S][:parts=all|mlp|attn]")?;
    let (eris_path, ziz_path) = paths
        .split_once(',')
        .ok_or("persona spec expects two comma-separated paths <eris_path>,<ziz_path>")?;
    let mut mix = 0.0f32;
    let mut strength = 1.0f32;
    let mut parts = PersonaPartMask::All;
    for kv in parts_iter {
        if let Some(v) = kv.strip_prefix("mix=") {
            mix = v.parse().map_err(|_| format!("invalid persona mix {v:?}"))?;
        } else if let Some(v) = kv.strip_prefix("strength=") {
            strength = v
                .parse()
                .map_err(|_| format!("invalid persona strength {v:?}"))?;
        } else if let Some(v) = kv.strip_prefix("parts=") {
            parts = match v {
                "all" => PersonaPartMask::All,
                "mlp" => PersonaPartMask::Mlp,
                "attn" | "attention" => PersonaPartMask::Attention,
                _ => return Err(format!("invalid persona parts {v:?}")),
            };
        } else {
            return Err(format!("unknown persona option {kv:?}"));
        }
    }
    Ok(PatchBundle {
        name: "persona".to_string(),
        on_incompatible: OnIncompatible::Error,
        compat: inkling2_loop_compat(),
        patches: vec![PatchSpec::PersonaBlend {
            name: "persona".to_string(),
            eris_path: eris_path.to_string(),
            ziz_path: ziz_path.to_string(),
            mix,
            strength,
            parts,
        }],
    })
}

fn parse_head_list(raw: &str) -> Result<Vec<(u8, u8)>, String> {
    let mut out = Vec::new();
    for item in raw.split(',').filter(|s| !s.trim().is_empty()) {
        let (l_str, h_str) = item
            .trim()
            .split_once('.')
            .ok_or_else(|| format!("expected <layer>.<head>, got {item:?}"))?;
        let layer: usize = l_str
            .parse()
            .map_err(|_| format!("invalid layer {l_str:?}"))?;
        let head: usize = h_str
            .parse()
            .map_err(|_| format!("invalid head {h_str:?}"))?;
        if layer >= 24 || head >= 24 {
            return Err(format!("head ({layer}.{head}) out of range 0..24"));
        }
        out.push((layer as u8, head as u8));
    }
    if out.is_empty() {
        return Err("head list must contain at least one <layer>.<head>".into());
    }
    Ok(out)
}

/// Parse legacy `INK_WSP_SPEC` strings into a unified [`PatchBundle`].
pub fn parse_legacy_wsp_spec(raw: &str) -> Result<PatchBundle, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("off") {
        return Ok(PatchBundle {
            name: "off".to_string(),
            on_incompatible: OnIncompatible::Skip,
            compat: CompatRequirement::default(),
            patches: Vec::new(),
        });
    }
    let parts: Vec<&str> = trimmed.split(':').collect();
    match parts[0] {
        "head_ablate" => {
            if parts.len() != 3 {
                return Err(format!("invalid head_ablate spec {trimmed:?}"));
            }
            let l: u8 = parts[1].parse().map_err(|_| "invalid layer")?;
            let h: u8 = parts[2].parse().map_err(|_| "invalid head")?;
            if l >= 24 || h >= 24 {
                return Err("head out of range".into());
            }
            return Ok(PatchBundle {
                name: trimmed.to_string(),
                on_incompatible: OnIncompatible::Error,
                compat: inkling2_loop_compat(),
                patches: vec![PatchSpec::AttnHeadScale {
                    name: format!("head_ablate:{l}.{h}"),
                    visits: VisitFilter::Decode,
                    scale: 0.0,
                    gate: None,
                    heads: vec![(l, h)],
                }],
            });
        }
        "heads_static" | "heads_decode" | "heads_p3" => {
            if parts.len() != 3 {
                return Err(format!("invalid {} spec {trimmed:?}", parts[0]));
            }
            let scale: f32 = parts[1].parse().map_err(|_| "invalid scale")?;
            if !scale.is_finite() {
                return Err("scale must be finite".into());
            }
            let visits = match parts[0] {
                "heads_static" => VisitFilter::All,
                "heads_decode" => VisitFilter::Decode,
                "heads_p3" => VisitFilter::DecodePass3,
                _ => unreachable!(),
            };
            let heads = parse_head_list(parts[2])?;
            return Ok(PatchBundle {
                name: parts[0].to_string(),
                on_incompatible: OnIncompatible::Error,
                compat: inkling2_loop_compat(),
                patches: vec![PatchSpec::AttnHeadScale {
                    name: parts[0].to_string(),
                    visits,
                    scale,
                    gate: None,
                    heads,
                }],
            });
        }
        "heads_trig" | "heads_trig_p3" => {
            if !(5..=6).contains(&parts.len()) {
                return Err(format!("invalid {} spec {trimmed:?}", parts[0]));
            }
            let scale: f32 = parts[1].parse().map_err(|_| "invalid scale")?;
            let decay: f32 = parts[2].parse().map_err(|_| "invalid ema_decay")?;
            let thresh: f32 = parts[3].parse().map_err(|_| "invalid ema_thresh")?;
            if !scale.is_finite()
                || !decay.is_finite()
                || !(0.0..1.0).contains(&decay)
                || !thresh.is_finite()
            {
                return Err("invalid heads_trig numeric parameters".into());
            }
            let heads = parse_head_list(parts[4])?;
            let tau = if parts.len() == 6 {
                let body = parts[5]
                    .strip_prefix("tau=")
                    .ok_or("expected tau=<t17>")?;
                body.parse::<f32>().map_err(|_| "invalid tau17")?
            } else {
                LOOP_ESCAPE_TAU17
            };
            let visits = if parts[0] == "heads_trig_p3" {
                VisitFilter::DecodePass3
            } else {
                VisitFilter::Decode
            };
            return Ok(PatchBundle {
                name: parts[0].to_string(),
                on_incompatible: OnIncompatible::Error,
                compat: inkling2_loop_compat(),
                patches: vec![
                    PatchSpec::SparseMoeSensor {
                        name: "l17-ema".to_string(),
                        layer: 17,
                        slot: 47,
                        tau,
                        decay,
                        out_signal: LOOP_ESCAPE_SIGNAL.to_string(),
                    },
                    PatchSpec::AttnHeadScale {
                        name: parts[0].to_string(),
                        visits,
                        scale,
                        gate: Some(SignalGate {
                            signal: LOOP_ESCAPE_SIGNAL.to_string(),
                            gt: thresh,
                        }),
                        heads,
                    },
                ],
            });
        }
        _ => {}
    }

    if !(2..=3).contains(&parts.len()) {
        return Err(format!("invalid legacy WSP spec {trimmed:?}"));
    }
    let (mode_name, orth) = match parts[0].strip_prefix("orth_") {
        Some(rest) => (rest, true),
        None => (parts[0], false),
    };
    let (visits, rectified) = match mode_name {
        "static" => (VisitFilter::All, false),
        "decode" => (VisitFilter::Decode, false),
        "rect_all" => (VisitFilter::Decode, true),
        "rect_p3" => (VisitFilter::DecodePass3, true),
        _ => return Err(format!("unknown WSP mode {mode_name:?}")),
    };
    let alpha: f32 = parts[1].parse().map_err(|_| "invalid WSP alpha")?;
    if !alpha.is_finite() {
        return Err("WSP alpha must be finite".into());
    }
    let tau_override = if parts.len() == 3 {
        let body = parts[2]
            .strip_prefix("tau=")
            .ok_or("expected tau=<t16>,<t17>")?;
        let (a, b) = body.split_once(',').ok_or("expected two taus")?;
        Some([
            a.parse::<f32>().map_err(|_| "invalid tau16")?,
            b.parse::<f32>().map_err(|_| "invalid tau17")?,
        ])
    } else {
        None
    };
    Ok(PatchBundle {
        name: trimmed.to_string(),
        on_incompatible: OnIncompatible::Error,
        compat: inkling2_loop_compat(),
        patches: vec![PatchSpec::SparseMoeWriter {
            name: trimmed.to_string(),
            visits,
            alpha,
            rectified,
            orth,
            tau_override,
        }],
    })
}

/// Load and validate a JSON `inkling.patch.v1` manifest file.
pub fn load_manifest_file(path: &Path) -> Result<PatchBundle, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read patch manifest {}: {e}", path.display()))?;
    parse_manifest_json(&raw)
}

/// Parse a JSON `inkling.patch.v1` manifest string.
pub fn parse_manifest_json(raw: &str) -> Result<PatchBundle, String> {
    let doc: Value =
        serde_json::from_str(raw).map_err(|e| format!("invalid patch manifest JSON: {e}"))?;
    let schema = doc["schema"]
        .as_str()
        .ok_or("patch manifest missing string field 'schema'")?;
    if schema != MANIFEST_SCHEMA {
        return Err(format!(
            "unsupported patch manifest schema {schema:?}; expected {MANIFEST_SCHEMA:?}"
        ));
    }
    let name = doc["name"]
        .as_str()
        .unwrap_or("custom-manifest")
        .to_string();
    let on_incompatible = match doc["on_incompatible"].as_str().unwrap_or("error") {
        "skip" => OnIncompatible::Skip,
        "error" => OnIncompatible::Error,
        other => return Err(format!("invalid on_incompatible {other:?}")),
    };
    let compat = parse_compat(&doc["compat"])?;
    let arr = doc["patches"]
        .as_array()
        .ok_or("patch manifest missing 'patches' array")?;
    let mut patches = Vec::with_capacity(arr.len());
    for entry in arr {
        patches.push(parse_patch_entry(entry)?);
    }
    Ok(PatchBundle {
        name,
        on_incompatible,
        compat,
        patches,
    })
}

fn parse_compat(v: &Value) -> Result<CompatRequirement, String> {
    if v.is_null() {
        return Ok(CompatRequirement::default());
    }
    let opt_usize = |k: &str| v.get(k).and_then(|x| x.as_u64()).map(|n| n as usize);
    let output_weight_tys = match v.get("output_quants").and_then(|x| x.as_array()) {
        Some(list) => {
            let mut tys = Vec::new();
            for item in list {
                let s = item.as_str().ok_or("output_quants entries must be strings")?;
                let ty = match s {
                    "Q4_K" | "q4_k" => T_Q4_K,
                    "Q5_K" | "q5_k" => T_Q5_K,
                    "Q6_K" | "q6_k" => T_Q6_K,
                    _ => return Err(format!("unsupported output_quant {s:?}")),
                };
                tys.push(ty);
            }
            Some(tys)
        }
        None => None,
    };
    Ok(CompatRequirement {
        arch_prefix: v
            .get("arch")
            .and_then(|x| x.as_str())
            .map(ToString::to_string),
        n_phys: opt_usize("n_phys"),
        n_slot: opt_usize("n_slot"),
        embed_dim: opt_usize("embed_dim"),
        n_head: opt_usize("n_head"),
        head_dim: opt_usize("head_dim"),
        n_experts: opt_usize("n_experts"),
        top_k: opt_usize("top_k"),
        ff_dim: opt_usize("ff_dim"),
        output_weight_tys,
    })
}

fn parse_visit_filter(s: &str) -> Result<VisitFilter, String> {
    match s {
        "all" => Ok(VisitFilter::All),
        "decode" => Ok(VisitFilter::Decode),
        "decode_p3" | "pass3" => Ok(VisitFilter::DecodePass3),
        other => {
            if let Some(slot_s) = other.strip_prefix("slot:") {
                let slot: usize = slot_s.parse().map_err(|_| format!("bad slot {slot_s:?}"))?;
                Ok(VisitFilter::DecodeSlot(slot))
            } else {
                Err(format!("unknown visits filter {other:?}"))
            }
        }
    }
}

fn parse_patch_entry(v: &Value) -> Result<PatchSpec, String> {
    let kind = v["kind"]
        .as_str()
        .ok_or("patch entry missing string field 'kind'")?;
    let name = v["name"].as_str().unwrap_or(kind).to_string();
    match kind {
        "loopcd" => Ok(PatchSpec::LoopCd {
            alpha: v["alpha"].as_f64().unwrap_or(0.30) as f32,
        }),
        "sparse_moe_ema_detector" => {
            let layer = v["layer"].as_u64().unwrap_or(17) as usize;
            let slot = v["slot"].as_u64().unwrap_or(47) as usize;
            let tau = v["tau"].as_f64().unwrap_or(f64::from(LOOP_ESCAPE_TAU17)) as f32;
            let decay = v["decay"].as_f64().unwrap_or(0.90) as f32;
            let out_signal = v["out_signal"]
                .as_str()
                .unwrap_or(LOOP_ESCAPE_SIGNAL)
                .to_string();
            if !(0.0..1.0).contains(&decay) || !tau.is_finite() {
                return Err("invalid sparse_moe_ema_detector tau/decay".into());
            }
            Ok(PatchSpec::SparseMoeSensor {
                name,
                layer,
                slot,
                tau,
                decay,
                out_signal,
            })
        }
        "sparse_moe_writer" => {
            let visits = parse_visit_filter(v["visits"].as_str().unwrap_or("decode_p3"))?;
            let alpha = v["alpha"].as_f64().ok_or("writer missing alpha")? as f32;
            let rectified = v["rectified"].as_bool().unwrap_or(true);
            let orth = v["orth"].as_bool().unwrap_or(false);
            let tau_override = v.get("tau").and_then(|t| t.as_array()).and_then(|a| {
                if a.len() == 2 {
                    Some([a[0].as_f64()? as f32, a[1].as_f64()? as f32])
                } else {
                    None
                }
            });
            Ok(PatchSpec::SparseMoeWriter {
                name,
                visits,
                alpha,
                rectified,
                orth,
                tau_override,
            })
        }
        "attn_head_scale" => {
            let visits = parse_visit_filter(v["visits"].as_str().unwrap_or("decode"))?;
            let scale = v["scale"].as_f64().ok_or("attn_head_scale missing scale")? as f32;
            let gate = if let Some(g) = v.get("gate").filter(|x| !x.is_null()) {
                let signal = g["signal"]
                    .as_str()
                    .ok_or("gate missing 'signal'")?
                    .to_string();
                let gt = g["gt"].as_f64().ok_or("gate missing 'gt'")? as f32;
                Some(SignalGate { signal, gt })
            } else {
                None
            };
            let heads_arr = v["heads"]
                .as_array()
                .ok_or("attn_head_scale missing 'heads' array")?;
            let mut heads = Vec::with_capacity(heads_arr.len());
            for item in heads_arr {
                if let Some(pair) = item.as_array() {
                    if pair.len() != 2 {
                        return Err("each head entry must be [layer, head]".into());
                    }
                    let l = pair[0].as_u64().ok_or("bad head layer")?;
                    let h = pair[1].as_u64().ok_or("bad head index")?;
                    if l >= 24 || h >= 24 {
                        return Err(format!("head [{l}, {h}] out of range 0..24"));
                    }
                    heads.push((l as u8, h as u8));
                } else if let Some(s) = item.as_str() {
                    heads.extend(parse_head_list(s)?);
                } else {
                    return Err("head entry must be [layer, head] or \"layer.head\"".into());
                }
            }
            if heads.is_empty() {
                return Err("attn_head_scale requires at least one head".into());
            }
            Ok(PatchSpec::AttnHeadScale {
                name,
                visits,
                scale,
                gate,
                heads,
            })
        }
        "policy_circuit" => {
            let path = v["path"]
                .as_str()
                .ok_or("policy_circuit missing 'path'")?
                .to_string();
            Ok(PatchSpec::PolicyCircuit { name, path })
        }
        "multistream_imsa" => {
            let path = v["path"]
                .as_str()
                .ok_or("multistream_imsa missing 'path'")?
                .to_string();
            Ok(PatchSpec::MultistreamImsa { name, path })
        }
        "persona_blend" => {
            let eris_path = v["eris_path"]
                .as_str()
                .ok_or("persona_blend missing 'eris_path'")?
                .to_string();
            let ziz_path = v["ziz_path"]
                .as_str()
                .ok_or("persona_blend missing 'ziz_path'")?
                .to_string();
            let mix = v["mix"].as_f64().unwrap_or(0.0) as f32;
            let strength = v["strength"].as_f64().unwrap_or(1.0) as f32;
            let parts = match v["parts"].as_str().unwrap_or("all") {
                "all" => PersonaPartMask::All,
                "mlp" => PersonaPartMask::Mlp,
                "attn" | "attention" => PersonaPartMask::Attention,
                other => return Err(format!("invalid persona parts {other:?}")),
            };
            Ok(PatchSpec::PersonaBlend {
                name,
                eris_path,
                ziz_path,
                mix,
                strength,
                parts,
            })
        }
        other => Err(format!("unknown patch kind {other:?}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::implant::{HookSite, ModelFingerprint, PatchPlan};

    #[test]
    fn parses_v1_json_manifest_and_wires_signal_bus_loop_escape() {
        let raw = r#"{
            "schema": "inkling.patch.v1",
            "name": "custom-loop-escape",
            "on_incompatible": "skip",
            "compat": { "arch": "inkling", "n_phys": 24, "n_slot": 48, "n_head": 24, "head_dim": 128 },
            "patches": [
                { "kind": "sparse_moe_ema_detector", "layer": 17, "slot": 47, "tau": 15.274, "decay": 0.90, "out_signal": "loop.l17_ema" },
                { "kind": "attn_head_scale", "visits": "decode", "scale": 0.0, "gate": { "signal": "loop.l17_ema", "gt": 1.0 }, "heads": [[23, 12], [23, 4]] }
            ]
        }"#;
        let bundle = parse_manifest_json(raw).unwrap();
        assert_eq!(bundle.name, "custom-loop-escape");
        assert_eq!(bundle.on_incompatible, OnIncompatible::Skip);
        assert_eq!(bundle.patches.len(), 2);

        let fp = ModelFingerprint::inkling2_mini(T_Q6_K, T_Q4_K);
        let plan = PatchPlan::resolve(vec![bundle], &fp).unwrap();
        assert!(plan.hook_mask().contains(HookSite::PostMoeExperts));
        assert!(plan.hook_mask().contains(HookSite::PreAttnOutProj));
    }

    #[test]
    fn default_bundles_enables_loop_escape_for_generation_and_off_for_check() {
        let run_b = super::super::presets::default_bundles("run", &[], false).unwrap();
        assert_eq!(run_b.len(), 1);
        assert_eq!(run_b[0].name, "loop-escape");
        assert_eq!(run_b[0].on_incompatible, OnIncompatible::Skip);

        let check_b = super::super::presets::default_bundles("check", &[], false).unwrap();
        assert!(check_b.is_empty());

        let disabled = super::super::presets::default_bundles("run", &[], true).unwrap();
        assert!(disabled.is_empty());

        let off_flag =
            super::super::presets::default_bundles("run", &["off".to_string()], false).unwrap();
        assert!(off_flag.is_empty());
    }
}
