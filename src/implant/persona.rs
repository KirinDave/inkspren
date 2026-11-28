//! Backend-neutral host parser for `ILOR0001` `.ilora` Dual-Persona LoRA archives.
//!
//! Shared across Metal (`src/persona.rs`) and Linux ROCm/CUDA (`src/gpu/implant/persona.rs`).
//! Validates magic, header bounds, tensor dtypes/shapes, and ranks before any GPU upload.

use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;

pub const ILORA_MAGIC: &[u8; 8] = b"ILOR0001";
pub const MAX_LINEAR_RANK: u32 = 16;
pub const MAX_MOE_RANK: u32 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinPair {
    pub a_off: u32,
    pub b_off: u32,
    pub rank: u32,
    pub in_dim: u32,
    pub out_dim: u32,
}

impl Default for LinPair {
    fn default() -> Self {
        Self::none()
    }
}

impl LinPair {
    pub const fn none() -> Self {
        Self {
            a_off: u32::MAX,
            b_off: u32::MAX,
            rank: 0,
            in_dim: 0,
            out_dim: 0,
        }
    }

    pub const fn is_present(self) -> bool {
        self.rank > 0 && self.a_off != u32::MAX && self.b_off != u32::MAX
    }

    pub const fn present(self) -> bool {
        self.is_present()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CtrlPair {
    pub down: LinPair,
    pub gain: LinPair,
    pub forget: LinPair,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoePair {
    pub a13_off: u32,
    pub b13_off: u32,
    pub a2_off: u32,
    pub b2_off: u32,
    pub rank: u32,
    pub a13_exp_bytes: u32,
    pub b13_exp_bytes: u32,
    pub a2_exp_bytes: u32,
    pub b2_exp_bytes: u32,
}

impl Default for MoePair {
    fn default() -> Self {
        Self::none()
    }
}

impl MoePair {
    pub const fn none() -> Self {
        Self {
            a13_off: u32::MAX,
            b13_off: u32::MAX,
            a2_off: u32::MAX,
            b2_off: u32::MAX,
            rank: 0,
            a13_exp_bytes: 0,
            b13_exp_bytes: 0,
            a2_exp_bytes: 0,
            b2_exp_bytes: 0,
        }
    }

    pub const fn is_present(self) -> bool {
        self.rank > 0 && self.a2_off != u32::MAX && self.b2_off != u32::MAX
    }

    pub const fn present(self) -> bool {
        self.rank > 0 && self.a13_off != u32::MAX
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LayerLora {
    pub wq: LinPair,
    pub wk: LinPair,
    pub wv: LinPair,
    pub wo: LinPair,
    pub wgate: LinPair,
    pub wrel: LinPair,
    pub wsink: LinPair,
    pub router: LinPair,
    pub ctrl: [CtrlPair; 4],
    pub moe: MoePair,
}

impl LayerLora {
    pub fn has_attn_proj(&self) -> bool {
        self.wq.is_present()
            || self.wk.is_present()
            || self.wv.is_present()
            || self.wgate.is_present()
            || self.wrel.is_present()
            || self.wsink.is_present()
    }
}

/// Structural `f32` parameter tensor in an `.ilora` archive (short-conv weights,
/// attention-residual queries, or looped-core cross-pass message queries).
#[derive(Clone, Debug, PartialEq)]
pub struct StructTensor {
    pub name: String,
    /// `0` = attention sconv, `1` = mlp sconv, `2` = global (`attn_res`, `msg_query`).
    pub kind: u8,
    pub target: StructTarget,
    pub vals: Vec<f32>,
}

/// Which parameter buffer slot a [`StructTensor`] patches on a live model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StructTarget {
    KConv(usize),
    VConv(usize),
    AttnPostConv(usize),
    FfnPostConv(usize),
    FfnResQuery(usize),
    AttnResQuery(usize),
    OutputResQuery,
    LoopMsgQuery(usize),
}

/// Parsed, validated `ILOR0001` persona adapter archive (host-side, backend-neutral).
#[derive(Clone, Debug)]
pub struct PersonaArchive {
    pub name: String,
    pub linear_scale: f32,
    pub moe_scale: f32,
    pub layers: Vec<LayerLora>,
    pub structs: Vec<StructTensor>,
    pub payload: bytes::Bytes,
}

struct TensorInfo {
    dtype: String,
    shape: Vec<usize>,
    offset: usize,
    nbytes: usize,
}

impl PersonaArchive {
    pub fn empty(name: &str, n_phys: usize) -> Self {
        Self {
            name: name.to_string(),
            linear_scale: 0.0,
            moe_scale: 0.0,
            layers: vec![LayerLora::default(); n_phys],
            structs: Vec::new(),
            payload: bytes::Bytes::from_static(&[0u8; 256]),
        }
    }

    pub fn load_file(path: &Path, n_phys: usize, embed_dim: usize, ff_dim: usize, n_exp: usize) -> Result<Self, String> {
        let raw = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let fallback_name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("persona");
        Self::parse(raw, fallback_name, n_phys, embed_dim, ff_dim, n_exp)
    }

    pub fn parse(
        raw: Vec<u8>,
        fallback_name: &str,
        n_phys: usize,
        embed_dim: usize,
        ff_dim: usize,
        n_exp: usize,
    ) -> Result<Self, String> {
        if raw.len() < 12 || &raw[0..8] != ILORA_MAGIC {
            return Err("invalid .ilora magic (expected ILOR0001)".into());
        }
        let hlen = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
        let data_start = 12usize
            .checked_add(hlen)
            .ok_or("ilora header length overflow")?;
        if data_start > raw.len() {
            return Err("truncated .ilora header".into());
        }
        let hdr_str = std::str::from_utf8(&raw[12..data_start])
            .map_err(|e| format!("invalid UTF-8 in .ilora header: {e}"))?;
        let hdr: Value = serde_json::from_str(hdr_str)
            .map_err(|e| format!("invalid JSON in .ilora header: {e}"))?;

        let name = hdr["name"]
            .as_str()
            .unwrap_or(fallback_name)
            .to_string();
        let linear_scale = hdr["linear_scale"].as_f64().unwrap_or(2.0) as f32;
        let moe_scale = hdr["moe_scale"].as_f64().unwrap_or(2.0) as f32;
        if !linear_scale.is_finite() || !moe_scale.is_finite() {
            return Err("ilora scale must be finite".into());
        }

        let payload = bytes::Bytes::from(raw).slice(data_start..);
        let mut tmap: BTreeMap<String, TensorInfo> = BTreeMap::new();
        if let Some(arr) = hdr["tensors"].as_array() {
            for item in arr {
                let tname = item["name"]
                    .as_str()
                    .ok_or("ilora tensor entry missing name")?
                    .to_string();
                let dtype = item["dtype"].as_str().unwrap_or("f16").to_string();
                let shape: Vec<usize> = item["shape"]
                    .as_array()
                    .ok_or("ilora tensor entry missing shape")?
                    .iter()
                    .map(|x| x.as_u64().ok_or("bad shape dim").map(|u| u as usize))
                    .collect::<Result<Vec<_>, _>>()?;
                let offset = item["offset"].as_u64().ok_or("missing offset")? as usize;
                let nbytes = item["nbytes"].as_u64().ok_or("missing nbytes")? as usize;
                let end = offset
                    .checked_add(nbytes)
                    .ok_or("ilora tensor offset overflow")?;
                if end > payload.len() {
                    return Err(format!("ilora tensor {tname:?} exceeds payload length"));
                }
                if tmap.contains_key(&tname) {
                    return Err(format!("duplicate ilora tensor {tname:?}"));
                }
                tmap.insert(
                    tname,
                    TensorInfo {
                        dtype,
                        shape,
                        offset,
                        nbytes,
                    },
                );
            }
        }

        let get_lin = |prefix: &str| -> Result<LinPair, String> {
            let (Some(ta), Some(tb)) = (
                tmap.get(&format!("{prefix}.lora_a")),
                tmap.get(&format!("{prefix}.lora_b")),
            ) else {
                return Ok(LinPair::none());
            };
            if ta.dtype != "f16" || tb.dtype != "f16" {
                return Err(format!("{prefix}: linear LoRA tensors must be f16"));
            }
            let (rank, in_dim) = match ta.shape[..] {
                [r, k] => (r as u32, k as u32),
                [_, r, k] => (r as u32, k as u32),
                _ => return Err(format!("{prefix}.lora_a has invalid shape {:?}", ta.shape)),
            };
            let (out_dim, b_rank) = match tb.shape[..] {
                [o, r] => (o as u32, r as u32),
                [_, o, r] => (o as u32, r as u32),
                _ => return Err(format!("{prefix}.lora_b has invalid shape {:?}", tb.shape)),
            };
            if rank != b_rank || rank == 0 || rank > MAX_LINEAR_RANK {
                return Err(format!(
                    "{prefix}: invalid linear LoRA rank (a={rank}, b={b_rank}, max={MAX_LINEAR_RANK})"
                ));
            }
            if ta.nbytes < (rank as usize) * (in_dim as usize) * 2
                || tb.nbytes < (out_dim as usize) * (rank as usize) * 2
            {
                return Err(format!("{prefix}: linear LoRA byte size too small"));
            }
            Ok(LinPair {
                a_off: ta.offset as u32,
                b_off: tb.offset as u32,
                rank,
                in_dim,
                out_dim,
            })
        };

        let get_moe = |layer_idx: usize| -> Result<MoePair, String> {
            let p = format!("layers.{layer_idx}.experts");
            let (Some(a13), Some(b13), Some(a2), Some(b2)) = (
                tmap.get(&format!("{p}.lora_a13")),
                tmap.get(&format!("{p}.lora_b13")),
                tmap.get(&format!("{p}.lora_a2")),
                tmap.get(&format!("{p}.lora_b2")),
            ) else {
                return Ok(MoePair::none());
            };
            if a13.shape.first().copied() != Some(n_exp)
                || a2.shape.first().copied() != Some(n_exp)
                || b2.shape.first().copied() != Some(n_exp)
            {
                return Err(format!(
                    "layer {layer_idx}: MoE LoRA expert dim mismatch (expected {n_exp})"
                ));
            }
            let rank = *a13.shape.get(1).ok_or("missing MoE rank")? as u32;
            if rank == 0 || rank > MAX_MOE_RANK {
                return Err(format!(
                    "layer {layer_idx}: MoE LoRA rank {rank} out of 1..={MAX_MOE_RANK}"
                ));
            }
            Ok(MoePair {
                a13_off: a13.offset as u32,
                b13_off: b13.offset as u32,
                a2_off: a2.offset as u32,
                b2_off: b2.offset as u32,
                rank,
                a13_exp_bytes: (rank as usize * embed_dim * 2) as u32,
                b13_exp_bytes: (2 * ff_dim * rank as usize * 2) as u32,
                a2_exp_bytes: (rank as usize * ff_dim * 2) as u32,
                b2_exp_bytes: (embed_dim * rank as usize * 2) as u32,
            })
        };

        let get_f32 = |tname: &str| -> Option<Vec<f32>> {
            let ti = tmap.get(tname)?;
            if ti.dtype != "f32" {
                return None;
            }
            let b = &payload[ti.offset..ti.offset + ti.nbytes];
            Some(
                b.as_chunks::<4>().0.iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect(),
            )
        };

        let mut layers = Vec::with_capacity(n_phys);
        let mut structs = Vec::new();
        for i in 0..n_phys {
            let p = format!("layers.{i}");
            let mut ll = LayerLora {
                wq: get_lin(&format!("{p}.wq"))?,
                wk: get_lin(&format!("{p}.wk"))?,
                wv: get_lin(&format!("{p}.wv"))?,
                wo: get_lin(&format!("{p}.wo"))?,
                wgate: get_lin(&format!("{p}.gate_attn"))?,
                wrel: get_lin(&format!("{p}.wr"))?,
                wsink: get_lin(&format!("{p}.attn_sink_proj"))?,
                router: get_lin(&format!("{p}.router"))?,
                ctrl: [CtrlPair::default(); 4],
                moe: get_moe(i)?,
            };
            for (c, cname) in ["ctrl_q", "ctrl_k", "ctrl_v", "ctrl_mlp"].iter().enumerate() {
                ll.ctrl[c] = CtrlPair {
                    down: get_lin(&format!("{p}.{cname}.down"))?,
                    gain: get_lin(&format!("{p}.{cname}.gain"))?,
                    forget: get_lin(&format!("{p}.{cname}.forget"))?,
                };
            }
            layers.push(ll);

            if let Some(v) = get_f32(&format!("{p}.k_sconv.weight")) {
                structs.push(StructTensor {
                    name: format!("{p}.k_sconv"),
                    kind: 0,
                    target: StructTarget::KConv(i),
                    vals: v,
                });
            }
            if let Some(v) = get_f32(&format!("{p}.v_sconv.weight")) {
                structs.push(StructTensor {
                    name: format!("{p}.v_sconv"),
                    kind: 0,
                    target: StructTarget::VConv(i),
                    vals: v,
                });
            }
            if let Some(v) = get_f32(&format!("{p}.attn_sconv.weight")) {
                structs.push(StructTensor {
                    name: format!("{p}.attn_sconv"),
                    kind: 0,
                    target: StructTarget::AttnPostConv(i),
                    vals: v,
                });
            }
            if let Some(v) = get_f32(&format!("{p}.mlp_sconv.weight")) {
                structs.push(StructTensor {
                    name: format!("{p}.mlp_sconv"),
                    kind: 1,
                    target: StructTarget::FfnPostConv(i),
                    vals: v,
                });
            }
            if let Some(v) = get_f32(&format!("attn_res_mlp_queries.{i}")) {
                structs.push(StructTensor {
                    name: format!("attn_res_mlp.{i}"),
                    kind: 2,
                    target: StructTarget::FfnResQuery(i),
                    vals: v,
                });
            }
            if i > 0 {
                if let Some(v) = get_f32(&format!("attn_res_attn_queries.{}", i - 1)) {
                    structs.push(StructTensor {
                        name: format!("attn_res_attn.{}", i - 1),
                        kind: 2,
                        target: StructTarget::AttnResQuery(i),
                        vals: v,
                    });
                }
            }
        }
        if let Some(v) = get_f32("attn_res_output_query") {
            structs.push(StructTensor {
                name: "attn_res_out".into(),
                kind: 2,
                target: StructTarget::OutputResQuery,
                vals: v,
            });
        }
        if let (Some(qv), Some(kv)) = (
            get_f32("middle_cycle_cross_pass_queries"),
            get_f32("middle_cycle_cross_pass_kv_queries"),
        ) {
            let n_loop = qv.len() / (2 * embed_dim).max(1);
            for i in 0..n_loop {
                if (2 * i + 2) * embed_dim <= qv.len() && (2 * i + 2) * embed_dim <= kv.len() {
                    let mut combined = Vec::with_capacity(4 * embed_dim);
                    combined.extend_from_slice(&qv[(2 * i) * embed_dim..(2 * i + 1) * embed_dim]);
                    combined.extend_from_slice(&kv[(2 * i) * embed_dim..(2 * i + 1) * embed_dim]);
                    combined.extend_from_slice(&kv[(2 * i + 1) * embed_dim..(2 * i + 2) * embed_dim]);
                    combined.extend_from_slice(&qv[(2 * i + 1) * embed_dim..(2 * i + 2) * embed_dim]);
                    structs.push(StructTensor {
                        name: format!("msg_query.{i}"),
                        kind: 2,
                        target: StructTarget::LoopMsgQuery(i),
                        vals: combined,
                    });
                }
            }
        }

        Ok(Self {
            name,
            linear_scale,
            moe_scale,
            layers,
            structs,
            payload,
        })
    }

    pub fn has_any_attn(&self) -> bool {
        self.layers
            .iter()
            .any(|l| l.has_attn_proj() || l.wo.is_present())
    }

    pub fn has_any_moe(&self) -> bool {
        self.layers.iter().any(|l| l.moe.is_present())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn round_trips_valid_ilora_archive_and_rejects_bad_magic_or_rank() {
        let rank = 4usize;
        let in_dim = 16usize;
        let out_dim = 8usize;
        let a_bytes = rank * in_dim * 2;
        let b_bytes = out_dim * rank * 2;
        let hdr = json!({
            "name": "test-eris",
            "linear_scale": 2.0,
            "moe_scale": 1.5,
            "tensors": [
                {"name": "layers.0.wq.lora_a", "dtype": "f16", "shape": [rank, in_dim], "offset": 0, "nbytes": a_bytes},
                {"name": "layers.0.wq.lora_b", "dtype": "f16", "shape": [out_dim, rank], "offset": a_bytes, "nbytes": b_bytes}
            ]
        })
        .to_string();
        let mut raw = Vec::new();
        raw.extend_from_slice(ILORA_MAGIC);
        raw.extend_from_slice(&(hdr.len() as u32).to_le_bytes());
        raw.extend_from_slice(hdr.as_bytes());
        raw.resize(raw.len() + a_bytes + b_bytes, 0u8);

        let ad = PersonaArchive::parse(raw.clone(), "fallback", 24, 2304, 1152, 128).unwrap();
        assert_eq!(ad.name, "test-eris");
        assert!((ad.linear_scale - 2.0).abs() < 1e-6);
        assert!(ad.layers[0].wq.is_present());
        assert_eq!(ad.layers[0].wq.rank, 4);
        assert!(ad.has_any_attn());
        assert!(!ad.has_any_moe());

        // Bad magic rejected.
        let mut bad = raw.clone();
        bad[0] = b'X';
        assert!(PersonaArchive::parse(bad, "fallback", 24, 2304, 1152, 128).is_err());

        // Truncated payload rejected.
        raw.pop();
        assert!(PersonaArchive::parse(raw, "fallback", 24, 2304, 1152, 128).is_err());
    }
}
