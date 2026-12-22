//! Pure-Rust data-driven `DecisionHead` loader and FP32 readout math (`head.safetensors`).
//!
//! Implements the generic `inkspren-head.v1` binary contract with zero extra Cargo
//! dependencies (parsing `.safetensors` directly with `serde_json`, matching
//! `indexer.rs`). Head topologies (`categorical`, `multilabel`, `binned_score`, and
//! `dynamic_choice`) are declared purely in `__metadata__.heads_spec` and evaluated
//! strictly in IEEE-754 `f32` for `< 1e-5` parity against Python/PyTorch training.

use crate::model::E;
use serde_json::{json, Map, Value};
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

pub const SCHEMA_VERSION: &str = "inkspren-head.v1";
pub const DEFAULT_NORM_EPS: f32 = 1e-6;
pub const DEFAULT_CHOICE_K_MIN: usize = 2;
pub const DEFAULT_CHOICE_K_MAX: usize = 8;
pub const DEFAULT_CHOICE_MAX_PROBE_TOKENS: usize = 512;

pub const REQUIRED_METADATA_KEYS: [&str; 11] = [
    "schema_version",
    "model_id",
    "d_model",
    "d_in",
    "d_trunk",
    "d_ff",
    "trunk_arch",
    "tap_sources",
    "tap_combine",
    "config_sha256",
    "heads_spec",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TapSource {
    Fout,
    Loop2,
    Loop3,
}

impl TapSource {
    pub fn parse(name: &str) -> io::Result<Self> {
        match name.trim() {
            "fout" => Ok(Self::Fout),
            "loop2" => Ok(Self::Loop2),
            "loop3" => Ok(Self::Loop3),
            other => Err(invalid_data(format!(
                "unsupported tap source `{other}` (expected fout, loop2, or loop3)"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fout => "fout",
            Self::Loop2 => "loop2",
            Self::Loop3 => "loop3",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TapCombine {
    Concat,
    WeightedSum,
}

impl TapCombine {
    pub fn parse(name: &str) -> io::Result<Self> {
        match name.trim() {
            "concat" => Ok(Self::Concat),
            "weighted_sum" => Ok(Self::WeightedSum),
            other => Err(invalid_data(format!(
                "unsupported tap_combine `{other}` (expected concat or weighted_sum)"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Concat => "concat",
            Self::WeightedSum => "weighted_sum",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrunkArch {
    Linear,
    SwiGluRes1,
    SwiGluRes2,
}

impl TrunkArch {
    pub fn parse(name: &str) -> io::Result<Self> {
        match name.trim() {
            "linear" => Ok(Self::Linear),
            "swiglu_res_1" => Ok(Self::SwiGluRes1),
            "swiglu_res_2" => Ok(Self::SwiGluRes2),
            other => Err(invalid_data(format!(
                "unsupported trunk_arch `{other}` (expected linear, swiglu_res_1, or swiglu_res_2)"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::SwiGluRes1 => "swiglu_res_1",
            Self::SwiGluRes2 => "swiglu_res_2",
        }
    }

    pub const fn num_blocks(self) -> usize {
        match self {
            Self::Linear => 0,
            Self::SwiGluRes1 => 1,
            Self::SwiGluRes2 => 2,
        }
    }
}

/// Template controlling how a dynamic choice probe renders its ephemeral suffix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SuffixTemplate {
    pub header: String,
    pub option_line: String,
    pub footer: String,
}

impl Default for SuffixTemplate {
    fn default() -> Self {
        Self {
            header: "\n[DECIDE]\nQ: {question}\n".to_string(),
            option_line: "({idx}) {text} [MARK]\n".to_string(),
            footer: "[EVAL]".to_string(),
        }
    }
}

/// Borrowed hidden vectors at a single token position for `DecisionHead` evaluation.
#[derive(Clone, Copy, Debug, Default)]
pub struct TapVectors<'a> {
    pub fout: Option<&'a [f32]>,
    pub loop2: Option<&'a [f32]>,
    pub loop3: Option<&'a [f32]>,
}

impl<'a> TapVectors<'a> {
    pub fn get(&self, source: TapSource) -> Option<&'a [f32]> {
        match source {
            TapSource::Fout => self.fout,
            TapSource::Loop2 => self.loop2,
            TapSource::Loop3 => self.loop3,
        }
    }
}

/// Metadata summary exposed by `GET /v1/heads`.
#[derive(Clone, Debug)]
pub struct HeadMeta {
    pub name: String,
    pub schema_version: String,
    pub model_id: String,
    pub d_model: usize,
    pub d_in: usize,
    pub d_trunk: usize,
    pub d_ff: usize,
    pub trunk_arch: TrunkArch,
    pub tap_sources: Vec<TapSource>,
    pub tap_combine: TapCombine,
    pub config_sha256: String,
    pub weight_bytes: usize,
}

#[derive(Clone, Debug)]
struct Linear {
    out_features: usize,
    in_features: usize,
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
}

impl Linear {
    fn forward(&self, x: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.in_features);
        let mut out = vec![0.0f32; self.out_features];
        self.forward_into(x, &mut out);
        out
    }

    fn forward_into(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_features);
        debug_assert_eq!(out.len(), self.out_features);
        for (r, dst) in out.iter_mut().enumerate() {
            let row = &self.weight[r * self.in_features..(r + 1) * self.in_features];
            let mut acc = 0.0f32;
            for (&w, &v) in row.iter().zip(x.iter()) {
                acc += w * v;
            }
            if let Some(bias) = &self.bias {
                acc += bias[r];
            }
            *dst = acc;
        }
    }
}

#[derive(Clone, Debug)]
struct SwiGluBlock {
    norm: Vec<f32>,
    w_gate: Linear,
    w_up: Linear,
    w_down: Linear,
}

#[derive(Clone, Debug)]
enum TipHead {
    Categorical {
        name: String,
        labels: Vec<String>,
        linear: Linear,
        temperature: f32,
    },
    Multilabel {
        name: String,
        labels: Vec<String>,
        linear: Linear,
        temperatures: Vec<f32>,
    },
    BinnedScore {
        name: String,
        group: Option<String>,
        bin_centers: Vec<f32>,
        linear: Linear,
        temperature: f32,
    },
}

impl TipHead {
    fn name(&self) -> &str {
        match self {
            Self::Categorical { name, .. }
            | Self::Multilabel { name, .. }
            | Self::BinnedScore { name, .. } => name,
        }
    }

    fn group(&self) -> Option<&str> {
        match self {
            Self::BinnedScore { group, .. } => group.as_deref(),
            _ => None,
        }
    }

    fn kind_str(&self) -> &'static str {
        match self {
            Self::Categorical { .. } => "categorical",
            Self::Multilabel { .. } => "multilabel",
            Self::BinnedScore { .. } => "binned_score",
        }
    }
}

#[derive(Clone, Debug)]
struct DynamicChoiceHead {
    name: String,
    q_proj: Linear,
    opt_proj: Linear,
    opt_bias: Option<Vec<f32>>,
    d_proj: usize,
    scale_factor: f32,
    temperature: f32,
    k_min: usize,
    k_max: usize,
    max_probe_tokens: usize,
    suffix_template: SuffixTemplate,
}

/// Public read-only view of a loaded `dynamic_choice` head configuration.
#[derive(Clone, Copy, Debug)]
pub struct ChoiceHeadConfig<'a> {
    pub name: &'a str,
    pub k_min: usize,
    pub k_max: usize,
    pub max_probe_tokens: usize,
    pub suffix_template: &'a SuffixTemplate,
}

/// Parsed CLI `--decision-head <name>=<weights.safetensors>[:<config.json>]` specification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecisionHeadSpec {
    pub name: String,
    pub weights_path: PathBuf,
    pub config_path: Option<PathBuf>,
}

impl DecisionHeadSpec {
    pub fn parse(raw: &str) -> io::Result<Self> {
        let Some((name, rest)) = raw.split_once('=') else {
            return Err(invalid_input(format!(
                "invalid --decision-head `{raw}`: expected `<name>=<weights.safetensors>[:<config.json>]`"
            )));
        };
        let name = name.trim();
        if name.is_empty()
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        {
            return Err(invalid_input(format!(
                "invalid --decision-head name `{name}`: must be non-empty ASCII [A-Za-z0-9._-]"
            )));
        }
        let rest = rest.trim();
        if rest.is_empty() {
            return Err(invalid_input(format!(
                "invalid --decision-head `{raw}`: weights path is empty"
            )));
        }
        let (weights_str, config_path) = match rest.rsplit_once(':') {
            Some((w, c)) if !w.is_empty() && !c.is_empty() => (w, Some(PathBuf::from(c))),
            _ => (rest, None),
        };
        Ok(Self {
            name: name.to_string(),
            weights_path: PathBuf::from(weights_str),
            config_path,
        })
    }
}

#[derive(Clone, Debug)]
pub struct CategoricalOutput {
    pub labels: Vec<String>,
    pub probs: Vec<f32>,
    pub selected: String,
    pub entropy: f32,
    pub temperature: f32,
}

#[derive(Clone, Debug)]
pub struct MultilabelOutput {
    pub labels: Vec<String>,
    pub probs: Vec<f32>,
    pub temperatures: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct BinnedScoreOutput {
    pub group: Option<String>,
    pub bin_centers: Vec<f32>,
    pub probs: Vec<f32>,
    pub expected: f32,
    pub std: f32,
    pub entropy: f32,
    pub temperature: f32,
}

#[derive(Clone, Debug)]
pub enum TipHeadOutput {
    Categorical {
        name: String,
        output: CategoricalOutput,
    },
    Multilabel {
        name: String,
        output: MultilabelOutput,
    },
    BinnedScore {
        name: String,
        output: BinnedScoreOutput,
    },
}

#[derive(Clone, Debug, Default)]
pub struct TipEvaluation {
    pub outputs: Vec<TipHeadOutput>,
}

impl TipEvaluation {
    pub fn to_json(&self) -> Value {
        let mut rubrics = Map::new();
        for item in &self.outputs {
            match item {
                TipHeadOutput::Categorical { name, output } => {
                    let mut probs = Map::new();
                    for (lbl, &p) in output.labels.iter().zip(&output.probs) {
                        probs.insert(lbl.clone(), json!(p));
                    }
                    rubrics.insert(
                        name.clone(),
                        json!({
                            "labels": output.labels,
                            "probs": probs,
                            "selected": output.selected,
                            "entropy": output.entropy,
                            "temperature": output.temperature,
                        }),
                    );
                }
                TipHeadOutput::Multilabel { name, output } => {
                    let mut probs = Map::new();
                    let mut temps = Map::new();
                    for (i, lbl) in output.labels.iter().enumerate() {
                        probs.insert(lbl.clone(), json!(output.probs[i]));
                        temps.insert(lbl.clone(), json!(output.temperatures[i]));
                    }
                    rubrics.insert(
                        name.clone(),
                        json!({
                            "type": "multilabel_sigmoid",
                            "labels": output.labels,
                            "probs": probs,
                            "temperatures": temps,
                        }),
                    );
                }
                TipHeadOutput::BinnedScore { name, output } => {
                    let val = json!({
                        "bin_centers": output.bin_centers,
                        "probs": output.probs,
                        "expected": output.expected,
                        "std": output.std,
                        "entropy": output.entropy,
                        "temperature": output.temperature,
                    });
                    if let Some(group) = &output.group {
                        let entry = rubrics
                            .entry(group.clone())
                            .or_insert_with(|| Value::Object(Map::new()));
                        if let Value::Object(map) = entry {
                            map.insert(name.clone(), val);
                        }
                    } else {
                        rubrics.insert(name.clone(), val);
                    }
                }
            }
        }
        Value::Object(rubrics)
    }
}

#[derive(Clone, Debug)]
pub struct ChoiceOutput {
    pub probs: Vec<f32>,
    pub selected_index: usize,
    pub entropy: f32,
    pub temperature: f32,
}

/// Loaded FP32 decision head ready for CPU evaluation on hidden tap vectors.
#[derive(Debug)]
pub struct DecisionHead {
    meta: HeadMeta,
    norm_eps: f32,
    tap_norms: Vec<Option<Vec<f32>>>,
    tap_weights: Option<Vec<f32>>,
    in_norm: Vec<f32>,
    in_proj: Option<Linear>,
    blocks: Vec<SwiGluBlock>,
    out_norm: Option<Vec<f32>>,
    tip_heads: Vec<TipHead>,
    dynamic_choice: Option<DynamicChoiceHead>,
}

struct ParsedTensor<'a> {
    dtype: String,
    shape: Vec<usize>,
    bytes: &'a [u8],
}

impl DecisionHead {
    /// Load and validate a `head.safetensors` file (and optional companion config JSON).
    pub fn load(
        name: impl Into<String>,
        weights_path: &Path,
        config_path: Option<&Path>,
    ) -> io::Result<Self> {
        let bytes = fs::read(weights_path)?;
        let config_json = match config_path {
            Some(path) => {
                let raw = fs::read_to_string(path)?;
                let val: Value = serde_json::from_str(&raw).map_err(|e| {
                    invalid_data(format!(
                        "invalid decision head config JSON `{}`: {e}",
                        path.display()
                    ))
                })?;
                Some(val)
            }
            None => None,
        };
        Self::from_safetensors_bytes(name, &bytes, config_json.as_ref())
    }

    /// Parse and validate a `DecisionHead` from raw `.safetensors` bytes.
    pub fn from_safetensors_bytes(
        name: impl Into<String>,
        bytes: &[u8],
        config_json: Option<&Value>,
    ) -> io::Result<Self> {
        let name = name.into();
        if bytes.len() < 8 {
            return Err(invalid_data("safetensors file shorter than 8-byte header length"));
        }
        let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let data_start = 8usize
            .checked_add(header_len)
            .ok_or_else(|| invalid_data("safetensors header length overflow"))?;
        if data_start > bytes.len() {
            return Err(invalid_data(format!(
                "safetensors header length {header_len} exceeds file size {}",
                bytes.len()
            )));
        }
        let header: Map<String, Value> = serde_json::from_slice(&bytes[8..data_start])
            .map_err(|e| invalid_data(format!("invalid safetensors JSON header: {e}")))?;
        let payload = &bytes[data_start..];

        let meta_obj = header
            .get("__metadata__")
            .and_then(Value::as_object)
            .ok_or_else(|| invalid_data("safetensors missing `__metadata__` object"))?;

        let mut meta_map: HashMap<&str, &str> = HashMap::with_capacity(meta_obj.len());
        for (k, v) in meta_obj {
            let s = v.as_str().ok_or_else(|| {
                invalid_data(format!("safetensors __metadata__.{k} must be a string"))
            })?;
            meta_map.insert(k.as_str(), s);
        }
        for &req in &REQUIRED_METADATA_KEYS {
            if !meta_map.contains_key(req) {
                return Err(invalid_data(format!(
                    "safetensors __metadata__ missing required key `{req}`"
                )));
            }
        }

        let schema_version = meta_map["schema_version"].to_string();
        if schema_version != SCHEMA_VERSION {
            return Err(invalid_data(format!(
                "unsupported decision head schema_version `{schema_version}` (expected `{SCHEMA_VERSION}`)"
            )));
        }
        let model_id = meta_map["model_id"].to_string();
        let d_model = parse_meta_usize(meta_map["d_model"], "d_model")?;
        if d_model != E {
            return Err(invalid_data(format!(
                "decision head d_model={d_model} does not match backbone hidden dim E={E}"
            )));
        }
        let d_in = parse_meta_usize(meta_map["d_in"], "d_in")?;
        let d_trunk = parse_meta_usize(meta_map["d_trunk"], "d_trunk")?;
        let d_ff = parse_meta_usize(meta_map["d_ff"], "d_ff")?;
        let trunk_arch = TrunkArch::parse(meta_map["trunk_arch"])?;
        let tap_sources = parse_tap_sources(meta_map["tap_sources"])?;
        let tap_combine = TapCombine::parse(meta_map["tap_combine"])?;
        let config_sha256 = meta_map["config_sha256"].to_string();

        let expected_d_in = match tap_combine {
            TapCombine::Concat => d_model * tap_sources.len(),
            TapCombine::WeightedSum => d_model,
        };
        if d_in != expected_d_in {
            return Err(invalid_data(format!(
                "decision head d_in={d_in} inconsistent with tap_sources={tap_sources:?} + tap_combine={}",
                tap_combine.as_str()
            )));
        }
        if d_trunk == 0 {
            return Err(invalid_data("decision head d_trunk must be > 0"));
        }
        if trunk_arch.num_blocks() > 0 && d_ff == 0 {
            return Err(invalid_data(format!(
                "trunk_arch `{}` requires d_ff > 0",
                trunk_arch.as_str()
            )));
        }

        let norm_eps = if let Some(raw_eps) = meta_map.get("norm_eps") {
            let v: f32 = raw_eps.trim().parse().map_err(|_| {
                invalid_data(format!("invalid norm_eps metadata `{raw_eps}`"))
            })?;
            if !v.is_finite() || v <= 0.0 {
                return Err(invalid_data(format!("norm_eps must be finite > 0, got {v}")));
            }
            v
        } else if let Some(v) = config_json
            .and_then(|c| c.get("trunk"))
            .and_then(|t| t.get("norm_eps"))
            .and_then(Value::as_f64)
        {
            v as f32
        } else {
            DEFAULT_NORM_EPS
        };

        if let Some(cfg) = config_json {
            validate_against_config(
                cfg,
                &schema_version,
                d_model,
                d_in,
                d_trunk,
                d_ff,
                trunk_arch,
                &tap_sources,
                tap_combine,
            )?;
        }

        let heads_spec_val: Value = serde_json::from_str(meta_map["heads_spec"]).map_err(|e| {
            invalid_data(format!("invalid JSON in __metadata__.heads_spec: {e}"))
        })?;
        let heads_spec_arr = heads_spec_val.as_array().ok_or_else(|| {
            invalid_data("__metadata__.heads_spec must be a JSON array")
        })?;
        if heads_spec_arr.is_empty() {
            return Err(invalid_data("__metadata__.heads_spec must not be empty"));
        }

        // Index all tensors in the safetensors header.
        let mut tensors: HashMap<&str, ParsedTensor<'_>> = HashMap::with_capacity(header.len());
        for (tname, val) in &header {
            if tname == "__metadata__" {
                continue;
            }
            let obj = val.as_object().ok_or_else(|| {
                invalid_data(format!("tensor `{tname}` descriptor must be a JSON object"))
            })?;
            let dtype = obj
                .get("dtype")
                .and_then(Value::as_str)
                .ok_or_else(|| invalid_data(format!("tensor `{tname}` missing string `dtype`")))?
                .to_string();
            let shape_arr = obj
                .get("shape")
                .and_then(Value::as_array)
                .ok_or_else(|| invalid_data(format!("tensor `{tname}` missing array `shape`")))?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            for d in shape_arr {
                let dim = d
                    .as_u64()
                    .and_then(|u| usize::try_from(u).ok())
                    .ok_or_else(|| invalid_data(format!("tensor `{tname}` invalid shape dim")))?;
                shape.push(dim);
            }
            let offsets = obj
                .get("data_offsets")
                .and_then(Value::as_array)
                .filter(|a| a.len() == 2)
                .ok_or_else(|| invalid_data(format!("tensor `{tname}` invalid data_offsets")))?;
            let lo = offsets[0]
                .as_u64()
                .and_then(|u| usize::try_from(u).ok())
                .ok_or_else(|| invalid_data(format!("tensor `{tname}` invalid start offset")))?;
            let hi = offsets[1]
                .as_u64()
                .and_then(|u| usize::try_from(u).ok())
                .ok_or_else(|| invalid_data(format!("tensor `{tname}` invalid end offset")))?;
            if lo > hi || hi > payload.len() {
                return Err(invalid_data(format!(
                    "tensor `{tname}` data_offsets [{lo}, {hi}] out of bounds (payload={})",
                    payload.len()
                )));
            }
            tensors.insert(
                tname.as_str(),
                ParsedTensor {
                    dtype,
                    shape,
                    bytes: &payload[lo..hi],
                },
            );
        }

        // Optional per-tap RMSNorm weights (when multi-tap).
        let mut tap_norms = Vec::with_capacity(tap_sources.len());
        for &src in &tap_sources {
            let key = format!("tap.norm.{}.weight", src.as_str());
            if tensors.contains_key(key.as_str()) {
                tap_norms.push(Some(load_tensor_f32(&tensors, &key, &[d_model])?));
            } else {
                tap_norms.push(None);
            }
        }
        let tap_weights = match tap_combine {
            TapCombine::WeightedSum => Some(load_tensor_f32(
                &tensors,
                "tap.weights",
                &[tap_sources.len()],
            )?),
            TapCombine::Concat => None,
        };

        let in_norm = load_tensor_f32(&tensors, "trunk.in_norm.weight", &[d_in])?;
        let in_proj = if d_in != d_trunk || tensors.contains_key("trunk.in_proj.weight") {
            let weight = load_tensor_f32(&tensors, "trunk.in_proj.weight", &[d_trunk, d_in])?;
            let bias = if tensors.contains_key("trunk.in_proj.bias") {
                Some(load_tensor_f32(&tensors, "trunk.in_proj.bias", &[d_trunk])?)
            } else {
                None
            };
            Some(Linear {
                out_features: d_trunk,
                in_features: d_in,
                weight,
                bias,
            })
        } else {
            None
        };

        let num_blocks = trunk_arch.num_blocks();
        let mut blocks = Vec::with_capacity(num_blocks);
        for i in 0..num_blocks {
            let norm = load_tensor_f32(
                &tensors,
                &format!("trunk.blocks.{i}.norm.weight"),
                &[d_trunk],
            )?;
            let w_gate = Linear {
                out_features: d_ff,
                in_features: d_trunk,
                weight: load_tensor_f32(
                    &tensors,
                    &format!("trunk.blocks.{i}.w_gate.weight"),
                    &[d_ff, d_trunk],
                )?,
                bias: None,
            };
            let w_up = Linear {
                out_features: d_ff,
                in_features: d_trunk,
                weight: load_tensor_f32(
                    &tensors,
                    &format!("trunk.blocks.{i}.w_up.weight"),
                    &[d_ff, d_trunk],
                )?,
                bias: None,
            };
            let w_down = Linear {
                out_features: d_trunk,
                in_features: d_ff,
                weight: load_tensor_f32(
                    &tensors,
                    &format!("trunk.blocks.{i}.w_down.weight"),
                    &[d_trunk, d_ff],
                )?,
                bias: None,
            };
            blocks.push(SwiGluBlock {
                norm,
                w_gate,
                w_up,
                w_down,
            });
        }

        let out_norm = if num_blocks > 0 || tensors.contains_key("trunk.out_norm.weight") {
            Some(load_tensor_f32(&tensors, "trunk.out_norm.weight", &[d_trunk])?)
        } else {
            None
        };

        // Load all heads strictly from __metadata__.heads_spec.
        let mut tip_heads: Vec<TipHead> = Vec::new();
        let mut dynamic_choice: Option<DynamicChoiceHead> = None;
        let mut seen_names: BTreeSet<String> = BTreeSet::new();

        for (idx, entry) in heads_spec_arr.iter().enumerate() {
            let obj = entry.as_object().ok_or_else(|| {
                invalid_data(format!("heads_spec[{idx}] must be a JSON object"))
            })?;
            let h_name = obj
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| {
                    invalid_data(format!("heads_spec[{idx}] missing non-empty string `name`"))
                })?
                .to_string();
            let kind = obj
                .get("kind")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    invalid_data(format!("heads_spec[{idx}] (`{h_name}`) missing string `kind`"))
                })?;
            let prefix = obj
                .get("tensor_prefix")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| format!("heads.{h_name}"));

            let unique_key = match obj.get("group").and_then(Value::as_str) {
                Some(g) if !g.is_empty() => format!("{g}/{h_name}"),
                _ => h_name.clone(),
            };
            if !seen_names.insert(unique_key.clone()) {
                return Err(invalid_data(format!(
                    "duplicate head entry `{unique_key}` in heads_spec"
                )));
            }

            match kind {
                "categorical" => {
                    let labels = parse_string_list(obj.get("labels"), &format!("heads_spec[{idx}].labels"))?;
                    if labels.len() < 2 {
                        return Err(invalid_data(format!(
                            "categorical head `{h_name}` requires >= 2 labels"
                        )));
                    }
                    let (linear, temperature) =
                        load_required_categorical(&tensors, &prefix, labels.len(), d_trunk)?;
                    tip_heads.push(TipHead::Categorical {
                        name: h_name,
                        labels,
                        linear,
                        temperature,
                    });
                }
                "multilabel" => {
                    let labels = parse_string_list(obj.get("labels"), &format!("heads_spec[{idx}].labels"))?;
                    if labels.is_empty() {
                        return Err(invalid_data(format!(
                            "multilabel head `{h_name}` requires >= 1 label"
                        )));
                    }
                    let (linear, temperatures) =
                        load_required_multilabel(&tensors, &prefix, labels.len(), d_trunk)?;
                    tip_heads.push(TipHead::Multilabel {
                        name: h_name,
                        labels,
                        linear,
                        temperatures,
                    });
                }
                "binned_score" => {
                    let bin_centers = parse_f32_list(
                        obj.get("bin_centers"),
                        &format!("heads_spec[{idx}].bin_centers"),
                    )?;
                    if bin_centers.len() < 2 {
                        return Err(invalid_data(format!(
                            "binned_score head `{h_name}` requires >= 2 bin_centers"
                        )));
                    }
                    let group = match obj.get("group") {
                        None | Some(Value::Null) => None,
                        Some(Value::String(s)) if !s.trim().is_empty() => Some(s.clone()),
                        Some(_) => {
                            return Err(invalid_data(format!(
                                "binned_score head `{h_name}` `group` must be a non-empty string or null"
                            )));
                        }
                    };
                    let (linear, temperature) =
                        load_required_categorical(&tensors, &prefix, bin_centers.len(), d_trunk)?;
                    tip_heads.push(TipHead::BinnedScore {
                        name: h_name,
                        group,
                        bin_centers,
                        linear,
                        temperature,
                    });
                }
                "dynamic_choice" => {
                    if dynamic_choice.is_some() {
                        return Err(invalid_data(
                            "heads_spec may declare at most one `dynamic_choice` head",
                        ));
                    }
                    let choice = load_dynamic_choice(&tensors, &h_name, &prefix, obj, d_trunk)?;
                    dynamic_choice = Some(choice);
                }
                other => {
                    return Err(invalid_data(format!(
                        "heads_spec[{idx}] (`{h_name}`) unsupported kind `{other}` (expected categorical, multilabel, binned_score, or dynamic_choice)"
                    )));
                }
            }
        }

        let meta = HeadMeta {
            name,
            schema_version,
            model_id,
            d_model,
            d_in,
            d_trunk,
            d_ff,
            trunk_arch,
            tap_sources,
            tap_combine,
            config_sha256,
            weight_bytes: bytes.len(),
        };

        Ok(Self {
            meta,
            norm_eps,
            tap_norms,
            tap_weights,
            in_norm,
            in_proj,
            blocks,
            out_norm,
            tip_heads,
            dynamic_choice,
        })
    }

    pub fn meta(&self) -> &HeadMeta {
        &self.meta
    }

    pub fn required_sources(&self) -> &[TapSource] {
        &self.meta.tap_sources
    }

    pub fn supports_choice(&self) -> bool {
        self.dynamic_choice.is_some()
    }

    pub fn choice_config(&self) -> Option<ChoiceHeadConfig<'_>> {
        self.dynamic_choice.as_ref().map(|c| ChoiceHeadConfig {
            name: &c.name,
            k_min: c.k_min,
            k_max: c.k_max,
            max_probe_tokens: c.max_probe_tokens,
            suffix_template: &c.suffix_template,
        })
    }

    /// Top-level rubric names exposed by this head (using group name for grouped `binned_score` heads).
    pub fn rubric_names(&self) -> Vec<String> {
        let mut out = Vec::new();
        for h in &self.tip_heads {
            let key = h.group().unwrap_or_else(|| h.name());
            if !out.iter().any(|existing: &String| existing == key) {
                out.push(key.to_string());
            }
        }
        out
    }

    pub fn info_json(&self) -> Value {
        let sources: Vec<&str> = self.meta.tap_sources.iter().map(|s| s.as_str()).collect();
        let mut head_entries = Vec::with_capacity(self.tip_heads.len() + usize::from(self.dynamic_choice.is_some()));
        for h in &self.tip_heads {
            let mut m = Map::new();
            m.insert("name".into(), json!(h.name()));
            m.insert("kind".into(), json!(h.kind_str()));
            if let Some(g) = h.group() {
                m.insert("group".into(), json!(g));
            }
            head_entries.push(Value::Object(m));
        }
        if let Some(c) = &self.dynamic_choice {
            head_entries.push(json!({
                "name": c.name,
                "kind": "dynamic_choice",
                "k_min": c.k_min,
                "k_max": c.k_max,
                "max_probe_tokens": c.max_probe_tokens,
            }));
        }
        json!({
            "name": self.meta.name,
            "schema_version": self.meta.schema_version,
            "model_id": self.meta.model_id,
            "d_model": self.meta.d_model,
            "tap_sources": sources,
            "tap_combine": self.meta.tap_combine.as_str(),
            "trunk_arch": self.meta.trunk_arch.as_str(),
            "rubrics": self.rubric_names(),
            "heads": head_entries,
            "supports_choice": self.supports_choice(),
            "weight_bytes": self.meta.weight_bytes,
            "config_sha256": self.meta.config_sha256,
        })
    }

    /// Run tap fusion + shared trunk (`RMSNorm -> optional in_proj -> SwiGLU blocks -> optional out_norm`).
    pub fn forward_trunk(&self, taps: &TapVectors<'_>) -> io::Result<Vec<f32>> {
        let d_model = self.meta.d_model;
        let mut sources = Vec::with_capacity(self.meta.tap_sources.len());
        for (idx, &src) in self.meta.tap_sources.iter().enumerate() {
            let raw = taps.get(src).ok_or_else(|| {
                invalid_data(format!(
                    "missing required tap vector `{}` for head `{}`",
                    src.as_str(),
                    self.meta.name
                ))
            })?;
            if raw.len() != d_model {
                return Err(invalid_data(format!(
                    "tap `{}` length {} != d_model {}",
                    src.as_str(),
                    raw.len(),
                    d_model
                )));
            }
            let normed = if let Some(w) = &self.tap_norms[idx] {
                rmsnorm(raw, w, self.norm_eps)
            } else {
                raw.to_vec()
            };
            sources.push(normed);
        }

        let combined = match self.meta.tap_combine {
            TapCombine::Concat => {
                if sources.len() == 1 {
                    sources.into_iter().next().unwrap()
                } else {
                    let mut cat = Vec::with_capacity(self.meta.d_in);
                    for v in sources {
                        cat.extend_from_slice(&v);
                    }
                    cat
                }
            }
            TapCombine::WeightedSum => {
                let raw_w = self
                    .tap_weights
                    .as_ref()
                    .expect("tap.weights validated on load");
                let alpha = softmax_unit(raw_w);
                let mut acc = vec![0.0f32; d_model];
                for (&a, src) in alpha.iter().zip(&sources) {
                    for (dst, &v) in acc.iter_mut().zip(src.iter()) {
                        *dst += a * v;
                    }
                }
                acc
            }
        };

        let mut x = rmsnorm(&combined, &self.in_norm, self.norm_eps);
        if let Some(proj) = &self.in_proj {
            x = proj.forward(&x);
        }

        if !self.blocks.is_empty() {
            let mut g = vec![0.0f32; self.meta.d_ff];
            let mut v = vec![0.0f32; self.meta.d_ff];
            let mut delta = vec![0.0f32; self.meta.d_trunk];
            for blk in &self.blocks {
                let u = rmsnorm(&x, &blk.norm, self.norm_eps);
                blk.w_gate.forward_into(&u, &mut g);
                blk.w_up.forward_into(&u, &mut v);
                for (gj, &vj) in g.iter_mut().zip(v.iter()) {
                    *gj = silu(*gj) * vj;
                }
                blk.w_down.forward_into(&g, &mut delta);
                for (xj, &dj) in x.iter_mut().zip(delta.iter()) {
                    *xj += dj;
                }
            }
        }

        if let Some(out_norm) = &self.out_norm {
            x = rmsnorm(&x, out_norm, self.norm_eps);
        }
        Ok(x)
    }

    /// Validate requested tip-tap rubric names (matching head `name` or `binned_score` `group`).
    pub fn validate_rubrics(&self, rubrics: Option<&[String]>) -> io::Result<()> {
        self.select_tip_indices(rubrics).map(|_| ())
    }

    fn select_tip_indices(&self, rubrics: Option<&[String]>) -> io::Result<Vec<usize>> {
        match rubrics {
            None => Ok((0..self.tip_heads.len()).collect()),
            Some(list) if list.is_empty() => Ok((0..self.tip_heads.len()).collect()),
            Some(list) => {
                let mut selected = vec![false; self.tip_heads.len()];
                for req in list {
                    let mut matched = false;
                    for (idx, h) in self.tip_heads.iter().enumerate() {
                        if h.name() == req || h.group() == Some(req.as_str()) {
                            selected[idx] = true;
                            matched = true;
                        }
                    }
                    if !matched {
                        return Err(invalid_input(format!(
                            "unknown tip rubric `{req}` (available: {:?})",
                            self.rubric_names()
                        )));
                    }
                }
                Ok(selected
                    .into_iter()
                    .enumerate()
                    .filter_map(|(i, keep)| keep.then_some(i))
                    .collect())
            }
        }
    }

    /// Evaluate loaded tip-tap rubrics (`M = 0`). When `rubrics` is `None` or empty, evaluates
    /// all loaded tip rubrics (returning an empty `TipEvaluation` for choice-only heads).
    pub fn eval_tip(
        &self,
        taps: &TapVectors<'_>,
        rubrics: Option<&[String]>,
    ) -> io::Result<TipEvaluation> {
        let indices = self.select_tip_indices(rubrics)?;
        if indices.is_empty() {
            return Ok(TipEvaluation::default());
        }
        let z = self.forward_trunk(taps)?;
        let mut outputs = Vec::with_capacity(indices.len());

        for idx in indices {
            match &self.tip_heads[idx] {
                TipHead::Categorical {
                    name,
                    labels,
                    linear,
                    temperature,
                } => {
                    let logits = linear.forward(&z);
                    let (probs, entropy) = softmax_temp(&logits, *temperature);
                    let selected = labels[argmax(&probs)].clone();
                    outputs.push(TipHeadOutput::Categorical {
                        name: name.clone(),
                        output: CategoricalOutput {
                            labels: labels.clone(),
                            probs,
                            selected,
                            entropy,
                            temperature: *temperature,
                        },
                    });
                }
                TipHead::Multilabel {
                    name,
                    labels,
                    linear,
                    temperatures,
                } => {
                    let logits = linear.forward(&z);
                    let mut probs = Vec::with_capacity(labels.len());
                    for i in 0..labels.len() {
                        probs.push(sigmoid(logits[i] / temperatures[i]));
                    }
                    outputs.push(TipHeadOutput::Multilabel {
                        name: name.clone(),
                        output: MultilabelOutput {
                            labels: labels.clone(),
                            probs,
                            temperatures: temperatures.clone(),
                        },
                    });
                }
                TipHead::BinnedScore {
                    name,
                    group,
                    bin_centers,
                    linear,
                    temperature,
                } => {
                    let logits = linear.forward(&z);
                    let (probs, entropy) = softmax_temp(&logits, *temperature);
                    let mut expected = 0.0f32;
                    for (&p, &c) in probs.iter().zip(bin_centers.iter()) {
                        expected += p * c;
                    }
                    let mut var = 0.0f32;
                    for (&p, &c) in probs.iter().zip(bin_centers.iter()) {
                        let diff = c - expected;
                        var += p * diff * diff;
                    }
                    outputs.push(TipHeadOutput::BinnedScore {
                        name: name.clone(),
                        output: BinnedScoreOutput {
                            group: group.clone(),
                            bin_centers: bin_centers.clone(),
                            probs,
                            expected,
                            std: var.max(0.0).sqrt(),
                            entropy,
                            temperature: *temperature,
                        },
                    });
                }
            }
        }
        Ok(TipEvaluation { outputs })
    }

    /// Evaluate the dynamic bilinear + self-bias choice scorer (`K in k_min..=k_max`).
    pub fn eval_choice(
        &self,
        query_taps: &TapVectors<'_>,
        option_taps: &[TapVectors<'_>],
    ) -> io::Result<ChoiceOutput> {
        let Some(head) = &self.dynamic_choice else {
            return Err(invalid_input(
                "head does not include `dynamic_choice` weights",
            ));
        };
        if !(head.k_min..=head.k_max).contains(&option_taps.len()) {
            return Err(invalid_input(format!(
                "dynamic_choice requires {}..={} options, got {}",
                head.k_min,
                head.k_max,
                option_taps.len()
            )));
        }
        let z_q = self.forward_trunk(query_taps)?;
        let q = head.q_proj.forward(&z_q);
        let mut scores = Vec::with_capacity(option_taps.len());
        let mut k = vec![0.0f32; head.d_proj];
        for opt in option_taps {
            let z_o = self.forward_trunk(opt)?;
            head.opt_proj.forward_into(&z_o, &mut k);
            let mut dot_qk = 0.0f32;
            for (&qv, &kv) in q.iter().zip(k.iter()) {
                dot_qk += qv * kv;
            }
            let mut score = dot_qk * head.scale_factor;
            if let Some(u) = &head.opt_bias {
                let mut bias_dot = 0.0f32;
                for (&uv, &zv) in u.iter().zip(z_o.iter()) {
                    bias_dot += uv * zv;
                }
                score += bias_dot;
            }
            scores.push(score);
        }
        let (probs, entropy) = softmax_temp(&scores, head.temperature);
        let selected_index = argmax(&probs);
        Ok(ChoiceOutput {
            probs,
            selected_index,
            entropy,
            temperature: head.temperature,
        })
    }
}

#[inline]
fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    debug_assert_eq!(x.len(), w.len());
    let mut sum_sq = 0.0f32;
    for &v in x {
        sum_sq += v * v;
    }
    let inv_rms = 1.0f32 / (sum_sq / (x.len() as f32) + eps).sqrt();
    let mut out = Vec::with_capacity(x.len());
    for (&v, &wj) in x.iter().zip(w.iter()) {
        out.push(v * inv_rms * wj);
    }
    out
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0f32 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x).exp())
}

fn softmax_unit(logits: &[f32]) -> Vec<f32> {
    softmax_temp(logits, 1.0).0
}

fn softmax_temp(logits: &[f32], temp: f32) -> (Vec<f32>, f32) {
    let inv_t = 1.0f32 / temp;
    let mut max_v = f32::NEG_INFINITY;
    for &z in logits {
        let s = z * inv_t;
        if s > max_v {
            max_v = s;
        }
    }
    let mut probs = Vec::with_capacity(logits.len());
    let mut sum = 0.0f32;
    for &z in logits {
        let e = (z * inv_t - max_v).exp();
        probs.push(e);
        sum += e;
    }
    let inv_sum = 1.0f32 / sum;
    let mut entropy = 0.0f32;
    for p in &mut probs {
        *p *= inv_sum;
        entropy -= *p * p.max(1e-12f32).ln();
    }
    (probs, entropy)
}

fn argmax(vals: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in vals.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

fn invalid_data(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

fn invalid_input(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, msg.into())
}

fn parse_meta_usize(raw: &str, key: &str) -> io::Result<usize> {
    raw.trim()
        .parse::<usize>()
        .map_err(|_| invalid_data(format!("invalid integer metadata `{key}`=`{raw}`")))
}

fn parse_tap_sources(raw: &str) -> io::Result<Vec<TapSource>> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let src = TapSource::parse(trimmed)?;
        if out.contains(&src) {
            return Err(invalid_data(format!(
                "duplicate tap source `{}` in tap_sources `{raw}`",
                src.as_str()
            )));
        }
        out.push(src);
    }
    if out.is_empty() {
        return Err(invalid_data("tap_sources metadata must not be empty"));
    }
    Ok(out)
}

fn parse_string_list(val: Option<&Value>, ctx: &str) -> io::Result<Vec<String>> {
    let arr = val
        .and_then(Value::as_array)
        .ok_or_else(|| invalid_data(format!("{ctx} must be an array of strings")))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let s = item
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| invalid_data(format!("{ctx}[{i}] must be a non-empty string")))?;
        out.push(s.to_string());
    }
    Ok(out)
}

fn parse_f32_list(val: Option<&Value>, ctx: &str) -> io::Result<Vec<f32>> {
    let arr = val
        .and_then(Value::as_array)
        .ok_or_else(|| invalid_data(format!("{ctx} must be an array of numbers")))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let n = item
            .as_f64()
            .filter(|x| x.is_finite())
            .ok_or_else(|| invalid_data(format!("{ctx}[{i}] must be a finite number")))?;
        out.push(n as f32);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn validate_against_config(
    cfg: &Value,
    schema_version: &str,
    d_model: usize,
    d_in: usize,
    d_trunk: usize,
    d_ff: usize,
    trunk_arch: TrunkArch,
    tap_sources: &[TapSource],
    tap_combine: TapCombine,
) -> io::Result<()> {
    if let Some(sv) = cfg.get("schema_version").and_then(Value::as_str) {
        if sv != schema_version {
            return Err(invalid_data(format!(
                "config schema_version `{sv}` != safetensors `{schema_version}`"
            )));
        }
    }
    if let Some(dm) = cfg
        .get("backbone")
        .and_then(|b| b.get("d_model"))
        .and_then(Value::as_u64)
    {
        if dm as usize != d_model {
            return Err(invalid_data(format!(
                "config d_model={dm} != safetensors d_model={d_model}"
            )));
        }
    }
    if let Some(trunk) = cfg.get("trunk") {
        if let Some(arch) = trunk.get("arch").and_then(Value::as_str) {
            if arch != trunk_arch.as_str() {
                return Err(invalid_data(format!(
                    "config trunk.arch `{arch}` != safetensors `{}`",
                    trunk_arch.as_str()
                )));
            }
        }
        for (field, actual) in [("d_in", d_in), ("d_trunk", d_trunk), ("d_ff", d_ff)] {
            if let Some(v) = trunk.get(field).and_then(Value::as_u64) {
                if v as usize != actual {
                    return Err(invalid_data(format!(
                        "config trunk.{field}={v} != safetensors {actual}"
                    )));
                }
            }
        }
    }
    if let Some(tap) = cfg.get("backbone").and_then(|b| b.get("tap")) {
        if let Some(arr) = tap.get("sources").and_then(Value::as_array) {
            let cfg_sources: Vec<&str> = arr.iter().filter_map(Value::as_str).collect();
            let meta_sources: Vec<&str> = tap_sources.iter().map(|s| s.as_str()).collect();
            if cfg_sources != meta_sources {
                return Err(invalid_data(format!(
                    "config tap.sources={cfg_sources:?} != safetensors {meta_sources:?}"
                )));
            }
        }
        if let Some(comb) = tap.get("combine").and_then(Value::as_str) {
            if comb != tap_combine.as_str() {
                return Err(invalid_data(format!(
                    "config tap.combine=`{comb}` != safetensors `{}`",
                    tap_combine.as_str()
                )));
            }
        }
    }
    Ok(())
}

fn load_tensor_f32(
    tensors: &HashMap<&str, ParsedTensor<'_>>,
    name: &str,
    expected_shape: &[usize],
) -> io::Result<Vec<f32>> {
    let t = tensors
        .get(name)
        .ok_or_else(|| invalid_data(format!("missing required tensor `{name}`")))?;
    if t.shape != expected_shape {
        return Err(invalid_data(format!(
            "tensor `{name}` shape {:?} != expected {:?}",
            t.shape, expected_shape
        )));
    }
    decode_tensor_to_f32(name, &t.dtype, &t.shape, t.bytes)
}

fn decode_tensor_to_f32(
    name: &str,
    dtype: &str,
    shape: &[usize],
    bytes: &[u8],
) -> io::Result<Vec<f32>> {
    let n_elems = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| invalid_data(format!("tensor `{name}` shape overflow")))?;
    match dtype {
        "F32" => {
            if bytes.len() != n_elems * 4 {
                return Err(invalid_data(format!(
                    "tensor `{name}` byte len {} != expected {}",
                    bytes.len(),
                    n_elems * 4
                )));
            }
            let mut out = Vec::with_capacity(n_elems);
            for chunk in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
            }
            Ok(out)
        }
        "F16" => {
            if bytes.len() != n_elems * 2 {
                return Err(invalid_data(format!(
                    "tensor `{name}` byte len {} != expected {}",
                    bytes.len(),
                    n_elems * 2
                )));
            }
            let lut = inkspren_core::ikv::h2f_lut();
            let mut out = Vec::with_capacity(n_elems);
            for chunk in bytes.chunks_exact(2) {
                let bits = u16::from_le_bytes(chunk.try_into().unwrap());
                out.push(lut[bits as usize]);
            }
            Ok(out)
        }
        "BF16" => {
            if bytes.len() != n_elems * 2 {
                return Err(invalid_data(format!(
                    "tensor `{name}` byte len {} != expected {}",
                    bytes.len(),
                    n_elems * 2
                )));
            }
            let mut out = Vec::with_capacity(n_elems);
            for chunk in bytes.chunks_exact(2) {
                let bits = u16::from_le_bytes(chunk.try_into().unwrap());
                out.push(f32::from_bits(u32::from(bits) << 16));
            }
            Ok(out)
        }
        other => Err(invalid_data(format!(
            "tensor `{name}` unsupported dtype `{other}` (expected F32, F16, or BF16)"
        ))),
    }
}

fn check_positive_temp(name: &str, t: f32) -> io::Result<f32> {
    if !t.is_finite() || t <= 0.0 {
        return Err(invalid_data(format!(
            "tensor `{name}` temperature must be finite and > 0, got {t}"
        )));
    }
    Ok(t)
}

fn load_required_categorical(
    tensors: &HashMap<&str, ParsedTensor<'_>>,
    prefix: &str,
    classes: usize,
    d_trunk: usize,
) -> io::Result<(Linear, f32)> {
    let weight = load_tensor_f32(tensors, &format!("{prefix}.weight"), &[classes, d_trunk])?;
    let bias = load_tensor_f32(tensors, &format!("{prefix}.bias"), &[classes])?;
    let t_name = format!("{prefix}.temperature");
    let t_vec = load_tensor_f32(tensors, &t_name, &[1])?;
    let temperature = check_positive_temp(&t_name, t_vec[0])?;
    Ok((
        Linear {
            out_features: classes,
            in_features: d_trunk,
            weight,
            bias: Some(bias),
        },
        temperature,
    ))
}

fn load_required_multilabel(
    tensors: &HashMap<&str, ParsedTensor<'_>>,
    prefix: &str,
    classes: usize,
    d_trunk: usize,
) -> io::Result<(Linear, Vec<f32>)> {
    let weight = load_tensor_f32(tensors, &format!("{prefix}.weight"), &[classes, d_trunk])?;
    let bias = load_tensor_f32(tensors, &format!("{prefix}.bias"), &[classes])?;
    let t_name = format!("{prefix}.temperature");
    let t_desc = tensors
        .get(t_name.as_str())
        .ok_or_else(|| invalid_data(format!("missing required tensor `{t_name}`")))?;
    let temps_vec = if t_desc.shape == [classes] {
        load_tensor_f32(tensors, &t_name, &[classes])?
    } else if t_desc.shape == [1] {
        let s = load_tensor_f32(tensors, &t_name, &[1])?[0];
        vec![s; classes]
    } else {
        return Err(invalid_data(format!(
            "tensor `{t_name}` shape {:?} != expected [{classes}] or [1]",
            t_desc.shape
        )));
    };
    let mut temperatures = Vec::with_capacity(classes);
    for t in temps_vec {
        temperatures.push(check_positive_temp(&t_name, t)?);
    }
    Ok((
        Linear {
            out_features: classes,
            in_features: d_trunk,
            weight,
            bias: Some(bias),
        },
        temperatures,
    ))
}

fn load_dynamic_choice(
    tensors: &HashMap<&str, ParsedTensor<'_>>,
    name: &str,
    prefix: &str,
    spec: &Map<String, Value>,
    d_trunk: usize,
) -> io::Result<DynamicChoiceHead> {
    let q_w_name = format!("{prefix}.q_proj.weight");
    let q_desc = tensors
        .get(q_w_name.as_str())
        .ok_or_else(|| invalid_data(format!("missing required tensor `{q_w_name}`")))?;
    if q_desc.shape.len() != 2 || q_desc.shape[1] != d_trunk || q_desc.shape[0] == 0 {
        return Err(invalid_data(format!(
            "tensor `{q_w_name}` shape {:?} invalid for d_trunk={d_trunk}",
            q_desc.shape
        )));
    }
    let d_proj = q_desc.shape[0];
    if let Some(spec_proj) = spec.get("proj_dim").and_then(Value::as_u64) {
        if spec_proj as usize != d_proj {
            return Err(invalid_data(format!(
                "dynamic_choice `{name}` proj_dim={spec_proj} != tensor dim {d_proj}"
            )));
        }
    }

    let q_proj = Linear {
        out_features: d_proj,
        in_features: d_trunk,
        weight: load_tensor_f32(tensors, &q_w_name, &[d_proj, d_trunk])?,
        bias: Some(load_tensor_f32(
            tensors,
            &format!("{prefix}.q_proj.bias"),
            &[d_proj],
        )?),
    };
    let opt_proj = Linear {
        out_features: d_proj,
        in_features: d_trunk,
        weight: load_tensor_f32(
            tensors,
            &format!("{prefix}.opt_proj.weight"),
            &[d_proj, d_trunk],
        )?,
        bias: Some(load_tensor_f32(
            tensors,
            &format!("{prefix}.opt_proj.bias"),
            &[d_proj],
        )?),
    };
    let opt_bias_name = format!("{prefix}.opt_bias.weight");
    let opt_bias = if tensors.contains_key(opt_bias_name.as_str()) {
        Some(load_tensor_f32(tensors, &opt_bias_name, &[1, d_trunk])?)
    } else {
        None
    };
    let t_name = format!("{prefix}.temperature");
    let t_vec = load_tensor_f32(tensors, &t_name, &[1])?;
    let temperature = check_positive_temp(&t_name, t_vec[0])?;

    let k_min = spec
        .get("k_min")
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .unwrap_or(DEFAULT_CHOICE_K_MIN);
    let k_max = spec
        .get("k_max")
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .unwrap_or(DEFAULT_CHOICE_K_MAX);
    if k_min < 2 || k_max < k_min {
        return Err(invalid_data(format!(
            "dynamic_choice `{name}` invalid k bounds k_min={k_min}, k_max={k_max}"
        )));
    }
    let max_probe_tokens = spec
        .get("max_probe_tokens")
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .unwrap_or(DEFAULT_CHOICE_MAX_PROBE_TOKENS);
    if max_probe_tokens == 0 {
        return Err(invalid_data(format!(
            "dynamic_choice `{name}` max_probe_tokens must be > 0"
        )));
    }
    let scale_factor = spec
        .get("scale_factor")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(|v| v as f32)
        .unwrap_or_else(|| 1.0f32 / (d_proj as f32).sqrt());

    let suffix_template = if let Some(tobj) = spec.get("suffix_template").and_then(Value::as_object)
    {
        let def = SuffixTemplate::default();
        SuffixTemplate {
            header: tobj
                .get("header")
                .and_then(Value::as_str)
                .unwrap_or(&def.header)
                .to_string(),
            option_line: tobj
                .get("option_line")
                .and_then(Value::as_str)
                .unwrap_or(&def.option_line)
                .to_string(),
            footer: tobj
                .get("footer")
                .and_then(Value::as_str)
                .unwrap_or(&def.footer)
                .to_string(),
        }
    } else {
        SuffixTemplate::default()
    };

    Ok(DynamicChoiceHead {
        name: name.to_string(),
        q_proj,
        opt_proj,
        opt_bias,
        d_proj,
        scale_factor,
        temperature,
        k_min,
        k_max,
        max_probe_tokens,
        suffix_template,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hidden_tap::{encode_safetensors, SafetensorSpec};
    use std::collections::BTreeMap;

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn base_metadata(
        d_in: usize,
        d_trunk: usize,
        d_ff: usize,
        trunk_arch: &str,
        tap_sources: &str,
        tap_combine: &str,
        heads_spec: &Value,
    ) -> BTreeMap<String, String> {
        let mut m = BTreeMap::new();
        m.insert("schema_version".into(), SCHEMA_VERSION.into());
        m.insert("model_id".into(), "inkling-2-mini-iq3".into());
        m.insert("d_model".into(), E.to_string());
        m.insert("d_in".into(), d_in.to_string());
        m.insert("d_trunk".into(), d_trunk.to_string());
        m.insert("d_ff".into(), d_ff.to_string());
        m.insert("trunk_arch".into(), trunk_arch.into());
        m.insert("tap_sources".into(), tap_sources.into());
        m.insert("tap_combine".into(), tap_combine.into());
        m.insert("config_sha256".into(), "deadbeef".into());
        m.insert("heads_spec".into(), heads_spec.to_string());
        m
    }

    #[test]
    fn parses_spec_with_and_without_config_path() {
        let a = DecisionHeadSpec::parse("head-v1=/tmp/head.safetensors").unwrap();
        assert_eq!(a.name, "head-v1");
        assert_eq!(a.weights_path, PathBuf::from("/tmp/head.safetensors"));
        assert_eq!(a.config_path, None);

        let b = DecisionHeadSpec::parse("head-v1=/tmp/head.safetensors:/tmp/head_config.json")
            .unwrap();
        assert_eq!(b.weights_path, PathBuf::from("/tmp/head.safetensors"));
        assert_eq!(b.config_path, Some(PathBuf::from("/tmp/head_config.json")));

        assert!(DecisionHeadSpec::parse("bad name=/tmp/a.safetensors").is_err());
        assert!(DecisionHeadSpec::parse("missing_eq").is_err());
    }

    #[test]
    fn evaluates_swiglu_res_1_all_generic_head_kinds_and_dynamic_choice() {
        let d_trunk = E;
        let d_ff = 16;
        let d_proj = 8;
        let bins: Vec<f32> = (0..11).map(|i| i as f32 * 0.1).collect();

        let in_norm = f32_bytes(&vec![1.0f32; E]);
        let b_norm = f32_bytes(&vec![1.0f32; d_trunk]);
        let w_gate = f32_bytes(&vec![0.01f32; d_ff * d_trunk]);
        let w_up = f32_bytes(&vec![0.02f32; d_ff * d_trunk]);
        let w_down = f32_bytes(&vec![0.01f32; d_trunk * d_ff]);
        let out_norm = f32_bytes(&vec![1.0f32; d_trunk]);

        let cat_w = f32_bytes(&vec![0.0f32; 3 * d_trunk]);
        let cat_b = f32_bytes(&[0.0, 1.0, 2.0]);
        let cat_t = f32_bytes(&[2.0]);

        let ml_w = f32_bytes(&vec![0.0f32; 4 * d_trunk]);
        let ml_b = f32_bytes(&[-2.0, 0.0, 1.0, 2.0]);
        let ml_t = f32_bytes(&[1.0, 1.0, 1.0, 2.0]);

        let score_a_w = f32_bytes(&vec![0.0f32; 11 * d_trunk]);
        let mut score_a_b_vals = vec![-10.0f32; 11];
        score_a_b_vals[3] = 10.0;
        let score_a_b = f32_bytes(&score_a_b_vals);
        let score_a_t = f32_bytes(&[1.0]);

        let score_b_w = f32_bytes(&vec![0.0f32; 11 * d_trunk]);
        let mut score_b_b_vals = vec![-10.0f32; 11];
        score_b_b_vals[7] = 10.0;
        let score_b_b = f32_bytes(&score_b_b_vals);
        let score_b_t = f32_bytes(&[1.0]);

        let mut q_w_vals = vec![0.0f32; d_proj * d_trunk];
        let mut o_w_vals = vec![0.0f32; d_proj * d_trunk];
        for r in 0..d_proj {
            q_w_vals[r * d_trunk + r] = 1.0;
            o_w_vals[r * d_trunk + r] = 1.0;
        }
        let q_w = f32_bytes(&q_w_vals);
        let q_b = f32_bytes(&vec![0.0f32; d_proj]);
        let o_w = f32_bytes(&o_w_vals);
        let o_b = f32_bytes(&vec![0.0f32; d_proj]);
        let opt_bias = f32_bytes(&vec![0.0f32; d_trunk]);
        let c_t = f32_bytes(&[1.0]);

        let heads_spec = json!([
            {
                "name": "category_a",
                "kind": "categorical",
                "tensor_prefix": "heads.category_a",
                "labels": ["LOW", "MID", "HIGH"]
            },
            {
                "name": "tags",
                "kind": "multilabel",
                "tensor_prefix": "heads.tags",
                "labels": ["tag_0", "tag_1", "tag_2", "tag_3"]
            },
            {
                "name": "dim_a",
                "kind": "binned_score",
                "group": "scores",
                "tensor_prefix": "heads.scores.dim_a",
                "bin_centers": bins
            },
            {
                "name": "dim_b",
                "kind": "binned_score",
                "group": "scores",
                "tensor_prefix": "heads.scores.dim_b",
                "bin_centers": bins
            },
            {
                "name": "dynamic_choice",
                "kind": "dynamic_choice",
                "tensor_prefix": "heads.dynamic_choice",
                "k_min": 2,
                "k_max": 8,
                "max_probe_tokens": 512,
                "proj_dim": d_proj
            }
        ]);

        let specs = vec![
            SafetensorSpec { name: "trunk.in_norm.weight", dtype: "F32", shape: vec![E], data: &in_norm },
            SafetensorSpec { name: "trunk.blocks.0.norm.weight", dtype: "F32", shape: vec![d_trunk], data: &b_norm },
            SafetensorSpec { name: "trunk.blocks.0.w_gate.weight", dtype: "F32", shape: vec![d_ff, d_trunk], data: &w_gate },
            SafetensorSpec { name: "trunk.blocks.0.w_up.weight", dtype: "F32", shape: vec![d_ff, d_trunk], data: &w_up },
            SafetensorSpec { name: "trunk.blocks.0.w_down.weight", dtype: "F32", shape: vec![d_trunk, d_ff], data: &w_down },
            SafetensorSpec { name: "trunk.out_norm.weight", dtype: "F32", shape: vec![d_trunk], data: &out_norm },
            SafetensorSpec { name: "heads.category_a.weight", dtype: "F32", shape: vec![3, d_trunk], data: &cat_w },
            SafetensorSpec { name: "heads.category_a.bias", dtype: "F32", shape: vec![3], data: &cat_b },
            SafetensorSpec { name: "heads.category_a.temperature", dtype: "F32", shape: vec![1], data: &cat_t },
            SafetensorSpec { name: "heads.tags.weight", dtype: "F32", shape: vec![4, d_trunk], data: &ml_w },
            SafetensorSpec { name: "heads.tags.bias", dtype: "F32", shape: vec![4], data: &ml_b },
            SafetensorSpec { name: "heads.tags.temperature", dtype: "F32", shape: vec![4], data: &ml_t },
            SafetensorSpec { name: "heads.scores.dim_a.weight", dtype: "F32", shape: vec![11, d_trunk], data: &score_a_w },
            SafetensorSpec { name: "heads.scores.dim_a.bias", dtype: "F32", shape: vec![11], data: &score_a_b },
            SafetensorSpec { name: "heads.scores.dim_a.temperature", dtype: "F32", shape: vec![1], data: &score_a_t },
            SafetensorSpec { name: "heads.scores.dim_b.weight", dtype: "F32", shape: vec![11, d_trunk], data: &score_b_w },
            SafetensorSpec { name: "heads.scores.dim_b.bias", dtype: "F32", shape: vec![11], data: &score_b_b },
            SafetensorSpec { name: "heads.scores.dim_b.temperature", dtype: "F32", shape: vec![1], data: &score_b_t },
            SafetensorSpec { name: "heads.dynamic_choice.q_proj.weight", dtype: "F32", shape: vec![d_proj, d_trunk], data: &q_w },
            SafetensorSpec { name: "heads.dynamic_choice.q_proj.bias", dtype: "F32", shape: vec![d_proj], data: &q_b },
            SafetensorSpec { name: "heads.dynamic_choice.opt_proj.weight", dtype: "F32", shape: vec![d_proj, d_trunk], data: &o_w },
            SafetensorSpec { name: "heads.dynamic_choice.opt_proj.bias", dtype: "F32", shape: vec![d_proj], data: &o_b },
            SafetensorSpec { name: "heads.dynamic_choice.opt_bias.weight", dtype: "F32", shape: vec![1, d_trunk], data: &opt_bias },
            SafetensorSpec { name: "heads.dynamic_choice.temperature", dtype: "F32", shape: vec![1], data: &c_t },
        ];

        let meta = base_metadata(E, d_trunk, d_ff, "swiglu_res_1", "fout", "concat", &heads_spec);
        let blob = encode_safetensors(&specs, &meta).unwrap();
        let head = DecisionHead::from_safetensors_bytes("generic-head", &blob, None).unwrap();
        assert_eq!(head.rubric_names(), vec!["category_a", "tags", "scores"]);

        let h = vec![0.25f32; E];
        let eval = head
            .eval_tip(&TapVectors { fout: Some(&h), ..Default::default() }, None)
            .unwrap();
        let js = eval.to_json();
        assert_eq!(js["category_a"]["selected"], "HIGH");
        assert!((js["tags"]["probs"]["tag_1"].as_f64().unwrap() - 0.5).abs() < 1e-6);
        assert!((js["tags"]["probs"]["tag_3"].as_f64().unwrap() - sigmoid(1.0) as f64).abs() < 1e-6);
        assert!((js["scores"]["dim_a"]["expected"].as_f64().unwrap() - 0.3).abs() < 1e-4);
        assert!((js["scores"]["dim_b"]["expected"].as_f64().unwrap() - 0.7).abs() < 1e-4);

        // Filtering by group name selects both grouped axes; filtering by single member selects one.
        let scores_only = head
            .eval_tip(
                &TapVectors { fout: Some(&h), ..Default::default() },
                Some(&["scores".to_string()]),
            )
            .unwrap()
            .to_json();
        assert!(scores_only.get("category_a").is_none());
        assert!(scores_only["scores"].get("dim_a").is_some());
        assert!(scores_only["scores"].get("dim_b").is_some());

        let mut q_vec = vec![0.0f32; E];
        q_vec[0] = 5.0;
        let mut o0 = vec![0.0f32; E];
        o0[0] = 5.0;
        let mut o1 = vec![0.0f32; E];
        o1[1] = 5.0;
        let choice = head
            .eval_choice(
                &TapVectors { fout: Some(&q_vec), ..Default::default() },
                &[
                    TapVectors { fout: Some(&o0), ..Default::default() },
                    TapVectors { fout: Some(&o1), ..Default::default() },
                ],
            )
            .unwrap();
        assert_eq!(choice.selected_index, 0);
        assert!((choice.probs.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn supports_choice_only_head_with_zero_tip_rubrics() {
        let d_trunk = 64;
        let d_proj = 16;
        let in_norm = f32_bytes(&vec![1.0f32; E]);
        let in_proj_w = f32_bytes(&vec![0.01f32; d_trunk * E]);
        let in_proj_b = f32_bytes(&vec![0.0f32; d_trunk]);
        let q_w = f32_bytes(&vec![0.02f32; d_proj * d_trunk]);
        let q_b = f32_bytes(&vec![0.0f32; d_proj]);
        let o_w = f32_bytes(&vec![0.02f32; d_proj * d_trunk]);
        let o_b = f32_bytes(&vec![0.0f32; d_proj]);
        let c_t = f32_bytes(&[1.0]);

        let heads_spec = json!([
            {
                "name": "dynamic_choice",
                "kind": "dynamic_choice",
                "tensor_prefix": "heads.dynamic_choice",
                "k_min": 2,
                "k_max": 8,
                "max_probe_tokens": 512,
                "proj_dim": d_proj
            }
        ]);
        let specs = [
            SafetensorSpec { name: "trunk.in_norm.weight", dtype: "F32", shape: vec![E], data: &in_norm },
            SafetensorSpec { name: "trunk.in_proj.weight", dtype: "F32", shape: vec![d_trunk, E], data: &in_proj_w },
            SafetensorSpec { name: "trunk.in_proj.bias", dtype: "F32", shape: vec![d_trunk], data: &in_proj_b },
            SafetensorSpec { name: "heads.dynamic_choice.q_proj.weight", dtype: "F32", shape: vec![d_proj, d_trunk], data: &q_w },
            SafetensorSpec { name: "heads.dynamic_choice.q_proj.bias", dtype: "F32", shape: vec![d_proj], data: &q_b },
            SafetensorSpec { name: "heads.dynamic_choice.opt_proj.weight", dtype: "F32", shape: vec![d_proj, d_trunk], data: &o_w },
            SafetensorSpec { name: "heads.dynamic_choice.opt_proj.bias", dtype: "F32", shape: vec![d_proj], data: &o_b },
            SafetensorSpec { name: "heads.dynamic_choice.temperature", dtype: "F32", shape: vec![1], data: &c_t },
        ];
        let meta = base_metadata(E, d_trunk, 0, "linear", "fout", "concat", &heads_spec);
        let blob = encode_safetensors(&specs, &meta).unwrap();
        let head = DecisionHead::from_safetensors_bytes("yesno", &blob, None).unwrap();
        assert!(head.supports_choice());
        assert!(head.rubric_names().is_empty());

        let h = vec![0.1f32; E];
        let tip = head
            .eval_tip(&TapVectors { fout: Some(&h), ..Default::default() }, None)
            .unwrap();
        assert_eq!(tip.to_json(), json!({}));
        assert!(head
            .validate_rubrics(Some(&["missing".to_string()]))
            .is_err());
    }

    #[test]
    fn rejects_missing_required_metadata_key() {
        let in_norm = f32_bytes(&vec![1.0f32; E]);
        let w = f32_bytes(&vec![0.0f32; 2 * E]);
        let b = f32_bytes(&[0.0; 2]);
        let t = f32_bytes(&[1.0]);
        let specs = [
            SafetensorSpec { name: "trunk.in_norm.weight", dtype: "F32", shape: vec![E], data: &in_norm },
            SafetensorSpec { name: "heads.cls.weight", dtype: "F32", shape: vec![2, E], data: &w },
            SafetensorSpec { name: "heads.cls.bias", dtype: "F32", shape: vec![2], data: &b },
            SafetensorSpec { name: "heads.cls.temperature", dtype: "F32", shape: vec![1], data: &t },
        ];
        let heads_spec = json!([{
            "name": "cls", "kind": "categorical", "tensor_prefix": "heads.cls", "labels": ["NO", "YES"]
        }]);
        let mut meta = base_metadata(E, E, 0, "linear", "fout", "concat", &heads_spec);
        meta.remove("heads_spec");
        let blob = encode_safetensors(&specs, &meta).unwrap();
        let err = DecisionHead::from_safetensors_bytes("bad", &blob, None).unwrap_err();
        assert!(err.to_string().contains("heads_spec"));
    }

    #[test]
    fn supports_multi_tap_weighted_sum_and_rubric_validation() {
        let tn0 = f32_bytes(&vec![1.0f32; E]);
        let tn1 = f32_bytes(&vec![1.0f32; E]);
        let tw = f32_bytes(&[0.0, 20.0]);
        let in_norm = f32_bytes(&vec![1.0f32; E]);
        let mut cls_w_vals = vec![0.0f32; 3 * E];
        cls_w_vals[0] = 1.0;
        let cls_w = f32_bytes(&cls_w_vals);
        let cls_b = f32_bytes(&[0.0; 3]);
        let cls_t = f32_bytes(&[1.0]);
        let heads_spec = json!([{
            "name": "priority",
            "kind": "categorical",
            "tensor_prefix": "heads.priority",
            "labels": ["P0", "P1", "P2"]
        }]);
        let specs = [
            SafetensorSpec { name: "tap.norm.fout.weight", dtype: "F32", shape: vec![E], data: &tn0 },
            SafetensorSpec { name: "tap.norm.loop3.weight", dtype: "F32", shape: vec![E], data: &tn1 },
            SafetensorSpec { name: "tap.weights", dtype: "F32", shape: vec![2], data: &tw },
            SafetensorSpec { name: "trunk.in_norm.weight", dtype: "F32", shape: vec![E], data: &in_norm },
            SafetensorSpec { name: "heads.priority.weight", dtype: "F32", shape: vec![3, E], data: &cls_w },
            SafetensorSpec { name: "heads.priority.bias", dtype: "F32", shape: vec![3], data: &cls_b },
            SafetensorSpec { name: "heads.priority.temperature", dtype: "F32", shape: vec![1], data: &cls_t },
        ];
        let meta = base_metadata(E, E, 0, "linear", "fout,loop3", "weighted_sum", &heads_spec);
        let blob = encode_safetensors(&specs, &meta).unwrap();
        let head = DecisionHead::from_safetensors_bytes("ws", &blob, None).unwrap();
        let h_fout = vec![-1.0f32; E];
        let mut h_loop3 = vec![0.0f32; E];
        h_loop3[0] = 10.0;
        let eval = head
            .eval_tip(
                &TapVectors {
                    fout: Some(&h_fout),
                    loop3: Some(&h_loop3),
                    ..Default::default()
                },
                None,
            )
            .unwrap();
        assert_eq!(eval.to_json()["priority"]["selected"], "P0");
        assert!(head.validate_rubrics(Some(&["priority".to_string()])).is_ok());
        assert!(head.validate_rubrics(None).is_ok());
        assert!(head.validate_rubrics(Some(&[])).is_ok());
        let unknown = head
            .validate_rubrics(Some(&["nonexistent_rubric".to_string()]))
            .unwrap_err();
        assert_eq!(unknown.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn matches_external_parity_fixture_when_env_set() {
        let Some(dir) = std::env::var_os("INK_HEAD_PARITY_DIR") else {
            return;
        };
        let data_dir = PathBuf::from(dir);
        let st_path = data_dir.join("parity_fixture.safetensors");
        let json_path = data_dir.join("parity_fixture.json");
        let st_bytes = fs::read(&st_path)
            .unwrap_or_else(|e| panic!("read {}: {e}", st_path.display()));
        let fixture: Value = serde_json::from_slice(
            &fs::read(&json_path)
                .unwrap_or_else(|e| panic!("read {}: {e}", json_path.display())),
        )
        .expect("parse parity_fixture.json");
        let tol = fixture
            .get("parity_max_abs_diff")
            .and_then(Value::as_f64)
            .unwrap_or(1e-5) as f32;

        let head = DecisionHead::from_safetensors_bytes(
            "parity",
            &st_bytes,
            fixture.get("config"),
        )
        .expect("load parity fixture head");

        let parse_vec = |v: &Value| -> Vec<f32> {
            v.as_array()
                .expect("array")
                .iter()
                .map(|x| x.as_f64().expect("f64") as f32)
                .collect()
        };
        let parse_f32 = |v: &Value| -> f32 { v.as_f64().expect("f64") as f32 };
        let parse_taps = |obj: &Value| -> (Option<Vec<f32>>, Option<Vec<f32>>, Option<Vec<f32>>) {
            (
                obj.get("fout").filter(|v| !v.is_null()).map(parse_vec),
                obj.get("loop2").filter(|v| !v.is_null()).map(parse_vec),
                obj.get("loop3").filter(|v| !v.is_null()).map(parse_vec),
            )
        };

        let mut max_diff = 0.0f32;
        let check_scalar = |max_diff: &mut f32, label: &str, got: f32, want: f32| {
            let d = (got - want).abs();
            if d > *max_diff {
                *max_diff = d;
            }
            assert!(
                d < tol,
                "{label}: got={got} want={want} diff={d} >= tol={tol}"
            );
        };
        let check_slice = |max_diff: &mut f32, label: &str, got: &[f32], want: &[f32]| {
            assert_eq!(got.len(), want.len(), "{label}: length mismatch");
            for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                let d = (g - w).abs();
                if d > *max_diff {
                    *max_diff = d;
                }
                assert!(
                    d < tol,
                    "{label}[{i}]: got={g} want={w} diff={d} >= tol={tol}"
                );
            }
        };

        if let Some(tip_in) = fixture.get("tip_inputs").filter(|v| !v.is_null()) {
            let (tf, tl2, tl3) = parse_taps(tip_in);
            let tip = head
                .eval_tip(
                    &TapVectors {
                        fout: tf.as_deref(),
                        loop2: tl2.as_deref(),
                        loop3: tl3.as_deref(),
                    },
                    None,
                )
                .expect("eval_tip on parity fixture");
            let exp = &fixture["tip_expected"];
            for item in &tip.outputs {
                match item {
                    TipHeadOutput::Categorical { name, output } => {
                        let want = &exp[name];
                        check_slice(&mut max_diff, &format!("{name}.probs"), &output.probs, &parse_vec(&want["probs"]));
                        check_scalar(&mut max_diff, &format!("{name}.entropy"), output.entropy, parse_f32(&want["entropy"]));
                        check_scalar(&mut max_diff, &format!("{name}.temperature"), output.temperature, parse_f32(&want["temperature"]));
                    }
                    TipHeadOutput::Multilabel { name, output } => {
                        let want = &exp[name];
                        check_slice(&mut max_diff, &format!("{name}.probs"), &output.probs, &parse_vec(&want["probs"]));
                        if let Some(temps) = want.get("temperatures") {
                            check_slice(&mut max_diff, &format!("{name}.temperatures"), &output.temperatures, &parse_vec(temps));
                        }
                    }
                    TipHeadOutput::BinnedScore { name, output } => {
                        let want = match &output.group {
                            Some(g) => &exp[g][name],
                            None => &exp[name],
                        };
                        check_slice(&mut max_diff, &format!("{name}.probs"), &output.probs, &parse_vec(&want["probs"]));
                        check_scalar(&mut max_diff, &format!("{name}.expected"), output.expected, parse_f32(&want["expected"]));
                        check_scalar(&mut max_diff, &format!("{name}.std"), output.std, parse_f32(&want["std"]));
                        check_scalar(&mut max_diff, &format!("{name}.entropy"), output.entropy, parse_f32(&want["entropy"]));
                        check_scalar(&mut max_diff, &format!("{name}.temperature"), output.temperature, parse_f32(&want["temperature"]));
                    }
                }
            }
        }

        if let Some(ch_in) = fixture.get("choice_inputs").filter(|v| !v.is_null()) {
            let (qf, ql2, ql3) = parse_taps(&ch_in["query"]);
            let opts_raw: Vec<_> = ch_in["options"]
                .as_array()
                .expect("choice options")
                .iter()
                .map(parse_taps)
                .collect();
            let opt_refs: Vec<TapVectors<'_>> = opts_raw
                .iter()
                .map(|(f, l2, l3)| TapVectors {
                    fout: f.as_deref(),
                    loop2: l2.as_deref(),
                    loop3: l3.as_deref(),
                })
                .collect();
            let choice = head
                .eval_choice(
                    &TapVectors {
                        fout: qf.as_deref(),
                        loop2: ql2.as_deref(),
                        loop3: ql3.as_deref(),
                    },
                    &opt_refs,
                )
                .expect("eval_choice on parity fixture");
            let ch_exp = &fixture["choice_expected"];
            check_slice(&mut max_diff, "dynamic_choice.probs", &choice.probs, &parse_vec(&ch_exp["probs"]));
            check_scalar(&mut max_diff, "dynamic_choice.entropy", choice.entropy, parse_f32(&ch_exp["entropy"]));
            check_scalar(&mut max_diff, "dynamic_choice.temperature", choice.temperature, parse_f32(&ch_exp["temperature"]));
        }

        eprintln!("parity_fixture max_abs_diff = {max_diff:.3e} (tol = {tol:.1e})");
    }
}
