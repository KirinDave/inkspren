//! Batch hidden-state extraction (`inkspren dump-hidden`) and prefill `HiddenTap`.
//!
//! Captures exact post-RMSNorm pre-`lm_head` hidden states (`Arena.fout`, `d_model = 2304`)
//! via `Step::mix_head` without invoking the 201K-vocabulary `lm_head`, plus optional
//! Loop-2 (`visit.slot == 35`) and Loop-3 (`visit.slot == 47`, captured before L18
//! `loopcd_before`) residual states with zero extra forward passes.
//!
//! Writes standard HuggingFace `.safetensors` shards using `serde_json` (zero extra
//! Cargo dependencies) alongside a `.manifest.jsonl` index mapping each output row to
//! its trajectory, step index, absolute token position, and step byte length.

use crate::device::Device;
use crate::model::arena::Arena;
use crate::model::E;
use crate::{load_command_engine, Result, Tokenizer};
use inkspren_core::{DumpHiddenConfig, HiddenDtype, HiddenTapSet, Opts};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// End of Loop Pass 1 (Loop-2, physical Layer 17).
pub(crate) const LOOP2_SLOT: usize = 35;

/// End of Loop Pass 2 (Loop-3, physical Layer 17, captured before Layer 18 `loopcd_before`).
pub(crate) const LOOP3_SLOT: usize = 47;

/// Map chronological token position `pos` inside a prefill chunk `chunk_start..chunk_start+chunk_len`
/// to its physical row slot in the GPU activation arena (which stores multi-row chunks reversed).
#[inline]
pub(crate) fn reverse_phys_row(chunk_start: usize, chunk_len: usize, pos: usize) -> usize {
    debug_assert!(chunk_len > 0 && pos >= chunk_start && pos < chunk_start + chunk_len);
    if chunk_len <= 1 {
        0
    } else {
        (chunk_start + chunk_len - 1) - pos
    }
}

/// IEEE-754 binary32 -> binary16 (round-to-nearest-even).
#[inline]
pub(crate) fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - new_exp);
        let round = (m >> 12) & 1;
        let sticky = if (m & 0x0fff) != 0 { 1 } else { 0 };
        let res = (m >> 13) + (round & (sticky | ((m >> 13) & 1)));
        return sign | (res as u16);
    }
    let round_bit = (mant >> 12) & 1;
    let sticky = if (mant & 0x0fff) != 0 { 1 } else { 0 };
    let lsb = (mant >> 13) & 1;
    let mut frac = (mant >> 13) + (round_bit & (sticky | lsb));
    let mut e = new_exp as u32;
    if frac == 0x0400 {
        frac = 0;
        e += 1;
        if e >= 31 {
            return sign | 0x7c00;
        }
    }
    sign | ((e << 10) as u16) | (frac as u16)
}

/// IEEE-754 binary32 -> bfloat16 (round-to-nearest-even, quiet-NaN preserving).
#[inline]
pub(crate) fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

/// Encode `src` (`f32`) into little-endian bytes for `dtype`, overwriting `dst`.
pub(crate) fn encode_f32_into(src: &[f32], dtype: HiddenDtype, dst: &mut [u8]) {
    let eb = dtype.elem_bytes();
    debug_assert_eq!(dst.len(), src.len() * eb);
    match dtype {
        HiddenDtype::F16 => {
            for (i, &v) in src.iter().enumerate() {
                dst[i * 2..i * 2 + 2].copy_from_slice(&f32_to_f16(v).to_le_bytes());
            }
        }
        HiddenDtype::Bf16 => {
            for (i, &v) in src.iter().enumerate() {
                dst[i * 2..i * 2 + 2].copy_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
        }
        HiddenDtype::F32 => {
            for (i, &v) in src.iter().enumerate() {
                dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
    }
}

/// Selective hidden-state tap attached to a prefill pass for one trajectory.
pub(crate) struct HiddenTap {
    pub(crate) taps: HiddenTapSet,
    pub(crate) dtype: HiddenDtype,
    /// Sorted, deduplicated absolute token positions to capture.
    targets: Vec<usize>,
    row_bytes: usize,
    fout_bytes: Vec<u8>,
    loop2_bytes: Vec<u8>,
    loop3_bytes: Vec<u8>,
    captured_fout: Vec<bool>,
    captured_loop2: Vec<bool>,
    captured_loop3: Vec<bool>,
    row_scratch: Vec<f32>,
}

impl HiddenTap {
    pub(crate) fn new(taps: HiddenTapSet, dtype: HiddenDtype, mut targets: Vec<usize>) -> Self {
        targets.sort_unstable();
        targets.dedup();
        let n = targets.len();
        let row_bytes = E * dtype.elem_bytes();
        Self {
            taps,
            dtype,
            targets,
            row_bytes,
            fout_bytes: if taps.fout { vec![0u8; n * row_bytes] } else { Vec::new() },
            loop2_bytes: if taps.loop2 { vec![0u8; n * row_bytes] } else { Vec::new() },
            loop3_bytes: if taps.loop3 { vec![0u8; n * row_bytes] } else { Vec::new() },
            captured_fout: vec![false; n],
            captured_loop2: vec![false; n],
            captured_loop3: vec![false; n],
            row_scratch: vec![0.0f32; E],
        }
    }

    /// Range of indices into `self.targets` that fall within `positions`.
    pub(crate) fn targets_in_range(&self, positions: &Range<usize>) -> Range<usize> {
        let lo = self.targets.partition_point(|&p| p < positions.start);
        let hi = self.targets.partition_point(|&p| p < positions.end);
        lo..hi
    }

    /// Smallest target position inside `positions`, if any.
    /// Used as `first_readout` so Layer-23 tail pruning (`schedule/tail.rs`) preserves
    /// every tapped row in the chunk.
    pub(crate) fn first_target_in(&self, positions: &Range<usize>) -> Option<usize> {
        let r = self.targets_in_range(positions);
        (r.start < r.end).then(|| self.targets[r.start])
    }

    pub(crate) fn wants_fout(&self) -> bool {
        self.taps.fout
    }

    pub(crate) fn wants_slot(&self, slot: usize) -> bool {
        (slot == LOOP2_SLOT && self.taps.loop2) || (slot == LOOP3_SLOT && self.taps.loop3)
    }

    /// Capture intermediate residual `Arena::vec(out_vec)` right after `visit.slot` completes.
    /// Captures `slot 35` (Loop-2 end) and `slot 47` (Loop-3 end, pre-`loopcd_before`).
    pub(crate) fn record_slot(
        &mut self,
        device: &Device,
        slot: usize,
        positions: Range<usize>,
        arenas: Range<usize>,
        arena_stride: u32,
        out_vec: usize,
    ) -> Result<()> {
        if !self.wants_slot(slot) {
            return Ok(());
        }
        let target_range = self.targets_in_range(&positions);
        if target_range.is_empty() {
            return Ok(());
        }
        let stride = arena_stride as usize;
        let vec_off = Arena::vec(out_vec) as usize;
        let act = device.active_act();
        for idx in target_range {
            let pos = self.targets[idx];
            let phys = reverse_phys_row(positions.start, positions.len(), pos);
            let src = arenas.start + phys * stride + vec_off;
            device
                .stream
                .memcpy_dtoh(&act.slice(src..src + E), &mut self.row_scratch)?;
            let dst_off = idx * self.row_bytes;
            let dst_end = dst_off + self.row_bytes;
            if slot == LOOP2_SLOT {
                encode_f32_into(&self.row_scratch, self.dtype, &mut self.loop2_bytes[dst_off..dst_end]);
                self.captured_loop2[idx] = true;
            } else if slot == LOOP3_SLOT {
                encode_f32_into(&self.row_scratch, self.dtype, &mut self.loop3_bytes[dst_off..dst_end]);
                self.captured_loop3[idx] = true;
            }
        }
        Ok(())
    }

    /// Capture exact post-RMSNorm pre-`lm_head` hidden state `Arena.fout` right after `Step::mix_head`.
    pub(crate) fn record_fout(
        &mut self,
        device: &Device,
        positions: Range<usize>,
        arenas: Range<usize>,
        arena_stride: u32,
        fout_off: u32,
    ) -> Result<()> {
        if !self.taps.fout {
            return Ok(());
        }
        let target_range = self.targets_in_range(&positions);
        if target_range.is_empty() {
            return Ok(());
        }
        let stride = arena_stride as usize;
        let fout = fout_off as usize;
        let act = device.active_act();
        for idx in target_range {
            let pos = self.targets[idx];
            let phys = reverse_phys_row(positions.start, positions.len(), pos);
            let src = arenas.start + phys * stride + fout;
            device
                .stream
                .memcpy_dtoh(&act.slice(src..src + E), &mut self.row_scratch)?;
            let dst_off = idx * self.row_bytes;
            let dst_end = dst_off + self.row_bytes;
            encode_f32_into(&self.row_scratch, self.dtype, &mut self.fout_bytes[dst_off..dst_end]);
            self.captured_fout[idx] = true;
        }
        Ok(())
    }

    /// Verify every requested target position was captured and look up a position's encoded slice.
    pub(crate) fn verify_complete(&self) -> Result<()> {
        for (i, &pos) in self.targets.iter().enumerate() {
            if (self.taps.fout && !self.captured_fout[i])
                || (self.taps.loop2 && !self.captured_loop2[i])
                || (self.taps.loop3 && !self.captured_loop3[i])
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("hidden tap missed target token position {pos}"),
                )
                .into());
            }
        }
        Ok(())
    }

    fn index_of(&self, pos: usize) -> Option<usize> {
        self.targets.binary_search(&pos).ok()
    }

    pub(crate) fn fout_slice(&self, pos: usize) -> Option<&[u8]> {
        if !self.taps.fout {
            return None;
        }
        let idx = self.index_of(pos)?;
        Some(&self.fout_bytes[idx * self.row_bytes..(idx + 1) * self.row_bytes])
    }

    pub(crate) fn loop2_slice(&self, pos: usize) -> Option<&[u8]> {
        if !self.taps.loop2 {
            return None;
        }
        let idx = self.index_of(pos)?;
        Some(&self.loop2_bytes[idx * self.row_bytes..(idx + 1) * self.row_bytes])
    }

    pub(crate) fn loop3_slice(&self, pos: usize) -> Option<&[u8]> {
        if !self.taps.loop3 {
            return None;
        }
        let idx = self.index_of(pos)?;
        Some(&self.loop3_bytes[idx * self.row_bytes..(idx + 1) * self.row_bytes])
    }
}

// =============================================================================
// Pure-Rust Safetensors Writer (zero extra dependencies)
// =============================================================================

pub(crate) struct SafetensorSpec<'a> {
    pub(crate) name: &'a str,
    pub(crate) dtype: &'static str,
    pub(crate) shape: Vec<usize>,
    pub(crate) data: &'a [u8],
}

fn dtype_byte_width(dtype: &str) -> Option<usize> {
    match dtype {
        "F16" | "BF16" | "I16" | "U16" => Some(2),
        "F32" | "I32" | "U32" => Some(4),
        "F64" | "I64" | "U64" => Some(8),
        "I8" | "U8" | "BOOL" => Some(1),
        _ => None,
    }
}

/// Serialize tensors and `__metadata__` into standard HuggingFace `.safetensors` bytes
/// with an 8-byte-aligned JSON header.
pub(crate) fn encode_safetensors(
    tensors: &[SafetensorSpec<'_>],
    metadata: &BTreeMap<String, String>,
) -> io::Result<Vec<u8>> {
    let mut header = Map::new();
    if !metadata.is_empty() {
        let mut meta_obj = Map::new();
        for (k, v) in metadata {
            meta_obj.insert(k.clone(), Value::String(v.clone()));
        }
        header.insert("__metadata__".to_string(), Value::Object(meta_obj));
    }

    let mut offset = 0usize;
    for t in tensors {
        let elem_bytes = dtype_byte_width(t.dtype).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("unsupported safetensors dtype `{}`", t.dtype),
            )
        })?;
        let n_elems = t
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "tensor shape overflow"))?;
        let expected = n_elems
            .checked_mul(elem_bytes)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "tensor byte overflow"))?;
        if t.data.len() != expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "tensor `{}` byte length {} != expected {} for shape {:?} dtype {}",
                    t.name,
                    t.data.len(),
                    expected,
                    t.shape,
                    t.dtype
                ),
            ));
        }
        let end = offset
            .checked_add(t.data.len())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "safetensors size overflow"))?;
        header.insert(
            t.name.to_string(),
            json!({
                "dtype": t.dtype,
                "shape": t.shape,
                "data_offsets": [offset, end],
            }),
        );
        offset = end;
    }

    let mut header_bytes = serde_json::to_vec(&Value::Object(header))
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    // Pad header with ASCII spaces so the binary payload starts on an 8-byte boundary.
    while !(8 + header_bytes.len()).is_multiple_of(8) {
        header_bytes.push(b' ');
    }

    let mut out = Vec::with_capacity(8 + header_bytes.len() + offset);
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    for t in tensors {
        out.extend_from_slice(t.data);
    }
    Ok(out)
}

pub(crate) fn write_safetensors_atomic(
    path: &Path,
    tensors: &[SafetensorSpec<'_>],
    metadata: &BTreeMap<String, String>,
) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let bytes = encode_safetensors(tensors, metadata)?;
    let tmp = tmp_sibling_path(path);
    {
        let f = File::create(&tmp)?;
        let mut w = BufWriter::with_capacity(4 * 1024 * 1024, f);
        w.write_all(&bytes)?;
        w.flush()?;
    }
    fs::rename(&tmp, path)?;
    Ok(())
}

fn tmp_sibling_path(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".tmp");
    PathBuf::from(os)
}

pub(crate) fn manifest_path_for(output: &Path) -> PathBuf {
    if output
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
    {
        output.with_extension("manifest.jsonl")
    } else {
        let mut os = output.as_os_str().to_os_string();
        os.push(".manifest.jsonl");
        PathBuf::from(os)
    }
}

// =============================================================================
// Input JSONL Trajectory Parsing & Incremental Step Tokenization
// =============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StepSpec {
    pub(crate) step_idx: i32,
    pub(crate) text: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum TrajectoryBody {
    Tokens {
        tokens: Vec<u32>,
        offsets: Vec<usize>,
    },
    Steps {
        prefix_text: Option<String>,
        steps: Vec<StepSpec>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ChoiceProbeInput {
    pub(crate) probe_id: String,
    pub(crate) at_step_idx: i32,
    pub(crate) suffix_text: String,
    pub(crate) expected_options: Option<usize>,
    pub(crate) mark_token_offsets: Option<Vec<usize>>,
    pub(crate) eval_token_offset: Option<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TrajectoryInput {
    pub(crate) id: String,
    pub(crate) ikv_prefixes: Vec<String>,
    pub(crate) body: TrajectoryBody,
    pub(crate) choice_probes: Vec<ChoiceProbeInput>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ResolvedTarget {
    pub(crate) step_idx: i32,
    /// Relative 0-based index into `ResolvedTrajectory::tokens` (added to `ikv_len` for absolute pos).
    pub(crate) rel_offset: usize,
    pub(crate) byte_len: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ResolvedTrajectory {
    pub(crate) tokens: Vec<u32>,
    pub(crate) targets: Vec<ResolvedTarget>,
}

/// Parse one trajectory JSONL line.
///
/// Accepts:
/// - `{ "id"|"trajectory_id", "tokens": [u32], "offsets"?: [usize], "ikv_prefixes"?: [str] }`
/// - `{ "id"|"trajectory_id", "steps": [str | {"delta_text": str, "step_idx"?: i32}], "prefix_text"?: str, "ikv_prefixes"?: [str] }`
pub(crate) fn parse_trajectory_line(line: &str, line_num: usize) -> io::Result<TrajectoryInput> {
    let val: Value = serde_json::from_str(line).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("line {line_num}: invalid JSON: {e}"),
        )
    })?;
    let obj = val.as_object().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("line {line_num}: expected JSON object"),
        )
    })?;

    let id = obj
        .get("id")
        .or_else(|| obj.get("trajectory_id"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| format!("traj_{}", line_num.saturating_sub(1)));

    let ikv_prefixes = match obj.get("ikv_prefixes") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(arr)) => arr
            .iter()
            .map(|v| {
                v.as_str().map(ToOwned::to_owned).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("line {line_num}: `ikv_prefixes` entries must be strings"),
                    )
                })
            })
            .collect::<io::Result<Vec<_>>>()?,
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("line {line_num}: `ikv_prefixes` must be an array of strings"),
            ))
        }
    };

    let has_tokens = obj.contains_key("tokens");
    let has_steps = obj.contains_key("steps");
    if has_tokens == has_steps {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("line {line_num} ({id}): specify exactly one of `tokens` or `steps`"),
        ));
    }

    let body = if has_tokens {
        let tok_arr = obj
            .get("tokens")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("line {line_num} ({id}): `tokens` must be an array of u32"),
                )
            })?;
        if tok_arr.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("line {line_num} ({id}): `tokens` must be non-empty"),
            ));
        }
        let mut tokens = Vec::with_capacity(tok_arr.len());
        for t in tok_arr {
            let n = t
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("line {line_num} ({id}): token id must be a u32"),
                    )
                })?;
            tokens.push(n);
        }
        let offsets = match obj.get("offsets") {
            None | Some(Value::Null) => vec![tokens.len() - 1],
            Some(Value::Array(arr)) => {
                if arr.is_empty() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("line {line_num} ({id}): `offsets` must be non-empty"),
                    ));
                }
                let mut out = Vec::with_capacity(arr.len());
                for o in arr {
                    let idx = o
                        .as_u64()
                        .and_then(|v| usize::try_from(v).ok())
                        .ok_or_else(|| {
                            io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!("line {line_num} ({id}): offset must be a non-negative integer"),
                            )
                        })?;
                    if idx >= tokens.len() {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "line {line_num} ({id}): offset {idx} out of range for {} tokens",
                                tokens.len()
                            ),
                        ));
                    }
                    out.push(idx);
                }
                out
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("line {line_num} ({id}): `offsets` must be an array of integers"),
                ))
            }
        };
        TrajectoryBody::Tokens { tokens, offsets }
    } else {
        let prefix_text = match obj.get("prefix_text") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(s.clone()),
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("line {line_num} ({id}): `prefix_text` must be a string"),
                ))
            }
        };
        let step_arr = obj
            .get("steps")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("line {line_num} ({id}): `steps` must be an array"),
                )
            })?;
        if step_arr.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("line {line_num} ({id}): `steps` must be non-empty"),
            ));
        }
        let mut steps = Vec::with_capacity(step_arr.len());
        for (i, item) in step_arr.iter().enumerate() {
            if let Some(s) = item.as_str() {
                steps.push(StepSpec {
                    step_idx: i as i32,
                    text: s.to_owned(),
                });
            } else if let Some(so) = item.as_object() {
                let text = so
                    .get("delta_text")
                    .or_else(|| so.get("text"))
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("line {line_num} ({id}): step[{i}] object requires string `delta_text`"),
                        )
                    })?;
                let step_idx = so
                    .get("step_idx")
                    .and_then(Value::as_i64)
                    .and_then(|v| i32::try_from(v).ok())
                    .unwrap_or(i as i32);
                steps.push(StepSpec {
                    step_idx,
                    text: text.to_owned(),
                });
            } else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "line {line_num} ({id}): step[{i}] must be a string or object with `delta_text`"
                    ),
                ));
            }
        }
        TrajectoryBody::Steps { prefix_text, steps }
    };

    let valid_step_ids: Vec<i32> = match &body {
        TrajectoryBody::Tokens { offsets, .. } => (0..offsets.len() as i32).collect(),
        TrajectoryBody::Steps { steps, .. } => steps.iter().map(|s| s.step_idx).collect(),
    };

    let mut choice_probes = Vec::new();
    if let Some(cp_val) = obj.get("choice_probes").filter(|v| !v.is_null()) {
        let cp_arr = cp_val.as_array().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("line {line_num} ({id}): `choice_probes` must be an array"),
            )
        })?;
        for (p_idx, item) in cp_arr.iter().enumerate() {
            let po = item.as_object().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("line {line_num} ({id}): choice_probes[{p_idx}] must be an object"),
                )
            })?;
            let probe_id = po
                .get("probe_id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| format!("{id}:probe_{p_idx}"));
            let at_step_idx = po
                .get("at_step_idx")
                .and_then(Value::as_i64)
                .and_then(|v| i32::try_from(v).ok())
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "line {line_num} ({id}): choice_probes[{p_idx}] requires integer `at_step_idx`"
                        ),
                    )
                })?;
            if !valid_step_ids.contains(&at_step_idx) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "line {line_num} ({id}): choice_probes[{p_idx}] at_step_idx={at_step_idx} not in steps"
                    ),
                ));
            }
            let (suffix_text, expected_options) = if let Some(s) =
                po.get("suffix_text").and_then(Value::as_str)
            {
                if s.is_empty() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "line {line_num} ({id}): choice_probes[{p_idx}].suffix_text must not be empty"
                        ),
                    ));
                }
                (s.to_owned(), None)
            } else {
                let question = po
                    .get("question")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "line {line_num} ({id}): choice_probes[{p_idx}] requires `suffix_text` or `question` + `options`"
                            ),
                        )
                    })?;
                let opts_arr = po
                    .get("options")
                    .and_then(Value::as_array)
                    .ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "line {line_num} ({id}): choice_probes[{p_idx}].options must be an array of strings"
                            ),
                        )
                    })?;
                let mut options = Vec::with_capacity(opts_arr.len());
                for (oi, ov) in opts_arr.iter().enumerate() {
                    let os = ov.as_str().ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "line {line_num} ({id}): choice_probes[{p_idx}].options[{oi}] must be a string"
                            ),
                        )
                    })?;
                    options.push(os.to_owned());
                }
                let rendered = crate::probe::render_choice_suffix(question, &options)?;
                (rendered, Some(options.len()))
            };

            let mark_token_offsets = match po.get("mark_token_offsets") {
                None | Some(Value::Null) => None,
                Some(Value::Array(arr)) => {
                    let mut out = Vec::with_capacity(arr.len());
                    for mv in arr {
                        let off = mv
                            .as_u64()
                            .and_then(|u| usize::try_from(u).ok())
                            .ok_or_else(|| {
                                io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    format!(
                                        "line {line_num} ({id}): choice_probes[{p_idx}].mark_token_offsets entries must be non-negative integers"
                                    ),
                                )
                            })?;
                        out.push(off);
                    }
                    Some(out)
                }
                Some(_) => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "line {line_num} ({id}): choice_probes[{p_idx}].mark_token_offsets must be an array"
                        ),
                    ));
                }
            };
            let eval_token_offset = match po.get("eval_token_offset") {
                None | Some(Value::Null) => None,
                Some(v) => Some(
                    v.as_u64()
                        .and_then(|u| usize::try_from(u).ok())
                        .ok_or_else(|| {
                            io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!(
                                    "line {line_num} ({id}): choice_probes[{p_idx}].eval_token_offset must be a non-negative integer"
                                ),
                            )
                        })?,
                ),
            };
            choice_probes.push(ChoiceProbeInput {
                probe_id,
                at_step_idx,
                suffix_text,
                expected_options,
                mark_token_offsets,
                eval_token_offset,
            });
        }
    }

    if choice_probes.is_empty() {
        if let Some(eph_val) = obj.get("ephemeral_suffixes").filter(|v| !v.is_null()) {
            let eph_arr = eph_val.as_array().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("line {line_num} ({id}): `ephemeral_suffixes` must be an array"),
                )
            })?;
            if eph_arr.len() > valid_step_ids.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "line {line_num} ({id}): `ephemeral_suffixes` length {} exceeds steps length {}",
                        eph_arr.len(),
                        valid_step_ids.len()
                    ),
                ));
            }
            for (step_pos, list_val) in eph_arr.iter().enumerate() {
                let list = list_val.as_array().ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "line {line_num} ({id}): ephemeral_suffixes[{step_pos}] must be an array of strings"
                        ),
                    )
                })?;
                let step_idx = valid_step_ids[step_pos];
                for (local_idx, item) in list.iter().enumerate() {
                    let s = item.as_str().filter(|s| !s.is_empty()).ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "line {line_num} ({id}): ephemeral_suffixes[{step_pos}][{local_idx}] must be a non-empty string"
                            ),
                        )
                    })?;
                    choice_probes.push(ChoiceProbeInput {
                        probe_id: format!("{id}:s{step_idx}:p{local_idx}"),
                        at_step_idx: step_idx,
                        suffix_text: s.to_owned(),
                        expected_options: None,
                        mark_token_offsets: None,
                        eval_token_offset: None,
                    });
                }
            }
        }
    }

    Ok(TrajectoryInput {
        id,
        ikv_prefixes,
        body,
        choice_probes,
    })
}

/// Resolve a trajectory body into flat token IDs and per-step target offsets.
///
/// Steps are tokenized independently with `encode(text, false)` (matching live incremental
/// `append` BPE boundaries and preventing `<|...|>` special-token injection).
pub(crate) fn resolve_trajectory_with<Efn, Dfn>(
    traj: &TrajectoryInput,
    mut encode_plain: Efn,
    mut token_byte_len: Dfn,
) -> io::Result<ResolvedTrajectory>
where
    Efn: FnMut(&str) -> Vec<u32>,
    Dfn: FnMut(u32) -> usize,
{
    match &traj.body {
        TrajectoryBody::Tokens { tokens, offsets } => {
            let mut targets = Vec::with_capacity(offsets.len());
            let mut prev_end = 0usize;
            for (i, &off) in offsets.iter().enumerate() {
                let seg_start = if off >= prev_end { prev_end } else { off };
                let byte_len: usize = tokens[seg_start..=off]
                    .iter()
                    .map(|&id| token_byte_len(id))
                    .sum();
                targets.push(ResolvedTarget {
                    step_idx: i as i32,
                    rel_offset: off,
                    byte_len,
                });
                prev_end = off + 1;
            }
            Ok(ResolvedTrajectory {
                tokens: tokens.clone(),
                targets,
            })
        }
        TrajectoryBody::Steps { prefix_text, steps } => {
            let mut tokens = Vec::new();
            if let Some(prefix) = prefix_text.as_deref() {
                if !prefix.is_empty() {
                    tokens.extend(encode_plain(prefix));
                }
            }
            let mut targets = Vec::with_capacity(steps.len());
            for step in steps {
                let ids = encode_plain(&step.text);
                if ids.is_empty() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "trajectory `{}` step {} encoded to 0 tokens",
                            traj.id, step.step_idx
                        ),
                    ));
                }
                tokens.extend_from_slice(&ids);
                targets.push(ResolvedTarget {
                    step_idx: step.step_idx,
                    rel_offset: tokens.len() - 1,
                    byte_len: step.text.len(),
                });
            }
            Ok(ResolvedTrajectory { tokens, targets })
        }
    }
}

fn resolve_trajectory(traj: &TrajectoryInput, tk: &Tokenizer) -> io::Result<ResolvedTrajectory> {
    resolve_trajectory_with(
        traj,
        |s| tk.encode(s, false),
        |id| tk.decode_bytes(id).len(),
    )
}

/// Resolve per-trajectory `.ikv` paths from line `ikv_prefixes`, CLI `--ikv`, and `--ikv-dir`.
pub(crate) fn resolve_ikv_paths(
    line_prefixes: &[String],
    cli_ikv: &[PathBuf],
    ikv_dir: Option<&Path>,
) -> io::Result<Vec<PathBuf>> {
    if line_prefixes.is_empty() {
        return Ok(cli_ikv.to_vec());
    }
    let mut resolved = Vec::with_capacity(line_prefixes.len());
    for raw in line_prefixes {
        let p = Path::new(raw);
        if p.exists() {
            resolved.push(p.to_path_buf());
            continue;
        }
        // Match against explicit CLI --ikv paths by file name or stem.
        let stem_match = cli_ikv.iter().find(|cand| {
            cand.file_name().and_then(|s| s.to_str()) == Some(raw.as_str())
                || cand.file_stem().and_then(|s| s.to_str()) == Some(raw.as_str())
        });
        if let Some(found) = stem_match {
            resolved.push(found.clone());
            continue;
        }
        // Match against --ikv-dir (exact or with .ikv extension).
        if let Some(dir) = ikv_dir {
            let direct = dir.join(raw);
            if direct.exists() {
                resolved.push(direct);
                continue;
            }
            let with_ext = dir.join(format!("{raw}.ikv"));
            if with_ext.exists() {
                resolved.push(with_ext);
                continue;
            }
        }
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!(
                "cartridge `{raw}` from `ikv_prefixes` not found (pass --ikv or --ikv-dir)"
            ),
        ));
    }
    Ok(resolved)
}

/// Fast deterministic SHA-256 fingerprint of a GGUF file (size + first 4 MiB header/directory).
fn model_fingerprint(path: &str) -> io::Result<String> {
    use ring::digest::{Context, SHA256};
    let mut file = File::open(path)?;
    let len = file.metadata()?.len();
    let mut ctx = Context::new(&SHA256);
    ctx.update(&len.to_le_bytes());
    let mut buf = vec![0u8; 64 * 1024];
    let mut left = len.min(4 * 1024 * 1024) as usize;
    while left > 0 {
        let want = left.min(buf.len());
        let n = file.read(&mut buf[..want])?;
        if n == 0 {
            break;
        }
        ctx.update(&buf[..n]);
        left -= n;
    }
    let digest = ctx.finish();
    let mut hex = String::with_capacity(digest.as_ref().len() * 2);
    for b in digest.as_ref() {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok(hex)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ManifestKind {
    Tip,
    ChoiceMark,
    ChoiceEval,
}

impl ManifestKind {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Tip => "tip",
            Self::ChoiceMark => "choice_mark",
            Self::ChoiceEval => "choice_eval",
        }
    }
}

struct ManifestRow {
    row_idx: usize,
    id: String,
    traj_idx: i32,
    step_idx: i32,
    token_pos: i32,
    byte_len: usize,
    kind: ManifestKind,
    probe_id: Option<String>,
    option_idx: Option<usize>,
}

fn write_manifest_atomic(path: &Path, rows: &[ManifestRow]) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let tmp = tmp_sibling_path(path);
    {
        let f = File::create(&tmp)?;
        let mut w = BufWriter::with_capacity(1024 * 1024, f);
        for r in rows {
            let mut obj = serde_json::Map::new();
            obj.insert("row_idx".into(), json!(r.row_idx));
            obj.insert("id".into(), json!(r.id));
            obj.insert("traj_idx".into(), json!(r.traj_idx));
            obj.insert("step_idx".into(), json!(r.step_idx));
            obj.insert("token_pos".into(), json!(r.token_pos));
            obj.insert("byte_len".into(), json!(r.byte_len));
            obj.insert("kind".into(), json!(r.kind.as_str()));
            if let Some(pid) = &r.probe_id {
                obj.insert("probe_id".into(), json!(pid));
            }
            if let Some(oidx) = r.option_idx {
                obj.insert("option_idx".into(), json!(oidx));
            }
            serde_json::to_writer(&mut w, &Value::Object(obj))
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            w.write_all(b"\n")?;
        }
        w.flush()?;
    }
    fs::rename(&tmp, path)?;
    Ok(())
}

fn i32_slice_as_le_bytes(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Entry point for `inkspren dump-hidden`.
pub fn run_dump_hidden(config: &DumpHiddenConfig, options: &Opts) -> Result<()> {
    let started = Instant::now();

    // Parse all input JSONL lines upfront so schema errors fail fast before loading 11 GiB weights.
    let input_file = File::open(&config.input)?;
    let reader = BufReader::new(input_file);
    let mut trajectories = Vec::new();
    for (idx, line_res) in reader.lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        trajectories.push(parse_trajectory_line(trimmed, idx + 1)?);
    }
    if trajectories.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("no trajectories found in {}", config.input.display()),
        )
        .into());
    }

    // Pre-validate all referenced `.ikv` paths exist before loading the model.
    let mut traj_ikvs = Vec::with_capacity(trajectories.len());
    for t in &trajectories {
        traj_ikvs.push(resolve_ikv_paths(
            &t.ikv_prefixes,
            &config.ikv,
            config.ikv_dir.as_deref(),
        )?);
    }

    let model_sha = model_fingerprint(&options.model)?;
    let (mut engine, tk) = load_command_engine("dump-hidden", options)?;

    #[cfg(feature = "cartridge")]
    let mut ikv_cache: HashMap<PathBuf, (inkspren_core::ikv::MountedIkv, Vec<u32>)> =
        HashMap::new();

    let elem_bytes = config.dtype.elem_bytes();
    let row_bytes = E * elem_bytes;
    let mut all_fout: Vec<u8> = Vec::new();
    let mut all_loop2: Vec<u8> = Vec::new();
    let mut all_loop3: Vec<u8> = Vec::new();
    let mut all_traj_idx: Vec<i32> = Vec::new();
    let mut all_step_idx: Vec<i32> = Vec::new();
    let mut all_token_pos: Vec<i32> = Vec::new();
    let mut manifest_rows: Vec<ManifestRow> = Vec::new();
    // Only a mounted cartridge adds a name or moves the start position.
    #[cfg_attr(not(feature = "cartridge"), allow(unused_mut))]
    let mut used_ikv_names: Vec<String> = Vec::new();
    let mut total_prefill_tokens: usize = 0;

    for (traj_i, (traj, ikv_paths)) in trajectories.iter().zip(traj_ikvs.iter()).enumerate() {
        let resolved = resolve_trajectory(traj, &tk)?;
        engine.reset()?;

        #[cfg_attr(not(feature = "cartridge"), allow(unused_mut))]
        let mut pos = 0usize;
        if !ikv_paths.is_empty() {
            #[cfg(not(feature = "cartridge"))]
            {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "--ikv requires building inkspren with the `cartridge` feature",
                )
                .into());
            }
            #[cfg(feature = "cartridge")]
            {
                for (ci, path) in ikv_paths.iter().enumerate() {
                    if !ikv_cache.contains_key(path) {
                        let p_str = path.to_string_lossy().to_string();
                        let cart = inkspren_core::ikv::MountedIkv::open(&p_str)?;
                        if cart.header.model_vocab as usize != engine.model.n_vocab {
                            return Err(inkspren_core::CoreError::from(
                                inkspren_core::IkvError::VocabMismatch {
                                    cartridge: cart.header.model_vocab,
                                    model: engine.model.n_vocab,
                                },
                            )
                            .into());
                        }
                        let ids = cart.read_all_tokens()?;
                        ikv_cache.insert(path.clone(), (cart, ids));
                    }
                    let name = path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("cartridge.ikv")
                        .to_string();
                    if !used_ikv_names.contains(&name) {
                        used_ikv_names.push(name);
                    }
                    let (cart, ids) = ikv_cache.get(path).unwrap();
                    if !ids.is_empty() {
                        let is_eof = ci + 1 == ikv_paths.len();
                        let spliced = engine.splice_cartridge_range(
                            cart,
                            ids,
                            0..ids.len(),
                            pos,
                            is_eof,
                        )?;
                        if spliced.is_none() {
                            return Err(crate::CartridgeGpuError::InvalidKvGeometry.into());
                        }
                        pos += ids.len();
                    }
                }
            }
        }

        let traj_idx_i32 = i32::try_from(traj_i)?;
        let mut append_tap_row = |tap: &HiddenTap,
                                  abs_pos: usize,
                                  step_idx: i32,
                                  byte_len: usize,
                                  kind: ManifestKind,
                                  probe_id: Option<String>,
                                  option_idx: Option<usize>|
         -> Result<()> {
            let row_idx = manifest_rows.len();
            if config.taps.fout {
                let slice = tap.fout_slice(abs_pos).expect("verified fout target");
                debug_assert_eq!(slice.len(), row_bytes);
                all_fout.extend_from_slice(slice);
            }
            if config.taps.loop2 {
                let slice = tap.loop2_slice(abs_pos).expect("verified loop2 target");
                debug_assert_eq!(slice.len(), row_bytes);
                all_loop2.extend_from_slice(slice);
            }
            if config.taps.loop3 {
                let slice = tap.loop3_slice(abs_pos).expect("verified loop3 target");
                debug_assert_eq!(slice.len(), row_bytes);
                all_loop3.extend_from_slice(slice);
            }
            all_traj_idx.push(traj_idx_i32);
            all_step_idx.push(step_idx);
            let pos_i32 = i32::try_from(abs_pos)?;
            all_token_pos.push(pos_i32);
            manifest_rows.push(ManifestRow {
                row_idx,
                id: traj.id.clone(),
                traj_idx: traj_idx_i32,
                step_idx,
                token_pos: pos_i32,
                byte_len,
                kind,
                probe_id,
                option_idx,
            });
            Ok(())
        };

        let mut traj_emitted_rows = 0usize;
        if traj.choice_probes.is_empty() {
            let abs_targets: Vec<usize> = resolved
                .targets
                .iter()
                .map(|t| pos + t.rel_offset)
                .collect();
            let mut tap = HiddenTap::new(config.taps, config.dtype, abs_targets);
            engine.prefill_with_hidden_tap(pos, &resolved.tokens, &mut tap)?;
            tap.verify_complete()?;
            total_prefill_tokens += resolved.tokens.len();

            for t in &resolved.targets {
                let abs_pos = pos + t.rel_offset;
                append_tap_row(
                    &tap,
                    abs_pos,
                    t.step_idx,
                    t.byte_len,
                    ManifestKind::Tip,
                    None,
                    None,
                )?;
                traj_emitted_rows += 1;
            }
        } else {
            // Group choice probes by target step_idx so we batch all tokens up to each probed
            // step, run each ephemeral probe inside ProbeGuard (bit-exact rollback), then continue.
            let mut probes_by_step: HashMap<i32, Vec<&ChoiceProbeInput>> = HashMap::new();
            for p in &traj.choice_probes {
                probes_by_step.entry(p.at_step_idx).or_default().push(p);
            }

            let mut seg_tok_start = 0usize;
            let mut seg_target_start = 0usize;
            let n_targets = resolved.targets.len();

            for t_idx in 0..n_targets {
                let target = &resolved.targets[t_idx];
                let has_probes = probes_by_step.contains_key(&target.step_idx);
                let is_last_target = t_idx + 1 == n_targets;
                if !has_probes && !is_last_target {
                    continue;
                }

                let seg_tok_end = if is_last_target && !has_probes {
                    resolved.tokens.len()
                } else {
                    target.rel_offset + 1
                };
                let seg_tokens = &resolved.tokens[seg_tok_start..seg_tok_end];
                let seg_targets = &resolved.targets[seg_target_start..=t_idx];
                let seg_base_pos = pos + seg_tok_start;
                let abs_targets: Vec<usize> =
                    seg_targets.iter().map(|t| pos + t.rel_offset).collect();

                let mut tap = HiddenTap::new(config.taps, config.dtype, abs_targets);
                engine.prefill_with_hidden_tap(seg_base_pos, seg_tokens, &mut tap)?;
                tap.verify_complete()?;
                total_prefill_tokens += seg_tokens.len();

                for t in seg_targets {
                    let abs_pos = pos + t.rel_offset;
                    append_tap_row(
                        &tap,
                        abs_pos,
                        t.step_idx,
                        t.byte_len,
                        ManifestKind::Tip,
                        None,
                        None,
                    )?;
                    traj_emitted_rows += 1;
                }

                let cur_pos = pos + seg_tok_end;
                if let Some(step_probes) = probes_by_step.get(&target.step_idx) {
                    for probe in step_probes {
                        let (probe_tokens, mark_offsets, eval_offset) =
                            if let (Some(marks), Some(eval_off)) =
                                (&probe.mark_token_offsets, probe.eval_token_offset)
                            {
                                let toks = tk.encode(&probe.suffix_text, false);
                                if toks.is_empty() {
                                    return Err(io::Error::new(
                                        io::ErrorKind::InvalidData,
                                        format!(
                                            "probe `{}` suffix_text encoded to zero tokens",
                                            probe.probe_id
                                        ),
                                    )
                                    .into());
                                }
                                if marks.iter().any(|&o| o >= toks.len()) || eval_off >= toks.len()
                                {
                                    return Err(io::Error::new(
                                        io::ErrorKind::InvalidData,
                                        format!(
                                            "probe `{}` explicit token offset out of range for {} tokens",
                                            probe.probe_id,
                                            toks.len()
                                        ),
                                    )
                                    .into());
                                }
                                (toks, marks.clone(), eval_off)
                            } else {
                                let tok = crate::probe::tokenize_choice_suffix(
                                    &probe.suffix_text,
                                    probe.expected_options,
                                    &tk,
                                )?;
                                (tok.tokens, tok.mark_offsets, tok.eval_offset)
                            };

                        let mut probe_targets: Vec<usize> =
                            mark_offsets.iter().map(|&o| cur_pos + o).collect();
                        probe_targets.push(cur_pos + eval_offset);
                        let mut ptap = HiddenTap::new(config.taps, config.dtype, probe_targets);

                        let mut guard =
                            crate::probe::ProbeGuard::enter(&mut engine, cur_pos, probe_tokens.len())?;
                        let prefill_res = guard
                            .engine()
                            .prefill_with_hidden_tap(cur_pos, &probe_tokens, &mut ptap)
                            .and_then(|()| ptap.verify_complete());
                        let restore_res = guard.commit_restore();
                        restore_res?;
                        prefill_res?;
                        total_prefill_tokens += probe_tokens.len();

                        for (opt_idx, &mark_off) in mark_offsets.iter().enumerate() {
                            append_tap_row(
                                &ptap,
                                cur_pos + mark_off,
                                probe.at_step_idx,
                                probe.suffix_text.len(),
                                ManifestKind::ChoiceMark,
                                Some(probe.probe_id.clone()),
                                Some(opt_idx),
                            )?;
                            traj_emitted_rows += 1;
                        }
                        append_tap_row(
                            &ptap,
                            cur_pos + eval_offset,
                            probe.at_step_idx,
                            probe.suffix_text.len(),
                            ManifestKind::ChoiceEval,
                            Some(probe.probe_id.clone()),
                            None,
                        )?;
                        traj_emitted_rows += 1;
                    }
                }

                seg_tok_start = seg_tok_end;
                seg_target_start = t_idx + 1;
            }
        }

        if !options.quiet {
            let secs = started.elapsed().as_secs_f64().max(1e-6);
            eprintln!(
                "[dump-hidden] traj={}/{} id={} prefix_tok={} new_tok={} rows={} total_rows={} ({:.0} tok/s)",
                traj_i + 1,
                trajectories.len(),
                traj.id,
                pos,
                resolved.tokens.len(),
                traj_emitted_rows,
                manifest_rows.len(),
                total_prefill_tokens as f64 / secs,
            );
        }
    }

    let n_rows = manifest_rows.len();
    let dtype_str = config.dtype.as_safetensors_dtype();
    let traj_idx_bytes = i32_slice_as_le_bytes(&all_traj_idx);
    let step_idx_bytes = i32_slice_as_le_bytes(&all_step_idx);
    let token_pos_bytes = i32_slice_as_le_bytes(&all_token_pos);

    let mut tensors = Vec::new();
    if config.taps.fout {
        tensors.push(SafetensorSpec {
            name: "h_fout",
            dtype: dtype_str,
            shape: vec![n_rows, E],
            data: &all_fout,
        });
    }
    if config.taps.loop2 {
        tensors.push(SafetensorSpec {
            name: "h_loop2",
            dtype: dtype_str,
            shape: vec![n_rows, E],
            data: &all_loop2,
        });
    }
    if config.taps.loop3 {
        tensors.push(SafetensorSpec {
            name: "h_loop3",
            dtype: dtype_str,
            shape: vec![n_rows, E],
            data: &all_loop3,
        });
    }
    tensors.push(SafetensorSpec {
        name: "traj_idx",
        dtype: "I32",
        shape: vec![n_rows],
        data: &traj_idx_bytes,
    });
    tensors.push(SafetensorSpec {
        name: "step_idx",
        dtype: "I32",
        shape: vec![n_rows],
        data: &step_idx_bytes,
    });
    tensors.push(SafetensorSpec {
        name: "token_pos",
        dtype: "I32",
        shape: vec![n_rows],
        data: &token_pos_bytes,
    });

    let quant_label = if engine.model.uses_mixed_iq() {
        "iq2_mixed"
    } else if engine.model.uses_packed_iq() {
        "iq3"
    } else {
        "q4"
    };
    let loopcd_label = match engine.guidance() {
        inkspren_core::guidance::Guidance::Hidden => "hidden",
        inkspren_core::guidance::Guidance::Off => "off",
    };
    let kv_enc_label = if engine.cache.encoding().is_kv8() {
        "kv8"
    } else {
        "fp16"
    };

    let mut metadata = BTreeMap::new();
    metadata.insert("format".into(), "inkspren-hidden.v1".into());
    metadata.insert("d_model".into(), E.to_string());
    metadata.insert("quant".into(), quant_label.into());
    metadata.insert("model_sha".into(), model_sha);
    metadata.insert("loopcd".into(), loopcd_label.into());
    metadata.insert("kv_encoding".into(), kv_enc_label.into());
    metadata.insert("dtype".into(), dtype_str.into());
    metadata.insert("taps".into(), config.taps.label());
    metadata.insert("ikv_names".into(), used_ikv_names.join(","));

    let manifest_path = manifest_path_for(&config.output);
    write_safetensors_atomic(&config.output, &tensors, &metadata)?;
    write_manifest_atomic(&manifest_path, &manifest_rows)?;

    if !options.quiet {
        eprintln!(
            "[dump-hidden] DONE: {} trajectories, {} rows, {} tokens -> {} + {} ({:.2}s)",
            trajectories.len(),
            n_rows,
            total_prefill_tokens,
            config.output.display(),
            manifest_path.display(),
            started.elapsed().as_secs_f64(),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f16_to_f32(bits: u16) -> f32 {
        let sign = ((bits & 0x8000) as u32) << 16;
        let exp = ((bits >> 10) & 0x1f) as u32;
        let mant = (bits & 0x03ff) as u32;
        if exp == 0 {
            if mant == 0 {
                return f32::from_bits(sign);
            }
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            return f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13));
        }
        if exp == 31 {
            return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
        }
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }

    fn bf16_to_f32(bits: u16) -> f32 {
        f32::from_bits((bits as u32) << 16)
    }

    #[test]
    fn reverse_phys_row_maps_chronological_positions_correctly() {
        assert_eq!(reverse_phys_row(0, 1, 0), 0);
        assert_eq!(reverse_phys_row(42, 1, 42), 0);
        assert_eq!(reverse_phys_row(0, 4, 0), 3);
        assert_eq!(reverse_phys_row(0, 4, 1), 2);
        assert_eq!(reverse_phys_row(0, 4, 2), 1);
        assert_eq!(reverse_phys_row(0, 4, 3), 0);
        assert_eq!(reverse_phys_row(256, 256, 256), 255);
        assert_eq!(reverse_phys_row(256, 256, 511), 0);
        assert_eq!(reverse_phys_row(256, 256, 300), 211);
    }

    #[test]
    fn hidden_tap_range_and_first_target_respect_chunk_boundaries() {
        let tap = HiddenTap::new(
            HiddenTapSet {
                fout: true,
                loop2: true,
                loop3: true,
            },
            HiddenDtype::F16,
            vec![300, 12, 255, 12, 40],
        );
        assert_eq!(tap.targets, vec![12, 40, 255, 300]);
        assert_eq!(tap.first_target_in(&(0..12)), None);
        assert_eq!(tap.first_target_in(&(0..256)), Some(12));
        assert_eq!(tap.targets_in_range(&(0..256)), 0..3);
        assert_eq!(tap.first_target_in(&(256..512)), Some(300));
        assert_eq!(tap.targets_in_range(&(256..512)), 3..4);
        assert_eq!(tap.first_target_in(&(301..512)), None);
        assert!(tap.wants_slot(LOOP2_SLOT));
        assert!(tap.wants_slot(LOOP3_SLOT));
        assert!(!tap.wants_slot(5));
        assert!(!tap.wants_slot(17));
        assert!(!tap.wants_slot(23));
    }

    #[test]
    fn float_conversions_round_nearest_even() {
        for &v in &[0.0f32, -0.0, 1.0, -2.5, 0.125, 65504.0, 1e-6] {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            assert!((back - v).abs() <= v.abs() * 1e-3 + 1e-4, "f16 {v} -> {back}");
            let b = f32_to_bf16(v);
            let bback = bf16_to_f32(b);
            assert!((bback - v).abs() <= v.abs() * 1e-2 + 1e-6, "bf16 {v} -> {bback}");
        }
        assert!(f16_to_f32(f32_to_f16(f32::INFINITY)).is_infinite());
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
        assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
    }

    #[test]
    fn safetensors_serialization_header_alignment_and_roundtrip() {
        let f16_vals = [1.0f32, -0.5, 2.25, 0.0];
        let mut h_bytes = vec![0u8; f16_vals.len() * 2];
        encode_f32_into(&f16_vals, HiddenDtype::F16, &mut h_bytes);
        let idx_bytes = i32_slice_as_le_bytes(&[0, 1]);
        let pos_bytes = i32_slice_as_le_bytes(&[10, 25]);

        let tensors = vec![
            SafetensorSpec {
                name: "h_fout",
                dtype: "F16",
                shape: vec![2, 2],
                data: &h_bytes,
            },
            SafetensorSpec {
                name: "traj_idx",
                dtype: "I32",
                shape: vec![2],
                data: &idx_bytes,
            },
            SafetensorSpec {
                name: "token_pos",
                dtype: "I32",
                shape: vec![2],
                data: &pos_bytes,
            },
        ];
        let mut meta = BTreeMap::new();
        meta.insert("d_model".into(), "2304".into());
        meta.insert("quant".into(), "iq3".into());
        meta.insert("loopcd".into(), "hidden".into());

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("shard.safetensors");
        write_safetensors_atomic(&path, &tensors, &meta).unwrap();

        let raw = fs::read(&path).unwrap();
        let header_len = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
        assert_eq!((8 + header_len) % 8, 0, "payload must be 8-byte aligned");
        let hdr: Value = serde_json::from_slice(&raw[8..8 + header_len]).unwrap();
        let obj = hdr.as_object().unwrap();
        assert_eq!(obj["__metadata__"]["d_model"], "2304");
        assert_eq!(obj["__metadata__"]["quant"], "iq3");
        assert_eq!(obj["h_fout"]["dtype"], "F16");
        assert_eq!(obj["h_fout"]["shape"], json!([2, 2]));
        assert_eq!(obj["h_fout"]["data_offsets"], json!([0, 8]));
        assert_eq!(obj["traj_idx"]["data_offsets"], json!([8, 16]));
        assert_eq!(obj["token_pos"]["data_offsets"], json!([16, 24]));
        assert_eq!(raw.len(), 8 + header_len + 24);

        let payload = &raw[8 + header_len..];
        let got_h: Vec<f32> = payload[0..8]
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        assert_eq!(got_h, f16_vals);
        let got_pos: Vec<i32> = payload[16..24]
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(got_pos, vec![10, 25]);
    }

    #[test]
    fn incremental_step_tokenization_and_tokens_offsets_parse_cleanly() {
        let line_tokens = r#"{"id":"t1","tokens":[10,20,30,40],"offsets":[1,3]}"#;
        let parsed = parse_trajectory_line(line_tokens, 1).unwrap();
        assert_eq!(parsed.id, "t1");
        let resolved = resolve_trajectory_with(&parsed, |_| unreachable!(), |_| 2).unwrap();
        assert_eq!(resolved.tokens, vec![10, 20, 30, 40]);
        assert_eq!(
            resolved.targets,
            vec![
                ResolvedTarget { step_idx: 0, rel_offset: 1, byte_len: 4 },
                ResolvedTarget { step_idx: 1, rel_offset: 3, byte_len: 4 },
            ]
        );

        // Plain string steps
        let line_steps = r#"{"id":"s1","prefix_text":"sys ","steps":["ev1","ev22"]}"#;
        let parsed = parse_trajectory_line(line_steps, 2).unwrap();
        // Mock byte-level tokenizer: 1 token per byte, independent per step.
        let resolved =
            resolve_trajectory_with(&parsed, |s| s.bytes().map(u32::from).collect(), |_| 1)
                .unwrap();
        assert_eq!(resolved.tokens.len(), 4 + 3 + 4);
        assert_eq!(
            resolved.targets,
            vec![
                ResolvedTarget { step_idx: 0, rel_offset: 6, byte_len: 3 },
                ResolvedTarget { step_idx: 1, rel_offset: 10, byte_len: 4 },
            ]
        );

        // Golden-eval object steps + trajectory_id + ikv_prefixes
        let line_golden = r#"{"trajectory_id":"g01","ikv_prefixes":["profile.ikv"],"steps":[{"step_idx":0,"delta_text":"ab"},{"step_idx":2,"delta_text":"cde"}]}"#;
        let parsed = parse_trajectory_line(line_golden, 3).unwrap();
        assert_eq!(parsed.id, "g01");
        assert_eq!(parsed.ikv_prefixes, vec!["profile.ikv"]);
        let resolved =
            resolve_trajectory_with(&parsed, |s| s.bytes().map(u32::from).collect(), |_| 1)
                .unwrap();
        assert_eq!(
            resolved.targets,
            vec![
                ResolvedTarget { step_idx: 0, rel_offset: 1, byte_len: 2 },
                ResolvedTarget { step_idx: 2, rel_offset: 4, byte_len: 3 },
            ]
        );
    }

    #[test]
    fn manifest_path_follows_safetensors_convention() {
        assert_eq!(
            manifest_path_for(Path::new("/tmp/out.safetensors")),
            PathBuf::from("/tmp/out.manifest.jsonl")
        );
        assert_eq!(
            manifest_path_for(Path::new("/tmp/out.bin")),
            PathBuf::from("/tmp/out.bin.manifest.jsonl")
        );
    }

    #[test]
    fn parses_choice_probes_and_ephemeral_suffixes_and_writes_tagged_manifest() {
        let line_cp = r#"{
            "trajectory_id": "mc_001",
            "steps": [{"step_idx": 0, "delta_text": "ev0"}, {"step_idx": 1, "delta_text": "ev1"}],
            "choice_probes": [
                {"probe_id": "p1", "at_step_idx": 1, "question": "Next action?", "options": ["Ignore", "Watch", "Wake"]}
            ]
        }"#;
        let parsed = parse_trajectory_line(line_cp, 1).unwrap();
        assert_eq!(parsed.choice_probes.len(), 1);
        assert_eq!(parsed.choice_probes[0].probe_id, "p1");
        assert_eq!(parsed.choice_probes[0].at_step_idx, 1);
        assert_eq!(parsed.choice_probes[0].expected_options, Some(3));
        assert!(parsed.choice_probes[0].suffix_text.contains("(3) Wake [MARK]\n[EVAL]"));

        let line_eph = r#"{
            "id": "doc_001",
            "steps": ["a", "b"],
            "ephemeral_suffixes": [[], ["\n[DECIDE]\nQ: Tone?\n(1) Formal [MARK]\n(2) Casual [MARK]\n[EVAL]"]]
        }"#;
        let parsed_eph = parse_trajectory_line(line_eph, 2).unwrap();
        assert_eq!(parsed_eph.choice_probes.len(), 1);
        assert_eq!(parsed_eph.choice_probes[0].probe_id, "doc_001:s1:p0");
        assert_eq!(parsed_eph.choice_probes[0].at_step_idx, 1);

        let bad_step = r#"{
            "id": "bad",
            "steps": ["a"],
            "choice_probes": [{"probe_id": "p", "at_step_idx": 5, "question": "Q", "options": ["A", "B"]}]
        }"#;
        assert!(parse_trajectory_line(bad_step, 3).is_err());

        let dir = tempfile::tempdir().unwrap();
        let mpath = dir.path().join("shard.manifest.jsonl");
        let rows = vec![
            ManifestRow {
                row_idx: 0,
                id: "mc_001".into(),
                traj_idx: 0,
                step_idx: 1,
                token_pos: 20,
                byte_len: 10,
                kind: ManifestKind::Tip,
                probe_id: None,
                option_idx: None,
            },
            ManifestRow {
                row_idx: 1,
                id: "mc_001".into(),
                traj_idx: 0,
                step_idx: 1,
                token_pos: 32,
                byte_len: 50,
                kind: ManifestKind::ChoiceMark,
                probe_id: Some("p1".into()),
                option_idx: Some(0),
            },
            ManifestRow {
                row_idx: 2,
                id: "mc_001".into(),
                traj_idx: 0,
                step_idx: 1,
                token_pos: 41,
                byte_len: 50,
                kind: ManifestKind::ChoiceEval,
                probe_id: Some("p1".into()),
                option_idx: None,
            },
        ];
        write_manifest_atomic(&mpath, &rows).unwrap();
        let lines: Vec<Value> = fs::read_to_string(&mpath)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0]["kind"], "tip");
        assert!(lines[0].get("probe_id").is_none());
        assert_eq!(lines[1]["kind"], "choice_mark");
        assert_eq!(lines[1]["probe_id"], "p1");
        assert_eq!(lines[1]["option_idx"], 0);
        assert_eq!(lines[2]["kind"], "choice_eval");
        assert_eq!(lines[2]["probe_id"], "p1");
        assert!(lines[2].get("option_idx").is_none());
    }
}
