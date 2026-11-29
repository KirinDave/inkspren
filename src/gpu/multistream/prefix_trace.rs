use super::*;
use crate::gpu::model::E;
use inkspren::multistream_imsa::Adapter;
use inkspren::multistream_tick::{CHANNELS, INPUTS, OUTPUTS};
use std::collections::BTreeSet;
use std::io::{BufWriter, Read, Write};
use std::path::Path;

pub(in crate::gpu) const TARGET_LAYER: usize = 17;
pub(in crate::gpu) const TARGET_SLOT: usize = 47;
const TOP: usize = 4;
const MAX_EPISODE_BYTES: u64 = 4 << 20;
const READOUT_TENSORS: [&str; 3] = [
    "output_channel_embedding.weight",
    "silence_adapter.unembed_delta",
    "silence_adapter.unembed_bias",
];

#[derive(Default)]
pub(in crate::gpu) struct PrefixTrace {
    tick: Option<u32>,
    rows: Vec<TraceRow>,
    pre_readout: [Option<Vec<f32>>; OUTPUTS],
}

pub(in crate::gpu) struct TargetCapture {
    pub wo_input: Vec<f32>,
    pub base_wo: Vec<f32>,
    pub residual: Option<StateVector>,
    pub depth: Vec<StateVector>,
    pub message_bank: [StateVector; 2],
    pub mlp_message: Vec<f32>,
}

pub(in crate::gpu) struct ControllerCapture {
    pub u: Vec<f32>,
    pub message: Vec<f32>,
    pub normalized: Vec<f32>,
    pub output: Vec<f32>,
}

#[derive(Debug)]
pub(in crate::gpu) struct StateVector {
    pub handle: usize,
    pub values: Vec<f32>,
}

pub(in crate::gpu) struct VisitOutput {
    pub layer: usize,
    pub slot: usize,
    pub state: StateVector,
}

struct Candidate {
    target: u32,
    winner: u32,
    scores: Vec<(u32, f32)>,
    pre_readout_hidden: Option<Vec<f32>>,
}

pub(in crate::gpu) struct TraceRow {
    tick: u32,
    index: usize,
    token: u32,
    channel: usize,
    position: u32,
    key: Option<usize>,
    loopcd: Option<[Vec<f32>; 2]>,
    target: Option<TargetCapture>,
    controller: Option<ControllerCapture>,
    outputs: Vec<VisitOutput>,
    candidates: Option<Candidate>,
}

impl PrefixTrace {
    pub(in crate::gpu) fn begin_tick(&mut self, plan: &inkspren::multistream_tick::TickPlan) {
        assert!(self.tick.is_none() && self.rows.is_empty());
        self.tick = Some(plan.tick);
        self.rows = plan
            .rows
            .iter()
            .enumerate()
            .map(|(index, row)| TraceRow {
                tick: plan.tick,
                index,
                token: row.token,
                channel: row.channel,
                position: row.position,
                key: row.key,
                loopcd: None,
                target: None,
                controller: None,
                outputs: Vec::new(),
                candidates: None,
            })
            .collect();
    }

    pub(in crate::gpu) fn set_loopcd(&mut self, values: Vec<[Vec<f32>; 2]>) {
        assert_eq!(values.len(), self.rows.len());
        for (row, value) in self.rows.iter_mut().zip(values) {
            assert!(row.loopcd.replace(value).is_none());
        }
    }

    pub(in crate::gpu) fn set_target(&mut self, values: Vec<TargetCapture>) {
        assert_eq!(values.len(), self.rows.len());
        for (row, value) in self.rows.iter_mut().zip(values) {
            assert!(row.target.replace(value).is_none());
        }
    }

    pub(in crate::gpu) fn set_controller(&mut self, values: Vec<ControllerCapture>) {
        assert_eq!(values.len(), self.rows.len());
        for (row, value) in self.rows.iter_mut().zip(values) {
            assert!(row.controller.replace(value).is_none());
        }
    }

    pub(in crate::gpu) fn push_output(
        &mut self,
        layer: usize,
        slot: usize,
        handle: usize,
        values: Vec<Vec<f32>>,
    ) {
        assert_eq!(values.len(), self.rows.len());
        for (row, values) in self.rows.iter_mut().zip(values) {
            row.outputs.push(VisitOutput {
                layer,
                slot,
                state: StateVector { handle, values },
            });
        }
    }

    pub(in crate::gpu) fn attach_logits(
        &mut self,
        first_output: usize,
        logits: &[Vec<f32>],
        targets: &[u32],
        silence: u32,
    ) -> Result<()> {
        if logits.len() != OUTPUTS
            || targets.len() != OUTPUTS
            || self.rows.len() - first_output != OUTPUTS
        {
            return Err("prefix trace requires the legacy output layout".into());
        }
        for (i, ((scores, &target), row)) in logits
            .iter()
            .zip(targets)
            .zip(&mut self.rows[first_output..])
            .enumerate()
        {
            if scores.is_empty()
                || target as usize >= scores.len()
                || silence as usize >= scores.len()
            {
                return Err("prefix trace requires complete native output logits".into());
            }
            let mut top = [(0, f32::NEG_INFINITY); TOP];
            for (id, &score) in scores.iter().enumerate() {
                if !score.is_finite() {
                    return Err("nonfinite prefix trace logit".into());
                }
                if let Some(slot) = top.iter().position(|&(_, old)| score > old) {
                    top[slot..].rotate_right(1);
                    top[slot] = (id as u32, score);
                }
            }
            let ids = top
                .into_iter()
                .map(|p| p.0)
                .chain([target, silence])
                .collect::<BTreeSet<_>>();
            row.candidates = Some(Candidate {
                target,
                winner: top[0].0,
                scores: ids
                    .into_iter()
                    .map(|id| (id, scores[id as usize]))
                    .collect(),
                pre_readout_hidden: self.pre_readout[i].take(),
            });
            assert_eq!(row.channel, i + INPUTS);
        }
        Ok(())
    }

    pub(in crate::gpu) fn record_pre_readout(
        &mut self,
        slot: usize,
        value: Vec<f32>,
    ) -> Result<()> {
        if value.len() != E || value.iter().any(|v| !v.is_finite()) {
            return Err("invalid native pre-readout hidden".into());
        }
        assert!(self.pre_readout[slot].replace(value).is_none());
        Ok(())
    }

    pub(in crate::gpu) fn finish_tick(&mut self) -> Result<Vec<TraceRow>> {
        let tick = self
            .tick
            .take()
            .ok_or("prefix trace tick was not started")?;
        if self.rows.iter().any(|row| {
            row.tick != tick
                || row.loopcd.is_none()
                || row.target.is_none()
                || row.controller.is_none()
                || row.outputs.len() != 7
                || row.outputs[0].layer != TARGET_LAYER
                || row.outputs[0].slot != TARGET_SLOT
                || row.outputs[1..]
                    .iter()
                    .enumerate()
                    .any(|(i, output)| output.layer != 18 + i || output.slot != 18 + i)
                || (row.channel >= INPUTS) != row.candidates.is_some()
                || row
                    .candidates
                    .as_ref()
                    .is_some_and(|candidate| candidate.pre_readout_hidden.is_none())
        }) {
            return Err("incomplete native prefix trace topology".into());
        }
        Ok(std::mem::take(&mut self.rows))
    }
}

struct SampleTick {
    inputs: [Option<u32>; INPUTS],
    teacher: [u32; OUTPUTS],
    supervised: [bool; OUTPUTS],
}

struct Episode {
    id: String,
    source: String,
    ticks: Vec<SampleTick>,
}

fn episode(path: &Path, vocab: usize) -> Result<Episode> {
    let mut text = String::new();
    fs::File::open(path)?
        .take(MAX_EPISODE_BYTES + 1)
        .read_to_string(&mut text)?;
    if text.len() as u64 > MAX_EPISODE_BYTES {
        return Err("prefix trace episode exceeds 4 MiB".into());
    }
    let mut lines = text.lines().filter(|line| !line.trim().is_empty());
    let item: Value = serde_json::from_str(lines.next().ok_or("missing prefix trace episode")?)?;
    if lines.next().is_some() {
        return Err("prefix trace accepts exactly one Work157 episode".into());
    }
    if item["provenance"]["source"] != "synthetic-work157-v1"
        || !item["provenance"]["split"]
            .as_str()
            .is_some_and(|split| split.starts_with("train"))
    {
        return Err("prefix trace requires a released Work157 training episode".into());
    }
    let id = item["id"]
        .as_str()
        .filter(|id| !id.is_empty())
        .ok_or("missing Work157 episode id")?
        .to_owned();
    let source = item["provenance"]["source"].as_str().unwrap().to_owned();
    let raw = item["ticks"]
        .as_array()
        .filter(|ticks| (1..=128).contains(&ticks.len()))
        .ok_or("prefix trace episode must have 1 to 128 ticks")?;
    let mut ticks = Vec::with_capacity(raw.len());
    for item in raw {
        let tick = SampleTick {
            inputs: serde_json::from_value(item["inputs"].clone())?,
            teacher: serde_json::from_value(item["teacher"].clone())?,
            supervised: serde_json::from_value(item["supervised"].clone())?,
        };
        if tick
            .inputs
            .iter()
            .flatten()
            .chain(&tick.teacher)
            .any(|&id| id as usize >= vocab)
        {
            return Err("Work157 episode token outside vocabulary".into());
        }
        ticks.push(tick);
    }
    Ok(Episode { id, source, ticks })
}

fn reset_rss_high_water() -> Result<()> {
    fs::write("/proc/self/clear_refs", b"5\n")?;
    Ok(())
}

fn rss_high_water_kib() -> Result<u64> {
    let status = fs::read_to_string("/proc/self/status")?;
    status
        .lines()
        .find_map(|line| {
            line.strip_prefix("VmHWM:")?
                .split_whitespace()
                .next()?
                .parse()
                .ok()
        })
        .ok_or_else(|| "missing VmHWM in /proc/self/status".into())
}

fn readout(path: Option<&Path>, learned: bool) -> Result<Adapter> {
    let raw = path
        .map(fs::read)
        .transpose()?
        .unwrap_or_else(|| b"IMSA0001\x02\0\0\0{}".to_vec());
    let adapter = Adapter::parse(raw)?;
    const PAIR: [&str; 2] = ["layers.17.wo.lora_a", "layers.17.wo.lora_b"];
    if adapter.layout != ChannelLayout::legacy()
        || adapter.native_framing
        || !adapter.preamble.is_empty()
        || adapter.silence_id != INKLING_SILENCE
        || adapter.eom_id != INKLING_EOM
        || adapter.tool_id != 200_049
        || adapter.peer_id != 200_009
        || adapter
            .iter_tensors()
            .any(|(name, _)| !READOUT_TENSORS.contains(&name) && !(learned && PAIR.contains(&name)))
    {
        return Err("prefix trace requires standard framing and a readout-only IMSA".into());
    }
    if learned {
        for name in PAIR {
            let tensor = adapter.tensor(name).ok_or("missing learned pass pair")?;
            if tensor.shape[0] != 3 {
                return Err("expected three LoRA pass planes".into());
            }
            let start = tensor.offset as usize;
            let plane = tensor.nbytes / 3;
            let bytes = &adapter.payload[start..start + tensor.nbytes];
            if bytes[..2 * plane].iter().any(|&b| b != 0)
                || bytes[2 * plane..].iter().all(|&b| b == 0)
            {
                return Err("LoRA has no learned pass-2 plane or writes other passes".into());
            }
        }
    }
    Ok(adapter)
}

struct TensorWriter {
    data: BufWriter<fs::File>,
    words: u64,
}

impl TensorWriter {
    fn new(path: &Path) -> Result<Self> {
        Ok(Self {
            data: BufWriter::new(fs::File::create(path)?),
            words: 0,
        })
    }

    fn put(&mut self, values: &[f32]) -> Result<Value> {
        if values.iter().any(|value| !value.is_finite()) {
            return Err("nonfinite native prefix tensor".into());
        }
        let offset = self.words;
        for chunk in values.chunks(4096) {
            let bytes: Vec<_> = chunk.iter().flat_map(|value| value.to_le_bytes()).collect();
            self.data.write_all(&bytes)?;
        }
        self.words += values.len() as u64;
        Ok(json!({"offset_words":offset,"count_words":values.len()}))
    }

    fn state(&mut self, state: &StateVector) -> Result<Value> {
        let tensor = self.put(&state.values)?;
        Ok(
            json!({"handle":state.handle,"offset_words":tensor["offset_words"],
            "count_words":tensor["count_words"]}),
        )
    }

    fn flush(&mut self) -> Result<()> {
        self.data.flush()?;
        Ok(())
    }
}

fn write_row(
    out: &mut BufWriter<fs::File>,
    tensors: &mut TensorWriter,
    row: TraceRow,
    supervised: Option<bool>,
) -> Result<()> {
    let target = row.target.unwrap();
    let controller = row.controller.unwrap();
    let loopcd = row.loopcd.unwrap();
    let attention_residual = target
        .residual
        .as_ref()
        .map(|state| tensors.state(state))
        .transpose()?;
    let bank = target
        .depth
        .iter()
        .map(|state| tensors.state(state))
        .collect::<Result<Vec<_>>>()?;
    let prior_pass = target
        .message_bank
        .iter()
        .map(|state| tensors.state(state))
        .collect::<Result<Vec<_>>>()?;
    let mut outputs = row.outputs.into_iter();
    let target_ffn = outputs.next().unwrap();
    let target_ffn_output = json!({"handle":target_ffn.state.handle,
        "output":tensors.put(&target_ffn.state.values)?});
    let coda = outputs
        .map(|output| {
            Ok(
                json!({"layer":output.layer,"slot":output.slot,"handle":output.state.handle,
                "output":tensors.put(&output.state.values)?}),
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let logits = row
        .candidates
        .map(|candidate| -> Result<Value> {
            Ok(json!({"target":candidate.target,"winner":candidate.winner,
                "candidates":candidate.scores,
                "pre_readout_hidden":tensors.put(&candidate.pre_readout_hidden.unwrap())?}))
        })
        .transpose()?;
    serde_json::to_writer(
        &mut *out,
        &json!({
            "tick":row.tick,"row":row.index,"channel":row.channel,"token":row.token,
            "position":row.position,"key":row.key,"supervised":supervised,
            "input_wo":tensors.put(&target.wo_input)?,
            "raw_wo":tensors.put(&target.base_wo)?,
            "attention_residual":attention_residual,
            "bank":bank,
            "mlp_message":tensors.put(&target.mlp_message)?,
            "loopcd_mid_reference":tensors.put(&loopcd[0])?,
            "loopcd_end_reference":tensors.put(&loopcd[1])?,
            "target_ffn_output":target_ffn_output,
            "coda":coda,
            "controller":{"u":tensors.put(&controller.u)?,
                "message":tensors.put(&controller.message)?,
                "normalized":tensors.put(&controller.normalized)?,
                "output":tensors.put(&controller.output)?},
            "prior_pass":prior_pass,
            "logits":logits,
        }),
    )?;
    out.write_all(b"\n")?;
    Ok(())
}

#[test]
#[ignore = "read-only native GPU prefix trace on an authorised device"]
fn capture_lora_prefix() -> Result<()> {
    capture(false)
}

#[test]
#[ignore = "read-only native GPU learned export trace on an authorised device"]
fn replay_lora_prefix() -> Result<()> {
    capture(true)
}

fn capture(learned: bool) -> Result<()> {
    let model_path = std::env::var("INK_MS_LORA_MODEL")?;
    let episode_path = std::env::var("INK_MS_LORA_EPISODE")?;
    let output_path = std::env::var("INK_MS_LORA_CAPTURE")?;
    let readout_path = std::env::var_os("INK_MS_LORA_READOUT").map(std::path::PathBuf::from);
    let adapter = readout(readout_path.as_deref(), learned)?;
    let model = RuntimeModel::load_runtime(&model_path)?;
    if !model.uses_packed_iq() || model.layers[TARGET_LAYER].wo.k as usize != 3072 {
        return Err("prefix trace requires the native Inkling IQ3 3072x2304 WO".into());
    }
    let episode = episode(Path::new(&episode_path), model.n_vocab)?;
    reset_rss_high_water()?;
    let mut ms = Multistream::load_bound(
        model,
        Some(adapter),
        (episode.ticks.len() * CHANNELS).next_power_of_two().max(64),
        0,
        None,
        Scheduling::Adaptive,
    )?;
    let load_bound_vmhwm_kib = rss_high_water_kib()?;
    assert!(ms.prefill.is_fast());
    assert_eq!(ms.report_config()["guidance"], "Hidden");
    assert!(ms.device.has_imsa());
    ms.prefix_trace = Some(PrefixTrace::default());

    let output_path = Path::new(&output_path);
    fs::create_dir(output_path)?;
    let mut records = BufWriter::new(fs::File::create(output_path.join("rows.jsonl"))?);
    let mut tensors = TensorWriter::new(&output_path.join("tensors.f32le"))?;
    let mut row_count = 0;
    reset_rss_high_water()?;
    for tick in &episode.ticks {
        let (receipt, _) = ms.step_inner(&tick.inputs, Some(&tick.teacher), true)?;
        let rows = ms.prefix_trace.as_mut().unwrap().finish_tick()?;
        assert_eq!(rows.len(), receipt.rows.len());
        for row in rows {
            let supervised = row
                .channel
                .checked_sub(INPUTS)
                .map(|channel| tick.supervised[channel]);
            write_row(&mut records, &mut tensors, row, supervised)?;
            row_count += 1;
        }
    }
    let forward_vmhwm_kib = rss_high_water_kib()?;
    records.flush()?;
    tensors.flush()?;
    let manifest = json!({
        "version":1,"episode":episode.id,"source":episode.source,"episode_path":episode_path,
        "ticks":episode.ticks.len(),"rows":row_count,"tensor_file":"tensors.f32le",
        "tensor_encoding":"f32le","tensor_offsets":"f32 words","tensor_words":tensors.words,
        "row_fields":["tick","row","channel","token","position","key","supervised",
            "input_wo","raw_wo","attention_residual","bank","mlp_message",
            "loopcd_mid_reference","loopcd_end_reference","target_ffn_output","coda",
            "controller","prior_pass","logits"],
        "vector_ref":{"offset":"offset_words","count":"count_words"},
        "nested_fields":{
            "attention_residual":"null | {handle,offset_words,count_words}",
            "bank":"[{handle,offset_words,count_words}] (native blocks only; excludes mid)",
            "target_ffn_output":"{handle,output:{offset_words,count_words}}",
            "coda":"six [{layer,slot,handle,output:{offset_words,count_words}}]",
            "controller":"{u,message,normalized,output}; values are vector refs",
            "prior_pass":"two [{handle,offset_words,count_words}]",
            "logits":"null | {target,winner,candidates:[[token,score]],pre_readout_hidden:vector ref}"
        },
        "target":{"projection":"layers.17.wo","layer":TARGET_LAYER,"slot":TARGET_SLOT,
            "input_width":3072,"output_width":E},
        "hidden_width":E,"coda_layers":[18,19,20,21,22,23],
        "rss":{"unit":"KiB","reset":"/proc/self/clear_refs mode 5",
            "load_bound_vmhwm":load_bound_vmhwm_kib,"forward_vmhwm":forward_vmhwm_kib},
        "readout":readout_path.map(|path|path.display().to_string()),"learned_lora":learned,"config":ms.report_config(),
    });
    fs::write(
        output_path.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    println!("MS_LORA_PREFIX_CAPTURE {manifest}");
    Ok(())
}

#[test]
fn released_episode_scope_is_single_training_record() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("ink-prefix-scope-{}", std::process::id()));
    fs::create_dir_all(&dir)?;
    let path = dir.join("episode.jsonl");
    let record = json!({"id":"one","provenance":{"source":"synthetic-work157-v1","split":"train-smoke"},
        "ticks":[{"inputs":[1,null,null],"teacher":[2,3,4,5],"supervised":[false,true,true,false]}]});
    fs::write(&path, format!("{record}\n"))?;
    let parsed = episode(&path, 8)?;
    assert_eq!(parsed.id, "one");
    fs::write(&path, format!("{record}\n{record}\n"))?;
    assert!(episode(&path, 8).is_err());
    let mut wrong = record;
    wrong["provenance"]["split"] = json!("dev");
    fs::write(&path, format!("{wrong}\n"))?;
    assert!(episode(&path, 8).is_err());
    fs::remove_dir_all(dir)?;
    Ok(())
}
