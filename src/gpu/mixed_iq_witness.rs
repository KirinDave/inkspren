//! Paired real-model ordinary decode witness; weights differ, prompts and policy do not.
use super::*;
use crate::{gguf::Gguf, renderer::Renderer};
use serde_json::{json, Value};
use std::path::Path;
use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    io::Write,
};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Arm {
    Old,
    Matrix,
    Wide,
}

/// (single row, layer, indirect, gate, format, path, paired, scale)
type DispatchKey = (
    bool,
    usize,
    bool,
    bool,
    &'static str,
    &'static str,
    bool,
    bool,
);

#[derive(Default)]
struct Dispatch {
    chunks: Vec<[usize; 3]>,
    experts: BTreeMap<DispatchKey, usize>,
}

thread_local! {
    static ARM: Cell<Arm> = const { Cell::new(Arm::Wide) };
    static DISPATCH: RefCell<Option<Dispatch>> = const { RefCell::new(None) };
}

pub(super) fn matrix_enabled() -> bool {
    ARM.with(Cell::get) != Arm::Old
}
pub(super) fn wide_enabled() -> bool {
    ARM.with(Cell::get) == Arm::Wide
}
pub(super) fn chunk(start: usize, end: usize, width: usize) {
    DISPATCH.with_borrow_mut(|d| {
        if let Some(d) = d {
            d.chunks.push([start, end, width]);
        }
    });
}
#[allow(clippy::too_many_arguments)]
pub(super) fn expert(
    layer: usize,
    gu: &'static str,
    down: &'static str,
    plan: [&'static str; 2],
    rows: usize,
    indirect: bool,
    paired: bool,
    scales: [bool; 2],
) {
    DISPATCH.with_borrow_mut(|d| {
        if let Some(d) = d {
            for (gate, fmt, path, scale) in [
                (true, gu, plan[0], scales[0]),
                (false, down, plan[1], scales[1]),
            ] {
                *d.experts
                    .entry((rows == 1, layer, indirect, gate, fmt, path, paired, scale))
                    .or_default() += 1;
            }
        }
    });
}

fn frame(tk: &Tokenizer, ids: &mut Vec<u32>, role: &str, body: &str) {
    ids.extend(tk.encode(role, true));
    ids.extend(tk.encode(body, false));
    ids.extend(tk.encode("<|end_message|>", true));
}

fn prompts(tk: &Tokenizer, context: usize) -> Result<[Vec<u32>; 2]> {
    let root = Path::new("eval");
    let source = fs::read_to_string(root.join("workspace/archive.txt"))?;
    let tasks: Vec<Value> = serde_json::from_slice(&fs::read(root.join("tasks.json"))?)?;
    let task = tasks
        .iter()
        .find(|row| row["id"] == "far-retained")
        .unwrap();
    let mut doc = String::from("// === FILE: archive.txt ===\n");
    for (i, line) in source.split_inclusive('\n').enumerate() {
        let i = i + 1;
        let selected = match context {
            0 => (64..=67).contains(&i) || (941..=945).contains(&i),
            1 => (1..=125).contains(&i) || (925..=960).contains(&i),
            2 => (1..=425).contains(&i) || (925..=960).contains(&i),
            _ => unreachable!(),
        };
        if selected {
            doc.push_str(line);
        }
    }
    if !doc.ends_with('\n') {
        doc.push('\n');
    }
    doc.push('\n');
    let mut fresh = Vec::new();
    let mut follow = Vec::new();
    const USER: &str = "<|message_user|><|content_text|>";
    frame(
        tk,
        &mut fresh,
        "<|message_system|><|content_text|>",
        "Thinking effort level: 0",
    );
    frame(tk, &mut fresh, USER, &doc);
    frame(
        tk,
        &mut fresh,
        USER,
        task["steps"][0]["prompt"].as_str().unwrap(),
    );
    frame(
        tk,
        &mut follow,
        USER,
        task["steps"][1]["prompt"].as_str().unwrap(),
    );
    assert_eq!(follow.len(), 34);
    match context {
        0 => assert_eq!(fresh.len(), 216),
        1 => assert_eq!(fresh.len(), 2691),
        2 => assert!((7000..9000).contains(&fresh.len())),
        _ => unreachable!(),
    }
    Ok([fresh, follow])
}

fn turn(s: &mut Session<'_>, tk: &Tokenizer, input: &[u32], label: &str) -> Result<Value> {
    let prior = s.pos;
    let pending_before = s.pending;
    DISPATCH.with_borrow_mut(|d| *d = Some(Dispatch::default()));
    let start = Instant::now();
    let first = s.prefill(input, true)?;
    let prefilled = s.pos;
    let decode_start = Instant::now();
    let mut renderer = Renderer::new(false, false);
    let mut visible = Vec::new();
    let mut chosen = Vec::new();
    let mut at_ns = Vec::new();
    let mut first_visible = None;
    const NOTE: &[u8] = b"\x1b[2m(thinking\xe2\x80\xa6)\x1b[0m ";
    let mut sampler = Sampler::new(0., 1, 1., s.softcap(), 0);
    s.generate(first, 256, &mut sampler, |id| {
        chosen.push(id);
        at_ns.push(decode_start.elapsed().as_nanos());
        renderer.push(tk, id, &mut visible);
        let text = visible.strip_prefix(NOTE).unwrap_or(&visible);
        if first_visible.is_none() && text.iter().any(|b| !b.is_ascii_whitespace()) {
            first_visible = Some(start.elapsed().as_nanos());
        }
        true
    })?;
    let decode_ns = decode_start.elapsed().as_nanos();
    let eos = s.pending == Some(s.eos);
    if eos {
        chosen.push(s.eos);
        at_ns.push(decode_ns);
    }
    renderer.end(&mut visible);
    let visible = visible.strip_prefix(NOTE).unwrap_or(&visible);
    let wall_ns = start.elapsed().as_nanos();
    let dispatch = DISPATCH.with_borrow_mut(|d| d.take().unwrap());
    let expert_dispatch: Vec<_> = dispatch.experts.into_iter().map(|((b1,layer,indirect,gate,format,path,paired,scaled),calls)| {
        json!({"b1":b1,"layer":layer,"indirect":indirect,"gate":gate,"format":format,"path":path,"paired":paired,"scaled":scaled,"calls":calls})
    }).collect();
    fs::write(format!("{label}.visible.txt"), visible)?;
    let logits = s.engine.logits()?;
    assert_eq!(logits.len(), 200058);
    assert!(logits.iter().all(|x| x.is_finite()));
    let mut out = std::io::BufWriter::new(fs::File::create(format!("{label}.head.f32"))?);
    for word in logits {
        out.write_all(&word.to_le_bytes())?;
    }
    out.flush()?;
    Ok(
        json!({"label":label,"input":input,"retained":prior,"pending_before":pending_before,
        "prefilled":prefilled,"end":s.pos,"b1":s.pos-prefilled,"selected":chosen,"selected_at_ns":at_ns,
        "eos":eos,"pending":s.pending,"first_visible_ns":first_visible,"wall_ns":wall_ns,
        "prefill_ns":decode_start.duration_since(start).as_nanos(),"decode_ns":decode_ns,
        "cache":s.engine.cache.capacities_now(),"chunks":dispatch.chunks,"expert_dispatch":expert_dispatch}),
    )
}

#[test]
#[ignore = "requires pinned model and guarded ROCm custody"]
fn paired_retained() -> Result<()> {
    let model = std::env::var("INK_TEST_MODEL")?;
    let arm = match std::env::var("INK_TEST_IQ2_ARM")?.as_str() {
        "old" => Arm::Old,
        "matrix" => Arm::Matrix,
        "wide" => Arm::Wide,
        _ => return Err("unexpected Work173 arm".into()),
    };
    ARM.set(arm);
    let load = Instant::now();
    let mut engine = Engine::load_encoded(
        &model,
        12288,
        0,
        SessionKind::Command,
        Guidance::Hidden,
        Profile::Fast,
        reload::Placement::Untracked,
        cache::Encoding::Fp16,
    )?;
    engine.attach_patches("chat", &[], true, false, None)?;
    let load_ns = load.elapsed().as_nanos();
    let weight = engine.device.weight_report();
    assert!(engine.device.uses_native_iq3_prefill());
    assert_eq!((weight.0.len(), weight.2), (25, 0));
    let tk = Tokenizer::load(&engine.model.g);
    let mut out = std::io::BufWriter::new(fs::File::create("turns.jsonl")?);
    writeln!(
        out,
        "{}",
        json!({"kind":"placement","mixed_iq":engine.model.uses_mixed_iq(),
        "head_type":engine.model.output.ty,"embedding_type":engine.model.tok_embd.ty,
        "resident":weight.1,"weight_stage":weight.2,"embedding_tile":weight.3,"load_ns":load_ns,
        "arm":format!("{arm:?}"),"profile":"fast","guidance":"hidden","patches":[],"loop_escape":false,"eos":tk.eos})
    )?;
    out.flush()?;
    for (i, context) in ["short", "medium", "long"].into_iter().enumerate() {
        let [fresh, follow] = prompts(&tk, i)?;
        let mut s = fresh_session(&mut engine, tk.eos);
        s.reset()?;
        let a = turn(&mut s, &tk, &fresh, &format!("{context}-fresh"))?;
        writeln!(out, "{a}")?;
        out.flush()?;
        let b = turn(&mut s, &tk, &follow, &format!("{context}-retained"))?;
        writeln!(out, "{b}")?;
        out.flush()?;
    }
    writeln!(out, "{}", json!({"kind":"complete"}))?;
    out.flush()?;
    Ok(())
}

#[test]
#[ignore = "requires pinned verified IQ2/IQ3 models and public fixture; CPU-only"]
fn paired_prompt_ids() -> Result<()> {
    let iq2 = Gguf::open(&std::env::var("INK_TEST_IQ2_MODEL")?)?;
    let iq3 = Gguf::open(&std::env::var("INK_TEST_IQ3_MODEL")?)?;
    let iq2 = Tokenizer::load(&iq2);
    let iq3 = Tokenizer::load(&iq3);
    assert_eq!(iq2.eos, iq3.eos);
    for context in 0..3 {
        let a = prompts(&iq2, context)?;
        assert_eq!(a, prompts(&iq3, context)?);
        println!(
            "case={context}: fresh={} follow={} plus actual pending token",
            a[0].len(),
            a[1].len()
        );
    }
    Ok(())
}
