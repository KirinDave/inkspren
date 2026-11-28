use crate::cli_runtime::{InferenceSession, Stats};
use crate::guidance::Guidance;
use crate::renderer::Renderer;
use crate::gpu::{reload, Engine, Profile, Session, SessionKind};
use crate::sampler::Sampler;
use crate::{Result, Tokenizer};
use serde_json::{json, Value};
use std::{env, fs, path::Path, time::Instant};

fn ids(dir: &Path, name: &str) -> Result<Vec<u32>> {
    Ok(fs::read_to_string(dir.join(name))?
        .split_whitespace()
        .map(str::parse)
        .collect::<std::result::Result<_, _>>()?)
}

fn turn(session: &mut Session<'_>, tk: &Tokenizer, prompt: &[u32]) -> Result<Value> {
    let before = session.stats();
    let start = session.pos;
    let pending = session.pending;
    let mut render = Renderer::new(false, false);
    let mut visible = Vec::new();
    let mut events = Vec::new();
    let mut emitted = Vec::new();
    let mut sample_offsets_s = Vec::new();
    let mut sampler = Sampler::new(0., 64, 1., session.softcap(), 1);
    let started = Instant::now();
    let first = session.prefill(prompt, true)?;
    let prefill_s = started.elapsed().as_secs_f64();
    let cap = 1024.min(session.ctx_left().saturating_sub(4));
    let mut hidden = 0;
    session.generate(first, cap, &mut sampler, |id| {
        emitted.push(id);
        sample_offsets_s.push(started.elapsed().as_secs_f64());
        let previous = visible.len();
        render.push(tk, id, &mut visible);
        if render.thinking {
            hidden += usize::from(!tk.is_special(id));
            visible.truncate(previous);
        }
        if visible.len() > previous {
            events.push((started.elapsed().as_secs_f64(), visible.len()));
        }
        true
    })?;
    let previous = visible.len();
    render.end(&mut visible);
    let wall_s = started.elapsed().as_secs_f64();
    if visible.len() > previous {
        events.push((wall_s, visible.len()));
    }
    let after = session.stats();
    let new_ids = after.prompt_tokens - before.prompt_tokens;
    assert_eq!(new_ids, prompt.len() + usize::from(pending.is_some()));
    let forwards = session.pos - start - new_ids;
    assert!(session.engine.pager.is_none(), "dense receipt required");
    let live = session.engine.device.cache_headroom(0)?;
    Ok(
        json!({"start":start,"end":session.pos,"pending_in":pending,"pending_out":session.pending,
        "eos_id":tk.eos,"new_ids":new_ids,"first":first,"emitted":emitted,"visible":String::from_utf8(visible)?,
        "hidden":hidden,"events":events,"sample_offsets_s":sample_offsets_s,"prefill_s":prefill_s,"wall_s":wall_s,
        "decode_forwards":forwards,"decode_s":(after.gen_time-before.gen_time).as_secs_f64(),
        "cache_rows_swa_full":session.engine.cache.capacities_now(),"hip_free_bytes":live.hip_free,"pci_free_bytes":live.pci_free}),
    )
}

fn fixed(
    session: &mut Session<'_>,
    prefix: &[u32],
    pending: Option<u32>,
    prompt: &[u32],
    tape: &[u32],
    tag: &str,
) -> Result<Value> {
    session.reset()?;
    if !prefix.is_empty() {
        session.prefill(prefix, true)?;
    }
    session.pending = pending;
    let first = session.prefill(prompt, true)?;
    let logits = session.engine.logits()?;
    assert!(logits.iter().all(|v| v.is_finite()));
    fs::write(
        format!("fixed-{tag}.f32le"),
        logits
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>(),
    )?;
    let start = session.pos;
    assert!(tape.len() > 104);
    session.engine.reserve(start + 105)?;
    let mut times = Vec::new();
    let mut guessed = Vec::new();
    for (i, &id) in tape.iter().take(104).enumerate() {
        session.engine.set_tokens(session.pos, &[id])?;
        let now = Instant::now();
        session
            .engine
            .step_inner(session.pos, id, true, true, true)?;
        session.pos += 1;
        guessed.push(session.engine.next_token(session.pos)?);
        if i >= 8 {
            times.push(now.elapsed().as_secs_f64());
        }
    }
    assert!(session.engine.pager.is_none());
    Ok(
        json!({"first": first, "position": start, "pending_in": pending, "seconds": times, "guess": guessed}),
    )
}

#[test]
#[ignore = "requires reviewed exclusive gfx1201 lease and frozen task inputs"]
fn fixed_and_natural() -> Result<()> {
    assert_eq!(env::var("INK_IQ3_EXPERTS").as_deref(), Ok("native"));
    let dir = env::var("INK_TEST_MMVQ_INPUTS")?;
    let dir = Path::new(&dir);
    let suite = env::var("INK_TEST_MMVQ_SUITE")?;
    let suite = Path::new(&suite);
    let fresh = ids(dir, "long.ids")?;
    let follow = ids(dir, "append.expected.ids")?;
    let tape_fresh = ids(dir, "teacher-fresh.ids")?;
    let tape_follow = ids(dir, "teacher-retained.ids")?;
    assert_eq!((fresh.len(), follow.len()), (7702, 2610));
    let arm = env::var("INK_IQ3_MMVQ")?;
    let started = Instant::now();
    let mut engine = Engine::load_with_prefill(
        &env::var("INK_TEST_IQ3_MODEL")?,
        16384,
        0,
        SessionKind::Command,
        Guidance::Off,
        Profile::Fast,
        reload::Placement::Untracked,
    )?;
    assert_eq!(engine.prefill_width, 256);
    let tk = Tokenizer::load(&engine.model.g);
    let load_s = started.elapsed().as_secs_f64();
    let (sets, resident, staging, embedding) = engine.device.weight_report();
    let mut session = Session {
        engine: &mut engine,
        eos: tk.eos,
        pos: 0,
        pending: None,
        stats: Stats::default(),
    };
    assert_eq!(tape_fresh.last(), Some(&tk.eos));
    let mut prefix = fresh.clone();
    prefix.extend(tape_fresh[..tape_fresh.len() - 1].iter());
    let fixed_fresh = fixed(&mut session, &[], None, &fresh, &tape_fresh, "fresh")?;
    let fixed_follow = fixed(
        &mut session,
        &prefix,
        Some(tk.eos),
        &follow,
        &tape_follow,
        "retained",
    )?;
    let mut rows = serde_json::Map::new();
    let groups: Vec<Vec<String>> = serde_json::from_slice(&fs::read(suite.join("tasks.json"))?)?;
    for group in groups {
        session.reset()?;
        for (i, tag) in group.into_iter().enumerate() {
            if i > 0 && session.pending != Some(tk.eos) {
                rows.insert(tag, json!({"skip": "previous turn did not finish at EOS"}));
                continue;
            }
            let raw = fs::read_to_string(suite.join("prompts").join(format!("{tag}.txt")))?;
            let text = format!(
                "{}<|message_user|><|content_text|>{}<|end_message|>",
                if i == 0 {
                    "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
                } else {
                    ""
                },
                raw.strip_suffix('\n').unwrap_or(&raw)
            );
            let prompt = tk.encode(&text, true);
            if tag == "ticket-fresh" {
                assert_eq!(prompt, fresh);
            }
            if tag == "ticket-tool" {
                assert_eq!(prompt, follow);
            }
            let value = turn(&mut session, &tk, &prompt)?;
            eprintln!(
                "[mmvq] {tag}: {} forwards, {} s",
                value["decode_forwards"], value["wall_s"]
            );
            rows.insert(tag, value);
            fs::write("progress.json", serde_json::to_vec_pretty(&rows)?)?;
        }
    }
    let receipt = json!({"arm":arm,"load_s":load_s,"weights":[sets,resident,staging,embedding],
        "fixed":{"fresh":fixed_fresh,"retained":fixed_follow},"turns":rows});
    Ok(fs::write(
        "replay.json",
        serde_json::to_vec_pretty(&receipt)?,
    )?)
}
