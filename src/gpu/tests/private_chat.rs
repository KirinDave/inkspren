use super::super::private_chat::{PrefixOutcome, PrivateChat};
use super::super::{
    Engine, InferenceSession, Result, Session, Stats, Tokenizer, BASE_PREFILL_WIDTH,
};
use crate::sampler::Sampler;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::time::Instant;

const CTX: usize = 2048;
const PREFIX: usize = 1024;
const MAX_GENERATED: usize = 256;
const MAX_PROMPT: usize = 1450;

fn prompt(path: &str) -> Result<Vec<u32>> {
    const MAX_BYTES: u64 = MAX_PROMPT as u64 * 12 + 1;
    let mut text = String::new();
    File::open(path)?
        .take(MAX_BYTES)
        .read_to_string(&mut text)?;
    assert!((text.len() as u64) < MAX_BYTES, "{path}: oversized fixture");
    let ids = text
        .split_whitespace()
        .take(MAX_PROMPT + 1)
        .map(str::parse)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    assert!(
        (1060..=MAX_PROMPT).contains(&ids.len()),
        "{path}: prompt length"
    );
    Ok(ids)
}

struct Replay {
    first: u32,
    logits: Vec<f32>,
    generated: Vec<u32>,
}

fn replay<'engine, S: InferenceSession>(
    s: &mut S,
    session: impl for<'a> Fn(&'a S) -> &'a Session<'engine>,
    prompt: &[u32],
    branch: &str,
) -> Result<Replay> {
    session(s).engine.device.stream.synchronize()?;
    let started = Instant::now();
    let first = s.prefill(prompt, true)?.expect("greedy first id");
    let ttft_ms = started.elapsed().as_secs_f64() * 1e3;
    let inner = session(s);
    let [swa_bytes, full_bytes] = inner
        .engine
        .cache
        .allocation()
        .map(|n| n * size_of::<u16>());
    println!(
        "{branch}: prompt={} ttft_ms={ttft_ms:.3} first={first} swa_bytes={swa_bytes} full_bytes={full_bytes}",
        prompt.len(),
    );
    assert_eq!(
        s.position(),
        prompt.len(),
        "{branch}: final prompt position"
    );
    let logits = inner.engine.logits()?;
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "{branch}: non-finite logits"
    );
    let first_logit = logits[first as usize];
    assert!(logits[..first as usize].iter().all(|&v| v < first_logit));
    assert!(logits[first as usize..].iter().all(|&v| v <= first_logit));

    let eos = inner.eos;
    let mut generated = Vec::with_capacity(MAX_GENERATED);
    let mut sampler = Sampler::new(0.0, 1, 1.0, s.softcap(), 0);
    s.generate(Some(first), MAX_GENERATED, &mut sampler, |id| {
        generated.push(id);
        true
    })?;
    // The production renderer callback never sees EOS; the pending token is authoritative.
    let natural_eos = session(s).pending == Some(eos);
    if natural_eos {
        generated.push(eos);
    }
    let out = File::options()
        .write(true)
        .create_new(true)
        .open(format!("{branch}.generated.ids"))?;
    let mut out = BufWriter::new(out);
    for id in &generated {
        writeln!(out, "{id}")?;
    }
    out.flush()?;
    println!(
        "{branch}: generated={} eos={eos} natural_eos={natural_eos}",
        generated.len()
    );
    assert!(
        natural_eos && generated.len() < MAX_GENERATED,
        "{branch}: did not reach natural EOS in fewer than {MAX_GENERATED} tokens"
    );
    Ok(Replay {
        first,
        logits,
        generated,
    })
}

fn same_replay(name: &str, baseline: &Replay, cached: &Replay) {
    assert_eq!(
        cached.logits.len(),
        baseline.logits.len(),
        "{name}: vocabulary"
    );
    for (i, (&reference, &actual)) in baseline.logits.iter().zip(&cached.logits).enumerate() {
        assert_eq!(
            reference.to_bits(),
            actual.to_bits(),
            "{name}: raw logit {i}"
        );
    }
    assert_eq!(baseline.first, cached.first, "{name}: first argmax");
    assert_eq!(
        baseline.generated, cached.generated,
        "{name}: greedy completion"
    );
    println!(
        "{name}: exact raw logits ({}) and greedy completion",
        baseline.logits.len()
    );
}

#[test]
#[ignore = "requires a gfx1201 GPU, INK_TEST_MODEL, and a.ids/b.ids in a fresh replay cwd"]
fn private_chat_prefix_replay() -> Result<()> {
    let a = prompt("a.ids")?;
    let b = prompt("b.ids")?;
    assert_eq!(BASE_PREFILL_WIDTH, 16);
    assert_eq!(&a[..PREFIX], &b[..PREFIX]);
    assert_ne!(&a[PREFIX..], &b[PREFIX..]);

    let model = std::env::var("INK_TEST_MODEL")?;
    let ordinal = std::env::var("INK_ROCM_DEVICE")
        .ok()
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(0);
    let mut engine = Engine::load(&model, CTX, ordinal, super::super::SessionKind::PrivateChat, crate::guidance::Guidance::Off)?;
    let tk = Tokenizer::load(&engine.model.g);
    let mut s = Session {
        engine: &mut engine,
        eos: tk.eos,
        pos: 0,
        pending: None,
        stats: Stats::default(),
    };
    let reference_a = replay(&mut s, |s| s, &a, "baseline-a")?;
    s.reset()?;
    let reference_b = replay(&mut s, |s| s, &b, "baseline-b")?;
    s.reset()?;

    // Keep the geometry grown by the baseline turns, with no artificial preallocation.
    let [swa_bytes, full_bytes] = s.engine.cache.allocation().map(|n| n * size_of::<u16>());
    println!("warmed geometry: swa_bytes={swa_bytes} full_bytes={full_bytes}");
    let mut chat = PrivateChat::new(s, PREFIX)?;
    assert!(chat.checkpoint_bytes().is_none());
    let miss = replay(&mut chat, |s| &s.session, &a, "miss-a")?;
    let outcome = chat.prefix_outcome();
    assert_eq!(outcome, PrefixOutcome::Empty, "first opt-in prefill");
    let bytes = chat
        .checkpoint_bytes()
        .expect("miss did not capture a checkpoint");
    println!("miss-a: outcome={outcome:?} checkpoint_bytes={bytes}");
    same_replay("miss-a", &reference_a, &miss);

    let followup = tk.encode(
        "<|message_user|><|content_text|>Thanks.<|end_message|>",
        true,
    );
    let prior_pos = chat.position();
    chat.prefill(&followup, true)?;
    assert_eq!(chat.position(), prior_pos + 1 + followup.len()); // includes the pending EOS
    assert_eq!(chat.prefix_outcome(), PrefixOutcome::NotAttempted);
    assert_eq!(chat.checkpoint_bytes(), Some(bytes));
    println!("normal later turn: outcome=NotAttempted checkpoint_bytes={bytes}");

    chat.rewind_prefix()?;
    assert_eq!(chat.position(), 0);
    assert_eq!(chat.checkpoint_bytes(), Some(bytes));
    let hit = replay(&mut chat, |s| &s.session, &b, "hit-b")?;
    let outcome = chat.prefix_outcome();
    assert_eq!(outcome, PrefixOutcome::Hit, "prefill after /reuse");
    println!("hit-b: outcome={outcome:?} checkpoint_bytes={bytes}");
    same_replay("hit-b", &reference_b, &hit);

    chat.reset()?;
    assert_eq!(chat.position(), 0);
    assert_eq!(chat.checkpoint_bytes(), None);
    chat.rewind_prefix()?;
    assert_eq!(chat.prefill(&b, true)?, Some(reference_b.first));
    let outcome = chat.prefix_outcome();
    assert_eq!(
        outcome,
        PrefixOutcome::Empty,
        "prefill after /reset then /reuse"
    );
    println!("after /reset then /reuse: outcome={outcome:?}");
    Ok(())
}
