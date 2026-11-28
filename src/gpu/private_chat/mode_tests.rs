use super::super::{Engine, SessionKind, Tokenizer};
use super::*;

const CONTEXT: usize = 256;
const PREFIX: usize = 16;
const LENGTHS: [usize; 3] = [34, PREFIX, 9];

#[derive(PartialEq, Eq)]
struct Prediction {
    first: u32,
    logits: Vec<u32>,
}

fn prediction(session: &Session<'_>, first: u32) -> Result<Prediction> {
    let logits = session.engine.logits()?;
    assert!(logits.iter().all(|word| word.is_finite()));
    Ok(Prediction {
        first,
        logits: logits.into_iter().map(f32::to_bits).collect(),
    })
}

fn stale_checkpoint(
    chat: &mut PrivateChat<'_>,
    source: &[u32],
    matching_prefix: &[u32],
) -> Result<()> {
    chat.reset()?;
    chat.prefill(source, true)?;
    assert_eq!(chat.prefix_outcome(), PrefixOutcome::Empty);
    let entry = chat
        .slot
        .0
        .as_mut()
        .expect("stale fixture captured a prefix");
    assert_ne!(entry.tokens.as_ref(), matching_prefix);
    entry.tokens.copy_from_slice(matching_prefix);
    assert!(chat
        .session
        .engine
        .device
        .prefix_state_fits(&chat.session.engine.cache, &entry.state));
    Ok(())
}

fn exercise(mode: Guidance, opposite: Guidance) -> Result<()> {
    let model = std::env::var("INK_TEST_MODEL")?;
    let mut engine = Engine::load(&model, CONTEXT, 0, SessionKind::PrivateChat, mode)?;
    let tk = Tokenizer::load(&engine.model.g);
    let input = tk.encode("<|message_user|><|content_text|>Remember the three stations: Larch Quay, Rowan Annex, Cedar Gate. Which station is listed in the middle? Return the name and nothing else.<|end_message|>", true);
    let full = &input[..LENGTHS[0]];
    let mut changed_suffix = full.to_vec();
    changed_suffix[PREFIX..].reverse();
    let mut stale = full.to_vec();
    stale[..PREFIX].reverse();
    assert_ne!(full, changed_suffix);
    let mut session = Session {
        engine: &mut engine,
        eos: tk.eos,
        pos: 0,
        pending: None,
        stats: Stats::default(),
    };
    let mut fresh = Vec::new();
    for prompt in LENGTHS
        .map(|length| &input[..length])
        .into_iter()
        .chain([changed_suffix.as_slice()])
    {
        session.reset()?;
        let first = session.prefill(prompt, true)?.expect("greedy first id");
        fresh.push(prediction(&session, first)?);
    }
    session.reset()?;
    let mut chat = PrivateChat::new(session, PREFIX)?;
    chat.prefill(full, true)?;
    assert_eq!(chat.prefix_outcome(), PrefixOutcome::Empty);
    chat.rewind_prefix()?;
    let first = chat.prefill(&changed_suffix, true)?.expect("greedy first id");
    assert_eq!(chat.prefix_outcome(), PrefixOutcome::Hit);
    assert!(
        prediction(&chat.session, first)? == fresh[3],
        "same-mode hit changed logits"
    );
    println!("{mode:?}: same-mode hit exact at context {CONTEXT}");

    // The key and layout match, but the retained numerical state was built from other tokens.
    stale_checkpoint(&mut chat, &stale, &full[..PREFIX])?;
    chat.rewind_prefix()?;
    let first = chat.prefill(full, true)?.expect("greedy first id");
    assert_eq!(chat.prefix_outcome(), PrefixOutcome::Hit);
    assert!(
        prediction(&chat.session, first)? != fresh[0],
        "stale restores must be distinguishable"
    );
    println!("{mode:?}: forced same-mode stale restore differs from fresh logits");

    for (index, length) in LENGTHS.into_iter().enumerate() {
        stale_checkpoint(&mut chat, &stale, &full[..PREFIX])?;
        // The other mode is metadata injection, not a foreign engine's KV snapshot.
        chat.slot.0.as_mut().unwrap().mode = opposite;
        if index == 0 {
            let prior = chat.position();
            chat.session.pending = Some(tk.eos);
            chat.prefill(&input[..2], true)?;
            assert_eq!(chat.prefix_outcome(), PrefixOutcome::NotAttempted);
            assert_eq!(chat.position(), prior + 3);
            assert_eq!(chat.slot.0.as_ref().unwrap().mode, opposite);
            chat.session.pending = Some(tk.eos);
        }
        chat.rewind_prefix()?;
        assert_eq!(chat.position(), 0);
        let first = chat.prefill(&input[..length], true)?.expect("greedy first id");
        assert_eq!(chat.prefix_outcome(), PrefixOutcome::ModeMismatch);
        assert!(chat.slot.0.is_none());
        assert!(chat.session.pending.is_none());
        assert_eq!(chat.position(), length);
        assert_eq!(chat.stats().prompt_tokens, length);
        assert!(
            prediction(&chat.session, first)? == fresh[index],
            "mismatch replay changed logits at input length {length}"
        );
        println!("{opposite:?} tag -> {mode:?}, prompt={length}: stale state evicted and full replay exact");
    }
    Ok(())
}

#[test]
#[ignore = "requires a guarded gfx1201 GPU and INK_TEST_MODEL; run after GPU handoff"]
fn private_chat_hidden_tag_cannot_restore_into_off() -> Result<()> {
    exercise(Guidance::Off, Guidance::Hidden)
}

#[test]
#[ignore = "requires a guarded gfx1201 GPU and INK_TEST_MODEL; run after GPU handoff"]
fn private_chat_off_tag_cannot_restore_into_hidden() -> Result<()> {
    exercise(Guidance::Hidden, Guidance::Off)
}
