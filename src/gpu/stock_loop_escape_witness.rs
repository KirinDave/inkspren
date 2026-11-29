use super::*;
use serde_json::{Value, json};

fn trace(e: &Engine) -> Result<(u32, u32, u32)> {
    let trace = e.device.read_implant_trace()?;
    Ok((
        trace.signals.values().next().unwrap().to_bits(),
        trace.sensor_triggers.values().sum(),
        trace.actuator_fires.values().sum(),
    ))
}

fn live_head(e: &Engine) -> Result<Vec<u32>> {
    let words = e.logits()?;
    assert!(words.iter().all(|word| word.is_finite()));
    Ok(words.into_iter().map(f32::to_bits).collect())
}

#[test]
#[ignore = "requires guarded resident gfx1201 and the Work203 detector fixture"]
fn stock_gate_matches_partial_and_whole_b1() -> Result<()> {
    let fixture: Value =
        serde_json::from_reader(File::open(std::env::var("INK_TEST_LOOP_FIXTURE")?)?)?;
    assert_eq!(fixture["id"], "disc_pair0_loop");
    let unit = " But is 20 the total? No, it is the remaining time.";
    let (root, _) = fixture["prefix"]
        .as_str()
        .unwrap()
        .split_once(unit)
        .unwrap();
    let path = std::env::var("INK_TEST_IQ3_MODEL")?;
    let mut engine = Engine::load_encoded(
        &path,
        2048,
        0,
        SessionKind::Command,
        Guidance::Hidden,
        Profile::Fast,
        reload::Placement::Untracked,
        cache::Encoding::Fp16,
    )?;
    let (_, resident, staged, _) = engine.device.weight_report();
    assert_eq!((resident, staged), (11_243_310_208, 0));
    let tk = Tokenizer::load(&engine.model.g);
    let prefix = tk.encode(root, true);
    let tape = tk.encode(&format!("{root}{}", unit.repeat(24)), true);
    let forced = tape
        .strip_prefix(prefix.as_slice())
        .ok_or("Work203 fixture seam shifted")?;
    engine.attach_patches("serve", &[], false, true, Some(&tk))?;
    assert!(engine.device.implants.has_stock_loop_escape());
    let mut session = fresh_session(&mut engine, tk.eos);
    session.engine.reserve(prefix.len() + forced.len() + 128)?;
    session.prefill(&prefix, true)?;
    let engine = session.engine;
    let seed = engine
        .device
        .capture_prefix_state(&engine.cache, prefix.len())?;
    for temp in [0., 1.] {
        let mut oracle = None;
        for whole in [false, true] {
            engine.reset()?;
            engine.device.whole_decode.enabled = whole;
            engine.device.restore_prefix_state(&engine.cache, &seed)?;
            let start = engine.device.whole_decode.replays;
            let mut session = fresh_session(engine, tk.eos);
            session.pos = prefix.len();
            let mut sampler = Sampler::new(temp, 64, 0.95, session.softcap(), 71);
            let mut fire = None;
            let mut records = Vec::new();
            for &id in forced {
                let before = session.engine.device.whole_decode.builds;
                session.engine.set_tokens(session.pos, &[id])?;
                session.pending = Some(id);
                session.decode_forward(false, false, &mut sampler)?;
                let (signal, sensors, fires) = trace(session.engine)?;
                records.push((session.pos, id, session.pending, signal, sensors, fires));
                if fires != 0 {
                    fire = Some(session.pos - 1);
                    if whole {
                        assert_eq!(session.engine.device.whole_decode.builds, before);
                    }
                    break;
                }
            }
            assert_eq!(fire, Some(99));
            let fire_head = live_head(session.engine)?;
            let fire_state = session
                .engine
                .device
                .capture_prefix_state(&session.engine.cache, session.pos)?;
            for _ in 0..128 {
                let id = session.pending.unwrap();
                if id == tk.eos {
                    break;
                }
                session.decode_forward(false, false, &mut sampler)?;
                let (signal, sensors, fires) = trace(session.engine)?;
                records.push((session.pos, id, session.pending, signal, sensors, fires));
            }
            let terminal = live_head(session.engine)?;
            let state = session
                .engine
                .device
                .capture_prefix_state(&session.engine.cache, session.pos)?;
            let replays = session.engine.device.whole_decode.replays - start;
            assert_eq!(replays, if whole { records.len() as u64 } else { 0 });
            if let Some((want, fire_words, fire_snapshot, terminal_words, snapshot)) = &oracle {
                assert_eq!(&records, want);
                assert_eq!(&fire_head, fire_words);
                assert!(fire_state.exact_words(fire_snapshot));
                assert_eq!(&terminal, terminal_words);
                assert!(state.exact_words(snapshot));
            } else {
                oracle = Some((records.clone(), fire_head, fire_state, terminal, state));
            }
            eprintln!(
                "{}",
                json!({"temp":temp,"whole":whole,"first_fire":fire,
                "steps":records.len(),"whole_replays":replays,"trace":records})
            );
        }
    }
    check_concurrent(engine, &tk, &prefix, forced)
}

fn check_concurrent(
    engine: &mut Engine,
    tk: &Tokenizer,
    prefix: &[u32],
    forced: &[u32],
) -> Result<()> {
    engine.reset()?;
    engine.device.whole_decode.enabled = true;
    engine.device.enter_sequence_mode()?;
    let mut a = engine.new_live(prefix.len())?;
    let mut b = engine.new_live(prefix.len())?;
    for live in [&mut a, &mut b] {
        engine.with_live(live, tk.eos, |session| -> Result<()> {
            session.prefill(prefix, true)?;
            assert_eq!(trace(session.engine)?, (0, 0, 0));
            Ok(())
        })?;
    }
    let mut first = None;
    let mut sampler = Sampler::new(1., 64, 0.95, engine.model.softcap, 71);
    for &id in forced {
        let fired = engine.with_live(&mut a, tk.eos, |session| -> Result<bool> {
            session.pending = Some(id);
            session.decode_forward(false, false, &mut sampler)?;
            Ok(trace(session.engine)?.2 > 0)
        })?;
        engine.with_live(&mut b, tk.eos, |session| -> Result<()> {
            assert_eq!(trace(session.engine)?, (0, 0, 0));
            Ok(())
        })?;
        if fired {
            first = Some(a.pos - 1);
            break;
        }
    }
    assert_eq!(first, Some(99));
    Ok(())
}
