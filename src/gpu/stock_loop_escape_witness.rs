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
    let (mut engine, tk, prefix, forced) = stock_fixture()?;
    let forced = forced.as_slice();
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

fn stock_fixture() -> Result<(Engine, Tokenizer, Vec<u32>, Vec<u32>)> {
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
        .ok_or("Work203 fixture seam shifted")?
        .to_vec();
    engine.attach_patches("serve", &[], false, true, Some(&tk))?;
    assert!(engine.device.implants.has_verify_transaction());
    Ok((engine, tk, prefix, forced))
}

#[test]
#[ignore = "requires guarded resident gfx1201 and the Work203 detector fixture"]
fn stock_w4_cuts_before_the_gate_and_publishes_only_the_prefix() -> Result<()> {
    use super::driver::DevicePtr;
    use super::schedule::verify_graph::{Verify, WIDTH};
    use std::ptr::NonNull;

    let (mut e, tk, prefix, forced) = stock_fixture()?;
    e.device.whole_decode.enabled = true;
    e.reserve(prefix.len() + forced.len())?;
    let mut s = fresh_session(&mut e, tk.eos);
    s.prefill(&prefix, true)?;
    let e = s.engine;
    let seed = e.device.capture_prefix_state(&e.cache, prefix.len())?;
    let stream = e.device.stream.clone();
    let mut verify = Verify::new(e)?;
    let mut rows = stream.alloc_zeros::<i32>(7)?;

    use inkspren::implant::presets::{
        LOOP_ESCAPE_DECAY as DECAY, LOOP_ESCAPE_EMA_THRESH as GT, LOOP_ESCAPE_TAU17 as TAU,
    };
    for pos in [80, 95, 96, 97, 98, 99, 100] {
        let start = pos - prefix.len();
        let ids = &forced[start..start + WIDTH];
        for poison in 0..=WIDTH {
            e.reset()?;
            e.device.restore_prefix_state(&e.cache, &seed)?;
            let mut s = fresh_session(e, tk.eos);
            s.pos = prefix.len();
            let mut sampler = Sampler::new(0., 1, 1., s.softcap(), 0);
            for &id in &forced[..start] {
                s.engine.set_tokens(s.pos, &[id])?;
                s.pending = Some(id);
                s.decode_forward(false, false, &mut sampler)?;
            }
            let before = s.engine.device.capture_prefix_state(&s.engine.cache, pos)?;
            let live = trace(s.engine)?;
            let mut proposed = [ids[0] as i32; 7];
            for (i, &id) in ids.iter().enumerate().skip(1) {
                proposed[i - 1] = if poison != WIDTH && i > poison {
                    13
                } else {
                    id as i32
                };
            }
            stream.memcpy_htod(&proposed, &mut rows)?;
            let (ptr, _read) = rows.device_ptr(&stream);
            let raw = NonNull::new(ptr as *mut i32).unwrap();
            let checked = verify.check(s.engine, pos, ids[0], tk.eos, raw, false)?;
            drop(_read);
            assert_eq!(trace(s.engine)?, live);
            let (excitation, snapshots) = s.engine.device.implants.verify_trace(&stream)?;
            let mut reference = Vec::new();
            let mut ema = f32::from_bits(live.0);
            let mut triggers = live.1;
            let mut observed = Vec::new();
            if ema <= GT {
                for row in 0..WIDTH.min(checked.safe_rows + 1) {
                    let exc = excitation[row];
                    let old = ema;
                    ema = DECAY * ema + (1.0 - DECAY) * exc;
                    triggers = triggers.wrapping_add(u32::from(exc > 0.));
                    let base = row * 3 * 64;
                    assert_eq!((ema.to_bits(), triggers), (snapshots[base], snapshots[base + 64]));
                    observed.push(json!({"pos":pos + row,"previous":old,"excitation":exc,"ema":ema,"gate":ema > GT}));
                    if ema > GT { break; }
                    reference.push((ema.to_bits(), triggers, live.2));
                }
            }
            assert_eq!(reference.len(), checked.safe_rows);
            let usable = checked.safe_rows;
            let keep = if poison == 0 { 0 } else { poison.min(usable) };
            verify.commit_selected(s.engine, pos, keep, None)?;
            let kept_state = s
                .engine
                .device
                .capture_prefix_state(&s.engine.cache, pos + keep)?;
            let got = trace(s.engine)?;
            assert_eq!(
                got,
                reference.get(keep.wrapping_sub(1)).copied().unwrap_or(live)
            );
            if keep == 0 {
                assert!(
                    s.engine
                        .device
                        .capture_prefix_state(&s.engine.cache, pos)?
                        .exact_words(&before)
                );
            }
            eprintln!(
                "{}",
                json!({"position":pos,"safe":usable,"keep":keep,"suffix":poison,"before":live,"after":got,"threshold":GT,"tau":TAU,"grouped":observed})
            );
            if poison == WIDTH {
                // Test the same real pending row with the committed grouped prefix.
                if usable < WIDTH {
                    s.pos = pos + usable;
                    s.engine.set_tokens(s.pos, &[ids[usable]])?;
                    s.pending = Some(ids[usable]);
                    let old = f32::from_bits(got.0);
                    let before_replays = s.engine.device.whole_decode.replays;
                    s.decode_forward(false, false, &mut sampler)?;
                    assert_eq!(s.engine.device.whole_decode.replays, before_replays + 1);
                    let continued = trace(s.engine)?;
                    let after = f32::from_bits(continued.0);
                    eprintln!(
                        "{}",
                        json!({"fallback":s.pos - 1,"previous":old,"ema":after,"excitation_inferred":(after - DECAY * old)/(1.0 - DECAY),"gate":continued.2 > got.2,"counts":continued,"pending":s.pending})
                    );
                }
                // Re-run the four ordinary rows independently from the same saved
                // starting state and bus. This is not the grouped oracle.
                e.reset()?;
                e.device.restore_prefix_state(&e.cache, &seed)?;
                let mut s = fresh_session(e, tk.eos);
                s.pos = prefix.len();
                let mut old = 0.0;
                let mut fire_count = 0;
                for &id in &forced[..start + WIDTH] {
                    s.engine.set_tokens(s.pos, &[id])?;
                    s.pending = Some(id);
                    s.decode_forward(false, false, &mut sampler)?;
                    let state = trace(s.engine)?;
                    let after = f32::from_bits(state.0);
                    if s.pos > pos {
                        eprintln!(
                            "{}",
                            json!({"scalar":s.pos-1,"window":pos,"previous":old,"ema":after,"excitation_inferred":(after - DECAY * old)/(1.0 - DECAY),"gate":state.2 > fire_count,"counts":state})
                        );
                    }
                    old = after;
                    fire_count = state.2;
                }
            } else {
                // Run again with the unaltered suffix, keeping exactly the same
                // number of rows for the transaction comparison below.
                e.reset()?;
                e.device.restore_prefix_state(&e.cache, &seed)?;
                let mut s = fresh_session(e, tk.eos);
                s.pos = prefix.len();
                for &id in &forced[..start] {
                    s.engine.set_tokens(s.pos, &[id])?;
                    s.pending = Some(id);
                    s.decode_forward(false, false, &mut sampler)?;
                }
                proposed[0..3]
                    .copy_from_slice(&ids[1..].iter().map(|&id| id as i32).collect::<Vec<_>>());
                stream.memcpy_htod(&proposed, &mut rows)?;
                let (ptr, _read) = rows.device_ptr(&stream);
                let original = verify.check(
                    s.engine,
                    pos,
                    ids[0],
                    tk.eos,
                    NonNull::new(ptr as *mut i32).unwrap(),
                    false,
                )?;
                let original_keep = keep.min(original.safe_rows);
                assert_eq!(
                    keep, original_keep,
                    "rejected suffix changed the preceding gate"
                );
                assert_eq!(checked.receipt[8..8 + keep], original.receipt[8..8 + keep]);
                verify.commit_selected(s.engine, pos, keep, None)?;
                let expected = trace(s.engine)?;
                let state = s
                    .engine
                    .device
                    .capture_prefix_state(&s.engine.cache, pos + keep)?;
                assert_eq!(
                    got, expected,
                    "rejected suffix changed the committed EMA or counters"
                );
                assert!(
                    kept_state.exact_words(&state),
                    "rejected suffix changed committed model state"
                );
            }
        }
    }
    e.device.release_verify()?;
    drop(verify);
    e.reset()?;
    let (command, mut opts) = crate::cli::parse_args(
        ["chat", "--model", "iq3", "--drafter", "dspark"].into_iter().map(String::from),
    )?;
    crate::cli::resolve_startup(&command, &mut opts)?;
    e.configure_decode(&opts, &command, true)?;
    let mut s = fresh_session(e, tk.eos);
    s.prefill(&prefix, true)?;
    let mut sampler = Sampler::new(1., 64, 0.95, s.softcap(), 71);
    for &id in &forced[..100 - prefix.len()] {
        s.engine.set_tokens(s.pos, &[id])?;
        s.pending = Some(id);
        s.decode_forward(false, false, &mut sampler)?;
    }
    assert!(f32::from_bits(trace(s.engine)?.0) > GT);
    let release = tk.encode(
        "A rain shower passes over the quiet garden, and the leaves glisten. \
        Beyond the fence a small path runs toward the lake. A pair of geese \
        stand on the shore while the clear sky reflects in the water.",
        false,
    );
    let mut active_rows = 0;
    let mut resumed = false;
    for id in release {
        let old = trace(s.engine)?;
        let active = f32::from_bits(old.0) > GT;
        let (_, before, kept) = s.engine.draft_counts().unwrap();
        s.engine.set_tokens(s.pos, &[id])?;
        s.pending = Some(id);
        let pos = s.pos;
        let rng = sampler.rng();
        let result = s.draft_group(id, 128, &mut sampler, &mut |_| true)?;
        let (_, after, new_kept) = s.engine.draft_counts().unwrap();
        if !active {
            assert_eq!(after, before + 1, "W4 did not reopen on the first inactive row");
            eprintln!("{}", json!({"resume_at":pos,"active_scalar_rows":active_rows,"ema":f32::from_bits(old.0),"w4_kept":new_kept - kept}));
            resumed = true;
            break;
        }
        assert!(matches!(result, super::draft_runtime::Group::Scalar));
        assert_eq!(after, before + u64::from(active_rows == 0));
        assert_eq!(trace(s.engine)?, old);
        let mut before_rng = Sampler::new(1., 64, 1., 0., 0);
        before_rng.set_rng(rng);
        let mut after_rng = Sampler::new(1., 64, 1., 0., 0);
        after_rng.set_rng(sampler.rng());
        for _ in 0..16 {
            assert_eq!(before_rng.sample(&[0.; 64]), after_rng.sample(&[0.; 64]));
        }
        let b1 = s.engine.device.whole_decode.replays;
        s.decode_forward(false, false, &mut sampler)?;
        assert_eq!(s.engine.device.whole_decode.replays, b1 + 1);
        active_rows += 1;
    }
    assert!(active_rows > 1 && resumed);
    Ok(())
}

#[test]
#[ignore = "requires guarded resident gfx1201 and the Work203 detector fixture"]
fn composed_w4_applies_static_heads_and_publishes_only_safe_signal_state() -> Result<()> {
    use crate::gpu::driver::DevicePtr;
    use crate::gpu::schedule::verify_graph::{Verify, WIDTH};
    use inkspren::implant::{OnIncompatible, PatchBundle, PatchPlan, PatchSpec, SignalGate, VisitFilter};
    use std::ptr::NonNull;

    let (mut engine, tk, prefix, forced) = stock_fixture()?;
    let sensor = |name: &str, layer, slot, decay, out_signal: &str| PatchSpec::SparseMoeSensor {
        name: name.into(), layer, slot, tau: 0., decay, out_signal: out_signal.into(),
    };
    let mut plan = PatchPlan::default();
    plan.active.push(PatchBundle {
        name: "composed-cut".into(), on_incompatible: OnIncompatible::Error,
        compat: inkspren::implant::presets::inkling2_loop_compat(),
        patches: vec![
            PatchSpec::AttnHeadScale { name: "static".into(), visits: VisitFilter::DecodeSlot(17), scale: 0.7, gate: None, heads: vec![(17, 0), (17, 0), (17, 1)] },
            // Declarative order is deliberately different from execution order.
            sensor("late", 17, 47, 0.85, "shared"),
            sensor("early", 16, 46, 0.93, "shared"),
            sensor("other", 17, 47, 0.80, "other"),
            PatchSpec::AttnHeadScale { name: "gated".into(), visits: VisitFilter::DecodeSlot(18), scale: 0.2, gate: Some(SignalGate { signal: "shared".into(), gt: f32::MAX }), heads: vec![(18, 2)] },
        ],
    });
    engine.device.set_patch_plan(&engine.model, plan.clone())?;
    engine.device.whole_decode.enabled = true;
    engine.reserve(prefix.len() + WIDTH)?;
    let mut session = fresh_session(&mut engine, tk.eos);
    session.prefill(&prefix, true)?;
    let engine = session.engine;
    let pos = prefix.len();
    let seed = engine.device.capture_prefix_state(&engine.cache, pos)?;
    let stream = engine.device.stream.clone();
    let mut verify = Verify::new(engine)?;
    let mut offers = stream.alloc_zeros::<i32>(7)?;
    let mut trial = |verify: &mut Verify, engine: &mut Engine, poison: bool| {
        let mut ids = [forced[1] as i32; 7];
        ids[1] = if poison { 13 } else { forced[2] as i32 };
        ids[2] = if poison { 25 } else { forced[3] as i32 };
        stream.memcpy_htod(&ids, &mut offers)?;
        let (ptr, _read) = offers.device_ptr(&stream);
        verify.check(engine, pos, forced[0], tk.eos, NonNull::new(ptr as *mut i32).unwrap(), false)
    };
    let scalar_fold = |old, decay, exc| decay * old + (1. - decay) * exc;
    let open = trial(&mut verify, engine, false)?;
    assert_eq!(open.safe_rows, WIDTH);
    let (exc, _) = engine.device.implants.verify_trace(&stream)?;
    verify.commit(engine, pos, 0)?;
    // Derive a cutoff at a rising boundary from the ungated grouped trace only.
    // This is a deterministic fixed-cut test, not a naturally triggered timing arm.
    let mut ema = 0.;
    let mut boundary = None;
    let mut high = 0.;
    for row in 0..WIDTH {
        ema = scalar_fold(scalar_fold(ema, 0.93, exc[WIDTH + row]), 0.85, exc[row]);
        if row >= 2 && ema > high {
            let gt = f32::midpoint(high, ema);
            if high < gt && gt < ema { boundary = Some((row, gt)); break; }
        }
        high = f32::max(ema, high);
    }
    let (cut, threshold) = boundary.ok_or("fixture no longer has a rising composed signal at row 2–3")?;
    let PatchSpec::AttnHeadScale { gate: Some(gate), .. } = &mut plan.active[0].patches[4] else { unreachable!() };
    gate.gt = threshold;
    engine.device.set_patch_plan(&engine.model, plan)?;
    let mut reference = None;
    for poison in [false, true] {
        engine.reset()?;
        engine.device.restore_prefix_state(&engine.cache, &seed)?;
        let before = engine.device.read_implant_trace()?;
        let checked = trial(&mut verify, engine, poison)?;
        assert!(checked.safe_rows >= 2);
        if !poison { assert_eq!(checked.safe_rows, cut); }
        assert_eq!(engine.device.read_implant_trace()?, before);
        let (exc, state) = engine.device.implants.verify_trace(&stream)?;
        let mut shared = 0.;
        let mut other = 0.;
        let mut triggers = [0u32; 3];
        for row in 0..2 {
            shared = scalar_fold(scalar_fold(shared, 0.93, exc[WIDTH + row]), 0.85, exc[row]);
            other = scalar_fold(other, 0.80, exc[2 * WIDTH + row]);
            for i in 0..3 { triggers[i] += u32::from(exc[i * WIDTH + row] > 0.); }
        }
        assert_eq!(&state[192..194], &[shared.to_bits(), other.to_bits()]);
        assert_eq!(&state[256..259], &triggers);
        verify.commit_selected(engine, pos, 2, None)?;
        let after = engine.device.read_implant_trace()?;
        assert_eq!(after.signals["shared"].to_bits(), shared.to_bits());
        assert_eq!(after.signals["other"].to_bits(), other.to_bits());
        assert_eq!(after.actuator_fires["static"], 4);
        assert_eq!(after.actuator_fires["gated"], 0);
        let model = engine.device.capture_prefix_state(&engine.cache, pos + 2)?;
        if let Some((want, want_model)) = reference.as_ref() {
            assert_eq!(&after, want);
            assert!(model.exact_words(want_model));
        } else { reference = Some((after, model)); }
        eprintln!("{}", json!({"fixture":"composed-cut","pos":pos,"threshold":threshold,"poison":poison,"safe":checked.safe_rows,"keep":2,"shared":shared,"other":other,"triggers":triggers,"static_head_visits":4}));
    }
    engine.device.release_verify()?;
    drop(verify);
    engine.reset()?;

    #[cfg(feature = "serve")]
    {
        engine.device.enter_sequence_mode()?;
        let mut first = engine.new_live(pos + WIDTH)?;
        let mut second = engine.new_live(pos + WIDTH)?;
        let before = engine.with_live(&mut second, tk.eos, |s| s.engine.device.read_implant_trace())?;
        let after = engine.with_live(&mut first, tk.eos, |s| -> Result<_> {
            s.prefill(&prefix, true)?;
            assert_eq!(s.pos, pos);
            let mut verify = Verify::new(s.engine)?;
            let checked = trial(&mut verify, s.engine, false)?;
            assert_eq!(checked.safe_rows, cut);
            verify.commit_selected(s.engine, pos, 2, None)?;
            s.engine.device.release_verify()?;
            s.engine.device.read_implant_trace()
        })?;
        assert_eq!(after, reference.unwrap().0);
        assert_eq!(engine.with_live(&mut second, tk.eos, |s| s.engine.device.read_implant_trace())?, before);
        assert_eq!(engine.with_live(&mut first, tk.eos, |s| s.engine.device.read_implant_trace())?, after);
    }

    let (command, mut opts) = crate::cli::parse_args(
        ["chat", "--model", "iq3", "--drafter", "dspark"].into_iter().map(String::from),
    )?;
    crate::cli::resolve_startup(&command, &mut opts)?;
    engine.configure_decode(&opts, &command, true)?;
    let mut s = fresh_session(engine, tk.eos);
    s.prefill(&prefix, true)?;
    s.engine.set_tokens(pos, &[forced[0]])?;
    s.pending = Some(forced[0]);
    let prior = s.engine.device.capture_prefix_state(&s.engine.cache, pos)?;
    let prior_trace = s.engine.device.read_implant_trace()?;
    let mut sampler = Sampler::new(1., 64, 0.95, s.softcap(), 71);
    let mut control = Sampler::new(1., 64, 0.95, s.softcap(), 71);
    assert!(matches!(s.draft_group(forced[0], 128, &mut sampler, &mut |_| false)?, super::draft_runtime::Group::Stopped));
    assert_eq!((s.pos, s.pending), (pos, Some(forced[0])));
    let (_, windows, kept) = s.engine.draft_counts().unwrap();
    assert_eq!((windows, kept), (1, 0));
    s.engine.device.check_draft_frontier(pos)?;
    assert_eq!(s.engine.device.read_implant_trace()?, prior_trace);
    assert!(s.engine.device.capture_prefix_state(&s.engine.cache, pos)?.exact_words(&prior));
    for _ in 0..16 {
        assert_eq!(sampler.sample(&[0.; 64]), control.sample(&[0.; 64]));
    }
    Ok(())
}
