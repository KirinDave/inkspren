use super::*;
use std::io::Write;

fn file(name: &str) -> Result<String> {
    Ok(std::env::var(name)?)
}

fn equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
#[ignore = "requires named RX9070 XT handoff"]
fn structural_on_model() -> Result<()> {
    let fixture: Value = serde_json::from_slice(&fs::read(file("INK_MS_STRUCTURAL")?)?)?;
    let mut ms = Multistream::load(&file("INK_MS_MODEL")?, None, 64, 0)?;
    assert_eq!(ms.report_config()["guidance"], "Hidden");
    let witness = ms.device.ms_lora_witness()?;
    assert_eq!(witness, [5.5, 2.5, 4.75]);
    println!(
        "MS_ADAPTER_LORA {}",
        json!({"passes":witness,"expected":[5.5,2.5,4.75],"synthetic":true})
    );
    let ticks = fixture["ticks"].as_array().unwrap();
    let mut receipt = Vec::new();
    for item in ticks {
        let inputs = serde_json::from_value(item["inputs"].clone())?;
        let forced = serde_json::from_value(item["teacher_forced_emitted"].clone())?;
        let (got, _) = ms.step_inner(inputs, Some(forced), false)?;
        assert_eq!(item["tick"], got.tick);
        let expected = item["active"].as_array().unwrap();
        assert_eq!(got.rows.len(), expected.len());
        for (row, want) in got.rows.iter().zip(expected) {
            assert_eq!(want["channel"], row.channel);
            assert_eq!(want["token"], row.token);
            assert_eq!(want["conv_pos_before"], row.position);
            assert_eq!(want["write_index"], json!(row.key));
        }
        receipt.push(json!({"tick":got.tick,"keys":got.n_kv}));
    }
    assert_eq!(
        receipt
            .iter()
            .map(|r| r["keys"].as_u64().unwrap())
            .collect::<Vec<_>>(),
        [2, 4, 7, 7]
    );
    let silence = [ms.silence(); OUTPUTS];
    let mut heads = |input| -> Result<_> {
        ms.reset()?;
        let (_, same) = ms.step_inner([Some(input), None, Some(510)], Some(silence), true)?;
        let (_, next) = ms.step_inner([None; 3], Some(silence), true)?;
        Ok((same, next))
    };
    let (same_a, next_a) = heads(41)?;
    let (same_b, next_b) = heads(49)?;
    for (a, b) in same_a.iter().zip(&same_b) {
        assert!(a.iter().all(|v| v.is_finite()));
        assert!(equal(a, b), "changed sibling leaked into same-tick head");
    }
    assert!(
        next_a.iter().zip(&next_b).all(|(a, b)| !equal(a, b)),
        "prior sibling not visible next tick"
    );
    println!(
        "MS_STRUCTURAL {}",
        json!({"clock":receipt,"same_tick_exact_words":same_a.iter().map(Vec::len).sum::<usize>(),
        "next_tick_changed_words":next_a.iter().zip(&next_b).map(|(a,b)|a.iter().zip(b).filter(|(x,y)|x.to_bits()!=y.to_bits()).count()).sum::<usize>()})
    );
    Ok(())
}

#[test]
#[ignore = "requires named RX9070 XT handoff; spontaneous no-adapter behaviour"]
fn spontaneous_control() -> Result<()> {
    let path = file("INK_MS_MODEL")?;
    let trial = std::env::var("INK_MS_RAW_PROMPT")
        .unwrap_or_else(|_| "Q: What is the capital of Canada?\nA:".into());
    let mut ms = Multistream::load(&path, None, 128, 0)?;
    assert_eq!(ms.report_config()["guidance"], "Hidden");
    let tokens = ms.tokenizer.encode(&trial, true);
    println!("MS_CONTROL_CONFIG {}", ms.report_config());
    let start = std::time::Instant::now();
    for input in tokens.iter().copied().map(Some).chain([None; 8]) {
        let t = ms.step([input, None, None])?;
        let text = t.emitted.map(|id| {
            if ms.tokenizer.is_special(id) {
                String::new()
            } else {
                String::from_utf8_lossy(&ms.tokenizer.decode_bytes(id)).into_owned()
            }
        });
        println!(
            "MS_SPONTANEOUS {}",
            json!({"tick":t.tick,"input":input,"emitted":t.emitted,"text":text,"n_kv":t.n_kv})
        );
    }
    println!("MS_CONTROL_ELAPSED {}", start.elapsed().as_secs_f64());
    std::io::stdout().flush()?;
    drop(ms);
    let mut eng = Engine::load_with_prefill(
        &path,
        128,
        0,
        SessionKind::Command,
        Guidance::Hidden,
        Profile::Fast,
        reload::Placement::Untracked,
    )?;
    assert_eq!(eng.guidance(), Guidance::Hidden);
    let tk = Tokenizer::load(&eng.model.g);
    let mut sess = Session {
        engine: &mut eng,
        eos: tk.eos,
        pos: 0,
        pending: None,
        stats: Stats::default(),
    };
    let first = sess.prefill(&tokens)?;
    let mut got = Vec::new();
    let mut sampler = Sampler::new(0., 1, 1., sess.softcap(), 1);
    sess.generate(first, 8, &mut sampler, |id| {
        got.push(id);
        true
    })?;
    if sess.pending == Some(tk.eos) {
        got.push(tk.eos);
    }
    let text: Vec<_> = got
        .iter()
        .filter(|&&id| !tk.is_special(id))
        .flat_map(|&id| tk.decode_bytes(id))
        .collect();
    println!(
        "MS_SINGLE_STREAM {}",
        json!({"raw":trial,"inputs":tokens,"emitted":got,"terminal":sess.pending,"text":String::from_utf8_lossy(&text)})
    );
    Ok(())
}
