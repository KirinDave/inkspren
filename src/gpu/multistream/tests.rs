use super::*;
use inkling::multistream_tick::OUTPUTS;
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
    let mut ms = Multistream::load(&file("INK_MS_MODEL")?, None, 64, 0, None)?;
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
        let inputs: Vec<Option<u32>> = serde_json::from_value(item["inputs"].clone())?;
        let forced: Vec<u32> = serde_json::from_value(item["teacher_forced_emitted"].clone())?;
        let (got, _) = ms.step_inner(&inputs, Some(&forced), false)?;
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
        let (_, same) = ms.step_inner(&[Some(input), None, Some(510)], Some(&silence), true)?;
        let (_, next) = ms.step_inner(&[None; 3], Some(&silence), true)?;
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
#[ignore = "requires a named local GPU handoff and the pinned model"]
fn declared_layouts_on_model() -> Result<()> {
    use inkling::multistream_tick::{Channel, Direction};
    let path = file("INK_MS_MODEL")?;
    for (name, input_count, output_count) in [("small", 1, 3), ("asymmetric", 6, 4)] {
        let channels = input_count + output_count;
        let mut order: Vec<_> = (0..output_count)
            .map(|i| Channel {
                name: format!("send{i}"),
                direction: Direction::Output,
            })
            .collect();
        order.splice(
            1..1,
            (0..input_count).map(|i| Channel {
                name: format!("recv{i}"),
                direction: Direction::Input,
            }),
        );
        let layout = ChannelLayout::new(order)?;
        let mut payload = Vec::new();
        let mut tensors = Vec::new();
        for (label, shape, scale) in [
            ("channel_embedding.weight", vec![channels, model::E], 0.001),
            (
                "output_channel_embedding.weight",
                vec![channels, model::E],
                0.001,
            ),
            (
                "output_channel_head.w1",
                vec![output_count, 1, model::E],
                0.0,
            ),
            ("output_channel_head.b1", vec![output_count, 1], 1.0),
            (
                "output_channel_head.w2",
                vec![output_count, model::E, 1],
                0.001,
            ),
        ] {
            let offset = payload.len();
            let len: usize = shape.iter().product();
            for i in 0..len {
                let row = i / shape.iter().skip(1).product::<usize>();
                let x: f32 = (row + 1) as f32 * scale;
                payload.extend_from_slice(&x.to_le_bytes());
            }
            tensors.push(
                json!({"name":label,"dtype":"f32","shape":shape,"offset":offset,"nbytes":len*4}),
            );
        }
        let header = serde_json::to_vec(&json!({"channels":layout.json(),"tensors":tensors}))?;
        let mut archive = b"IMSA0001".to_vec();
        archive.extend_from_slice(&(header.len() as u32).to_le_bytes());
        archive.extend_from_slice(&header);
        archive.extend_from_slice(&payload);
        let file = format!("{name}-work162.imsa");
        fs::write(&file, archive)?;
        let mut ms = Multistream::load(&path, Some(&file), 64, 0, None)?;
        assert_eq!(ms.layout(), &layout);
        let mut inputs: Vec<_> = (0..input_count).map(|i| Some(41 + i as u32)).collect();
        let force: Vec<_> = (0..output_count).map(|i| 190 + i as u32).collect();
        let inactive = vec![None; input_count];
        let first = ms.step_inner(&inputs, Some(&force), true)?;
        let follow = ms.step_inner(&inactive, Some(&force), true)?;
        assert_eq!(
            first.0.rows.iter().map(|r| r.channel).collect::<Vec<_>>(),
            [layout.inputs(), layout.outputs()].concat()
        );
        assert_eq!(first.0.n_kv, input_count);
        assert_eq!(follow.0.n_kv, channels);
        for (i, row) in follow.0.rows.iter().enumerate() {
            assert_eq!(
                (row.channel, row.position, row.token, row.key),
                (layout.outputs()[i], 1, force[i], Some(input_count + i))
            );
        }
        assert!(first
            .1
            .iter()
            .chain(&follow.1)
            .all(|v| v.len() == ms.model.n_vocab && v.iter().all(|x| x.is_finite())));
        assert!(first.1.windows(2).all(|p| !equal(&p[0], &p[1])));
        // Equal feedback and different sibling token: no current-tick leak; next tick sees it.
        ms.reset()?;
        inputs[input_count - 1] = Some(69);
        let other = ms.step_inner(&inputs, Some(&force), true)?;
        let other_follow = ms.step_inner(&inactive, Some(&force), true)?;
        assert!(first.1.iter().zip(&other.1).all(|(a, b)| equal(a, b)));
        assert!(follow
            .1
            .iter()
            .zip(&other_follow.1)
            .all(|(a, b)| !equal(a, b)));
        println!(
            "MS_LAYOUT {}",
            json!({"name":name,"inputs":input_count,"outputs":output_count,"rows":first.0.rows.len(),"n_vocab":ms.model.n_vocab,"same_tick_exact_words":ms.model.n_vocab*output_count,"next_tick_changed_heads":output_count})
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires named RX9070 XT handoff; spontaneous no-adapter behaviour"]
fn spontaneous_control() -> Result<()> {
    let path = file("INK_MS_MODEL")?;
    let trial = std::env::var("INK_MS_RAW_PROMPT")
        .unwrap_or_else(|_| "Q: What is the capital of Canada?\nA:".into());
    let mut ms = Multistream::load(&path, None, 128, 0, None)?;
    assert_eq!(ms.report_config()["guidance"], "Hidden");
    let tokens = ms.tokenizer.encode(&trial, true);
    println!("MS_CONTROL_CONFIG {}", ms.report_config());
    let start = std::time::Instant::now();
    for input in tokens.iter().copied().map(Some).chain([None; 8]) {
        let t = ms.step(&[input, None, None])?;
        let text: Vec<_> = t
            .emitted
            .iter()
            .map(|&id| {
                if ms.tokenizer.is_special(id) {
                    String::new()
                } else {
                    String::from_utf8_lossy(&ms.tokenizer.decode_bytes(id)).into_owned()
                }
            })
            .collect();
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
