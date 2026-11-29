use super::*;
use inkspren::multistream_tick::OUTPUTS;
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
    let mut ms = Multistream::load(
        &file("INK_MS_MODEL")?,
        None,
        64,
        0,
        None,
        Scheduling::Adaptive,
    )?;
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

fn layout_fixture(input_count: usize, output_count: usize) -> Result<(ChannelLayout, String)> {
    use inkspren::multistream_tick::{Channel, Direction};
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
        tensors
            .push(json!({"name":label,"dtype":"f32","shape":shape,"offset":offset,"nbytes":len*4}));
    }
    let header = serde_json::to_vec(&json!({"channels":layout.json(),"tensors":tensors}))?;
    let mut archive = b"IMSA0001".to_vec();
    archive.extend_from_slice(&(header.len() as u32).to_le_bytes());
    archive.extend_from_slice(&header);
    archive.extend_from_slice(&payload);
    let file = format!("layout-{input_count}-{output_count}.imsa");
    fs::write(&file, archive)?;
    Ok((layout, file))
}

#[test]
#[ignore = "requires a named local GPU handoff and the pinned model"]
fn declared_layouts_on_model() -> Result<()> {
    let path = file("INK_MS_MODEL")?;
    for (name, input_count, output_count) in [("small", 1, 3), ("asymmetric", 6, 4)] {
        let (layout, file) = layout_fixture(input_count, output_count)?;
        let channels = input_count + output_count;
        let mut ms = Multistream::load(&path, Some(&file), 64, 0, None, Scheduling::Strict)?;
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

#[derive(PartialEq)]
pub(in crate::gpu) struct RowSample {
    channel: usize,
    hash: u64,
    route: Vec<u32>,
}

impl RowSample {
    pub(in crate::gpu) fn new(channel: usize, words: &[f32], routing: bool) -> Self {
        use std::hash::{Hash, Hasher};
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        for word in words {
            word.to_bits().hash(&mut hash);
        }
        let route = if routing {
            words.iter().map(|word| word.to_bits()).collect()
        } else {
            Vec::new()
        };
        Self {
            channel,
            hash: hash.finish(),
            route,
        }
    }
}

#[derive(PartialEq)]
struct Sample {
    visit: Option<(usize, usize)>,
    stage: &'static str,
    rows: Vec<RowSample>,
    expert_dispatch: Option<(bool, bool)>,
}

thread_local! {
    static OBSERVE: std::cell::RefCell<Option<Vec<Sample>>> = const { std::cell::RefCell::new(None) };
}

pub(in crate::gpu) fn observe_rows(
    visit: Option<crate::traversal::Visit>,
    stage: &'static str,
    read: impl FnOnce() -> Result<Vec<RowSample>>,
) -> Result<()> {
    OBSERVE.with_borrow_mut(|record| {
        if let Some(record) = record {
            record.push(Sample {
                visit: visit.map(|v| (v.layer, v.slot)),
                stage,
                rows: read()?,
                expert_dispatch: None,
            });
        }
        Ok(())
    })
}

#[cfg(all(feature = "iq3", feature = "rocm"))]
pub(in crate::gpu) fn observe_expert_dispatch(matrix: bool, indirect: bool) {
    OBSERVE.with_borrow_mut(|record| {
        if let Some(last) = record.as_mut().and_then(|xs| xs.last_mut()) {
            assert_eq!(last.stage, "routes");
            last.expert_dispatch = Some((matrix, indirect));
        }
    });
}

/// Samples, per-tick losses and per-tick readouts of one forced run.
type Ticks = (Vec<Sample>, Vec<Vec<f32>>, Vec<Vec<f32>>);

fn run_matched(
    ms: &mut Multistream,
    inputs: &[Option<u32>],
    force: &[u32],
) -> Result<Ticks> {
    ms.reset()?;
    let inactive = vec![None; inputs.len()];
    let mut past = inactive.clone();
    past[0] = Some(173);
    ms.step_inner(&past, Some(force), false)?;
    OBSERVE.with_borrow_mut(|record| assert!(record.replace(Vec::new()).is_none()));
    let turn = ms.step_inner(inputs, Some(force), true);
    let trace = OBSERVE.with_borrow_mut(|record| record.take().unwrap());
    let (_, heads) = turn?;
    let (_, following) = ms.step_inner(&inactive, Some(force), true)?;
    Ok((trace, heads, following))
}

fn first_difference(a: &[Sample], b: &[Sample], output_channels: &[usize]) -> Option<Value> {
    use super::model::TOPK;
    assert_eq!(a.len(), b.len());
    for (index, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!((x.visit, x.stage), (y.visit, y.stage));
        for &channel in output_channels {
            let row = |sample: &Sample| {
                sample
                    .rows
                    .iter()
                    .position(|r| r.channel == channel)
                    .unwrap()
            };
            if x.rows[row(x)] == y.rows[row(y)] {
                continue;
            }
            let routing = |trace: &[Sample]| -> Option<Value> {
                let trace = trace[..=index]
                    .iter()
                    .rev()
                    .find(|s| s.visit == x.visit && s.stage == "routes")?;
                let ids = |r: &RowSample| {
                    r.route[..TOPK]
                        .iter()
                        .map(|&w| f32::from_bits(w) as u32)
                        .collect::<Vec<_>>()
                };
                let own = &trace.rows[row(trace)];
                let all: Vec<_> = trace.rows.iter().flat_map(ids).collect();
                Some(
                    json!({"target_ids":ids(own),"target_mixture_bits":&own.route[TOPK..],
                    "target_expert_occupancies":ids(own).into_iter().map(|e|all.iter().filter(|&&k|k==e).count()).collect::<Vec<_>>(),
                    "matrix_eligible_and_indirect":trace.expert_dispatch,
                    "target_expert_kernels":ids(own).into_iter().map(|e| if trace.expert_dispatch.is_some_and(|(matrix,_)|matrix) && all.iter().filter(|&&k|k==e).count()>=8 { "matrix" } else { "vector" }).collect::<Vec<_>>() }),
                )
            };
            return Some(
                json!({"channel":channel,"visit":x.visit,"stage":x.stage,"a":routing(a),"b":routing(b),"a_hash":x.rows[row(x)].hash,"b_hash":y.rows[row(y)].hash}),
            );
        }
    }
    None
}

fn compare_heads(a: &[Vec<f32>], b: &[Vec<f32>]) -> Value {
    fn top(head: &[f32]) -> (usize, f32) {
        let mut best = (0, f32::NEG_INFINITY);
        let mut second = f32::NEG_INFINITY;
        for (id, &value) in head.iter().enumerate() {
            assert!(value.is_finite());
            if value > best.1 {
                second = best.1;
                best = (id, value);
            } else if value > second {
                second = value;
            }
        }
        (best.0, best.1 - second)
    }
    json!(a.iter().zip(b).map(|(x,y)| {
        let (ax,am)=top(x);
        let (bx,bm)=top(y);
        json!({"changed_words":x.iter().zip(y).filter(|(p,q)|p.to_bits()!=q.to_bits()).count(),"ids":[ax,bx],"margins":[am,bm]})
    }).collect::<Vec<_>>())
}

#[test]
#[ignore = "requires a named local GPU handoff and the pinned model"]
fn ten_row_scheduling_on_model() -> Result<()> {
    let path = file("INK_MS_MODEL")?;
    let (layout, adapter) = layout_fixture(6, 4)?;
    let mut ms = Multistream::load(&path, Some(&adapter), 64, 0, None, Scheduling::Adaptive)?;
    let force = [190, 191, 192, 193];
    let a = [Some(41), Some(42), Some(43), Some(44), Some(45), Some(46)];
    let mut b = a;
    b[5] = Some(69);
    let mut shuffled = a;
    shuffled.swap(4, 5);
    let mut seven = a;
    seven[3..].fill(None);
    let mut eight = seven;
    eight[3] = a[3];
    let mut strict_reference = None;
    let targets = [layout.outputs(), &layout.inputs()[..1]].concat();
    for policy in [Scheduling::Adaptive, Scheduling::Strict] {
        ms.scheduling = policy;
        let (trace, heads, next) = run_matched(&mut ms, &a, &force)?;
        let (repeat_trace, repeat_heads, repeat_next) = run_matched(&mut ms, &a, &force)?;
        assert!(
            trace == repeat_trace,
            "non-deterministic identical replay: {}",
            policy.name()
        );
        assert!(heads.iter().zip(&repeat_heads).all(|(x, y)| equal(x, y)));
        assert!(next.iter().zip(&repeat_next).all(|(x, y)| equal(x, y)));
        let seven_run = run_matched(&mut ms, &seven, &force)?;
        for (name, input) in [
            ("changed-content", b),
            ("shuffled-payload", shuffled),
            ("seven-to-eight", eight),
        ] {
            let lhs = if name == "seven-to-eight" {
                (&seven_run.0, &seven_run.1, &seven_run.2)
            } else {
                (&trace, &heads, &next)
            };
            let (diff_trace, diff_heads, diff_next) = run_matched(&mut ms, &input, &force)?;
            let first = first_difference(lhs.0, &diff_trace, &targets);
            let same = lhs.1.iter().zip(&diff_heads).all(|(x, y)| equal(x, y));
            let changed_next = lhs
                .2
                .iter()
                .zip(&diff_next)
                .filter(|(x, y)| !equal(x, y))
                .count();
            println!(
                "MS_SCHEDULING {}",
                json!({"policy":policy.name(),"case":name,"past_keys":1,"replay_exact":true,"first_difference":first,"same_tick_exact":same,"heads":compare_heads(lhs.1,&diff_heads),"next_tick_changed_heads":changed_next})
            );
            assert_eq!(changed_next, 4, "changed sibling not visible next tick");
            if policy == Scheduling::Strict {
                assert!(same && first.is_none(), "strict {name} failed: {first:?}");
            }
        }
        // One separate unforced sequence, with the same incoming tokens and authentic feedback.
        // Synthetic embeddings are not a language- or role-competent checkpoint.
        ms.reset()?;
        let started = std::time::Instant::now();
        let mut free = Vec::new();
        for inputs in [a, b, shuffled, [None; 6], [None; 6], [None; 6]] {
            let row = ms.step(&inputs)?;
            free.push(row.emitted);
        }
        let seconds = started.elapsed().as_secs_f64();
        let silence: Vec<_> = (0..4)
            .map(|i| free.iter().filter(|row| row[i] == ms.silence()).count())
            .collect();
        let visible: Vec<_> = (0..4)
            .map(|i| {
                String::from_utf8_lossy(
                    &free
                        .iter()
                        .map(|row| row[i])
                        .filter(|&id| !ms.tokenizer.is_special(id))
                        .flat_map(|id| ms.tokenizer.decode_bytes(id))
                        .copied()
                        .collect::<Vec<u8>>(),
                )
                .into_owned()
            })
            .collect();
        println!(
            "MS_FREE {}",
            json!({"policy":policy.name(),"ticks":free.len(),"seconds":seconds,"silence":silence,"visible":visible,"tape":free})
        );
        if let Some(previous) = strict_reference.take() {
            let first = free
                .iter()
                .zip(&previous)
                .enumerate()
                .find(|(_, (x, y))| x != y)
                .map(|(i, _)| i);
            println!(
                "MS_FREE_COMPARE {}",
                json!({"first_policy_divergence":first})
            );
        } else {
            strict_reference = Some(free);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires named RX9070 XT handoff; spontaneous no-adapter behaviour"]
fn spontaneous_control() -> Result<()> {
    let path = file("INK_MS_MODEL")?;
    let trial = std::env::var("INK_MS_RAW_PROMPT")
        .unwrap_or_else(|_| "Q: What is the capital of Canada?\nA:".into());
    let mut ms = Multistream::load(&path, None, 128, 0, None, Scheduling::Adaptive)?;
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
                    String::from_utf8_lossy(ms.tokenizer.decode_bytes(id)).into_owned()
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
    let first = sess.prefill(&tokens, true)?;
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
        .copied()
        .collect();
    println!(
        "MS_SINGLE_STREAM {}",
        json!({"raw":trial,"inputs":tokens,"emitted":got,"terminal":sess.pending,"text":String::from_utf8_lossy(&text)})
    );
    Ok(())
}
