//! With the same starting state, rejected persona rows may change the trial
//! suffix, but not accepted picks, physical target state, or counters.

use super::*;
use super::model::{FF, HD, NH, NEXP, NKV};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

const MIX: f32 = 0.5;
const STRENGTH: f32 = 1.0;
const RANK: usize = 4;
const POISON_ID: u32 = 13;

/// The witness's own LCG: deterministic, reproducible archive contents.
struct Lcg(u32);

impl Lcg {
    /// Small normal-range magnitude in ±[2^-7, 2^-5): exactly representable in
    /// f16, large enough that a dropped hook moves the logits, tame enough not to
    /// destabilize the trunk.
    fn delta(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let m = ((self.0 >> 8) % 1024) as i32;
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let sign = self.0 & 1;
        let exp = -7 - ((self.0 >> 16) % 3) as i32;
        let v = (1. + m as f32 / 1024.) * 2f32.powi(exp);
        if sign == 1 { -v } else { v }
    }
}

/// Round-to-nearest f32 -> f16 bytes. The fixture feeds normal-range values.
fn f16_bytes(v: f32) -> [u8; 2] {
    let bits = v.to_bits();
    let sign = ((bits >> 24) & 0x80) as u16;
    let abs = bits & 0x7FFF_FFFF;
    let half = if abs >= 0x7F80_0000 {
        0x7C00u16 | ((abs >> 13) & 0x03FF) as u16
    } else if abs >= 0x4780_0000 {
        0x7C00u16
    } else if abs >= 0x3880_0000 {
        let exp = (((abs >> 23) & 0xFF) as i32 - 127 + 15) as u16;
        let m = ((abs >> 13) & 0x03FF) as u16;
        let packed = (exp << 10) | m;
        let rest = abs & 0x1FFF;
        if rest > 0x1000 || (rest == 0x1000 && m & 1 == 1) {
            packed + 1
        } else {
            packed
        }
    } else {
        0
    };
    (sign | half).to_le_bytes()
}

type Entry = (String, Vec<usize>, u32);

/// One `ILOR0001` archive: JSON header plus an f16 payload built from `entries`
/// (tensor name, shape, content seed). Shapes use the live model dims so the GPU
/// kernels read production-sized operands.
fn archive(
    path: &Path,
    name: &str,
    linear_scale: f32,
    moe_scale: f32,
    entries: &[Entry],
) -> Result<()> {
    let mut tensors = Vec::new();
    let mut payload = Vec::new();
    for (tname, shape, seed) in entries {
        let mut rng = Lcg(*seed);
        let offset = payload.len();
        payload.extend((0..shape.iter().product::<usize>()).flat_map(|_| f16_bytes(rng.delta())));
        tensors.push(json!({
            "name": tname.as_str(), "dtype": "f16",
            "shape": shape.iter().map(|&d| json!(d)).collect::<Vec<Value>>(),
            "offset": offset, "nbytes": payload.len() - offset,
        }));
    }
    let hdr = json!({
        "name": name,
        "linear_scale": linear_scale,
        "moe_scale": moe_scale,
        "tensors": tensors,
    })
    .to_string();
    let mut raw = Vec::new();
    raw.extend_from_slice(inkspren::implant::persona::ILORA_MAGIC);
    raw.extend_from_slice(&(hdr.len() as u32).to_le_bytes());
    raw.extend_from_slice(hdr.as_bytes());
    raw.extend_from_slice(&payload);
    std::fs::write(path, raw)?;
    Ok(())
}

fn lin_entries(layer: usize, projs: &[&str], seed: u32) -> Vec<Entry> {
    projs
        .iter()
        .enumerate()
        .flat_map(|(i, proj)| {
            let (input, output) = match *proj {
                "wq" => (E, NH * HD),
                "wk" | "wv" => (E, NKV * HD),
                "wo" => (NH * HD, E),
                _ => unreachable!(),
            };
            [
                (format!("layers.{layer}.{proj}.lora_a"), vec![RANK, input], seed + i as u32 * 2),
                (format!("layers.{layer}.{proj}.lora_b"), vec![output, RANK], seed + i as u32 * 2 + 1),
            ]
        })
        .collect()
}

fn moe_entries(layer: usize, seed: u32) -> Vec<Entry> {
    let stem = format!("layers.{layer}.experts");
    let shapes = [
        (format!("{stem}.lora_a13"), vec![NEXP, RANK]),
        (format!("{stem}.lora_b13"), vec![NEXP, RANK]),
        (format!("{stem}.lora_a2"), vec![NEXP, RANK, FF]),
        (format!("{stem}.lora_b2"), vec![NEXP, E, RANK]),
    ];
    shapes
        .into_iter()
        .enumerate()
        .map(|(i, (name, shape))| (name, shape, seed + i as u32))
        .collect()
}

fn total_fires(e: &Engine) -> Result<u32> {
    let trace = e.device.read_implant_trace()?;
    Ok(trace.actuator_fires.values().sum())
}

/// Loads the resident native IQ3 target and attaches the witness PersonaBlend.
/// eris carries the six attention pairs on layer 0, `wo` on loop layer 7 and the
/// routed MoE down on coda layer 20; ziz carries `wo` on 0 and 7 and MoE on 20.
/// The hooks therefore fire 7 (layer 0) + 3x1 (layer 7 slots) + 1 (layer 20)
/// times per accepted row. Returns the engine, tokenizer, prefix, forced suffix,
/// the per-row telemetry rate, and the fixture dir to remove afterwards.
fn persona_fixture() -> Result<(Engine, Tokenizer, Vec<u32>, Vec<u32>, u32, PathBuf)> {
    let model = std::env::var("INK_TEST_IQ3_MODEL")?;
    let dir = std::env::var_os("INK_TEST_PERSONA_DIR").map(PathBuf::from).unwrap_or_else(||
        std::env::temp_dir().join(format!("inkling-persona-witness-{}", std::process::id())));
    std::fs::create_dir_all(&dir)?;
    let eris = dir.join("eris.ilora");
    let ziz = dir.join("ziz.ilora");
    let mut eris_entries = lin_entries(0, &["wq", "wk", "wv", "wo"], 100);
    eris_entries.extend(lin_entries(7, &["wo"], 200));
    eris_entries.extend(moe_entries(20, 300));
    let mut ziz_entries = lin_entries(0, &["wo"], 400);
    ziz_entries.extend(lin_entries(7, &["wo"], 500));
    ziz_entries.extend(moe_entries(20, 600));
    archive(&eris, "eris", 0.5, 0.5, &eris_entries)?;
    archive(&ziz, "ziz", 0.5, 0.5, &ziz_entries)?;

    let mut engine = Engine::load_encoded(
        &model,
        2048,
        0,
        SessionKind::Command,
        Guidance::Hidden,
        Profile::Fast,
        reload::Placement::Untracked,
        cache::Encoding::Fp16,
    )?;
    let tk = Tokenizer::load(&engine.model.g);
    let spec = format!(
        "persona:{},{}:mix={MIX}:strength={STRENGTH}",
        eris.display(),
        ziz.display()
    );
    engine.attach_patches("serve", &[spec], false, true, Some(&tk))?;
    let (_, resident, staged, _) = engine.device.weight_report();
    assert!(staged == 0 && resident > 0, "witness requires fully resident weights");

    // Telemetry exposure contract: per-layer rates the fold replays per row.
    let fires = |layer: usize| engine.device.implants.persona_verify_fires(layer).map(|(_, f)| f);
    assert_eq!(fires(0), Some(4), "layer 0: Q/K/V and output");
    assert_eq!(fires(7), Some(1), "loop layer 7: wo only");
    assert_eq!(fires(20), Some(1), "coda layer 20: routed MoE down");
    assert_eq!(fires(1), None, "layers without entries stay silent");
    let slots: std::collections::BTreeSet<u32> = (0..crate::traversal::N_PHYS)
        .filter_map(|l| engine.device.implants.persona_verify_fires(l).map(|(s, _)| s))
        .collect();
    assert_eq!(slots.len(), 1, "one persona patch, one fire slot");
    let per_row: u32 = crate::traversal::execution_slots()
        .filter_map(|slot| fires(crate::traversal::physical_layer(slot)))
        .sum();
    assert_eq!(per_row, 8, "4 + 3x1 + 1 per accepted row");

    let root = tk.encode("A short walk at dusk, past the old mill and over the footbridge.", true);
    let tape = tk.encode(
        "A short walk at dusk, past the old mill and over the footbridge.\
         The garden wall needed repairs before autumn. Someone had left \
         tools leaning against the gate, and the path still held the \
         warmth of an afternoon sun.",
        true,
    );
    let forced = tape
        .strip_prefix(root.as_slice())
        .filter(|rest| rest.len() >= super::schedule::verify_graph::WIDTH + 1)
        .ok_or("witness prefix seam shifted")?
        .to_vec();
    Ok((engine, tk, root, forced, per_row, dir))
}

#[test]
#[ignore = "requires guarded resident gfx1201 and INK_TEST_IQ3_MODEL; run after the transaction fold lands"]
fn persona_w4_trial_publishes_only_the_kept_prefix() -> Result<()> {
    use super::driver::DevicePtr;
    use super::schedule::verify_graph::{Verify, WIDTH};
    use std::ptr::NonNull;

    let (mut e, tk, prefix, forced, per_row, dir) = persona_fixture()?;
    assert!(
        e.device.implants.has_verify_transaction(),
        "persona telemetry is not folded into the trial transaction; land the \
         patch-installation fold of persona_verify_fires first"
    );
    assert!(!e.device.can_capture_whole_decode(), "graph capture keeps excluding persona");
    assert!(e.device.can_verify_native(), "the eager native verifier arm must admit persona");
    assert!(forced[0] != tk.eos && !forced[..WIDTH].contains(&tk.eos));

    let pos = prefix.len();
    e.reserve(pos + forced.len() + 16)?;
    {
        let mut s = fresh_session(&mut e, tk.eos);
        s.prefill(&prefix, true)?;
    }
    let seed = e.device.capture_prefix_state(&e.cache, pos)?;

    let stream = e.device.stream.clone();
    let mut verify = Verify::new(&mut e)?;
    let mut rows = stream.alloc_zeros::<i32>(7)?;
    for keep in 0..=WIDTH {
        let mut reference = None;
        for poison in [false, true] {
            e.reset()?;
            e.device.restore_prefix_state(&e.cache, &seed)?;
            let baseline = total_fires(&e)?;
            assert_eq!(baseline, 0);
            let mut proposed = [POISON_ID as i32; 7];
            for (i, &id) in forced[1..WIDTH].iter().enumerate() {
                if !poison || i + 1 < keep {
                    proposed[i] = id as i32;
                }
            }
            stream.memcpy_htod(&proposed, &mut rows)?;
            let (ptr, read) = rows.device_ptr(&stream);
            let raw = NonNull::new(ptr as *mut i32).unwrap();
            let checked = verify.check(&mut e, pos, forced[0], tk.eos, raw, false)?;
            drop(read);
            assert_eq!(total_fires(&e)?, baseline, "trial wrote live counters");
            assert_eq!(checked.width, WIDTH);
            assert_eq!(checked.safe_rows, WIDTH);
            let picks = checked.receipt[8..8 + keep].to_vec();
            verify.commit_selected(&mut e, pos, keep, None)?;
            let fires = total_fires(&e)?;
            assert_eq!(fires, keep as u32 * per_row);
            let committed = e.device.capture_prefix_state(&e.cache, pos + keep)?;
            if keep == 0 {
                assert!(committed.exact_words(&seed), "zero keep must restore state");
            }
            if let Some((state, ids)) = &reference {
                assert!(committed.exact_words(state), "rejected suffix changed state at keep {keep}");
                assert_eq!(&picks, ids, "rejected suffix changed kept picks");
            } else {
                reference = Some((committed, picks));
            }
            eprintln!("{}", json!({"poison": poison, "keep": keep, "fires": fires}));
        }
    }
    e.device.release_verify()?;
    drop(verify);
    e.reset()?;
    if std::env::var_os("INK_TEST_PERSONA_DIR").is_none() {
        std::fs::remove_dir_all(&dir)?;
    }
    Ok(())
}
