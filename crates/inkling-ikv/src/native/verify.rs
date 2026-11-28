use super::*;
use std::fs::OpenOptions;

pub(super) fn run(engine: &mut Native, tk: &Tokenizer, o: &Args) -> StateResult<()> {
    let source = o
        .sources
        .first()
        .or(o.input.as_ref())
        .ok_or("verify requires --source FILE")?;
    let output = Path::new(o.output.as_deref().ok_or("verify requires -o FILE")?);
    let (doc, name, files, _) = ikv::collect_input_document(source)?;
    let ids = tk.encode(&doc, false);
    if files != 1 || !(2..=128).contains(&ids.len()) || o.question.is_empty() {
        return Err(
            "verify requires a single 2–128-token framed source plus a fixed --question".into(),
        );
    }
    // Reserve this nominated output, never overwrite a prior fixture.
    let _reservation = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)?;
    let result = compare(engine, tk, o, output, &doc, &name, &ids);
    if result.is_err() {
        let _ = std::fs::remove_file(output);
    }
    result
}

fn compare(
    engine: &mut Native,
    tk: &Tokenizer,
    o: &Args,
    output: &Path,
    doc: &str,
    name: &str,
    ids: &[u32],
) -> StateResult<()> {
    let t = Instant::now();
    engine.prefill(ids)?;
    let truth_full = engine.read(Family::Full, 0..ids.len())?;
    let truth_swa = engine.read(Family::Sliding, 0..ids.len())?;
    let truth_conv = engine.read_conv()?;
    let write_started = Instant::now();
    let mut bytes = 0;
    let hash = ikv::fnv1a_bytes(doc.as_bytes());
    ikv::write_cartridge_checked(
        output,
        name,
        hash,
        engine.vocab() as u32,
        ids,
        ikv::KV_FMT_FP16,
        false,
        &Export { engine, origin: 0 },
        || Ok(()),
    )?;
    let write_ms = ms(write_started);
    let query = tk.encode(&o.question, false);
    let first = engine.prefill(&query)?;
    let head = engine.logits()?;
    engine.reset()?;
    let open = Instant::now();
    let cart = MountedIkv::open(output.to_str().ok_or("output path is not UTF-8")?)?;
    let opened = ms(open);
    let restore = Instant::now();
    let tape = cart.read_all_tokens()?;
    if tape != ids {
        return Err("native roundtrip token tape differs".into());
    }
    let (keys, values, n) = cart.decode_sliding_range(0..ids.len())?;
    let (conv, c) = cart.decode_convolution_tail()?;
    bytes += n + c;
    engine.mount(&tape, 0, Some((0, Planes { keys, values }, conv)), |r| {
        let (keys, values, _, p) = cart.decode_full_kv_range(r.start, r.end)?;
        bytes += p;
        Ok(Planes { keys, values })
    })?;
    let restore_ms = ms(restore);
    exact_planes(&truth_full, engine.read(Family::Full, 0..ids.len())?)?;
    exact_planes(&truth_swa, engine.read(Family::Sliding, 0..ids.len())?)?;
    exact_float(&truth_conv, &engine.read_conv()?, "conv state")?;
    let actual_first = engine.prefill(&query)?;
    exact_float(&head, &engine.logits()?, "query head")?;
    if actual_first != first {
        return Err("native roundtrip selected ID differs".into());
    }
    receipt(
        json!({"operation":"verify", "source_hash":format!("{hash:016x}"), "ids":ids, "query_ids":query, "first_id":first,
        "full_fp16_words":truth_full.keys.len()+truth_full.values.len(), "swa_fp16_words":truth_swa.keys.len()+truth_swa.values.len(),
        "conv_fp32_words":truth_conv.len(),"query_logits":head.len(),"payload_bytes_read":bytes,
        "write_ms":write_ms,"open_ms":opened,"restore_ms":restore_ms,"e2e_ms":ms(t),"guidance":"hidden","profile":"fast"}),
    );
    Ok(())
}

fn exact_planes(expected: &Planes, actual: Planes) -> StateResult<()> {
    if actual.keys != expected.keys || actual.values != expected.values {
        return Err("native roundtrip KV words differ".into());
    }
    Ok(())
}

fn exact_float(expected: &[f32], actual: &[f32], name: &str) -> StateResult<()> {
    if expected.len() != actual.len() {
        return Err(format!("native {name} extent differs").into());
    }
    if let Some(i) = expected
        .iter()
        .zip(actual)
        .position(|(&a, &b)| !a.is_finite() || a.to_bits() != b.to_bits())
    {
        return Err(format!(
            "native {name} first nonfinite/different word {i}: {:08x} != {:08x}",
            expected[i].to_bits(),
            actual[i].to_bits()
        )
        .into());
    }
    Ok(())
}
