use super::*;
use std::fs::OpenOptions;

pub(super) fn run(
    engine: &mut Native,
    tk: &Tokenizer,
    args: &VerifyArgs,
    question: &str,
) -> CliResult<()> {
    let source = &args.input;
    let output = Path::new(&args.output);
    let (doc, name, files, _) =
        ikv::collect_input_document(source).map_err(crate::cli::enrich_core_error)?;
    let ids = tk.encode(&doc, false);
    if files != 1 || !(2..=128).contains(&ids.len()) || question.is_empty() {
        bail!("verify requires a single 2–128-token framed source plus a fixed --prompt");
    }
    // Reserve this nominated output, never overwrite a prior fixture.
    let _reservation = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)?;
    let result = compare(engine, tk, question, output, &doc, &name, &ids);
    if result.is_err() {
        let _ = std::fs::remove_file(output);
    }
    result
}

fn compare(
    engine: &mut Native,
    tk: &Tokenizer,
    question: &str,
    output: &Path,
    doc: &str,
    name: &str,
    ids: &[u32],
) -> CliResult<()> {
    let t = Instant::now();
    engine.prefill(ids).map_err(crate::cli::enrich_gpu_error)?;
    let truth_full = engine
        .read(Family::Full, 0..ids.len())
        .map_err(crate::cli::enrich_gpu_error)?;
    let truth_swa = engine
        .read(Family::Sliding, 0..ids.len())
        .map_err(crate::cli::enrich_gpu_error)?;
    let truth_conv = engine.read_conv().map_err(crate::cli::enrich_gpu_error)?;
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
    )
    .map_err(crate::cli::enrich_core_error)?;
    let write_ms = ms(write_started);
    let query = tk.encode(question, false);
    let first = engine.prefill(&query).map_err(crate::cli::enrich_gpu_error)?;
    let head = engine.logits().map_err(crate::cli::enrich_gpu_error)?;
    engine.reset().map_err(crate::cli::enrich_gpu_error)?;
    let open = Instant::now();
    let cart = MountedIkv::open(
        output
            .to_str()
            .ok_or_else(|| eyre!("output path is not UTF-8"))?,
    )
    .map_err(crate::cli::enrich_core_error)?;
    let opened = ms(open);
    let restore = Instant::now();
    let tape = cart
        .read_all_tokens()
        .map_err(crate::cli::enrich_core_error)?;
    if tape != ids {
        bail!("native roundtrip token tape differs");
    }
    let (keys, values, n) = cart
        .decode_sliding_range(0..ids.len())
        .map_err(crate::cli::enrich_core_error)?;
    let (conv, c) = cart
        .decode_convolution_tail()
        .map_err(crate::cli::enrich_core_error)?;
    bytes += n + c;
    engine
        .mount(&tape, 0, Some((0, Planes { keys, values }, conv)), |r| {
            let (keys, values, _, p) = cart.decode_full_kv_range(r.start, r.end)?;
            bytes += p;
            Ok(Planes { keys, values })
        })
        .map_err(crate::cli::enrich_gpu_error)?;
    let restore_ms = ms(restore);
    exact_planes(
        &truth_full,
        engine
            .read(Family::Full, 0..ids.len())
            .map_err(crate::cli::enrich_gpu_error)?,
    )?;
    exact_planes(
        &truth_swa,
        engine
            .read(Family::Sliding, 0..ids.len())
            .map_err(crate::cli::enrich_gpu_error)?,
    )?;
    exact_float(
        &truth_conv,
        &engine.read_conv().map_err(crate::cli::enrich_gpu_error)?,
        "conv state",
    )?;
    let actual_first = engine.prefill(&query).map_err(crate::cli::enrich_gpu_error)?;
    exact_float(
        &head,
        &engine.logits().map_err(crate::cli::enrich_gpu_error)?,
        "query head",
    )?;
    if actual_first != first {
        bail!("native roundtrip selected ID differs");
    }
    receipt(
        json!({"operation":"verify", "source_hash":format!("{hash:016x}"), "ids":ids, "query_ids":query, "first_id":first,
        "full_fp16_words":truth_full.keys.len()+truth_full.values.len(), "swa_fp16_words":truth_swa.keys.len()+truth_swa.values.len(),
        "conv_fp32_words":truth_conv.len(),"query_logits":head.len(),"payload_bytes_read":bytes,
        "write_ms":write_ms,"open_ms":opened,"restore_ms":restore_ms,"e2e_ms":ms(t),"guidance":"hidden","profile":"fast"}),
    );
    Ok(())
}

fn exact_planes(expected: &Planes, actual: Planes) -> CliResult<()> {
    if actual.keys != expected.keys || actual.values != expected.values {
        bail!("native roundtrip KV words differ");
    }
    Ok(())
}

fn exact_float(expected: &[f32], actual: &[f32], name: &str) -> CliResult<()> {
    if expected.len() != actual.len() {
        bail!("native {name} extent differs");
    }
    if let Some(i) = expected
        .iter()
        .zip(actual)
        .position(|(&a, &b)| !a.is_finite() || a.to_bits() != b.to_bits())
    {
        bail!(
            "native {name} first nonfinite/different word {i}: {:08x} != {:08x}",
            expected[i].to_bits(),
            actual[i].to_bits()
        );
    }
    Ok(())
}
