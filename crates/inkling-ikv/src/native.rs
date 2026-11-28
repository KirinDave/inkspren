use crate::ikv::{self, MountedIkv, ReadState, StateResult, IKV_FLAG_PREFIX_CONDITIONED};
use crate::slice::{resolve_line_range, SliceSpec};
use inkling::{
    gpu::cartridge::{Family, Native, Planes, SLIDING_ROWS},
    guidance::Guidance,
    renderer::Renderer,
    tokenizer::Tokenizer,
};
use serde_json::json;
use std::{io::Write, ops::Range, path::Path, time::Instant};

mod verify;

const PREFIX: &str = "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|><|message_user|><|content_text|>";
const SINK: &str = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Reference files:\n";

struct Export<'a> {
    engine: &'a Native,
    origin: usize,
}
impl ReadState for Export<'_> {
    fn full(&self, r: Range<usize>) -> StateResult<(Vec<u16>, Vec<u16>)> {
        self.read(Family::Full, r)
    }
    fn sliding(&self, r: Range<usize>) -> StateResult<(Vec<u16>, Vec<u16>)> {
        self.read(Family::Sliding, r)
    }
    fn conv(&self) -> StateResult<Vec<f32>> {
        self.engine.read_conv()
    }
}
impl Export<'_> {
    fn read(&self, family: Family, r: Range<usize>) -> StateResult<(Vec<u16>, Vec<u16>)> {
        let p = self
            .engine
            .read(family, self.origin + r.start..self.origin + r.end)?;
        Ok((p.keys, p.values))
    }
}

#[derive(Default)]
struct Args {
    model: String,
    input: Option<String>,
    output: Option<String>,
    carts: Vec<String>,
    question: String,
    system: String,
    ctx: Option<usize>,
    max: Option<usize>,
    bits: Option<u32>,
    prompt_lines: Option<SliceSpec>,
    explicit_import: bool,
    raw: bool,
    sink: bool,
    hidden: bool,
}

fn parse(mut args: impl Iterator<Item = String>) -> StateResult<Args> {
    let mut o = Args::default();
    while let Some(arg) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| format!("missing value for {arg}"))
        };
        match arg.as_str() {
            "-m" | "--model" => o.model = value()?,
            "-i" | "--input" | "--source" => o.input = Some(value()?),
            "-o" | "--output" => o.output = Some(value()?),
            "--ikv" => o.carts.push(value()?),
            "-q" | "--question" | "-p" => o.question = value()?,
            "--system" => o.system = value()?,
            "-c" | "--ctx" => o.ctx = Some(value()?.parse()?),
            "-n" => o.max = Some(value()?.parse()?),
            "--kv-bits" => o.bits = Some(value()?.parse()?),
            "--lines" => {
                let s = value()?;
                let (a, b) = s.split_once(':').ok_or("--lines expects FIRST:LAST")?;
                o.prompt_lines = Some(SliceSpec::LineRange {
                    start: a.parse()?,
                    end: Some(b.parse()?),
                });
            }
            "--import-known-cartridge" => o.explicit_import = true,
            "--raw-source" => o.raw = true,
            "--prefix-conditioned" => o.sink = true,
            "--loopcd" => {
                o.hidden = value()? == "hidden";
                if !o.hidden {
                    return Err("native cartridge path requires --loopcd hidden".into());
                }
            }
            _ => return Err(format!("unsupported option {arg}").into()),
        }
    }
    if o.model.is_empty() || !o.hidden {
        return Err("both -m MODEL and --loopcd hidden are required".into());
    }
    Ok(o)
}

pub(crate) fn run(command: &str, args: impl Iterator<Item = String>) -> StateResult<()> {
    let o = parse(args)?;
    let load = Instant::now();
    let mut engine = Native::open(&o.model, o.ctx, Guidance::Hidden)?;
    if engine.guidance() != Guidance::Hidden {
        return Err("native effective guidance is not Hidden".into());
    }
    let slots = engine.slot_map();
    if slots.iter().filter(|&&x| x).count() != ikv::IKV_N_FULL {
        return Err("native slot map is not IKV1 compatible".into());
    }
    let tk = engine.tokenizer();
    eprintln!(
        "[ikv] effective backend=rocm profile=fast guidance=hidden kv=fp16 load_ms={:.3}",
        ms(load)
    );
    match command {
        "pack" => pack(&mut engine, &tk, &o),
        "read" => read(&mut engine, &tk, &o),
        "verify" => verify::run(&mut engine, &tk, &o),
        _ => unreachable!(),
    }
}

fn pack(engine: &mut Native, tk: &Tokenizer, o: &Args) -> StateResult<()> {
    let file = o.input.as_deref().ok_or("pack requires -i INPUT")?;
    let output = Path::new(o.output.as_deref().ok_or("pack requires -o FILE")?);
    let bits = o.bits.unwrap_or(16);
    if !matches!(bits, 3 | 4 | 16) {
        return Err("--kv-bits expects 3, 4 or 16".into());
    }
    let started = Instant::now();
    let (doc, name, files, _) = ikv::collect_input_document(file)?;
    let ids = tk.encode(&doc, false);
    let hash = ikv::fnv1a_bytes(doc.as_bytes());
    if o.sink {
        engine.prefill(&tk.encode(SINK, true))?;
    }
    let origin = engine.position();
    engine.prefill(&ids)?;
    let prefill_ms = ms(started);
    let write = Instant::now();
    // Reopen and compare the exact source snapshot before permitting the atomic final rename.
    let src = Export { engine, origin };
    let h = ikv::write_cartridge_checked(
        output,
        &name,
        hash,
        engine.vocab() as u32,
        &ids,
        ikv::kv_bits_to_format(bits),
        o.sink,
        &src,
        || {
            if ikv::collect_input_document(file)?.0 != doc {
                return Err("source changed while packing; cartridge not published".into());
            }
            Ok(())
        },
    )?;
    receipt(
        json!({"operation":"pack","source":h.source_name,"content_hash":format!("{hash:016x}"),"source_bytes":doc.len(),"source_files":files,"framed_tokens":ids.len(),"conditioning_tokens":origin,
        "artifact_bytes":std::fs::metadata(output)?.len(),"prefill_ms":prefill_ms,"write_ms":ms(write),"compile_ms":ms(started),"wire_format":h.kv_format,"guidance":"hidden","profile":"fast"}),
    );
    Ok(())
}

fn source_input(o: &Args, tk: &Tokenizer) -> StateResult<Option<(String, String, Vec<u32>)>> {
    o.input
        .as_deref()
        .map(|p| {
            let text = std::fs::read_to_string(p)?;
            let name = Path::new(p)
                .file_name()
                .and_then(|x| x.to_str())
                .ok_or("source path has no UTF-8 file name")?
                .to_owned();
            let doc = ikv::format_file_document(&name, &text);
            let ids = tk.encode(&doc, false);
            Ok((name, text, ids))
        })
        .transpose()
}

fn read(engine: &mut Native, tk: &Tokenizer, o: &Args) -> StateResult<()> {
    if o.question.is_empty() {
        return Err("read requires --question TEXT".into());
    }
    let source = source_input(o, tk)?;
    if o.raw && source.is_none() {
        return Err("--raw-source needs --source FILE".into());
    }
    if o.prompt_lines.is_some() && (source.is_none() || o.carts.len() > 1) {
        return Err("--lines needs one --source and at most one --ikv".into());
    }
    if !o.raw && (o.carts.is_empty() || !o.explicit_import) {
        return Err("explicit --ikv import needs --import-known-cartridge and same weights/guidance/layout provenance".into());
    }
    let bounds = o
        .prompt_lines
        .as_ref()
        .map(|spec| {
            let (_, text, _) = source.as_ref().expect("validated source");
            resolve_line_range(text, spec)
                .map(|(_, _, b, e)| b..e)
                .ok_or("empty source range")
        })
        .transpose()?;
    let t = Instant::now();
    let sys = if o.system.contains("<|message_system|>") && o.system.contains("<|message_user|>") {
        o.system.clone()
    } else if o.system.contains("<|message_system|>") {
        format!("{}<|message_user|><|content_text|>", o.system)
    } else if o.system.is_empty() {
        PREFIX.to_owned()
    } else {
        format!(
            "<|message_system|><|content_text|>{}<|end_message|>{PREFIX}",
            o.system
        )
    };
    let mut raw_ids = tk.encode(&sys, true);
    let sys_count = raw_ids.len();
    engine.prefill(&raw_ids)?;
    let mut mounts = Vec::new();
    if o.raw {
        let (_, text, ids) = source.as_ref().expect("validated source");
        let selection = bounds
            .as_ref()
            .map_or_else(|| ids.clone(), |r| tk.encode(&text[r.clone()], false));
        if !selection.is_empty() {
            engine.prefill(&selection)?;
        }
        raw_ids.extend(selection);
    } else {
        for path in &o.carts {
            let open = Instant::now();
            let cart = MountedIkv::open(path)?;
            let open_ms = ms(open);
            if cart.header.model_vocab as usize != engine.vocab() {
                return Err("cartridge vocabulary does not match model".into());
            }
            let original = cart.read_all_tokens()?;
            if let Some((name, text, ids)) = &source {
                let doc = ikv::format_file_document(name, text);
                if o.carts.len() != 1
                    || cart.header.content_hash != ikv::fnv1a_bytes(doc.as_bytes())
                    || original != *ids
                {
                    return Err("cartridge miss: framed source edition or canonical token tape changed; use --raw-source".into());
                }
            }
            let (r, lead, tail) = if let Some(r) = &bounds {
                let (name, text, ids) = source.as_ref().expect("validated source");
                let mapped = ikv::map_file_byte_span_in_tokens(ids, tk, name, text, r.start, r.end)
                    .ok_or("cannot map exact source slice")?;
                (
                    mapped.t_start..mapped.t_end,
                    mapped.lead_text,
                    mapped.trail_text,
                )
            } else {
                (0..cart.n_tokens(), String::new(), String::new())
            };
            let lead_ids = tk.encode(&lead, false);
            let tail_ids = tk.encode(&tail, false);
            if !lead_ids.is_empty() {
                engine.prefill(&lead_ids)?;
            }
            let start = engine.position();
            let mounted = &original[r.clone()];
            let mount = Instant::now();
            let mut bytes = 0;
            let mut pages = 0;
            let eof = !r.is_empty()
                && r.end == cart.n_tokens()
                && cart.swa_tail_len() >= r.len().min(SLIDING_ROWS)
                && (r.start == 0 || r.len() >= SLIDING_ROWS);
            let state = if eof {
                let first = r.len().saturating_sub(SLIDING_ROWS);
                let (keys, values, n) = cart.decode_sliding_range(r.start + first..r.end)?;
                let (c, b) = cart.decode_convolution_tail()?;
                bytes += n + b;
                Some((first, Planes { keys, values }, c))
            } else {
                None
            };
            if !mounted.is_empty() {
                // No position-dependent transform: Inkling K/V has no RoPE.
                engine.mount(mounted, r.start, state, |local| {
                    let (keys, values, p, b) =
                        cart.decode_full_kv_range(r.start + local.start, r.start + local.end)?;
                    pages += p;
                    bytes += b;
                    Ok(Planes { keys, values })
                })?;
            }
            let mount_ms = ms(mount);
            if !tail_ids.is_empty() {
                engine.prefill(&tail_ids)?;
            }
            raw_ids.extend(&lead_ids);
            raw_ids.extend(&tail_ids);
            mounts.push(json!({"status":if mounted.is_empty(){"raw-boundary-only"}else{"explicit-import"},"source":cart.header.source_name,"content_hash":format!("{:016x}",cart.header.content_hash),
                "frame_tokens":original.len(),"source_token_range":[r.start,r.end],"destination_token_range":[start,start+mounted.len()],"mounted_ids":mounted,
                "source_byte_range":bounds.as_ref().map(|r|[r.start,r.end]),"raw_lead":lead,"raw_tail":tail,"raw_lead_ids":lead_ids,"raw_tail_ids":tail_ids,
                "eof_swa_conv":eof,"prefix_conditioned_source":cart.header.flags & IKV_FLAG_PREFIX_CONDITIONED != 0,
                "pages_read":pages,"payload_bytes_read":bytes,"state_bytes_restored":mounted.len()*ikv::IKV_N_FULL*8*128*4 + if eof { mounted.len().min(SLIDING_ROWS)*ikv::IKV_N_SWA*8*128*4+inkling::gpu::cartridge::CONV_WORDS*4 } else { 0 },"token_table_bytes_read":cart.header.tokens_len,"mount_ms":mount_ms,"open_ms":open_ms}));
        }
    }
    let question = if o.question.contains("<|end_message|>") {
        o.question.clone()
    } else {
        format!("\n{}<|end_message|>", o.question)
    };
    let q = tk.encode(&question, true);
    let mut token = engine.prefill(&q)?;
    let prefill_ms = ms(t);
    let dec = Instant::now();
    let mut out = std::io::stdout().lock();
    let mut renderer = Renderer::new(false, false);
    let mut selected = Vec::new();
    let cap = o
        .max
        .unwrap_or(256)
        .min(engine.limit().saturating_sub(engine.position()));
    let mut first_visible = None;
    for i in 0..cap {
        selected.push(token);
        if token == tk.eos {
            break;
        }
        if first_visible.is_none()
            && !renderer.thinking
            && !tk.is_special(token)
            && std::str::from_utf8(&tk.decode_bytes(token)).is_ok_and(|s| !s.trim().is_empty())
        {
            first_visible = Some(ms(t));
        }
        renderer.push(tk, token, &mut out);
        if i + 1 != cap {
            token = engine.advance(token)?;
        }
    }
    renderer.end(&mut out);
    writeln!(out)?;
    let eos = selected.last() == Some(&tk.eos);
    receipt(
        json!({"operation":"read","mode":if o.raw {"raw-source"}else{"explicit-import"},"approximate":!o.raw,"mounts":mounts,
        "raw_system_tokens":sys_count,"raw_source_tokens":raw_ids.len()-sys_count,"raw_question_tokens":q.len(),"prefill_ms":prefill_ms,
        "first_visible_ms":first_visible,"decode_ms":ms(dec),"e2e_ms":ms(t),"selected_ids":selected,"eos":eos,"cap":cap,"profile":"fast","guidance":"hidden"}),
    );
    Ok(())
}

fn receipt(value: serde_json::Value) {
    eprintln!("[ikv-receipt] {value}");
}
fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.
}
