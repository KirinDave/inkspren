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

#[cfg(test)]
mod parser_test;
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
    sources: Vec<String>,
    follow_ups: Vec<String>,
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
            "-i" | "--input" => o.input = Some(value()?),
            "--source" => o.sources.push(value()?),
            "--follow-up" => o.follow_ups.push(value()?),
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
    if o.follow_ups.iter().any(|q| q.is_empty()) {
        return Err("empty follow-up".into());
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

struct Source {
    name: String,
    text: String,
    ids: Vec<u32>,
    hash: u64,
}

impl Source {
    fn load(path: &str, tk: &Tokenizer) -> StateResult<Self> {
        let text = std::fs::read_to_string(path)?;
        let name = Path::new(path)
            .file_name()
            .and_then(|x| x.to_str())
            .ok_or("source path has no UTF-8 file name")?
            .to_owned();
        let doc = ikv::format_file_document(&name, &text);
        Ok(Self {
            name,
            text,
            ids: tk.encode(&doc, false),
            hash: ikv::fnv1a_bytes(doc.as_bytes()),
        })
    }
}

fn read(engine: &mut Native, tk: &Tokenizer, o: &Args) -> StateResult<()> {
    if o.question.is_empty() {
        return Err("read requires --question TEXT".into());
    }
    let sources = o
        .input
        .iter()
        .chain(&o.sources)
        .map(|p| Source::load(p, tk))
        .collect::<StateResult<Vec<_>>>()?;
    if o.raw && sources.is_empty() {
        return Err("--raw-source needs --source FILE".into());
    }
    if o.raw && !o.carts.is_empty() {
        return Err("--raw-source does not mount cartridges".into());
    }
    if o.prompt_lines.is_some() && (sources.len() != 1 || o.carts.len() > 1) {
        return Err("--lines needs one --source and at most one --ikv".into());
    }
    if !o.raw && (o.carts.is_empty() || !o.explicit_import) {
        return Err("explicit --ikv import needs --import-known-cartridge and same weights/guidance/layout provenance".into());
    }
    if !o.raw && !sources.is_empty() && o.carts.len() != sources.len() {
        return Err("use one --source per --ikv, in matching attachment order".into());
    }
    let bounds = o
        .prompt_lines
        .as_ref()
        .map(|spec| {
            resolve_line_range(&sources[0].text, spec)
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
    let system_ids = tk.encode(&sys, true);
    let sys_count = system_ids.len();
    let question = if o.question.contains("<|end_message|>") {
        o.question.clone()
    } else {
        format!("\n{}<|end_message|>", o.question)
    };
    let initial_question_ids = tk.encode(&question, true);
    let cartridges = if o.raw {
        Vec::new()
    } else {
        o.carts
            .iter()
            .map(|path| {
                let opened = Instant::now();
                let cart = MountedIkv::open(path)?;
                Ok((cart, ms(opened)))
            })
            .collect::<StateResult<Vec<_>>>()?
    };
    if bounds.is_none() {
        let lengths = if o.raw {
            sources.iter().map(|s| s.ids.len()).collect::<Vec<_>>()
        } else {
            cartridges
                .iter()
                .map(|(c, _)| c.n_tokens())
                .collect::<Vec<_>>()
        };
        let initial = lengths
            .into_iter()
            .try_fold(sys_count + initial_question_ids.len(), |n, add| {
                n.checked_add(add).ok_or("cartridge context size overflow")
            })?;
        // Size the known first turn while the dense planes are still empty.
        engine.prepare(initial)?;
    }
    let mut raw_source_count = 0;
    engine.prefill(&system_ids)?;
    let mut mounts = Vec::new();
    if o.raw {
        for source in &sources {
            let selection = bounds.as_ref().map_or_else(
                || source.ids.clone(),
                |r| tk.encode(&source.text[r.clone()], false),
            );
            if !selection.is_empty() {
                engine.prefill(&selection)?;
            }
            raw_source_count += selection.len();
        }
    } else {
        for (i, (cart, open_ms)) in cartridges.into_iter().enumerate() {
            if cart.header.model_vocab as usize != engine.vocab() {
                return Err("cartridge vocabulary does not match model".into());
            }
            let original = cart.read_all_tokens()?;
            if let Some(source) = sources.get(i) {
                if cart.header.source_name != source.name
                    || cart.header.content_hash != source.hash
                    || original != source.ids
                {
                    return Err("cartridge miss: framed source edition or canonical token tape changed; use --raw-source".into());
                }
            }
            let (r, lead, tail) = if let Some(r) = &bounds {
                let source = &sources[0];
                let mapped = ikv::map_file_byte_span_in_tokens(
                    &source.ids,
                    tk,
                    &source.name,
                    &source.text,
                    r.start,
                    r.end,
                )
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
            raw_source_count += lead_ids.len() + tail_ids.len();
            mounts.push(json!({"status":if mounted.is_empty(){"raw-boundary-only"}else{"explicit-import"},"source":cart.header.source_name,"content_hash":format!("{:016x}",cart.header.content_hash),
                "frame_tokens":original.len(),"source_token_range":[r.start,r.end],"destination_token_range":[start,start+mounted.len()],"mounted_ids":mounted,
                "source_byte_range":bounds.as_ref().map(|r|[r.start,r.end]),"raw_lead":lead,"raw_tail":tail,"raw_lead_ids":lead_ids,"raw_tail_ids":tail_ids,
                "eof_swa_conv":eof,"prefix_conditioned_source":cart.header.flags & IKV_FLAG_PREFIX_CONDITIONED != 0,
                "pages_read":pages,"payload_bytes_read":bytes,"state_bytes_restored":mounted.len()*ikv::IKV_N_FULL*8*128*4 + if eof { mounted.len().min(SLIDING_ROWS)*ikv::IKV_N_SWA*8*128*4+inkling::gpu::cartridge::CONV_WORDS*4 } else { 0 },"token_table_bytes_read":cart.header.tokens_len,"mount_ms":mount_ms,"open_ms":open_ms}));
        }
    }
    let sources_json = sources.iter().map(|s|json!({"name":s.name,"content_hash":format!("{:016x}",s.hash),"framed_tokens":s.ids.len()})).collect::<Vec<_>>();
    let max = o.max.unwrap_or(256);
    let mut ended = generate(
        engine,
        tk,
        initial_question_ids,
        t,
        max,
        json!({
            "operation":"read","mode":if o.raw {"raw-source"}else{"explicit-import"},"approximate":!o.raw,"mounts":mounts,
            "sources":sources_json,"raw_system_tokens":sys_count,"raw_source_tokens":raw_source_count,"turn":1
        }),
    )?;
    for (i, question) in o.follow_ups.iter().enumerate() {
        if !ended {
            return Err(
                "previous answer did not end naturally; no retained follow-up was run".into(),
            );
        }
        let started = Instant::now();
        let mut q = vec![tk.eos];
        q.extend(tk.encode("<|message_user|><|content_text|>", true));
        q.extend(tk.encode(question, false));
        q.extend(tk.encode("<|end_message|>", true));
        ended = generate(
            engine,
            tk,
            q,
            started,
            max,
            json!({
                "operation":"read","mode":"retained","turn":i+2,"mounts":[],"raw_system_tokens":0,"raw_source_tokens":0,"terminal_ids_replayed":1
            }),
        )?;
    }
    if !o.follow_ups.is_empty() {
        receipt(
            json!({"operation":"task-total","turns":o.follow_ups.len()+1,
        "elapsed_ms":ms(t),"final_position":engine.position(),"final_eos":ended,"profile":"fast","guidance":"hidden"}),
        );
    }
    Ok(())
}

fn generate(
    engine: &mut Native,
    tk: &Tokenizer,
    q: Vec<u32>,
    t: Instant,
    max: usize,
    mut fields: serde_json::Value,
) -> StateResult<bool> {
    let before = engine.position();
    let mut token = engine.prefill(&q)?;
    let prefill_ms = ms(t);
    let dec = Instant::now();
    let mut out = std::io::stdout().lock();
    let mut renderer = Renderer::new(false, false);
    let mut selected = Vec::new();
    let cap = max.min(engine.limit().saturating_sub(engine.position()));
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
    let [full_cache_bytes, sliding_cache_bytes] = engine.cache_bytes();
    let measured = json!({"raw_question_tokens":q.len(),"prefill_ms":prefill_ms,"first_visible_ms":first_visible,
        "decode_ms":ms(dec),"e2e_ms":ms(t),"selected_ids":selected,"eos":eos,"cap":cap,
        "position_before_question":before,"resident_position":engine.position(),
        "allocated_full_kv_bytes":full_cache_bytes,"allocated_sliding_kv_bytes":sliding_cache_bytes,"process_rss_peak_bytes":peak_rss(),
        "profile":"fast","guidance":"hidden"});
    fields
        .as_object_mut()
        .expect("turn fields are an object")
        .extend(
            measured
                .as_object()
                .unwrap()
                .iter()
                .map(|(k, v)| (k.clone(), v.clone())),
        );
    receipt(fields);
    Ok(eos)
}

fn peak_rss() -> Option<u64> {
    std::fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find_map(|l| {
            let kb = l
                .strip_prefix("VmHWM:")?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()?;
            kb.checked_mul(1024)
        })
}

fn receipt(value: serde_json::Value) {
    eprintln!("[ikv-receipt] {value}");
}
fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.
}
