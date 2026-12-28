use eyre::{bail, eyre, WrapErr};
use inkspren_core::ikv::slice::{resolve_line_range, SliceSpec};
use inkspren_core::ikv::{self, MountedIkv, ReadState, StateResult, IKV_FLAG_PREFIX_CONDITIONED};
use inkspren_core::{
    guidance::Guidance, renderer::Renderer, tokenizer::Tokenizer, DrafterChoice, IkvError,
};
use inkspren_gpu::cartridge::{Family, Native, Planes, CONV_WORDS, SLIDING_ROWS};
use jane_eyre::Result as CliResult;
use serde_json::json;
use std::{io::Write, ops::Range, path::Path, time::Instant};

mod verify;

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
        Ok(self.engine.read_conv()?)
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

use super::{CartridgeSettings, PackArgs, PackDirArgs, ReadArgs, VerifyArgs};

pub(super) fn parse_lines(value: &str) -> CliResult<SliceSpec> {
    let (start, end) = value
        .split_once(':')
        .ok_or_else(|| eyre!("--lines expects FIRST:LAST"))?;
    let start = start.parse()?;
    let end = end.parse()?;
    if start == 0 || start > end {
        bail!("--lines needs 1 <= FIRST <= LAST");
    }
    Ok(SliceSpec::LineRange {
        start,
        end: Some(end),
    })
}

fn with_engine(
    settings: &CartridgeSettings,
    drafter: DrafterChoice,
    kv8_auto_sparse: bool,
    action: impl FnOnce(&mut Native, &Tokenizer) -> CliResult<()>,
) -> CliResult<()> {
    let load = Instant::now();
    let (model, registered_iq3) =
        crate::cli::resolve_model_path(settings.model.as_deref().unwrap_or("auto"))?;
    let mut engine = Native::open_with_mode(
        &model,
        registered_iq3,
        settings.ctx,
        Guidance::Hidden,
        drafter,
        kv8_auto_sparse,
    )
    .map_err(crate::cli::enrich_gpu_error)?;
    if engine.guidance() != Guidance::Hidden {
        bail!("native effective guidance is not Hidden");
    }
    let slots = engine.slot_map();
    if slots.iter().filter(|&&x| x).count() != ikv::IKV_N_FULL {
        bail!("native slot map is not IKV1 compatible");
    }
    let tk = engine.tokenizer();
    eprintln!(
        "[ikv] effective backend=rocm profile=fast guidance=hidden kv={} load_ms={:.3}",
        engine.kv_mode_label(),
        ms(load)
    );
    action(&mut engine, &tk)
}

pub(super) fn pack_command(args: PackArgs, settings: CartridgeSettings) -> CliResult<()> {
    // Checked before the model loads.
    if args.plain && !Path::new(&args.input).is_file() {
        bail!("--plain packs one file, and `{}` is not a file", args.input);
    }
    let kv8_auto_sparse = args.kv_bits.unwrap_or(16) != 16;
    with_engine(&settings, DrafterChoice::Off, kv8_auto_sparse, |engine, tk| {
        pack(engine, tk, &args)
    })
}

pub(super) fn pack_dir_command(args: PackDirArgs, settings: CartridgeSettings) -> CliResult<()> {
    let kv8_auto_sparse = args.kv_bits.unwrap_or(4) != 16;
    with_engine(&settings, DrafterChoice::Off, kv8_auto_sparse, |engine, tk| {
        pack_dir(engine, tk, &args)
    })
}

pub(super) fn read_command(args: ReadArgs, settings: CartridgeSettings) -> CliResult<()> {
    let question = settings.question()?;
    if question.is_empty() {
        bail!("read requires a nonempty prompt");
    }
    let lines = args.lines.as_deref().map(parse_lines).transpose()?;
    let drafter = settings.drafter.unwrap_or(DrafterChoice::Auto);
    // Use KV8 + auto-sparse KV4 whenever reading lossy cartridges or raw long sources
    // so >100K-token cartridges mount and run cleanly on 16 GiB GPUs.
    let kv8_auto_sparse = if args.raw_source {
        true
    } else {
        args.ikv.iter().any(|p| {
            MountedIkv::open(p)
                .map(|c| c.header.kv_format != ikv::kv_bits_to_format(16))
                .unwrap_or(false)
        })
    };
    with_engine(&settings, drafter, kv8_auto_sparse, |engine, tk| {
        engine
            .enable_loop_escape()
            .map_err(crate::cli::enrich_gpu_error)?;
        read(
            engine,
            tk,
            &args,
            &question,
            settings.system.as_deref().unwrap_or_default(),
            settings.effort.as_deref().unwrap_or("medium"),
            settings.temp.unwrap_or(1.0),
            settings.top_p.unwrap_or(0.95),
            lines,
            settings.max_tokens,
            kv8_auto_sparse,
        )
    })
}

pub(super) fn verify_command(args: VerifyArgs, settings: CartridgeSettings) -> CliResult<()> {
    let question = settings.question()?;
    with_engine(&settings, DrafterChoice::Off, false, |engine, tk| {
        verify::run(engine, tk, &args, &question)
    })
}

fn pack(engine: &mut Native, tk: &Tokenizer, o: &PackArgs) -> CliResult<()> {
    let file = &o.input;
    let output = Path::new(&o.output);
    let bits = o.kv_bits.unwrap_or(16);
    let started = Instant::now();
    // A plain cartridge is the prefill of the file's own text from position 0. The framed one
    // is made for a place inside a chat prompt: a frame line, behind a prefix that is left out.
    let (framed, name, files, _) = ikv::collect_input_document(file).map_err(crate::cli::enrich_core_error)?;
    let doc = if o.plain { std::fs::read_to_string(file)? } else { framed };
    let ids = tk.encode(&doc, false);
    let hash = ikv::fnv1a_bytes(doc.as_bytes());
    if !o.plain {
        engine
            .prefill(&ikv::canonical_file_prefix(tk))
            .map_err(crate::cli::enrich_gpu_error)?;
    }
    let origin = engine.position();
    engine.prefill(&ids).map_err(crate::cli::enrich_gpu_error)?;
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
        !o.plain,
        &src,
        || {
            let now = if o.plain {
                std::fs::read_to_string(file).map_err(|_| IkvError::SourceChanged)?
            } else {
                ikv::collect_input_document(file)?.0
            };
            if now != doc {
                return Err(IkvError::SourceChanged.into());
            }
            Ok(())
        },
    )
    .map_err(crate::cli::enrich_core_error)?;
    receipt(
        json!({"operation":"pack","source":h.source_name,"content_hash":format!("{hash:016x}"),"source_bytes":doc.len(),"source_files":files,"framed_tokens":ids.len(),"conditioning_tokens":origin,
        "artifact_bytes":std::fs::metadata(output)?.len(),"prefill_ms":prefill_ms,"write_ms":ms(write),"compile_ms":ms(started),"wire_format":h.kv_format,"guidance":"hidden","profile":"fast"}),
    );
    Ok(())
}

const PACK_DIR_SKIP_DIRS: &[&str] = &[
    ".git",
    ".hg",
    ".svn",
    "target",
    "node_modules",
    "dist",
    "build",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    "venv",
    ".venv",
    ".tox",
    ".shadow-ikv",
];

fn walk_text_files(root: &Path, dir: &Path, out: &mut Vec<std::path::PathBuf>) -> CliResult<()> {
    if dir.is_file() {
        out.push(dir.to_path_buf());
        return Ok(());
    }
    let mut entries: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
        .wrap_err_with(|| format!("failed to read directory `{}`", dir.display()))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .collect();
    entries.sort();
    for path in entries {
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if path.is_dir() {
            if PACK_DIR_SKIP_DIRS.contains(&name) {
                continue;
            }
            walk_text_files(root, &path, out)?;
        } else if path.is_file() {
            out.push(path);
        }
    }
    Ok(())
}

fn pack_dir(engine: &mut Native, tk: &Tokenizer, o: &PackDirArgs) -> CliResult<()> {
    let in_root = Path::new(&o.input);
    let out_dir = Path::new(&o.output);
    std::fs::create_dir_all(out_dir)
        .wrap_err_with(|| format!("failed to create output directory `{}`", out_dir.display()))?;
    let bits = o.kv_bits.unwrap_or(4);
    let wire_fmt = ikv::kv_bits_to_format(bits);
    let sink_prefix = ikv::canonical_file_prefix(tk);
    let mut files = Vec::new();
    walk_text_files(in_root, in_root, &mut files)?;

    let started = Instant::now();
    let mut packed = 0usize;
    let mut skipped_existing = 0usize;
    let mut skipped_filter = 0usize;
    let mut total_tokens = 0usize;
    let mut total_bytes = 0u64;

    for path in &files {
        let Ok(meta) = std::fs::metadata(path) else {
            skipped_filter += 1;
            continue;
        };
        if (meta.len() as usize) < o.min_bytes {
            skipped_filter += 1;
            continue;
        }
        let Ok(raw_bytes) = std::fs::read(path) else {
            skipped_filter += 1;
            continue;
        };
        if raw_bytes.contains(&0) {
            skipped_filter += 1;
            continue;
        }
        let Ok(text) = String::from_utf8(raw_bytes) else {
            skipped_filter += 1;
            continue;
        };
        let rel = path
            .strip_prefix(in_root)
            .unwrap_or(path)
            .to_string_lossy()
            .replace('\\', "/");
        let doc = if o.framed {
            ikv::format_file_document(&rel, &text)
        } else {
            text
        };
        let ids = tk.encode(&doc, false);
        if ids.is_empty() || ids.len() > o.max_file_tokens {
            skipped_filter += 1;
            continue;
        }
        let hash = ikv::fnv1a_bytes(doc.as_bytes());
        let out_path = out_dir.join(format!("{hash:016x}.ikv"));
        if out_path.exists() {
            skipped_existing += 1;
            continue;
        }

        engine.reset().map_err(crate::cli::enrich_gpu_error)?;
        engine
            .prefill(&sink_prefix)
            .map_err(crate::cli::enrich_gpu_error)?;
        let origin = engine.position();
        engine.prefill(&ids).map_err(crate::cli::enrich_gpu_error)?;
        let src = Export { engine, origin };
        let _h = ikv::write_cartridge_checked(
            &out_path,
            &rel,
            hash,
            engine.vocab() as u32,
            &ids,
            wire_fmt,
            true,
            &src,
            || Ok(()),
        )
        .map_err(crate::cli::enrich_core_error)?;
        let sz = std::fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
        packed += 1;
        total_tokens += ids.len();
        total_bytes += sz;
        if packed % 25 == 0 {
            eprintln!(
                "[ikv-pack-dir] packed={packed} skipped_existing={skipped_existing} skipped_filter={skipped_filter} total_tokens={total_tokens} elapsed_s={:.1}",
                started.elapsed().as_secs_f64()
            );
        }
    }
    receipt(json!({
        "operation": "pack-dir",
        "input": o.input,
        "output": o.output,
        "kv_bits": bits,
        "framed": o.framed,
        "scanned": files.len(),
        "packed": packed,
        "skipped_existing": skipped_existing,
        "skipped_filter": skipped_filter,
        "total_tokens": total_tokens,
        "artifact_bytes": total_bytes,
        "elapsed_ms": ms(started),
    }));
    Ok(())
}

struct Source {
    name: String,
    text: String,
    ids: Vec<u32>,
    hash: u64,
}

impl Source {
    fn load(path: &str, tk: &Tokenizer) -> CliResult<Self> {
        let text = std::fs::read_to_string(path)
            .wrap_err_with(|| format!("failed to read source file `{path}`"))?;
        let name = Path::new(path)
            .file_name()
            .and_then(|x| x.to_str())
            .ok_or_else(|| eyre!("source path `{path}` has no UTF-8 file name"))?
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

fn read(
    engine: &mut Native,
    tk: &Tokenizer,
    o: &ReadArgs,
    question: &str,
    system: &str,
    effort: &str,
    temp: f32,
    top_p: f32,
    lines: Option<SliceSpec>,
    max_tokens: Option<usize>,
    kv8_auto_sparse: bool,
) -> CliResult<()> {
    let sources = o
        .source
        .iter()
        .map(|path| Source::load(path, tk))
        .collect::<CliResult<Vec<_>>>()?;
    let bounds = lines
        .as_ref()
        .map(|spec| {
            resolve_line_range(&sources[0].text, spec)
                .map(|(_, _, b, e)| b..e)
                .ok_or_else(|| eyre!("empty source range"))
        })
        .transpose()?;
    let t = Instant::now();
    let effort_val = inkspren_core::effort_str(effort);
    let prefix = format!(
        "<|message_system|><|content_text|>Thinking effort level: {effort_val}<|end_message|><|message_user|><|content_text|>"
    );
    let sys = if system.contains("<|message_system|>") && system.contains("<|message_user|>") {
        system.to_owned()
    } else if system.contains("<|message_system|>") {
        format!("{}<|message_user|><|content_text|>", system)
    } else if system.is_empty() {
        prefix
    } else {
        format!(
            "<|message_system|><|content_text|>{}<|end_message|>{prefix}",
            system
        )
    };
    let system_ids = tk.encode(&sys, true);
    let sys_count = system_ids.len();
    let question = if question.contains("<|end_message|>") {
        question.to_owned()
    } else {
        format!("\n{}<|end_message|>", question)
    };
    let initial_question_ids = tk.encode(&question, true);
    let cartridges = if o.raw_source {
        Vec::new()
    } else {
        o.ikv
            .iter()
            .map(|path| {
                let opened = Instant::now();
                let cart = MountedIkv::open(path).map_err(crate::cli::enrich_core_error)?;
                Ok((cart, ms(opened)))
            })
            .collect::<CliResult<Vec<_>>>()?
    };
    if bounds.is_none() {
        let lengths = if o.raw_source {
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
                n.checked_add(add)
                    .ok_or_else(|| eyre!("cartridge context size overflow"))
            })?;
        // Size the known first turn while the dense planes are still empty.
        engine.prepare(initial).map_err(crate::cli::enrich_gpu_error)?;
    }
    let mut raw_source_count = 0;
    engine
        .prefill(&system_ids)
        .map_err(crate::cli::enrich_gpu_error)?;
    let mut mounts = Vec::new();
    if o.raw_source {
        for source in &sources {
            let selection = bounds.as_ref().map_or_else(
                || source.ids.clone(),
                |r| tk.encode(&source.text[r.clone()], false),
            );
            if !selection.is_empty() {
                engine
                    .prefill(&selection)
                    .map_err(crate::cli::enrich_gpu_error)?;
            }
            raw_source_count += selection.len();
        }
    } else {
        for (i, (cart, open_ms)) in cartridges.into_iter().enumerate() {
            if cart.header.model_vocab as usize != engine.vocab() {
                return Err(crate::cli::enrich_core_error(
                    IkvError::VocabMismatch {
                        cartridge: cart.header.model_vocab,
                        model: engine.vocab(),
                    }
                    .into(),
                ));
            }
            let original = cart
                .read_all_tokens()
                .map_err(crate::cli::enrich_core_error)?;
            if let Some(source) = sources.get(i) {
                if cart.header.source_name != source.name
                    || cart.header.content_hash != source.hash
                    || original != source.ids
                {
                    return Err(crate::cli::enrich_core_error(
                        IkvError::ProvenanceMismatch.into(),
                    ));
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
                .ok_or_else(|| eyre!("cannot map exact source slice"))?;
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
                engine
                    .prefill(&lead_ids)
                    .map_err(crate::cli::enrich_gpu_error)?;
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
                let (keys, values, n) = cart
                    .decode_sliding_range(r.start + first..r.end)
                    .map_err(crate::cli::enrich_core_error)?;
                let (c, b) = cart
                    .decode_convolution_tail()
                    .map_err(crate::cli::enrich_core_error)?;
                bytes += n + b;
                Some((first, Planes { keys, values }, c))
            } else {
                None
            };
            if !mounted.is_empty() {
                // No position-dependent transform: Inkling K/V has no RoPE.
                if kv8_auto_sparse {
                    engine
                        .splice_cartridge(&cart, mounted, r.clone(), eof)
                        .map_err(crate::cli::enrich_gpu_error)?;
                } else {
                    engine
                        .mount(mounted, r.start, state, |local| {
                            let (keys, values, p, b) = cart
                                .decode_full_kv_range(r.start + local.start, r.start + local.end)?;
                            pages += p;
                            bytes += b;
                            Ok(Planes { keys, values })
                        })
                        .map_err(crate::cli::enrich_gpu_error)?;
                }
            }
            let mount_ms = ms(mount);
            if !tail_ids.is_empty() {
                engine
                    .prefill(&tail_ids)
                    .map_err(crate::cli::enrich_gpu_error)?;
            }
            raw_source_count += lead_ids.len() + tail_ids.len();
            mounts.push(json!({"status":if mounted.is_empty(){"raw-boundary-only"}else{"explicit-import"},"source":cart.header.source_name,"content_hash":format!("{:016x}",cart.header.content_hash),
                "frame_tokens":original.len(),"source_token_range":[r.start,r.end],"destination_token_range":[start,start+mounted.len()],"mounted_tokens":mounted.len(),
                "source_byte_range":bounds.as_ref().map(|r|[r.start,r.end]),"raw_lead":lead,"raw_tail":tail,"raw_lead_tokens":lead_ids.len(),"raw_tail_tokens":tail_ids.len(),
                "eof_swa_conv":eof,"prefix_conditioned_source":cart.header.flags & IKV_FLAG_PREFIX_CONDITIONED != 0,
                "pages_read":pages,"payload_bytes_read":bytes,"state_bytes_restored":mounted.len()*ikv::IKV_N_FULL*8*128*4 + if eof { mounted.len().min(SLIDING_ROWS)*ikv::IKV_N_SWA*8*128*4+CONV_WORDS*4 } else { 0 },"token_table_bytes_read":cart.header.tokens_len,"mount_ms":mount_ms,"open_ms":open_ms}));
        }
    }
    let sources_json = sources.iter().map(|s|json!({"name":s.name,"content_hash":format!("{:016x}",s.hash),"framed_tokens":s.ids.len()})).collect::<Vec<_>>();
    let max = max_tokens.unwrap_or(usize::MAX);
    let mut ended = generate(
        engine,
        tk,
        initial_question_ids,
        t,
        max,
        temp,
        top_p,
        json!({
            "operation":"read","mode":if o.raw_source {"raw-source"}else{"explicit-import"},"approximate":!o.raw_source,"mounts":mounts,
            "sources":sources_json,"raw_system_tokens":sys_count,"raw_source_tokens":raw_source_count,"turn":1
        }),
    )?;
    for (i, question) in o.follow_up.iter().enumerate() {
        if !ended {
            bail!("previous answer did not end naturally; no retained follow-up was run");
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
            temp,
            top_p,
            json!({
                "operation":"read","mode":"retained","turn":i+2,"mounts":[],"raw_system_tokens":0,"raw_source_tokens":0,"terminal_ids_replayed":1
            }),
        )?;
    }
    if !o.follow_up.is_empty() {
        receipt(json!({"operation":"task-total","turns":o.follow_up.len()+1,
        "elapsed_ms":ms(t),"final_position":engine.position(),"final_eos":ended,"profile":"fast","guidance":"hidden"}));
    }
    Ok(())
}

fn generate(
    engine: &mut Native,
    tk: &Tokenizer,
    q: Vec<u32>,
    t: Instant,
    max: usize,
    temp: f32,
    top_p: f32,
    mut fields: serde_json::Value,
) -> CliResult<bool> {
    let before = engine.position();
    let token = engine.prefill(&q).map_err(crate::cli::enrich_gpu_error)?;
    let prefill_ms = ms(t);
    let dec = Instant::now();
    let mut out = std::io::stdout().lock();
    let mut renderer = Renderer::new(true, false);
    let mut selected = Vec::new();
    let cap = max.min(engine.limit().saturating_sub(engine.position()));
    let mut first_visible = None;
    let seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    let eos = engine
        .generate_sampled(token, cap, tk.eos, temp, 64, top_p, seed, |tok| {
            selected.push(tok);
            if first_visible.is_none()
                && !renderer.thinking
                && !tk.is_special(tok)
                && std::str::from_utf8(&tk.decode_bytes(tok))
                    .is_ok_and(|s| !s.trim().is_empty())
            {
                first_visible = Some(ms(t));
            }
            renderer.push(tk, tok, &mut out);
        })
        .map_err(crate::cli::enrich_gpu_error)?;
    if eos {
        selected.push(tk.eos);
    }
    renderer.end(&mut out);
    writeln!(out)?;
    let [full_cache_bytes, sliding_cache_bytes] = engine.cache_bytes();
    let measured = json!({"raw_question_tokens":q.len(),"prefill_ms":prefill_ms,"first_visible_ms":first_visible,
        "decode_ms":ms(dec),"e2e_ms":ms(t),"selected_tokens":selected.len(),"eos":eos,"cap":cap,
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
