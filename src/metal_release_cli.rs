//! Apple-only command front end for the pinned upstream release.

use std::collections::VecDeque;
use std::ops::Deref;
use std::sync::atomic::Ordering;

use inkspren::batch::{self, BatchEngine, SampleCfg};
use inkspren::engine::{self, Engine};
use inkspren::multistream::{MsAdapter, MsEngine, MsSamplerCfg, CH_AGENT_IN, CH_USER_IN};
use inkspren::{kv256k, kv_probe, kv_share, offload, persona, webui};

use crate::{effort_str, first_turn, softcap, Opts, Result, Tokenizer};
use inkspren::renderer::Renderer;

pub(super) struct Options {
    batch: String,
    prompts_file: String,
    shared: bool,
    independent: bool,
    max_mem: Option<f64>,
    adapter: String,
    port: u16,
    ticks: usize,
    max_kv: usize,
    silence_penalty: f32,
    interrupt: String,
    interrupt_at: u32,
    peer_kv: String,
    pub(super) temp_set: bool,
    eris: String,
    ziz: String,
    webui: String,
    contexts: String,
    policy: String,
    subtest: String,
    kv_bits: u32,
    topk_pages: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            batch: "64".into(),
            prompts_file: String::new(),
            shared: false,
            independent: false,
            max_mem: None,
            adapter: String::new(),
            port: 8765,
            ticks: 96,
            max_kv: 4096,
            silence_penalty: 0.0,
            interrupt: String::new(),
            interrupt_at: 14,
            peer_kv: String::new(),
            temp_set: false,
            eris: String::new(),
            ziz: String::new(),
            webui: String::new(),
            contexts: String::new(),
            policy: "sweep".into(),
            subtest: "all".into(),
            kv_bits: 4,
            topk_pages: 64,
        }
    }
}

impl Options {
    /// The release options as the typed startup layers leave them: only an explicit temperature
    /// is recorded, since the release modes read everything else from `Opts`.
    pub(super) fn from_startup(temp_set: bool) -> Self {
        Self {
            temp_set,
            ..Default::default()
        }
    }

    pub(super) fn parse(&mut self, flag: &str, mut value: impl FnMut() -> String) -> Result<bool> {
        match flag {
            "-a" | "--adapter" => self.adapter = value(),
            "--eris" => self.eris = value(),
            "--ziz" => self.ziz = value(),
            "--webui" => self.webui = value(),
            "--contexts" => self.contexts = value(),
            "--policy" => self.policy = value(),
            "--subtest" => self.subtest = value(),
            "--kv-bits" => self.kv_bits = value().parse()?,
            "--topk-pages" => self.topk_pages = value().parse()?,
            "--port" => self.port = value().parse()?,
            "--ticks" => self.ticks = value().parse()?,
            "--max-kv" => self.max_kv = value().parse()?,
            "--silence-penalty" => self.silence_penalty = value().parse()?,
            "--interrupt" => self.interrupt = value(),
            "--interrupt-at" => self.interrupt_at = value().parse()?,
            "--peer-kv" => self.peer_kv = value(),
            "--prompts" => self.prompts_file = value(),
            "-b" | "--batch" => self.batch = value(),
            "--shared" => self.shared = true,
            "--independent" => self.independent = true,
            "--max-mem" => self.max_mem = Some(value().parse()?),
            _ => return Ok(false),
        }
        Ok(true)
    }
}

struct Invocation<'a> {
    common: &'a Opts,
    release: &'a Options,
    ctx: usize,
}

impl Deref for Invocation<'_> {
    type Target = Opts;
    fn deref(&self) -> &Opts {
        self.common
    }
}

pub(super) fn supports(command: &str) -> bool {
    matches!(
        command,
        "kbatch"
            | "multistream"
            | "serve"
            | "persona-serve"
            | "persona-check"
            | "batch"
            | "bench-batch"
            | "check-batch"
            | "prof-batch"
            | "bench-offload"
            | "kv-probe"
            | "bench-moe-opt"
            | "bench-256k"
            | "needle-10m"
            | "kv-share-probe"
    )
}

pub(super) fn print_usage(command: &str) {
    if supports(command) || matches!(command, "help" | "--help" | "-h") {
        println!("\nApple Metal release modes (see docs/metal-upstream.md):\n  multistream, serve, persona-serve, persona-check\n  batch, bench-batch, check-batch, prof-batch, kbatch\n  bench-offload, bench-moe-opt, bench-256k, needle-10m, kv-probe, kv-share-probe\n  -a, --adapter PATH is required for multistream and serve; both WebUIs bind loopback.");
    }
}

pub(super) fn command(command: &str, common: &Opts) -> Result<()> {
    let release = common
        .release
        .as_ref()
        .expect("selected Metal release command");
    match command {
        "multistream" | "serve" if release.adapter.is_empty() => {
            return Err("--adapter PATH is required".into())
        }
        "persona-check" | "persona-serve" if release.eris.is_empty() || release.ziz.is_empty() => {
            return Err("--eris PATH and --ziz PATH are required".into())
        }
        "persona-serve" if release.webui.is_empty() || release.contexts.is_empty() => {
            return Err("--webui PATH and --contexts PATH are required".into())
        }
        _ => {}
    }
    let o = Invocation {
        common,
        release,
        ctx: common
            .ctx
            .unwrap_or(16384)
            .checked_next_multiple_of(64)
            .ok_or("Metal release context overflows")?,
    };
    engine::KV8.store(common.kv8, Ordering::Relaxed);
    engine::KV_DISK.store(common.kv_disk, Ordering::Relaxed);
    match command {
        "kbatch" => Engine::load(&o.model, 4096).kbench_batch_probe(),
        "multistream" => run_multistream(&o),
        "serve" => run_serve(&o),
        "persona-serve" => persona::run_persona_serve(
            &o.model,
            &o.release.eris,
            &o.release.ziz,
            &o.release.webui,
            &o.release.contexts,
            o.release.port,
            o.ctx,
        ),
        "persona-check" => {
            persona::run_persona_check(&o.model, &o.release.eris, &o.release.ziz, o.ctx)
        }
        "batch" => run_batch(&o),
        "bench-batch" => bench_batch(&o),
        "check-batch" => check_batch(&o),
        "prof-batch" => prof_batch(&o),
        "bench-offload" => {
            let eng = Engine::load(&o.model, o.ctx);
            offload::run_bench_offload(&eng, &o.release.policy, o.release.max_mem);
        }
        "kv-probe" => {
            let eng = Engine::load(&o.model, o.ctx);
            let tk = Tokenizer::load(&eng.g);
            let d = if o.n_set { o.n } else { 24 };
            kv_probe::run_kv_probe(&eng, &tk, &o.prompt, d, &o.release.subtest);
        }
        "bench-moe-opt" => {
            let eng = Engine::load(&o.model, o.ctx);
            let batches: Vec<usize> = o
                .release
                .batch
                .split(',')
                .map(|s| s.trim().parse().expect("batch"))
                .collect();
            kv256k::run_bench_moe_opt(&eng, &batches, o.release.max_mem);
        }
        "bench-256k" => {
            let ctx = o.ctx.max(262144);
            let eng = Engine::load(&o.model, ctx);
            let tk = Tokenizer::load(&eng.g);
            let n_inst: usize = o
                .release
                .batch
                .split(',')
                .next()
                .unwrap()
                .parse()
                .unwrap_or(64);
            kv256k::run_bench_256k(
                &eng,
                &tk,
                n_inst,
                ctx,
                o.release.topk_pages,
                o.release.kv_bits,
                o.release.max_mem,
            );
        }
        "needle-10m" => {
            let eng = Engine::load(&o.model, 8192);
            let tk = Tokenizer::load(&eng.g);
            let eff: f32 = effort_str(&o.effort).parse().unwrap_or(0.0);
            kv256k::run_needle_1m_10m(&eng, &tk, o.release.topk_pages, eff, &o.release.subtest);
        }
        "kv-share-probe" => {
            let eng = Engine::load(&o.model, o.ctx);
            let tk = Tokenizer::load(&eng.g);
            let steps = if o.n_set { o.n } else { 32 };
            kv_share::run_kv_share_probe(&eng, &tk, steps);
        }
        _ => unreachable!("not a Metal release command"),
    }
    Ok(())
}

fn run_batch(o: &Invocation<'_>) {
    let eng = Engine::load(&o.model, o.ctx);
    let tk = Tokenizer::load(&eng.g);
    let b: usize = o
        .release
        .batch
        .split(',')
        .next()
        .unwrap()
        .parse()
        .expect("batch size");
    let n = if o.n_set { o.n } else { 256 };
    let max_mem = BatchEngine::safe_mem_limit(&eng, o.release.max_mem);
    let sample = if o.temp <= 0.0 {
        None
    } else {
        Some(SampleCfg {
            temp: o.temp,
            top_k: o.top_k,
            top_p: o.top_p,
            seed: o.seed,
        })
    };
    let need_slice = sample.is_some();
    let (results, stats) = if !o.release.prompts_file.is_empty() {
        let lines: Vec<String> = std::fs::read_to_string(&o.release.prompts_file)
            .expect("read prompts file")
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect();
        let prompts: Vec<Vec<u32>> = lines
            .iter()
            .map(|p| {
                let text = if o.raw { p.clone() } else { first_turn(o, p) };
                tk.encode(&text, true)
            })
            .collect();
        let max_p = prompts.iter().map(|p| p.len()).max().unwrap_or(64);
        let init_full = b.min(prompts.len()) * (max_p + n).div_ceil(batch::KV_BLK);
        let init_swa = b.min(prompts.len())
            * (max_p + n)
                .div_ceil(batch::KV_BLK)
                .min(batch::SWA_RING_BLKS);
        let mut be = BatchEngine::try_new(
            &eng,
            b.min(prompts.len()),
            o.ctx,
            init_swa,
            init_full,
            need_slice,
            max_mem,
        )
        .unwrap_or_else(|e| {
            eprintln!("error: {e}");
            std::process::exit(1)
        });
        be.generate_independent(&prompts, n, sample, tk.eos, true)
    } else {
        let text = if o.raw {
            o.prompt.clone()
        } else {
            first_turn(o, &o.prompt)
        };
        let toks = tk.encode(&text, true);
        let init_full = b * n.div_ceil(batch::KV_BLK);
        let init_swa = b * n.div_ceil(batch::KV_BLK).min(batch::SWA_RING_BLKS);
        let mut be = BatchEngine::try_new(&eng, b, o.ctx, init_swa, init_full, need_slice, max_mem)
            .unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(1)
            });
        be.generate_shared(&toks, b, n, sample, tk.eos, true)
    };
    if !o.quiet {
        let mut out = std::io::stdout();
        for (i, seq) in results.iter().enumerate() {
            println!("=== [{i}] ({} tokens) ===", seq.len());
            let mut r = Renderer::new(!o.hide_thinking, o.raw);
            for &t in seq {
                if t == tk.eos {
                    break;
                }
                r.push(&tk, t, &mut out);
            }
            r.end(&mut out);
            println!();
        }
    }
    eprintln!(
        "[inkspren batch] {} seqs (peak B={}) | prefill {} tok @ {:.1} tok/s ({:.1} ms) | decode {} tok in {} steps @ {:.1} tok/s ({:.2} tok/s/seq, {:.2} ms/step) | mem KV {:.0} MiB + CS {:.0} MiB + Act {:.0} MiB (cap {:.1} GiB)",
        results.len(), stats.peak_batch,
        stats.prompt_tokens, stats.prompt_tokens as f64 / stats.prompt_time.as_secs_f64().max(1e-9), stats.prompt_time.as_secs_f64() * 1e3,
        stats.gen_tokens, stats.decode_steps,
        stats.gen_tokens as f64 / stats.gen_time.as_secs_f64().max(1e-9),
        (stats.gen_tokens as f64 / stats.gen_time.as_secs_f64().max(1e-9)) / stats.peak_batch.max(1) as f64,
        stats.gen_time.as_secs_f64() * 1e3 / stats.decode_steps.max(1) as f64,
        stats.kv_bytes as f64 / 1048576.0, stats.cs_bytes as f64 / 1048576.0, stats.act_bytes as f64 / 1048576.0,
        max_mem as f64 / (1u64 << 30) as f64,
    );
}

fn bench_batch(o: &Invocation<'_>) {
    let eng = Engine::load(&o.model, o.ctx);
    let tk = Tokenizer::load(&eng.g);
    let n = if o.n_set { o.n } else { 64 };
    let max_mem = BatchEngine::safe_mem_limit(&eng, o.release.max_mem);
    let text = if o.raw {
        o.prompt.clone()
    } else {
        first_turn(o, &o.prompt)
    };
    let base_toks = tk.encode(&text, true);
    let sizes: Vec<usize> = o
        .release
        .batch
        .split(',')
        .map(|s| s.trim().parse().expect("batch size"))
        .collect();
    let sample = if o.temp <= 0.0 || !o.release.temp_set {
        None
    } else {
        Some(SampleCfg {
            temp: o.temp,
            top_k: o.top_k,
            top_p: o.top_p,
            seed: o.seed,
        })
    };
    let need_slice = sample.is_some();
    let shared_mode = !o.release.independent;
    println!("bench-batch: prompt {} tok, gen {} tok/stream, mode={}, kv={}, sampling={}, mem_cap={:.2} GiB",
             base_toks.len(), n,
             if shared_mode { "shared-prefix" } else { "independent" },
             if eng.kv8 { "kv8" } else { "fp16" },
             if sample.is_some() { format!("temp={}", o.temp) } else { "greedy".into() },
             max_mem as f64 / (1u64 << 30) as f64);
    for &b in &sizes {
        let p_len = base_toks.len();
        let (init_swa, init_full) = if shared_mode {
            let pf = n.div_ceil(batch::KV_BLK);
            (b * pf.min(batch::SWA_RING_BLKS), b * pf)
        } else {
            let pf = (p_len + n).div_ceil(batch::KV_BLK);
            (b * pf.min(batch::SWA_RING_BLKS), b * pf)
        };
        let mut be =
            match BatchEngine::try_new(&eng, b, o.ctx, init_swa, init_full, need_slice, max_mem) {
                Ok(be) => be,
                Err(err) => {
                    println!("  B={b:4} | SKIPPED ({err})");
                    continue;
                }
            };
        let (_, stats) = if shared_mode {
            be.generate_shared(&base_toks, b, n, sample, tk.eos, false)
        } else {
            // Create B slightly distinct prompts of the same length so routing diverges realistically
            let prompts: Vec<Vec<u32>> = (0..b)
                .map(|i| {
                    let mut v = base_toks.clone();
                    let vl = v.len();
                    if vl > 4 {
                        v[vl - 2] = 1000 + ((i * 7919) % 50000) as u32;
                    }
                    v
                })
                .collect();
            be.generate_independent(&prompts, n, sample, tk.eos, false)
        };
        let agg = stats.gen_tokens as f64 / stats.gen_time.as_secs_f64();
        let per = agg / b as f64;
        let ms_step = stats.gen_time.as_secs_f64() * 1e3 / stats.decode_steps.max(1) as f64;
        let pf_tps = stats.prompt_tokens as f64 / stats.prompt_time.as_secs_f64().max(1e-9);
        println!("  B={b:4} | prefill {:6} tok @ {:7.1} tok/s ({:6.1} ms) | decode {:6} tok: {:7.1} ms ({:6.2} ms/step) -> {:7.1} tok/s ({:5.2}/seq) | KV {:5.0} + CS {:4.0} + Act {:3.0} MiB",
                 stats.prompt_tokens, pf_tps, stats.prompt_time.as_secs_f64() * 1e3,
                 stats.gen_tokens, stats.gen_time.as_secs_f64() * 1e3, ms_step, agg, per,
                 stats.kv_bytes as f64 / 1048576.0, stats.cs_bytes as f64 / 1048576.0, stats.act_bytes as f64 / 1048576.0);
        drop(be);
    }
}

fn check_batch(o: &Invocation<'_>) {
    let eng = Engine::load(&o.model, o.ctx);
    let max_mem = BatchEngine::safe_mem_limit(&eng, o.release.max_mem);
    let toks: Vec<u32> = std::fs::read_to_string(format!("{}.tokens", o.reference))
        .unwrap()
        .lines()
        .map(|l| l.trim().parse().unwrap())
        .collect();
    let raw = std::fs::read(format!("{}.logits", o.reference)).unwrap();
    let nv = eng.n_vocab;
    let reflog: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let first_ref = toks.len() - reflog.len() / nv;
    let am = |v: &[f32]| {
        v.iter()
            .enumerate()
            .fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b })
            .0
    };
    let lse = |v: &[f32]| {
        let m = v.iter().cloned().fold(f32::MIN, f32::max);
        m + v.iter().map(|x| (x - m).exp()).sum::<f32>().ln()
    };

    let b_test: usize = o
        .release
        .batch
        .split(',')
        .next()
        .unwrap()
        .parse()
        .unwrap_or(8)
        .max(4);
    if toks.len() <= 200 {
        println!("=== check-batch Test 1: Independent paged decode (B={b_test}, checking stream 0 & stream {}) ===", b_test - 1);
        let init_p = b_test * toks.len().div_ceil(batch::KV_BLK) + 16;
        let mut be = BatchEngine::try_new(
            &eng,
            b_test,
            o.ctx,
            init_p.min(b_test * batch::SWA_RING_BLKS + 16),
            init_p,
            true,
            max_mem,
        )
        .unwrap();
        let mut seqs = be.make_seq_slots(b_test, false);
        let (mut agree0, mut agree_last, mut worst_kl, mut worst_pos) =
            (0usize, 0usize, 0f32, 0usize);
        for pos in 0..toks.len() {
            for (b, s) in seqs.iter_mut().enumerate() {
                s.next_tok = if b == 0 || b == b_test - 1 {
                    toks[pos]
                } else {
                    1000 + ((b * 997 + pos * 31) % 30000) as u32
                };
            }
            let lgs = be.step_logits(&mut seqs);
            if pos < first_ref {
                continue;
            }
            let r = &reflog[(pos - first_ref) * nv..(pos - first_ref + 1) * nv];
            let l2 = lse(r);
            for &(si, tag) in &[(0usize, 0usize), (b_test - 1, 1usize)] {
                let lg: Vec<f32> = lgs[si].iter().map(|&x| softcap(x, eng.softcap)).collect();
                let (a1, a2) = (am(&lg), am(r));
                let l1 = lse(&lg);
                let kl: f32 = r
                    .iter()
                    .zip(&lg)
                    .map(|(b, a)| {
                        let pb = (b - l2).exp();
                        pb * ((b - l2) - (a - l1))
                    })
                    .sum();
                if tag == 0 && a1 == a2 {
                    agree0 += 1;
                }
                if tag == 1 && a1 == a2 {
                    agree_last += 1;
                }
                if kl > worst_kl {
                    worst_kl = kl;
                    worst_pos = pos;
                }
            }
        }
        let nchk = toks.len() - first_ref;
        println!("  stream 0 argmax {agree0}/{nchk}, stream {} argmax {agree_last}/{nchk}, worst KL {worst_kl:.6} (at pos {worst_pos})", b_test - 1);
    } else {
        println!("=== check-batch Test 1: skipped step-by-step ({} toks > 200); covered by Tests 2 & 3 ===", toks.len());
    }

    let p_len_t2 = if first_ref > 0 {
        first_ref
    } else {
        toks.len() / 2
    };
    println!("=== check-batch Test 2: Shared-prefix cascade attention (prefix={p_len_t2}, B={b_test}) ===");
    {
        let rem = toks.len() - p_len_t2;
        let init_p = b_test * rem.div_ceil(batch::KV_BLK) + 16;
        let mut be = BatchEngine::try_new(
            &eng,
            b_test,
            o.ctx,
            init_p.min(b_test * batch::SWA_RING_BLKS + 16),
            init_p,
            true,
            max_mem,
        )
        .unwrap();
        be.set_prefix(&toks[..p_len_t2]);
        let mut seqs = be.make_seq_slots(b_test, true);
        let (mut agree, mut worst_kl, mut worst_pos, mut nchk) = (0usize, 0f32, 0usize, 0usize);
        for pos in p_len_t2..toks.len() {
            for (b, s) in seqs.iter_mut().enumerate() {
                s.next_tok = if b == 0 {
                    toks[pos]
                } else {
                    2000 + ((b * 733 + pos * 17) % 30000) as u32
                };
            }
            let lgs = be.step_logits(&mut seqs);
            if pos < first_ref {
                continue;
            }
            let r = &reflog[(pos - first_ref) * nv..(pos - first_ref + 1) * nv];
            let lg: Vec<f32> = lgs[0].iter().map(|&x| softcap(x, eng.softcap)).collect();
            let (a1, a2) = (am(&lg), am(r));
            let (l1, l2) = (lse(&lg), lse(r));
            let kl: f32 = r
                .iter()
                .zip(&lg)
                .map(|(b, a)| {
                    let pb = (b - l2).exp();
                    pb * ((b - l2) - (a - l1))
                })
                .sum();
            if a1 == a2 {
                agree += 1;
            }
            if kl > worst_kl {
                worst_kl = kl;
                worst_pos = pos;
            }
            nchk += 1;
        }
        println!("  shared-prefix cascade argmax {agree}/{nchk}, worst KL {worst_kl:.6} (at pos {worst_pos})");
    }

    println!("=== check-batch Test 3: Packed multi-prompt prefill + decode (B={b_test}) ===");
    {
        let p_len = (toks.len() - 1).max(1);
        let pf = toks.len().div_ceil(batch::KV_BLK);
        let mut be = BatchEngine::try_new(
            &eng,
            b_test,
            o.ctx,
            b_test * pf.min(batch::SWA_RING_BLKS) + 32,
            b_test * pf + 32,
            true,
            max_mem,
        )
        .unwrap();
        let mut alt_prompts: Vec<Vec<u32>> = Vec::with_capacity(b_test);
        for b in 0..b_test {
            if b == 0 || b == b_test - 1 {
                alt_prompts.push(toks[..p_len].to_vec());
            } else {
                alt_prompts.push(
                    (0..((p_len / 2).min(256) + b * 3).max(5))
                        .map(|i| 1500 + ((b * 101 + i * 29) % 20000) as u32)
                        .collect(),
                );
            }
        }
        let items: Vec<(usize, &[u32], usize)> = alt_prompts
            .iter()
            .enumerate()
            .map(|(i, v)| (i, v.as_slice(), 4))
            .collect();
        let (mut seqs, _, _) = be.prefill_packed(&items, None);
        let r_pre = &reflog[(p_len - 1 - first_ref) * nv..(p_len - first_ref) * nv];
        let ref_tok_pre = am(r_pre) as u32;
        println!(
            "  packed prefill next_tok: stream 0 = {} (ref {}), stream {} = {} (ref {})",
            seqs[0].next_tok,
            ref_tok_pre,
            b_test - 1,
            seqs[b_test - 1].next_tok,
            ref_tok_pre
        );
        seqs[0].next_tok = toks[p_len];
        seqs[b_test - 1].next_tok = toks[p_len];
        let lgs = be.step_logits(&mut seqs);
        let r = &reflog[(p_len - first_ref) * nv..(p_len + 1 - first_ref) * nv];
        let l2 = lse(r);
        for &si in &[0usize, b_test - 1] {
            let lg: Vec<f32> = lgs[si].iter().map(|&x| softcap(x, eng.softcap)).collect();
            let (a1, a2) = (am(&lg), am(r));
            let l1 = lse(&lg);
            let kl: f32 = r
                .iter()
                .zip(&lg)
                .map(|(b, a)| {
                    let pb = (b - l2).exp();
                    pb * ((b - l2) - (a - l1))
                })
                .sum();
            println!("  after packed prefill, decode step stream {si}: argmax {a1} ref {a2} {} KL {kl:.6}", if a1 == a2 { "OK" } else { "XX" });
        }
    }

    println!(
        "=== check-batch Test 4: Fused register-argmax & GPU top-k/top-p sampler (B={b_test}) ==="
    );
    {
        let p_len = p_len_t2.min(toks.len() - 1);
        let mut be = BatchEngine::try_new(
            &eng,
            b_test,
            o.ctx,
            b_test * 2 + 16,
            b_test * 2 + 16,
            true,
            max_mem,
        )
        .unwrap();
        be.set_prefix(&toks[..p_len]);
        // Compare step_tokens(None) vs step_logits argmax on the exact same state
        let mut s_ref = be.make_seq_slots(b_test, true);
        for (b, s) in s_ref.iter_mut().enumerate() {
            s.next_tok = if b == 0 {
                toks[p_len]
            } else {
                3000 + (b * 137) as u32
            };
        }
        let lgs = be.step_logits(&mut s_ref);
        let ref_am: Vec<u32> = lgs.iter().map(|v| am(v) as u32).collect();
        drop(be);

        let mut be2 = BatchEngine::try_new(
            &eng,
            b_test,
            o.ctx,
            b_test * 2 + 16,
            b_test * 2 + 16,
            true,
            max_mem,
        )
        .unwrap();
        be2.set_prefix(&toks[..p_len]);
        let mut s_am = be2.make_seq_slots(b_test, true);
        for (b, s) in s_am.iter_mut().enumerate() {
            s.next_tok = if b == 0 {
                toks[p_len]
            } else {
                3000 + (b * 137) as u32
            };
        }
        let fused_am = be2.step_tokens(&mut s_am, None);
        let match_am = fused_am.iter().zip(&ref_am).filter(|(a, b)| a == b).count();
        println!(
            "  fused k_lmhead_argmax exact match: {match_am}/{b_test} (stream 0: {} vs {})",
            fused_am[0], ref_am[0]
        );

        let sc = SampleCfg {
            temp: 1.0,
            top_k: 64,
            top_p: 0.95,
            seed: 42,
        };
        let sampled = be2.step_tokens(&mut s_am, Some(sc));
        let in_range = sampled.iter().all(|&t| (t as usize) < nv);
        let mut uniq = sampled.clone();
        uniq.sort();
        uniq.dedup();
        println!("  GPU top-k/top-p sampler: all in [0..{nv}) = {in_range}, unique tokens = {}/{b_test} {:?}", uniq.len(), &sampled[..b_test.min(8)]);
    }
}

fn prof_batch(o: &Invocation<'_>) {
    let eng = Engine::load(&o.model, o.ctx);
    let b: usize = o
        .release
        .batch
        .split(',')
        .next()
        .unwrap()
        .parse()
        .expect("batch size");
    let ctx_pos = if o.n_set { o.n } else { 256 };
    let shared = o.release.shared || !o.release.independent;
    let max_mem = BatchEngine::safe_mem_limit(&eng, o.release.max_mem);
    let sample = if o.release.temp_set && o.temp > 0.0 {
        Some(SampleCfg {
            temp: o.temp,
            top_k: o.top_k,
            top_p: o.top_p,
            seed: o.seed,
        })
    } else {
        None
    };
    let suf_pos = if shared { 16usize } else { ctx_pos.max(16) };
    let pages_full = b * (suf_pos + 1).div_ceil(batch::KV_BLK) + 16;
    let pages_swa = b
        * (suf_pos + 1)
            .div_ceil(batch::KV_BLK)
            .min(batch::SWA_RING_BLKS)
        + 16;
    let mut be = BatchEngine::try_new(
        &eng,
        b,
        o.ctx,
        pages_swa,
        pages_full,
        sample.is_some(),
        max_mem,
    )
    .unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1)
    });
    be.profile_decode(b, ctx_pos, shared, sample);
}

fn attach_release_patches(eng: &Engine, cmd: &str, o: &Invocation<'_>) {
    if o.patches.is_empty() && cmd != "serve" {
        return;
    }
    let fp = inkspren::implant::ModelFingerprint::from_gguf(&eng.g);
    let plan = inkspren::implant::PatchPlan::resolve_for_cli(cmd, &o.patches, o.no_patch, &fp)
        .unwrap_or_else(|e| {
            eprintln!("error: {e}");
            std::process::exit(1);
        });
    if !o.quiet {
        for (name, reason) in &plan.skipped {
            eprintln!("[implant] skipped {name:?} (incompatible): {reason}");
        }
        if !plan.is_empty() {
            eprintln!(
                "[implant] active: {} (cache_key=0x{:016x})",
                plan.summary(),
                plan.cache_key()
            );
        }
    }
    if let Err(e) = eng.attach_patches(plan) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run_multistream(o: &Invocation<'_>) {
    let eng = Engine::load(&o.model, 64);
    attach_release_patches(&eng, "multistream", o);
    let tk = Tokenizer::load(&eng.g);
    let adapter = MsAdapter::load(&eng, &o.release.adapter).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1);
    });
    let sil = adapter.silence_id;
    let eom = adapter.eom_id;
    let nf = adapter.native_framing;
    let pre = adapter.preamble.clone();
    let mut ms = MsEngine::new(&eng, adapter, o.release.max_kv);
    if nf && !pre.is_empty() {
        ms.warm_preamble(&tk.encode(&pre, true));
    }
    let temp = if o.release.temp_set { o.temp } else { 0.0 };
    let mut sampler = MsSamplerCfg::new(temp, o.top_k, o.top_p, o.release.silence_penalty, o.seed);

    let enc_u = |s: &str| -> Vec<u32> {
        let mut v = if nf {
            tk.encode(&format!("<|message_user|><|content_text|>{s}"), true)
        } else {
            tk.encode(s, true)
        };
        v.push(eom);
        v
    };

    let mut q: [VecDeque<u32>; 3] = [VecDeque::new(), VecDeque::new(), VecDeque::new()];
    for t in enc_u(&o.prompt) {
        q[CH_USER_IN].push_back(t);
    }

    let mut int_toks: Option<Vec<u32>> = if !o.release.interrupt.is_empty() {
        Some(enc_u(&o.release.interrupt))
    } else {
        None
    };

    let mut peer_scheduled: Option<(u32, Vec<u32>)> = None;
    let mut peer_buf: Vec<u32> = Vec::new();
    let mut out_toks: [Vec<u32>; 4] = Default::default();
    let mut idle_ticks = 0usize;
    let mut total_ms = 0.0f64;
    let mut ran_ticks = 0usize;

    for tick in 0..o.release.ticks as u32 {
        if tick == o.release.interrupt_at {
            if let Some(vt) = int_toks.take() {
                for t in vt {
                    q[CH_USER_IN].push_back(t);
                }
            }
        }
        if let Some((at, _)) = &peer_scheduled {
            if tick >= *at {
                let (_, vt) = peer_scheduled.take().unwrap();
                for t in vt {
                    q[CH_AGENT_IN].push_back(t);
                }
            }
        }
        let inputs = [q[0].pop_front(), q[1].pop_front(), q[2].pop_front()];
        let res = ms.step_tick(inputs, &mut sampler);
        total_ms += res.elapsed_ms;
        ran_ticks += 1;

        for i in 0..4 {
            if res.emitted[i] != sil {
                out_toks[i].push(res.emitted[i]);
            }
        }
        // Optional auto-peer response for CLI testing
        if !o.release.peer_kv.is_empty() && res.emitted[2] != sil {
            if res.emitted[2] == eom {
                let req_bytes: Vec<u8> =
                    peer_buf.iter().flat_map(|&t| tk.decode_bytes(t)).copied().collect();
                let req = String::from_utf8_lossy(&req_bytes).to_ascii_lowercase();
                let mut reply = String::new();
                for pair in o.release.peer_kv.split(',') {
                    if let Some((k, v)) = pair.trim().split_once('=') {
                        if req.contains(&k.trim().to_ascii_lowercase()) {
                            reply = format!("{}={}", k.trim(), v.trim());
                            break;
                        }
                    }
                }
                if reply.is_empty() {
                    reply = o
                        .release
                        .peer_kv
                        .split(',')
                        .next()
                        .unwrap_or("ok")
                        .trim()
                        .to_string();
                }
                let mut rt = tk.encode(&reply, true);
                rt.push(eom);
                peer_scheduled = Some((tick + 6, rt));
                peer_buf.clear();
            } else {
                peer_buf.push(res.emitted[2]);
            }
        }

        let any_act = inputs.iter().any(|x| x.is_some()) || res.emitted.iter().any(|&t| t != sil);
        if any_act
            || q.iter().any(|x| !x.is_empty())
            || int_toks.is_some()
            || peer_scheduled.is_some()
        {
            idle_ticks = 0;
        } else {
            idle_ticks += 1;
            if idle_ticks >= 8 {
                break;
            }
        }
    }

    let names = ["thinking", "user_output", "agent_msg_output", "tool_calls"];
    for i in 0..4 {
        let bytes: Vec<u8> = out_toks[i]
            .iter()
            .flat_map(|&t| tk.decode_bytes(t))
            .copied()
            .collect();
        let text = String::from_utf8_lossy(&bytes);
        println!("[{:16}] ({:3} tok): {}", names[i], out_toks[i].len(), text);
    }
    let avg_ms = total_ms / ran_ticks.max(1) as f64;
    eprintln!(
        "[multistream] {} ticks @ {:.1} ticks/s ({:.1} ms/tick) | non-silent KV {} | GPU working {:.1} MiB",
        ran_ticks,
        1000.0 / avg_ms.max(0.01),
        avg_ms,
        ms.kv_ticks.len(),
        ms.mem_bytes() as f64 / (1 << 20) as f64
    );
}

fn run_serve(o: &Invocation<'_>) {
    let eng = Engine::load(&o.model, 64);
    attach_release_patches(&eng, "serve", o);
    let tk = Tokenizer::load(&eng.g);
    let temp = if o.release.temp_set { o.temp } else { 0.4 };
    webui::run_server(
        &eng,
        tk,
        &o.release.adapter,
        o.release.port,
        o.release.max_kv,
        temp,
        o.seed,
    );
}
