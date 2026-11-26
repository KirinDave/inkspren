mod abi;
mod arena;
mod cache;
mod device;
mod embedding;
#[cfg(feature = "rocm-iq3")]
mod iq3_bridge;
mod model;
mod private_chat;
mod schedule;
#[cfg(feature = "serve")]
mod serve;

use self::arena::Arena;
use self::cache::{Geometry, Layout};
use self::device::Device;
use self::model::{RuntimeModel, NCH, N_SLOT};
use self::schedule::{Step, MAX_SPLIT};
use crate::cli_runtime::{self, InferenceSession, Stats};
use crate::guidance::Guidance;
use crate::sampler::Sampler;
use crate::{softcap, Opts, Result, Tokenizer};
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::time::Instant;

const BASE_PREFILL_WIDTH: usize = 16;
const WIDE_PREFILL_WIDTH: usize = 32;

#[derive(Clone, Copy)]
enum SessionKind {
    Command,
    PrivateChat,
    Messages,
}

impl SessionKind {
    fn plan(self, max_ctx: usize) -> (Layout, usize) {
        let layout = Layout::select(max_ctx, matches!(self, Self::PrivateChat));
        let width = match (self, layout) {
            (Self::Command, Layout::Exact64k) => WIDE_PREFILL_WIDTH,
            _ => BASE_PREFILL_WIDTH,
        };
        (layout, width)
    }
}

struct Engine {
    model: RuntimeModel,
    device: Device,
    arena: Arena,
    cache: Geometry,
    max_ctx: usize,
    prefill_width: usize,
}

impl Engine {
    fn load(path: &str, max_ctx: usize, ordinal: usize, kind: SessionKind, guidance: Guidance) -> Result<Self> {
        if !(64..=131_072).contains(&max_ctx) {
            return Err("ROCm context must be between 64 and 131072 tokens".into());
        }
        let started = Instant::now();
        let model = RuntimeModel::load_runtime(path, matches!(kind, SessionKind::Command))?;
        let arena = Arena::new(MAX_SPLIT, model.output.rows as usize);
        let arena = match guidance {
            Guidance::Off => arena,
            Guidance::Hidden => arena.with_loopcd(),
        };
        let (layout, prefill_width) = kind.plan(max_ctx);
        let cache = Geometry::new(&model, max_ctx, layout);
        let device = Device::new(
            &model,
            ordinal,
            arena,
            N_SLOT * NCH * 3,
            max_ctx,
            cache.allocation(),
            cache.workspace_bytes(max_ctx)?,
            prefill_width,
        )?;
        device.stream.synchronize()?;
        eprintln!(
            "[inkling] ROCm load: {:.3} s",
            started.elapsed().as_secs_f64()
        );
        Ok(Self {
            model,
            device,
            arena,
            cache,
            max_ctx,
            prefill_width,
        })
    }

    fn guidance(&self) -> Guidance {
        if self.arena.loopcd_reference.is_some() {
            Guidance::Hidden
        } else {
            Guidance::Off
        }
    }

    fn reserve(&mut self, n: usize) -> Result<()> {
        if n > self.max_ctx {
            return Err(format!("context full ({} tokens)", self.max_ctx).into());
        }
        self.cache.reserve(n, self.max_ctx, &mut self.device)
    }

    fn set_tokens(&mut self, pos: usize, tokens: &[u32]) -> Result<()> {
        if tokens
            .iter()
            .any(|&token| token as usize >= self.model.n_vocab)
        {
            return Err("token id outside model vocabulary".into());
        }
        let end = pos
            .checked_add(tokens.len())
            .ok_or("token positions overflow")?;
        if end > self.max_ctx {
            return Err("tokens exceed context".into());
        }
        let signed: Vec<_> = tokens.iter().map(|&token| token as i32).collect();
        self.device
            .stream
            .memcpy_htod(&signed, &mut self.device.toks.slice_mut(pos..end))?;
        Ok(())
    }

    fn step(&mut self, pos: usize, token: u32, logits: bool, argmax: bool) -> Result<()> {
        Step::new(&self.model, &mut self.device, &self.cache, self.arena)
            .decode(pos, token, logits, argmax)
    }

    fn next_token(&self, pos: usize) -> Result<u32> {
        let mut token = [0i32];
        self.device
            .stream
            .memcpy_dtoh(&self.device.toks.slice(pos..pos + 1), &mut token[..])?;
        Ok(token[0] as u32)
    }

    fn logits(&self) -> Result<Vec<f32>> {
        let start = self.arena.logits as usize;
        Ok(self
            .device
            .stream
            .clone_dtoh(&self.device.act.slice(start..start + self.model.n_vocab))?)
    }
}

struct Session<'a> {
    engine: &'a mut Engine,
    eos: u32,
    pos: usize,
    pending: Option<u32>,
    stats: Stats,
}

impl Session<'_> {
    fn prefill_inner(
        &mut self,
        tokens: &[u32],
        cancelled: Option<impl Fn() -> bool>,
    ) -> Result<Option<u32>> {
        let is_cancelled = || cancelled.as_ref().is_some_and(|check| check());
        if is_cancelled() {
            return Ok(None);
        }
        let started = Instant::now();
        let input: Vec<_> = self
            .pending
            .into_iter()
            .chain(tokens.iter().copied())
            .collect();
        if input.is_empty() {
            return Err("empty prompt".into());
        }
        let end = self.pos + input.len();
        self.engine.reserve(end)?;
        if !self.prefill_range(self.pos, &input, true, cancelled.as_ref())? {
            return Ok(None);
        }
        let first = self.engine.next_token(end)?;
        if is_cancelled() {
            return Ok(None);
        }
        self.commit_prefill(end, input.len(), started);
        Ok(Some(first))
    }

    fn prefill_range(
        &mut self,
        pos: usize,
        tokens: &[u32],
        emit_last: bool,
        cancelled: Option<&impl Fn() -> bool>,
    ) -> Result<bool> {
        let end = pos + tokens.len();
        self.engine.set_tokens(pos, tokens)?;
        let width = self.engine.prefill_width;
        for start in (pos..end).step_by(width) {
            if cancelled.is_some_and(|check| check()) {
                return Ok(false);
            }
            let stop = (start + width).min(end);
            let emit = emit_last && stop == end;
            let ids = &tokens[start - pos..stop - pos];
            if let [id] = ids {
                self.engine.step(start, *id, emit, emit)?;
            } else {
                let engine = &mut self.engine;
                let mut step = Step::new(
                    &engine.model,
                    &mut engine.device,
                    &engine.cache,
                    engine.arena,
                );
                if width == WIDE_PREFILL_WIDTH {
                    step.prefill_chunk::<true>(start, ids, emit)?;
                } else {
                    step.prefill_chunk::<false>(start, ids, emit)?;
                }
            }
            // A cancellable caller must not queue more than one chunk ahead of the GPU.
            // The final chunk is drained by the existing host readback.
            if cancelled.is_some() && !emit {
                self.engine.device.stream.synchronize()?;
            }
        }
        Ok(true)
    }

    fn commit_prefill(&mut self, end: usize, prompt_tokens: usize, started: Instant) {
        self.pos = end;
        self.pending = None;
        self.stats.prompt_tokens += prompt_tokens;
        self.stats.prompt_time += started.elapsed();
    }
}

impl InferenceSession for Session<'_> {
    fn reset(&mut self) -> Result<()> {
        self.engine.device.reset()?;
        self.stats = Stats::default();
        self.pos = 0;
        self.pending = None;
        Ok(())
    }
    fn ctx_left(&self) -> usize {
        self.max_ctx().saturating_sub(self.pos + 1)
    }
    fn position(&self) -> usize {
        self.pos
    }
    fn max_ctx(&self) -> usize {
        self.engine.max_ctx
    }
    fn softcap(&self) -> f32 {
        self.engine.model.softcap
    }
    fn prepare(&mut self, tokens: usize) -> Result<()> {
        self.engine.reserve(self.pos.saturating_add(tokens))
    }

    fn prefill(&mut self, tokens: &[u32]) -> Result<u32> {
        Ok(self
            .prefill_inner(tokens, None::<fn() -> bool>)?
            .expect("prefill cannot stop without a cancellation check"))
    }

    fn generate(
        &mut self,
        first: u32,
        max: usize,
        sampler: &mut Sampler,
        mut on_token: impl FnMut(u32) -> bool,
    ) -> Result<()> {
        if max == 0 {
            return Ok(());
        }
        let started = Instant::now();
        let greedy = sampler.greedy();
        let mut token = if greedy {
            first
        } else {
            sampler.sample(&self.engine.logits()?)
        };
        for i in 0..max {
            self.stats.gen_tokens += 1;
            if token == self.eos || !on_token(token) || i + 1 == max || self.ctx_left() == 0 {
                self.pending = Some(token);
                break;
            }
            self.engine.reserve(self.pos + 1)?;
            if !greedy {
                self.engine.set_tokens(self.pos, &[token])?;
            }
            self.engine.step(self.pos, token, true, greedy)?;
            self.pos += 1;
            token = if greedy {
                self.engine.next_token(self.pos)?
            } else {
                sampler.sample(&self.engine.logits()?)
            };
        }
        self.stats.gen_time += started.elapsed();
        Ok(())
    }

    fn stats(&self) -> Stats {
        self.stats
    }

    fn memory_note(&self, bench: bool) -> String {
        let mib = |bytes| bytes as f64 / 1048576.0;
        let bytes = self.engine.cache.allocation().iter().sum::<usize>() * 2;
        let mut note = format!("K/V cache {:.1} MiB", mib(bytes));
        if bench {
            note.push_str(&format!(
                " | activation scratch {:.1} MiB; {}-token prefill chunks",
                mib(self.engine.device.act.len() * size_of::<f32>()),
                self.engine.prefill_width
            ));
        }
        note
    }
}

fn check(engine: &mut Engine, prefix: &str) -> Result<()> {
    if prefix.is_empty() {
        return Err("check requires --ref PREFIX".into());
    }
    let tokens: Vec<u32> = fs::read_to_string(format!("{prefix}.tokens"))?
        .lines()
        .map(|line| line.trim().parse())
        .collect::<std::result::Result<_, _>>()?;
    let mut reference = BufReader::new(File::open(format!("{prefix}.logits"))?);
    let mut raw = vec![0u8; engine.model.n_vocab * 4];
    let size = reference.get_ref().metadata()?.len();
    let rows = (size / raw.len() as u64) as usize;
    if rows == 0 || rows > tokens.len() || size % raw.len() as u64 != 0 {
        return Err("reference logits and token list have incompatible lengths".into());
    }
    let from = tokens.len() - rows;
    engine.reserve(tokens.len())?;
    engine.set_tokens(0, &tokens)?;
    let mut passed = true;
    for (pos, token) in tokens.into_iter().enumerate() {
        engine.step(pos, token, pos >= from, false)?;
        if pos < from {
            continue;
        }
        reference.read_exact(&mut raw)?;
        let expected: Vec<f32> = raw
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let actual: Vec<f32> = engine
            .logits()?
            .into_iter()
            .map(|x| softcap(x, engine.model.softcap))
            .collect();
        let scores = compare(&expected, &actual)?;
        let ok = (scores.expected == scores.actual || scores.margin <= 0.02)
            && scores.max_error <= 0.15
            && scores.kl <= 0.01;
        println!(
            "pos {pos:3} tok {token:6} oracle {} actual {} margin {:.6} maxdiff {:.6} KL {:.8} {}",
            scores.expected,
            scores.actual,
            scores.margin,
            scores.max_error,
            scores.kl,
            if ok { "OK" } else { "FAIL" }
        );
        passed &= ok;
    }
    if !passed {
        return Err("reference logit gate failed".into());
    }
    Ok(())
}

struct Scores {
    expected: usize,
    actual: usize,
    margin: f32,
    max_error: f32,
    kl: f64,
}

fn compare(expected: &[f32], actual: &[f32]) -> Result<Scores> {
    if !expected.iter().chain(actual).all(|x| x.is_finite()) {
        return Err("non-finite logits".into());
    }
    fn peak(xs: &[f32]) -> (usize, f32) {
        xs.iter()
            .copied()
            .enumerate()
            .fold((0, f32::NEG_INFINITY), |best, (i, value)| {
                if value > best.1 {
                    (i, value)
                } else {
                    best
                }
            })
    }
    let (a, pa) = peak(expected);
    let (b, pb) = peak(actual);
    let runner_up = expected
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != a)
        .map(|(_, &v)| v)
        .fold(f32::NEG_INFINITY, f32::max);
    let lse = |xs: &[f32], p: f32| {
        f64::from(p)
            + xs.iter()
                .map(|&v| (f64::from(v) - f64::from(p)).exp())
                .sum::<f64>()
                .ln()
    };
    let (la, lb) = (lse(expected, pa), lse(actual, pb));
    let mut kl = 0.0;
    let mut max_error: f32 = 0.0;
    for (&x, &y) in expected.iter().zip(actual) {
        let (p, q) = (f64::from(x) - la, f64::from(y) - lb);
        kl += p.exp() * (p - q);
        max_error = max_error.max((x - y).abs());
    }
    Ok(Scores {
        expected: a,
        actual: b,
        margin: pa - runner_up,
        max_error,
        kl,
    })
}

pub(crate) fn command(cmd: &str, options: &Opts) -> Result<()> {
    match cmd {
        "run" | "chat" | "bench" | "check" => {}
        #[cfg(feature = "serve")]
        "serve" => {}
        _ => return Err(format!("command {cmd:?} is not available on the ROCm backend").into()),
    }
    if options.kv8 || options.kv_disk {
        return Err("ROCm currently supports only the exact FP16 K/V cache".into());
    }
    let device = std::env::var("INK_ROCM_DEVICE")
        .ok()
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(0);
    let kind = match cmd {
        "serve" => SessionKind::Messages,
        "chat" if options.reuse_prefix_tokens.is_some() => SessionKind::PrivateChat,
        _ => SessionKind::Command,
    };
    let mut engine = Engine::load(&options.model, options.ctx, device, kind, options.guidance)?;
    if options.guidance == Guidance::Hidden {
        eprintln!("[inkling] generation: LoopCD-Hidden (alpha=0.30, passes=3)");
    }
    if cmd == "check" {
        return check(&mut engine, &options.reference);
    }
    let tk = Tokenizer::load(&engine.model.g);
    let mut session = Session {
        engine: &mut engine,
        eos: tk.eos,
        pos: 0,
        pending: None,
        stats: Stats::default(),
    };
    if cmd == "chat" {
        if let Some(tokens) = options.reuse_prefix_tokens {
            let mut chat = private_chat::PrivateChat::new(session, tokens)?;
            return cli_runtime::command(cmd, options, &tk, &mut chat);
        }
    }
    #[cfg(feature = "serve")]
    if cmd == "serve" {
        return serve::run(options, &tk, &mut session);
    }
    cli_runtime::command(cmd, options, &tk, &mut session)
}

#[cfg(test)]
mod tests;
