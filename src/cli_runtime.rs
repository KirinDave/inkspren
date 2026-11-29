//! `run` / `chat` / `bench`, shared by every backend.
//!
//! A backend owns the engine, the tokenizer and the session (the only parts that know which GPU is in use) and
//! dispatches its own diagnostics; everything here is written against [`InferenceSession`] and the `Opts` that
//! `main` parsed, so a new backend gets these three commands by implementing the trait.

use crate::renderer::Renderer;
use crate::sampler::Sampler;
use crate::{first_turn, Opts, Result, Tokenizer};
use std::io::{BufRead, Write};
use std::time::Duration;

/// What a backend reports after a prefill/generate. The arithmetic over it (per-turn deltas, tok/s) is backend-neutral.
#[derive(Default, Copy, Clone)]
pub(crate) struct Stats {
    pub prompt_tokens: usize,
    pub prompt_time: Duration,
    pub gen_tokens: usize,
    pub gen_time: Duration,
}

/// The part of a backend's session that the shared commands use.
///
/// The session handed to [`command`] is freshly constructed, i.e. its context is empty: the shared commands do not
/// reset it before their first turn. `generate` takes `impl FnMut`, so this trait is not dyn-compatible; that costs
/// nothing because the backend is chosen by `cfg`.
pub(crate) trait InferenceSession {
    /// Start a fresh context on the same engine: nothing from the previous conversation survives, `stats` included
    /// (bench resets after its warm-up pass and then reports the counters of the measured run only).
    fn reset(&mut self) -> Result<()>;
    /// Clear the live context and stats while retaining any private checkpoint for the next first prefill.
    fn rewind_prefix(&mut self) -> Result<()> {
        self.reset()
    }
    /// Handle a private chat command before the shared loop tries to tokenize it.
    fn chat_command(&mut self, _line: &str) -> Result<bool> {
        Ok(false)
    }
    /// tokens that still fit in the context
    fn ctx_left(&self) -> usize;
    /// tokens whose K/V is in the cache, i.e. the position of the next token
    fn position(&self) -> usize;
    fn context_cap(&self) -> Option<usize>;
    /// final-logit softcap of the model, for the sampler
    fn softcap(&self) -> f32;
    /// Working memory for a prompt of `tokens` tokens, mapped before the clock starts.
    fn prepare(&mut self, tokens: usize) -> Result<()>;
    /// Feed `toks` through the model. A greedy turn gets the id to emit first; otherwise a
    /// backend may answer `None` when reading the argmax id back would be a wasted wait,
    /// because `generate` draws from logits that are still live on the device.
    fn prefill(&mut self, toks: &[u32], greedy: bool) -> Result<Option<u32>>;
    /// Generate up to `max` tokens after a prefill; `on_token` returns false to stop early.
    /// `first` is the id the prefill produced, when it produced one.
    fn generate(
        &mut self,
        first: Option<u32>,
        max: usize,
        sampler: &mut Sampler,
        on_token: impl FnMut(u32) -> bool,
    ) -> Result<()>;
    fn stats(&self) -> Stats;
    /// Memory besides the weights, as one line; `bench` asks for the full diagnostic form.
    fn memory_note(&self, bench: bool) -> String;
}

/// Dispatch the commands every backend shares. Any other command belongs to the backend.
pub(crate) fn command<S: InferenceSession>(
    cmd: &str,
    o: &Opts,
    tk: &Tokenizer,
    s: &mut S,
) -> Result<()> {
    match cmd {
        "run" => run(o, tk, s),
        "chat" => chat(o, tk, s, false).map(|_| ()),
        "bench" => bench(o, tk, s),
        _ => Ok(()),
    }
}

fn run<S: InferenceSession>(o: &Opts, tk: &Tokenizer, s: &mut S) -> Result<()> {
    let mut sampler = Sampler::new(o.temp, o.top_k, o.top_p, s.softcap(), o.seed);
    let toks = tk.encode(&prompt_text(o), true);
    s.prepare(toks.len())?; // working memory for this prompt, mapped before the prefill starts
    let first = s.prefill(&toks, sampler.greedy())?;
    let mut out = std::io::stdout();
    let mut r = Renderer::new(!o.hide_thinking, o.raw);
    s.generate(first, o.n, &mut sampler, |t| {
        if !o.quiet {
            r.push(tk, t, &mut out);
        }
        true
    })?;
    r.end(&mut out);
    let st = s.stats();
    eprintln!("\n[inkspren] prompt {} tok @ {:.1} tok/s | generated {} tok @ {:.2} tok/s{} | {} at {} tokens",
              st.prompt_tokens, rate(st.prompt_tokens, st.prompt_time), st.gen_tokens, rate(st.gen_tokens, st.gen_time),
              if sampler.greedy() { " (greedy)" } else { "" }, s.memory_note(false), s.position());
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChatExit {
    Done,
    Reload,
}

fn is_reload(line: &str, enabled: bool) -> bool {
    enabled && line.trim() == "/reload"
}

#[cfg(test)]
#[test]
fn reload_is_an_exact_command_and_only_enabled_by_the_owner() {
    assert!(is_reload(" /reload\r\n", true));
    assert!(!is_reload("/reload", false));
    assert!(!is_reload("/reload another.gguf", true));
    assert!(!is_reload("/reuse", true));
}

pub(crate) fn chat<S: InferenceSession>(
    o: &Opts,
    tk: &Tokenizer,
    s: &mut S,
    reload: bool,
) -> Result<ChatExit> {
    let mut sampler = Sampler::new(o.temp, o.top_k, o.top_p, s.softcap(), o.seed);
    let stdin = std::io::stdin();
    let mut out = std::io::stdout();
    let reuse_enabled = o.reuse_prefix_tokens.is_some();
    let reuse_help = if reuse_enabled {
        " /reuse to clear the context but keep the prefix checkpoint."
    } else {
        ""
    };
    let reload_help = if reload {
        " /reload to reopen the model and clear the context."
    } else {
        ""
    };
    let slots_help = if o.local_slots {
        " /slot NAME to switch, /slots to list, /drop NAME to remove a parked conversation."
    } else {
        ""
    };
    eprintln!("[inkspren] chat ready (effort {}, {}). empty line or Ctrl-D to quit, /reset to clear the context.{reuse_help}{reload_help}{slots_help}",
              o.effort, if sampler.greedy() { "greedy".to_string() } else { format!("temp {}", o.temp) });
    loop {
        print!("\n\x1b[1m> \x1b[0m");
        out.flush().ok();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        if reuse_enabled && matches!(line.as_str(), "/reuse" | "/reuse\n" | "/reuse\r\n") {
            s.rewind_prefix()?;
            eprintln!("[context cleared; prefix checkpoint retained if present]");
            continue;
        }
        let line = line.trim_end_matches(['\n', '\r']);
        if line.trim().is_empty() {
            break;
        }
        if is_reload(line, reload) {
            return Ok(ChatExit::Reload);
        }
        if line.trim() == "/reset" {
            s.reset()?;
            eprintln!("[context cleared]");
            continue;
        }
        if s.chat_command(line)? {
            continue;
        }
        let text = if s.position() == 0 {
            first_turn(o, line)
        } else {
            format!("<|message_user|><|content_text|>{line}<|end_message|>")
        };
        let before = s.stats();
        let toks = tk.encode(&text, true);
        if s.ctx_left().saturating_sub(64) < toks.len() {
            eprintln!("[context full: /reset]");
            continue;
        }
        let first = s.prefill(&toks, sampler.greedy())?;
        let mut r = Renderer::new(!o.hide_thinking, o.raw);
        let max = o.n.min(s.ctx_left().saturating_sub(4));
        s.generate(first, max, &mut sampler, |t| {
            r.push(tk, t, &mut out);
            true
        })?;
        r.end(&mut out);
        let st = s.stats();
        let (pt, gt) = (
            st.prompt_tokens - before.prompt_tokens,
            st.gen_tokens - before.gen_tokens,
        );
        let ctx = context_usage(s.position(), s.context_cap());
        eprintln!("\n\x1b[2m[{pt} prompt tok @ {:.0} tok/s · {gt} tok @ {:.1} tok/s · {ctx} · {}]\x1b[0m",
                  rate(pt, st.prompt_time - before.prompt_time), rate(gt, st.gen_time - before.gen_time), s.memory_note(false));
    }
    Ok(ChatExit::Done)
}

fn bench<S: InferenceSession>(o: &Opts, tk: &Tokenizer, s: &mut S) -> Result<()> {
    let n = if o.n_set { o.n } else { 128 };
    let toks = tk.encode(&prompt_text(o), true);
    let mut sampler = Sampler::new(0.0, 1, 1.0, s.softcap(), 0);
    // warm-up pass (pipelines, page mappings), then start the measured run from an empty context
    let first = s.prefill(&toks[..toks.len().min(64)], true)?;
    s.generate(first, 8, &mut sampler, |_| true)?;
    s.reset()?;
    s.prepare(toks.len())?; // as `run` does: working memory allocated and mapped before the clock starts
    let first = s.prefill(&toks, true)?;
    s.generate(first, n, &mut sampler, |_| true)?;
    let st = s.stats();
    println!(
        "prompt {:5} tok: {:8.1} ms  {:7.1} tok/s | decode {:4} tok: {:8.1} ms  {:6.2} tok/s",
        st.prompt_tokens,
        st.prompt_time.as_secs_f64() * 1e3,
        rate(st.prompt_tokens, st.prompt_time),
        st.gen_tokens,
        st.gen_time.as_secs_f64() * 1e3,
        rate(st.gen_tokens, st.gen_time)
    );
    println!("memory besides the weights: {}", s.memory_note(true));
    Ok(())
}

/// the prompt as the chat template renders it (`--raw` sends it untouched)
fn prompt_text(o: &Opts) -> String {
    if o.raw {
        o.prompt.clone()
    } else {
        first_turn(o, &o.prompt)
    }
}

fn rate(tokens: usize, time: Duration) -> f64 {
    tokens as f64 / time.as_secs_f64()
}

fn context_usage(occupied: usize, cap: Option<usize>) -> String {
    match cap {
        Some(cap) => format!("context {occupied}/{cap}"),
        None => format!("context {occupied} tokens (no configured cap)"),
    }
}
