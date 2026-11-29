//! Local script and interactive frontend for the native multistream engine.
//!
//! One tick line drives one tick:
//!
//! ```text
//! {"inputs": [null, 41, "relay_lookup result"], "interrupt": false}
//! ```
//!
//! Each input entry is idle (`null`), a token id, or text. Text
//! becomes a per-channel queue consumed one token per tick, so queues on several
//! channels advance in parallel in channel order. A numeric id requires its
//! channel queue to be empty unless the line interrupts, which drops every
//! queued token first, so an input is never silently reordered behind text.
//!
//! Every tick writes one normalized `{tick, inputs, emitted, text_delta}` receipt
//! in the order of fixtures/PROTOCOL.md, plus the active rows and the occupied key
//! count. Prompts, errors and interactive echoes go to stderr, so stdout is a pure
//! receipt stream. `inputs` holds the ids actually presented to the engine, not
//! the strings that queued them.
//!
//! The frontend opens no listener, never executes or routes a channel's tool
//! output, and adds no role framing or end-of-message token: scripts carry their
//! own frame ids. Sampled emissions re-enter only through the engine's dense
//! output feedback; nothing here feeds an expected emission back as input.

use super::multistream::{Multistream, Scheduling, TickReceipt};
use super::{Result, Tokenizer};
use inkspren::multistream_tick::ChannelLayout;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::fs::File;
use std::io::{self, BufRead, BufReader, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};

const DEFAULT_MAX_KV: usize = 4096;
const MAX_LINE_BYTES: usize = 256 * 1024;

const USAGE: &str = "usage: inkspren multistream --model PATH (--adapter PATH | --base) \
[--layout PATH] [--scheduling adaptive|strict] [--ticks PATH] [--max-ticks N] [--max-kv N] [--device N] [--webui] [--port N]

  --model PATH     GGUF model (required)
  --adapter PATH   .imsa adapter carrying the learned multistream deltas
  --base           explicit no learned deltas (exclusive with --adapter)
  --layout PATH    ordered channel JSON array for --base (default: legacy seven)
  --scheduling     adaptive (default) or strict per-row arithmetic
  --ticks PATH     tick script, one JSON object per line ('-' reads stdin)
  --max-ticks N    scripts: fail past N ticks; stdin: stop after N ticks
  --max-kv N       shared KV capacity in keys (default 4096)
  --device N       GPU ordinal (default 0)
  --webui          launch the 7-channel Multi-Stream HTTP+SSE WebUI on 127.0.0.1
  --port N         WebUI port (default 8765; implies --webui)
  --temp T         WebUI initial sampling temperature (default 0.4)
  --seed S         WebUI sampling RNG seed (default 0 = clock)
  --patch SPEC     attach a runtime implant/patch (repeatable: loop-escape, imsa:PATH, etc.)
  --no-patch       disable runtime implants

A tick line has one \"inputs\" entry per declared input, in schema order. Entries are null, token ids,
or text (queued, one token per tick, channels in parallel). \"interrupt\":true
drops every queued token before the tick. Interactive empty lines are idle
ticks; /idle, /interrupt, /reset, /config, /help and /quit are commands, and a
bare text line queues on the first declared input. EOF ends a script or the session.";

#[derive(Debug, PartialEq)]
struct Args {
    model: String,
    adapter: Option<String>,
    layout: Option<PathBuf>,
    scheduling: Scheduling,
    ticks: Option<PathBuf>,
    max_ticks: Option<u32>,
    max_kv: usize,
    device: usize,
    webui: bool,
    port: u16,
    temp: f32,
    seed: u64,
    patches: Vec<String>,
    no_patch: bool,
}

pub(crate) fn run(args: impl Iterator<Item = String>) -> Result<()> {
    let mut args = args.peekable();
    if args
        .peek()
        .is_some_and(|arg| arg == "--help" || arg == "-h")
    {
        args.next();
        if args.next().is_some() {
            return Err(USAGE.into());
        }
        println!("{USAGE}");
        return Ok(());
    }
    let args = parse_args(args)?;
    let interactive = args.ticks.is_none() && io::stdin().is_terminal();
    let mut engine = Multistream::load_with_patches(
        &args.model,
        args.adapter.as_deref(),
        args.max_kv,
        args.device,
        args.layout.as_deref().map(read_layout).transpose()?,
        args.scheduling,
        &args.patches,
        args.no_patch,
    )?;
    if args.webui {
        let tk = engine.clone_tokenizer();
        let active_path = args.adapter.clone().unwrap_or_else(|| "base".to_string());
        let adapters = if let Some(ref p) = args.adapter {
            let discovered = inkspren::webui::discover_adapters(p);
            if discovered.is_empty() {
                vec![inkspren::webui::AdapterEntry {
                    name: Path::new(p)
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("adapter")
                        .to_string(),
                    path: p.clone(),
                }]
            } else {
                discovered
            }
        } else {
            vec![inkspren::webui::AdapterEntry {
                name: "base".to_string(),
                path: "base".to_string(),
            }]
        };
        let seed = if args.seed == 0 {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(1, |d| d.as_nanos() as u64)
        } else {
            args.seed
        };
        inkspren::webui::run_server_with(
            &mut engine,
            tk,
            adapters,
            active_path,
            args.port,
            inkspren::multistream_tick::MsSamplerCfg::new(args.temp, 64, 0.95, 0.0, seed),
        );
        return Ok(());
    }
    let mut driver = Driver::new(engine, args.max_ticks);
    let input: Box<dyn BufRead> = match &args.ticks {
        Some(path) if path.as_os_str() != "-" => Box::new(BufReader::new(open(path)?)),
        _ => Box::new(io::stdin().lock()),
    };
    let stdout = io::stdout();
    let mut out = stdout.lock();
    if interactive {
        run_interactive(&mut driver, input, &mut out)
    } else {
        run_script(&mut driver, input, &mut out)
    }
}

fn read_layout(path: &Path) -> Result<ChannelLayout> {
    let mut bytes = Vec::new();
    File::open(path)?
        .take((MAX_LINE_BYTES + 1) as u64)
        .read_to_end(&mut bytes)?;
    if bytes.len() > MAX_LINE_BYTES {
        return Err("channel layout file exceeds 256 KiB".into());
    }
    Ok(ChannelLayout::from_json(&serde_json::from_slice(&bytes)?)?)
}

fn open(path: &Path) -> Result<File> {
    File::open(path)
        .map_err(|error| format!("could not open ticks {}: {error}", path.display()).into())
}

fn value(option: &str, next: Option<String>) -> Result<String> {
    next.ok_or_else(|| format!("{option} needs a value; {USAGE}").into())
}

fn positive<T>(option: &str, text: String) -> Result<T>
where
    T: std::str::FromStr + PartialOrd + Default,
{
    text.parse()
        .ok()
        .filter(|number| *number > T::default())
        .ok_or_else(|| format!("{option} must be a positive integer, not {text:?}").into())
}

fn parse_args(mut args: impl Iterator<Item = String>) -> Result<Args> {
    let mut model = None;
    let mut adapter = None;
    let mut base = false;
    let mut layout = None;
    let mut scheduling = None;
    let mut ticks = None;
    let mut max_ticks = None;
    let mut max_kv = None;
    let mut device = None;
    let mut webui = false;
    let mut port = 8765u16;
    let mut temp = 0.4f32;
    let mut seed = 0u64;
    let mut patches = Vec::new();
    let mut no_patch = false;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model" if model.is_none() => model = Some(value(&arg, args.next())?),
            "--adapter" if adapter.is_none() => adapter = Some(value(&arg, args.next())?),
            "--base" if !base => base = true,
            "--layout" if layout.is_none() => {
                layout = Some(PathBuf::from(value(&arg, args.next())?))
            }
            "--scheduling" if scheduling.is_none() => {
                scheduling = Some(match value(&arg, args.next())?.as_str() {
                    "adaptive" => Scheduling::Adaptive,
                    "strict" => Scheduling::Strict,
                    _ => return Err("--scheduling must be adaptive or strict".into()),
                });
            }
            "--webui" => webui = true,
            "--port" => {
                webui = true;
                let text = value(&arg, args.next())?;
                port = text
                    .parse()
                    .map_err(|_| format!("--port must be a u16 port, not {text:?}"))?;
            }
            "--temp" => {
                let text = value(&arg, args.next())?;
                temp = text
                    .parse()
                    .map_err(|_| format!("--temp must be a float, not {text:?}"))?;
            }
            "--seed" => {
                let text = value(&arg, args.next())?;
                seed = text
                    .parse()
                    .map_err(|_| format!("--seed must be an integer, not {text:?}"))?;
            }
            "--patch" => {
                let spec = value(&arg, args.next())?;
                if let Some(imsa_path) = spec.strip_prefix("imsa:") {
                    if adapter.is_none() {
                        adapter = Some(imsa_path.to_string());
                    }
                }
                patches.push(spec);
            }
            "--no-patch" => no_patch = true,
            "--drafter" => return Err("--drafter is only supported for single-stream run, chat, and serve".into()),
            "--ticks" if ticks.is_none() => {
                ticks = Some(PathBuf::from(value(&arg, args.next())?));
            }
            "--max-ticks" if max_ticks.is_none() => {
                max_ticks = Some(positive(&arg, value(&arg, args.next())?)?);
            }
            "--max-kv" if max_kv.is_none() => {
                max_kv = Some(positive(&arg, value(&arg, args.next())?)?);
            }
            "--device" if device.is_none() => {
                let text = value(&arg, args.next())?;
                device = Some(
                    text.parse()
                        .map_err(|_| format!("--device must be a GPU ordinal, not {text:?}"))?,
                );
            }
            _ => return Err(format!("unexpected multistream option {arg:?}; {USAGE}").into()),
        }
    }
    let adapter = match (adapter, base) {
        (Some(path), false) => Some(path),
        (None, true) => None,
        (Some(_), true) => {
            return Err(format!("--adapter and --base are exclusive; {USAGE}").into());
        }
        (None, false) => {
            return Err(format!("one of --adapter PATH or --base is required; {USAGE}").into());
        }
    };
    if adapter.is_some() && layout.is_some() {
        return Err(
            "--layout is only supported with --base; the adapter declares its layout".into(),
        );
    }
    Ok(Args {
        model: model.ok_or_else(|| format!("--model PATH is required; {USAGE}"))?,
        adapter,
        layout,
        scheduling: scheduling.unwrap_or_default(),
        ticks,
        max_ticks,
        max_kv: max_kv.unwrap_or(DEFAULT_MAX_KV),
        device: device.unwrap_or(0),
        webui,
        port,
        temp,
        seed,
        patches,
        no_patch,
    })
}

/// One script line: one entry per input channel plus an optional queue interrupt.
#[derive(Debug, PartialEq)]
struct TickLine {
    inputs: Vec<Entry>,
    interrupt: bool,
}

impl TickLine {
    fn idle(inputs: usize) -> Self {
        Self {
            inputs: (0..inputs).map(|_| Entry::Idle).collect(),
            interrupt: false,
        }
    }
}

#[derive(Debug, Default, PartialEq)]
enum Entry {
    #[default]
    Idle,
    Id(u32),
    Text(String),
}

fn parse_line(line: &str, at: &str, vocab: Option<u32>, input_count: usize) -> Result<TickLine> {
    let mut object = match serde_json::from_str::<Value>(line) {
        Ok(Value::Object(object)) => object,
        Ok(other) => return Err(format!("{at}: expected a JSON object, got {other}").into()),
        Err(error) => return Err(format!("{at}: invalid JSON: {error}").into()),
    };
    let inputs = object
        .remove("inputs")
        .ok_or_else(|| format!("{at}: missing \"inputs\""))?;
    let interrupt = match object.remove("interrupt") {
        None => false,
        Some(Value::Bool(flag)) => flag,
        Some(other) => {
            return Err(format!("{at}: \"interrupt\" must be true or false, got {other}").into());
        }
    };
    if let Some((key, _)) = object.into_iter().next() {
        return Err(format!(
            "{at}: unknown key {key:?}; expected \"inputs\" and optional \"interrupt\""
        )
        .into());
    }
    let Value::Array(entries) = inputs else {
        return Err(format!("{at}: \"inputs\" must be an array of {input_count} entries").into());
    };
    if entries.len() != input_count {
        return Err(format!(
            "{at}: \"inputs\" needs {input_count} entries, got {}",
            entries.len()
        )
        .into());
    }
    let parsed = entries
        .into_iter()
        .enumerate()
        .map(|(channel, entry)| parse_entry(entry, channel, at, vocab))
        .collect::<Result<_>>()?;
    Ok(TickLine {
        inputs: parsed,
        interrupt,
    })
}

fn parse_entry(entry: Value, channel: usize, at: &str, vocab: Option<u32>) -> Result<Entry> {
    match entry {
        Value::Null => Ok(Entry::Idle),
        Value::Number(number) => {
            let id = number
                .as_u64()
                .and_then(|id| u32::try_from(id).ok())
                .ok_or_else(|| {
                    format!(
                        "{at}: channel {channel}: token id must be a non-negative integer below 2^32, got {number}"
                    )
                })?;
            if let Some(vocab) = vocab {
                if id >= vocab {
                    return Err(format!(
                        "{at}: channel {channel}: token id {id} is outside the vocabulary of {vocab}"
                    )
                    .into());
                }
            }
            Ok(Entry::Id(id))
        }
        Value::String(text) if text.is_empty() => {
            Err(format!("{at}: channel {channel}: text is empty").into())
        }
        Value::String(text) => Ok(Entry::Text(text)),
        other => Err(format!(
            "{at}: channel {channel}: expected null, a token id, or text, got {other}"
        )
        .into()),
    }
}

/// Resolve one line against the channel queues, one token per channel per tick.
fn resolve(
    queues: &mut [VecDeque<u32>],
    line: TickLine,
    encode: impl Fn(&str) -> Vec<u32>,
) -> Result<Vec<Option<u32>>> {
    if line.interrupt {
        for queue in queues.iter_mut() {
            queue.clear();
        }
    }
    let mut inputs = vec![None; queues.len()];
    for (channel, entry) in line.inputs.into_iter().enumerate() {
        match entry {
            Entry::Idle => {}
            Entry::Id(id) => {
                if !queues[channel].is_empty() {
                    return Err(format!(
                        "channel {channel}: token id {id} queued behind {} pending token(s); tick them out or set \"interrupt\":true",
                        queues[channel].len()
                    )
                    .into());
                }
                inputs[channel] = Some(id);
            }
            Entry::Text(text) => {
                let tokens = encode(&text);
                if tokens.is_empty() {
                    return Err(
                        format!("channel {channel}: text {text:?} encodes to no tokens").into(),
                    );
                }
                queues[channel].extend(tokens);
            }
        }
    }
    for (channel, input) in inputs.iter_mut().enumerate() {
        if input.is_none() {
            *input = queues[channel].pop_front();
        }
    }
    Ok(inputs)
}

/// Control ids the adapter reports, so a control token never contributes text
/// even where the tokenizer does not flag it special.
#[derive(Debug, Default, Clone, Copy)]
struct Control {
    silence: Option<u32>,
    eom: Option<u32>,
}

impl Control {
    fn is_control(self, tokenizer: &Tokenizer, id: u32) -> bool {
        tokenizer.is_special(id) || self.silence == Some(id) || self.eom == Some(id)
    }
}

/// Incremental raw text of the output channels. A multi-byte character
/// split across ticks stays pending until it decodes, and a control token emits
/// no text without dropping a pending fragment.
#[derive(Default)]
struct TextStream {
    pending: Vec<Vec<u8>>,
}

impl TextStream {
    fn observe(&mut self, emitted: &[u32], tokenizer: &Tokenizer, control: Control) -> Vec<String> {
        let mut deltas = Vec::with_capacity(emitted.len());
        for (channel, &id) in emitted.iter().enumerate() {
            let pending = &mut self.pending[channel];
            if !control.is_control(tokenizer, id) {
                pending.extend_from_slice(tokenizer.decode_bytes(id));
            }
            deltas.push(take_text(pending));
        }
        deltas
    }

    fn clear(&mut self) {
        for pending in &mut self.pending {
            pending.clear();
        }
    }
}

/// Take the decodable prefix of `pending`, replacing bytes that can never
/// complete a character.
fn take_text(pending: &mut Vec<u8>) -> String {
    let mut text = String::new();
    loop {
        match std::str::from_utf8(pending) {
            Ok(whole) => {
                text.push_str(whole);
                pending.clear();
                break;
            }
            Err(error) => {
                let valid = error.valid_up_to();
                text.push_str(std::str::from_utf8(&pending[..valid]).expect("valid prefix"));
                match error.error_len() {
                    Some(invalid) => {
                        text.push('\u{FFFD}');
                        pending.drain(..valid + invalid);
                    }
                    None => {
                        pending.drain(..valid);
                        break;
                    }
                }
            }
        }
    }
    text
}

/// What the interactive echo shows for the last finished tick.
struct Echo {
    emitted: Vec<u32>,
    text: Vec<String>,
}

struct Driver {
    engine: Multistream,
    queues: Vec<VecDeque<u32>>,
    text: TextStream,
    last: Option<Echo>,
    ticks: u32,
    n_kv: usize,
    max_ticks: Option<u32>,
    vocab: Option<u32>,
    control: Control,
}

impl Driver {
    fn new(engine: Multistream, max_ticks: Option<u32>) -> Self {
        let config = engine.report_config();
        let id = |key: &str| {
            config
                .get(key)
                .and_then(Value::as_u64)
                .and_then(|id| u32::try_from(id).ok())
        };
        let vocab = id("n_vocab");
        let control = Control {
            silence: id("silence_id"),
            eom: id("eom_id"),
        };
        let queues = vec![VecDeque::new(); engine.layout().inputs().len()];
        let text = TextStream {
            pending: vec![Vec::new(); engine.layout().outputs().len()],
        };
        Self {
            engine,
            queues,
            text,
            last: None,
            ticks: 0,
            n_kv: 0,
            max_ticks,
            vocab,
            control,
        }
    }

    fn step(&mut self, line: TickLine, out: &mut impl Write) -> Result<()> {
        let engine = &self.engine;
        let inputs = resolve(&mut self.queues, line, |text| {
            engine.tokenizer().encode(text, false)
        })?;
        let receipt = self.engine.step(&inputs)?;
        let deltas = self
            .text
            .observe(&receipt.emitted, self.engine.tokenizer(), self.control);
        let value = receipt_json(&receipt, &inputs, &deltas);
        serde_json::to_writer(&mut *out, &value)?;
        out.write_all(b"\n")?;
        out.flush()?;
        self.ticks += 1;
        self.n_kv = receipt.n_kv;
        self.last = Some(Echo {
            emitted: receipt.emitted,
            text: deltas,
        });
        Ok(())
    }

    fn reset(&mut self) -> Result<()> {
        self.engine.reset()?;
        for queue in self.queues.iter_mut() {
            queue.clear();
        }
        self.text.clear();
        Ok(())
    }
}

fn receipt_json(receipt: &TickReceipt, inputs: &[Option<u32>], deltas: &[String]) -> Value {
    let rows: Vec<Value> = receipt
        .rows
        .iter()
        .map(|row| {
            json!({
                "token": row.token,
                "channel": row.channel,
                "position": row.position,
                "key": row.key,
            })
        })
        .collect();
    json!({
        "tick": receipt.tick,
        "inputs": inputs,
        "emitted": receipt.emitted,
        "text_delta": deltas,
        "n_kv": receipt.n_kv,
        "rows": rows,
    })
}

/// Read one line, stopping just past `MAX_LINE_BYTES` so an oversized line is
/// reported instead of truncated or buffered whole.
fn read_bounded(input: &mut impl BufRead, line: &mut Vec<u8>) -> io::Result<usize> {
    line.clear();
    loop {
        let available = input.fill_buf()?;
        if available.is_empty() {
            break;
        }
        let used = memchr::memchr(b'\n', available).map_or(available.len(), |at| at + 1);
        line.extend_from_slice(&available[..used]);
        input.consume(used);
        if line.last() == Some(&b'\n') || line.len() > MAX_LINE_BYTES {
            break;
        }
    }
    Ok(line.len())
}

fn run_script(driver: &mut Driver, mut input: impl BufRead, out: &mut impl Write) -> Result<()> {
    let mut line = Vec::new();
    let mut line_no = 0usize;
    loop {
        let read = read_bounded(&mut input, &mut line)?;
        if read == 0 {
            break;
        }
        line_no += 1;
        let at = format!("line {line_no}");
        if read > MAX_LINE_BYTES {
            return Err(format!("{at}: exceeds {MAX_LINE_BYTES} bytes").into());
        }
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let text = std::str::from_utf8(&line).map_err(|error| format!("{at}: {error}"))?;
        let tick = parse_line(text, &at, driver.vocab, driver.queues.len())?;
        if let Some(max) = driver.max_ticks {
            if driver.ticks >= max {
                return Err(format!(
                    "{at}: script continues past --max-ticks {max}; raise the cap or shorten the script"
                )
                .into());
            }
        }
        driver
            .step(tick, out)
            .map_err(|error| format!("{at}: {error}"))?;
    }
    summary(driver);
    Ok(())
}

fn run_interactive(
    driver: &mut Driver,
    mut input: impl BufRead,
    out: &mut impl Write,
) -> Result<()> {
    let mut line = Vec::new();
    loop {
        if let Some(max) = driver.max_ticks {
            if driver.ticks >= max {
                eprintln!("[multistream] stopped at --max-ticks {max}");
                break;
            }
        }
        eprint!("[tick {}] ", driver.ticks);
        io::stderr().flush()?;
        let read = read_bounded(&mut input, &mut line)?;
        if read == 0 {
            eprintln!();
            break;
        }
        if read > MAX_LINE_BYTES {
            eprintln!("[multistream] line exceeds {MAX_LINE_BYTES} bytes");
            continue;
        }
        let text = std::str::from_utf8(&line).map_err(|error| format!("input line: {error}"))?;
        let trimmed = text.trim();
        let started = driver.ticks;
        match trimmed {
            "" | "/idle" => driver.step(TickLine::idle(driver.queues.len()), out)?,
            "/quit" | "/exit" => break,
            "/interrupt" => {
                for queue in driver.queues.iter_mut() {
                    queue.clear();
                }
                eprintln!("[multistream] queues cleared");
            }
            "/reset" => {
                driver.reset()?;
                eprintln!("[multistream] reset");
            }
            "/config" => eprintln!("{}", driver.engine.report_config()),
            "/help" => eprintln!("{USAGE}"),
            command if command.starts_with('/') => {
                eprintln!("[multistream] unknown command {command:?}; /help lists them");
            }
            line if line.starts_with('{') => {
                let at = format!("tick {}", driver.ticks);
                match parse_line(line, &at, driver.vocab, driver.queues.len()) {
                    Ok(tick) => driver.step(tick, out)?,
                    Err(error) => eprintln!("[multistream] {error}"),
                }
            }
            text => {
                let mut tick = TickLine::idle(driver.queues.len());
                tick.inputs[0] = Entry::Text(text.to_owned());
                driver.step(tick, out)?;
            }
        }
        if driver.ticks != started {
            echo(driver);
        }
    }
    summary(driver);
    Ok(())
}

fn echo(driver: &Driver) {
    let Some(receipt) = &driver.last else {
        return;
    };
    for (channel, (&id, delta)) in receipt.emitted.iter().zip(&receipt.text).enumerate() {
        if !delta.is_empty() {
            let layout = driver.engine.layout();
            eprintln!(
                "  {:16} {id} {delta:?}",
                layout.channels()[layout.outputs()[channel]].name
            );
        }
    }
}

fn summary(driver: &Driver) {
    eprintln!("[multistream] {} ticks, {} keys", driver.ticks, driver.n_kv);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines<'a>(args: &'a [&'a str]) -> impl Iterator<Item = String> + 'a {
        args.iter().map(|arg| String::from(*arg))
    }

    fn parse(script: &str, vocab: Option<u32>) -> Result<TickLine> {
        parse_line(script, "line 1", vocab, 3)
    }

    #[test]
    fn args_require_a_model_and_an_explicit_delta_mode() {
        let args = parse_args(lines(&["--model", "m.gguf", "--base"])).unwrap();
        assert_eq!(args.model, "m.gguf");
        assert_eq!(args.adapter, None);
        assert_eq!(args.max_kv, DEFAULT_MAX_KV);
        assert_eq!(args.device, 0);
        assert_eq!(args.scheduling, Scheduling::Adaptive);
        assert_eq!(
            parse_args(lines(&["--model", "m", "--base", "--scheduling", "strict"]))
                .unwrap()
                .scheduling,
            Scheduling::Strict
        );
        assert!(parse_args(lines(&[
            "--model",
            "m",
            "--base",
            "--scheduling",
            "unknown"
        ]))
        .is_err());

        let args = parse_args(lines(&[
            "--device",
            "2",
            "--adapter",
            "a.imsa",
            "--model",
            "m.gguf",
            "--max-ticks",
            "9",
        ]))
        .unwrap();
        assert_eq!(args.adapter.as_deref(), Some("a.imsa"));
        assert_eq!(args.device, 2);
        assert_eq!(args.max_ticks, Some(9));

        assert!(parse_args(lines(&["--base"])).is_err());
        assert!(parse_args(lines(&["--model", "m.gguf"])).is_err());
        assert!(parse_args(lines(&[
            "--model",
            "m.gguf",
            "--base",
            "--adapter",
            "a.imsa"
        ]))
        .is_err());
        assert!(parse_args(lines(&["--model", "m.gguf", "--base", "--max-ticks", "0"])).is_err());
        assert!(parse_args(lines(&["--model", "m.gguf", "--base", "--max-ticks"])).is_err());
        assert!(parse_args(lines(&["--model", "m.gguf", "--base", "--model", "n.gguf"])).is_err());
        assert!(parse_args(lines(&["--model", "m.gguf", "--base", "--bogus"])).is_err());
        assert_eq!(
            parse_args(lines(&["--model", "m.gguf", "--base", "--device", "0"]))
                .unwrap()
                .device,
            0
        );
        assert!(parse_args(lines(&["--model", "m.gguf", "--base", "--device", "-1"])).is_err());
    }

    #[test]
    fn custom_input_axes_are_not_legacy_padded() {
        let mut queues = vec![VecDeque::new(); 1];
        let line = parse_line(r#"{"inputs":["ab"]}"#, "small", None, 1).unwrap();
        assert_eq!(
            resolve(&mut queues, line, encode_chars).unwrap(),
            [Some(97)]
        );
        assert_eq!(
            resolve(&mut queues, TickLine::idle(1), encode_chars).unwrap(),
            [Some(98)]
        );
        assert!(parse_line(r#"{"inputs":[null,null,null]}"#, "small", None, 1).is_err());
        assert!(parse_line(
            r#"{"inputs":[null,null,null,null,null,42]}"#,
            "large",
            None,
            6
        )
        .is_ok());
        assert!(parse_args(lines(&["--model", "m", "--adapter", "a", "--layout", "l"])).is_err());

        let web = parse_args(lines(&[
            "--model",
            "m.gguf",
            "--patch",
            "imsa:foo.imsa",
            "--patch",
            "loop-escape",
            "--port",
            "9123",
            "--temp",
            "0.6",
            "--seed",
            "42",
        ]))
        .unwrap();
        assert!(web.webui);
        assert_eq!(web.port, 9123);
        assert_eq!(web.adapter.as_deref(), Some("foo.imsa"));
        assert_eq!(web.patches, vec!["imsa:foo.imsa", "loop-escape"]);
        assert_eq!(web.temp, 0.6);
        assert_eq!(web.seed, 42);
    }

    #[test]
    fn lines_accept_idle_ids_text_and_interrupt() {
        let tick = parse(r#"{"inputs":[null,41,"hi there"]}"#, None).unwrap();
        assert_eq!(
            tick.inputs,
            [Entry::Idle, Entry::Id(41), Entry::Text("hi there".into())]
        );
        assert!(!tick.interrupt);

        let tick = parse(r#"{"interrupt":true,"inputs":[7,null,null]}"#, None).unwrap();
        assert_eq!(tick.inputs, [Entry::Id(7), Entry::Idle, Entry::Idle]);
        assert!(tick.interrupt);
    }

    #[test]
    fn lines_reject_bad_shapes_and_tokens() {
        for script in [
            "[]",
            "nope",
            r#"{"input":[null,null,null]}"#,
            r#"{"inputs":[null,null]}"#,
            r#"{"inputs":[null,null,null,null]}"#,
            r#"{"inputs":[null,null,null],"extra":1}"#,
            r#"{"inputs":[null,null,null],"interrupt":1}"#,
            r#"{"inputs":[null,-1,null]}"#,
            r#"{"inputs":[null,1.5,null]}"#,
            r#"{"inputs":[null,{},null]}"#,
            r#"{"inputs":["",null,null]}"#,
        ] {
            assert!(parse(script, None).is_err(), "accepted {script}");
        }
        assert!(parse(r#"{"inputs":[null,200058,null]}"#, Some(200058)).is_err());
        assert!(parse(r#"{"inputs":[null,200057,null]}"#, Some(200058)).is_ok());
        assert!(parse(r#"{"inputs":[null,4000000000,null]}"#, None).is_ok());
        assert!(parse(r#"{"inputs":[null,4294967296,null]}"#, None).is_err());
    }

    fn encode_chars(text: &str) -> Vec<u32> {
        text.chars().map(u32::from).collect()
    }

    #[test]
    fn string_queues_advance_in_parallel_and_interrupts_clear_them() {
        let mut queues = vec![VecDeque::new(); 3];
        let line = TickLine {
            inputs: vec![
                Entry::Text("ab".into()),
                Entry::Idle,
                Entry::Text("xy".into()),
            ],
            interrupt: false,
        };
        assert_eq!(
            resolve(&mut queues, line, encode_chars).unwrap(),
            [Some(u32::from('a')), None, Some(u32::from('x'))]
        );
        assert_eq!(
            resolve(&mut queues, TickLine::idle(3), encode_chars).unwrap(),
            [Some(u32::from('b')), None, Some(u32::from('y'))]
        );
        assert_eq!(
            resolve(&mut queues, TickLine::idle(3), encode_chars).unwrap(),
            [None, None, None]
        );

        let line = TickLine {
            inputs: vec![Entry::Text("ab".into()), Entry::Idle, Entry::Idle],
            interrupt: false,
        };
        resolve(&mut queues, line, encode_chars).unwrap();
        let blocked = TickLine {
            inputs: vec![Entry::Id(9), Entry::Idle, Entry::Idle],
            interrupt: false,
        };
        assert!(resolve(&mut queues, blocked, encode_chars).is_err());
        let interrupt = TickLine {
            inputs: vec![Entry::Id(9), Entry::Idle, Entry::Idle],
            interrupt: true,
        };
        assert_eq!(
            resolve(&mut queues, interrupt, encode_chars).unwrap(),
            [Some(9), None, None]
        );
    }

    #[test]
    fn bounded_reader_stops_at_newlines_eof_and_the_byte_cap() {
        let mut input = &b"a\n\nbc"[..];
        let mut line = Vec::new();
        assert_eq!(read_bounded(&mut input, &mut line).unwrap(), 2);
        assert_eq!(line, b"a\n");
        assert_eq!(read_bounded(&mut input, &mut line).unwrap(), 1);
        assert_eq!(line, b"\n");
        assert_eq!(read_bounded(&mut input, &mut line).unwrap(), 2);
        assert_eq!(line, b"bc");
        assert_eq!(read_bounded(&mut input, &mut line).unwrap(), 0);
        assert!(line.is_empty());

        let oversized = vec![b'x'; MAX_LINE_BYTES + 10];
        let mut input = &oversized[..];
        assert_eq!(
            read_bounded(&mut input, &mut line).unwrap(),
            MAX_LINE_BYTES + 10
        );
    }

    #[test]
    fn text_deltas_keep_fragments_and_replace_broken_bytes() {
        let mut pending = Vec::new();
        pending.extend_from_slice(b"Hel");
        assert_eq!(take_text(&mut pending), "Hel");
        pending.extend_from_slice("lo ".as_bytes());
        pending.extend_from_slice(&"\u{20ac}".as_bytes()[..2]);
        assert_eq!(take_text(&mut pending), "lo ");
        pending.push("\u{20ac}".as_bytes()[2]);
        assert_eq!(take_text(&mut pending), "\u{20ac}");
        assert!(pending.is_empty());

        pending.extend_from_slice(b"\xffz");
        assert_eq!(take_text(&mut pending), "\u{FFFD}z");
        pending.extend_from_slice(&[0x82]);
        assert_eq!(take_text(&mut pending), "\u{FFFD}");
        assert!(pending.is_empty());
    }
}
