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

use crate::multistream::{Multistream, TickReceipt};
use crate::{MultistreamGpuError, Result, Tokenizer};
use inkspren_core::MultistreamRun;
use inkspren_core::Opts;
use inkspren_core::multistream::tick::ChannelLayout;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::fs::File;
use std::io::{self, BufRead, BufReader, IsTerminal, Read, Write};
use std::path::Path;

const MAX_LINE_BYTES: usize = 256 * 1024;
const INTERACTIVE_HELP: &str = "commands: /idle, /interrupt, /reset, /config, /help, /quit; a bare line queues on the first input; EOF quits";

/// The Linux tick runner. Everything shared with `serve` arrives in `options`; the arguments
/// are the ones only this command has.
pub(crate) fn run(args: MultistreamRun, options: &Opts) -> Result<()> {
    let interactive = args.tick_script.is_none() && io::stdin().is_terminal();
    let adapter = options.adapter.as_deref().map(|p| p.to_string_lossy().into_owned());
    let mut engine = Multistream::load_with_patches(
        &options.model,
        adapter.as_deref(),
        options.max_kv,
        args.device.unwrap_or(0),
        args.layout.as_deref().map(read_layout).transpose()?,
        args.scheduling.unwrap_or_default(),
        &options.patches,
        options.no_patch,
    )?;
    if args.webui || options.port_configured {
        let tk = engine.clone_tokenizer();
        let active_path = adapter.clone().unwrap_or_else(|| "base".to_string());
        let adapters = if let Some(ref p) = adapter {
            let discovered = inkspren_core::multistream::webui::discover_adapters(p);
            if discovered.is_empty() {
                vec![inkspren_core::multistream::webui::AdapterEntry {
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
            vec![inkspren_core::multistream::webui::AdapterEntry {
                name: "base".to_string(),
                path: "base".to_string(),
            }]
        };
        let seed = if options.seed == 0 {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(1, |d| d.as_nanos() as u64)
        } else {
            options.seed
        };
        inkspren_core::multistream::webui::run_server_with(
            &mut engine,
            tk,
            adapters,
            active_path,
            options.port,
            inkspren_core::multistream::tick::MsSamplerCfg::new(options.temp, options.top_k, options.top_p, options.silence_penalty, seed),
        );
        return Ok(());
    }
    let mut driver = Driver::new(engine, options.max_ticks);
    let input: Box<dyn BufRead> = match &args.tick_script {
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
        return Err(MultistreamGpuError::LayoutFileTooLarge {
            max_bytes: MAX_LINE_BYTES,
        }
        .into());
    }
    ChannelLayout::from_json(&serde_json::from_slice(&bytes)?).map_err(|detail| {
        MultistreamGpuError::InvalidChannelLayout {
            detail: detail.into(),
        }
        .into()
    })
}

fn open(path: &Path) -> Result<File> {
    File::open(path).map_err(|source| {
        MultistreamGpuError::ScriptOpenFailed {
            path: path.display().to_string().into(),
            source,
        }
        .into()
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

fn parse_line(line: &str, line_no: usize, vocab: Option<u32>, input_count: usize) -> Result<TickLine> {
    let mut object = match serde_json::from_str::<Value>(line) {
        Ok(Value::Object(object)) => object,
        Ok(_) => return Err(MultistreamGpuError::ScriptLineNotObject { line: line_no }.into()),
        Err(source) => {
            return Err(MultistreamGpuError::ScriptLineInvalidJson {
                line: line_no,
                source,
            }
            .into());
        }
    };
    let inputs = object.remove("inputs").ok_or(MultistreamGpuError::ScriptLineInvalidField {
        line: line_no,
        field: "inputs",
    })?;
    let interrupt = match object.remove("interrupt") {
        None => false,
        Some(Value::Bool(flag)) => flag,
        Some(_) => {
            return Err(MultistreamGpuError::ScriptLineInvalidField {
                line: line_no,
                field: "interrupt",
            }
            .into());
        }
    };
    if let Some((key, _)) = object.into_iter().next() {
        return Err(MultistreamGpuError::ScriptLineUnknownKey {
            line: line_no,
            key: key.into(),
        }
        .into());
    }
    let Value::Array(entries) = inputs else {
        return Err(MultistreamGpuError::ScriptLineInvalidField {
            line: line_no,
            field: "inputs",
        }
        .into());
    };
    if entries.len() != input_count {
        return Err(MultistreamGpuError::ScriptInputsLengthMismatch {
            line: line_no,
            expected: input_count,
            got: entries.len(),
        }
        .into());
    }
    let parsed = entries
        .into_iter()
        .enumerate()
        .map(|(channel, entry)| parse_entry(entry, channel, line_no, vocab))
        .collect::<Result<_>>()?;
    Ok(TickLine {
        inputs: parsed,
        interrupt,
    })
}

fn parse_entry(entry: Value, channel: usize, line_no: usize, vocab: Option<u32>) -> Result<Entry> {
    match entry {
        Value::Null => Ok(Entry::Idle),
        Value::Number(number) => {
            let id = number
                .as_u64()
                .and_then(|id| u32::try_from(id).ok())
                .ok_or(MultistreamGpuError::ScriptChannelInvalidEntry {
                    line: line_no,
                    channel,
                })?;
            if let Some(vocab) = vocab {
                if id >= vocab {
                    return Err(MultistreamGpuError::ScriptChannelTokenOutOfVocab {
                        line: line_no,
                        channel,
                        id,
                        vocab,
                    }
                    .into());
                }
            }
            Ok(Entry::Id(id))
        }
        Value::String(text) if text.is_empty() => Err(MultistreamGpuError::ScriptChannelEmptyText {
            line: line_no,
            channel,
        }
        .into()),
        Value::String(text) => Ok(Entry::Text(text)),
        _ => Err(MultistreamGpuError::ScriptChannelInvalidEntry {
            line: line_no,
            channel,
        }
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
                    return Err(MultistreamGpuError::ChannelQueueBlocked {
                        channel,
                        id,
                        pending: queues[channel].len(),
                    }
                    .into());
                }
                inputs[channel] = Some(id);
            }
            Entry::Text(text) => {
                let tokens = encode(&text);
                if tokens.is_empty() {
                    return Err(MultistreamGpuError::ChannelEmptyEncoding { channel }.into());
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
        if read > MAX_LINE_BYTES {
            return Err(MultistreamGpuError::ScriptLineTooLarge {
                line: line_no,
                max_bytes: MAX_LINE_BYTES,
            }
            .into());
        }
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let text = std::str::from_utf8(&line).map_err(|source| {
            MultistreamGpuError::ScriptLineInvalidUtf8 {
                line: line_no,
                source,
            }
        })?;
        let tick = parse_line(text, line_no, driver.vocab, driver.queues.len())?;
        if let Some(max) = driver.max_ticks {
            if driver.ticks >= max {
                return Err(MultistreamGpuError::ScriptExceedsMaxTicks {
                    line: line_no,
                    max,
                }
                .into());
            }
        }
        driver.step(tick, out).map_err(|source| {
            MultistreamGpuError::ScriptStepFailed {
                line: line_no,
                source,
            }
        })?;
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
        let text = std::str::from_utf8(&line)?;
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
            "/help" => eprintln!("{INTERACTIVE_HELP}"),
            command if command.starts_with('/') => {
                eprintln!("[multistream] unknown command {command:?}; /help lists them");
            }
            line if line.starts_with('{') => {
                match parse_line(line, driver.ticks as usize, driver.vocab, driver.queues.len()) {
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

    fn parse(script: &str, vocab: Option<u32>) -> Result<TickLine> {
        parse_line(script, 1, vocab, 3)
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
