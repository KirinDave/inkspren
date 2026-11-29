use crate::{
    policy::{Policy, MAX_JSON_BYTES},
    Result,
};
use serde_json::Value;
use std::ffi::OsString;
use std::fs::File;
use std::io::{self, BufRead, Read, Write};
use std::path::PathBuf;

const USAGE: &str = "usage: inkspren policy --policy FILE (--reference | -m MODEL)";
const MAX_ROW_BYTES: usize = 256 * 1024;

#[derive(Debug, PartialEq)]
enum Mode {
    Reference,
    Native(OsString),
}

struct Args {
    policy: PathBuf,
    mode: Mode,
}

fn parse(mut args: impl Iterator<Item = OsString>) -> Result<Args> {
    let mut policy = None;
    let mut mode = None;
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--policy") if policy.is_none() => {
                policy = Some(PathBuf::from(args.next().ok_or("missing --policy FILE")?));
            }
            Some("--reference") if mode.is_none() => mode = Some(Mode::Reference),
            Some("-m" | "--model") if mode.is_none() => {
                mode = Some(Mode::Native(args.next().ok_or("missing -m MODEL")?));
            }
            _ => return Err(format!("unexpected policy option {arg:?}; {USAGE}").into()),
        }
    }
    Ok(Args {
        policy: policy.ok_or(USAGE)?,
        mode: mode.ok_or(USAGE)?,
    })
}

pub(crate) fn run(args: impl Iterator<Item = OsString>) -> Result<()> {
    let mut args = args.peekable();
    if args
        .peek()
        .is_some_and(|arg| arg == "--help" || arg == "-h")
    {
        args.next();
        if args.next().is_some() {
            return Err(USAGE.into());
        }
        println!("{USAGE}\n\nRead typed {{state, observation, prompt}} rows from stdin; write {{action, state}} rows to stdout.\n--reference needs no model. -m uses native Linux GPU inference.");
        return Ok(());
    }
    let args = parse(args)?;
    run_policy(args)
}

fn run_policy(args: Args) -> Result<()> {
    let path = args.policy.display();
    let source = File::open(&args.policy)
        .map_err(|error| format!("could not open policy {path}: {error}"))?;
    let mut text = String::new();
    source
        .take((MAX_JSON_BYTES + 1) as u64)
        .read_to_string(&mut text)
        .map_err(|error| format!("could not read policy {path}: {error}"))?;
    if text.len() > MAX_JSON_BYTES {
        return Err(format!("policy {path} exceeds {MAX_JSON_BYTES} bytes").into());
    }
    let policy = Policy::parse(&text).map_err(|error| format!("invalid policy {path}: {error}"))?;
    let stdin = io::stdin().lock();
    let stdout = io::stdout().lock();
    match args.mode {
        Mode::Reference => jsonl(stdin, stdout, |line| {
            let tick = policy.parse_tick(line)?;
            Ok(policy.reference(&tick))
        }),
        Mode::Native(model) => native(stdin, stdout, &policy, model),
    }
}

#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    any(feature = "rocm", feature = "cuda")
))]
fn native(stdin: impl BufRead, stdout: impl Write, policy: &Policy, model: OsString) -> Result<()> {
    use crate::gpu::policy_head::NativePolicy;
    let model = model.to_str().ok_or("model path must be UTF-8")?;
    let mut engine = None;
    jsonl(stdin, stdout, |line| {
        let tick = policy.parse_tick(line)?;
        let engine = match &mut engine {
            Some(engine) => engine,
            None => engine.insert(NativePolicy::load(model, policy.compiled())?),
        };
        let categories = engine.decide(&policy.encode(&tick), tick.prompt())?;
        Ok(policy.decode(&categories)?)
    })
}

#[cfg(not(all(
    target_os = "linux",
    target_arch = "x86_64",
    any(feature = "rocm", feature = "cuda")
)))]
fn native(
    _stdin: impl BufRead,
    _stdout: impl Write,
    _policy: &Policy,
    _model: OsString,
) -> Result<()> {
    Err("native policy needs a Linux x86_64 ROCm or CUDA build; use --reference".into())
}

fn jsonl(
    mut read: impl BufRead,
    mut write: impl Write,
    mut decide: impl FnMut(&str) -> Result<Value>,
) -> Result<()> {
    let mut line = Vec::new();
    for number in 1usize.. {
        line.clear();
        let n = (&mut read)
            .take((MAX_ROW_BYTES + 1) as u64)
            .read_until(b'\n', &mut line)?;
        if n == 0 {
            break;
        }
        let response = (|| -> Result<Value> {
            if n > MAX_ROW_BYTES {
                return Err("request exceeds 256 KiB".into());
            }
            decide(std::str::from_utf8(&line)?)
        })()
        .map_err(|error| format!("policy input line {number}: {error}"))?;
        serde_json::to_writer(&mut write, &response)?;
        write.write_all(b"\n")?;
        write.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn values<'a>(args: &'a [&str]) -> impl Iterator<Item = OsString> + 'a {
        args.iter().map(|arg| OsString::from(*arg))
    }
    #[test]
    fn requires_exactly_one_policy_and_mode() {
        assert_eq!(
            parse(values(&["--policy", "p.json", "--reference"]))
                .unwrap()
                .mode,
            Mode::Reference
        );
        assert_eq!(
            parse(values(&["-m", "m.gguf", "--policy", "p.json"]))
                .unwrap()
                .mode,
            Mode::Native("m.gguf".into())
        );
        assert!(parse(values(&[
            "--policy",
            "p.json",
            "--reference",
            "-m",
            "m.gguf"
        ]))
        .is_err());
        assert!(parse(values(&[
            "--policy",
            "p.json",
            "--policy",
            "q.json",
            "--reference"
        ]))
        .is_err());
        assert!(parse(values(&["--policy", "p.json"])).is_err());
    }
    #[test]
    fn bad_lines_preserve_previous_complete_rows() {
        let mut written = Vec::new();
        let err = jsonl(&b"{}\nnope\n{}\n"[..], &mut written, |line| {
            Ok(serde_json::from_str(line)?)
        })
        .unwrap_err();
        assert_eq!(written, b"{}\n");
        assert!(err.to_string().contains("line 2"));
        let err = jsonl(&b"\xff\n"[..], io::sink(), |_| {
            panic!("invalid UTF-8 dispatched")
        })
        .unwrap_err();
        assert!(err.to_string().contains("line 1"));
        let row = vec![b' '; MAX_ROW_BYTES + 1];
        let err = jsonl(&row[..], io::sink(), |_| {
            panic!("oversized request dispatched")
        })
        .unwrap_err();
        assert!(err.to_string().contains("exceeds 256 KiB"));
    }
}
