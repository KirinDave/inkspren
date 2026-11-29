use facet::Facet;
use figue as args;
use crate::{
    policy::{Policy, MAX_JSON_BYTES},
    Result,
};
use serde_json::Value;
use std::fs::File;
use std::io::{self, BufRead, Read, Write};
use std::path::PathBuf;

const MAX_ROW_BYTES: usize = 256 * 1024;

/// `inkspren policy`: evaluate typed policy rows and emit decisions.
#[derive(Clone, Debug, Facet)]
pub(crate) struct PolicyArgs {
    /// Path to the JSON policy definition file.
    #[facet(args::named)]
    pub(crate) policy: PathBuf,
    /// Evaluate on the CPU reference interpreter without loading a model.
    #[facet(args::named, default)]
    pub(crate) reference: bool,
    /// Run native Linux GPU inference with this model.
    #[facet(args::named, args::short = 'm', default)]
    pub(crate) model: Option<String>,
}

impl PolicyArgs {
    pub(crate) fn validate(&self) -> std::result::Result<(), crate::cli::startup::UsageError> {
        match (self.reference, self.model.is_some()) {
            (false, false) => Err(crate::cli::startup::UsageError::PolicyMode),
            (true, true) => Err(crate::cli::startup::UsageError::PolicyModeExclusive),
            _ => Ok(()),
        }
    }
}

pub(crate) fn run(args: PolicyArgs) -> Result<()> {
    run_policy(args)
}

fn run_policy(args: PolicyArgs) -> Result<()> {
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
    match args.model {
        None => jsonl(stdin, stdout, |line| {
            let tick = policy.parse_tick(line)?;
            Ok(policy.reference(&tick))
        }),
        Some(model) => native(stdin, stdout, &policy, &model),
    }
}

#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    any(feature = "rocm", feature = "cuda")
))]
fn native(stdin: impl BufRead, stdout: impl Write, policy: &Policy, model: &str) -> Result<()> {
    use crate::gpu::policy_head::NativePolicy;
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
    _model: &str,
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
    #[test]
    fn requires_exactly_one_policy_and_mode() {
        let policy = PathBuf::from("p.json");
        let args = |reference, model: Option<&str>| PolicyArgs { policy: policy.clone(), reference, model: model.map(String::from) };
        use crate::cli::startup::UsageError;
        assert_eq!(args(true, None).validate(), Ok(()));
        assert_eq!(args(false, Some("m.gguf")).validate(), Ok(()));
        assert_eq!(args(true, Some("m.gguf")).validate(), Err(UsageError::PolicyModeExclusive));
        assert_eq!(args(false, None).validate(), Err(UsageError::PolicyMode));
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
