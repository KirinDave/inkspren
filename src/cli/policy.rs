use eyre::{bail, WrapErr};
use facet::Facet;
use figue as args;
use inkspren_core::policy::{Policy, MAX_JSON_BYTES};
use jane_eyre::Result;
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
        .wrap_err_with(|| format!("could not open policy {path}"))?;
    let mut text = String::new();
    source
        .take((MAX_JSON_BYTES + 1) as u64)
        .read_to_string(&mut text)
        .wrap_err_with(|| format!("could not read policy {path}"))?;
    if text.len() > MAX_JSON_BYTES {
        bail!("policy {path} exceeds {MAX_JSON_BYTES} bytes");
    }
    let policy = Policy::parse(&text).wrap_err_with(|| format!("invalid policy {path}"))?;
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
    any(feature = "rocm", feature = "cuda")
))]
fn native(stdin: impl BufRead, stdout: impl Write, policy: &Policy, model: &str) -> Result<()> {
    use inkspren_gpu::policy_head::NativePolicy;
    let mut engine = None;
    jsonl(stdin, stdout, |line| {
        let tick = policy.parse_tick(line)?;
        let engine = match &mut engine {
            Some(engine) => engine,
            None => engine.insert(
                NativePolicy::load(model, policy.compiled())
                    .map_err(crate::cli::enrich_gpu_error)?,
            ),
        };
        let categories = engine
            .decide(&policy.encode(&tick), tick.prompt())
            .map_err(crate::cli::enrich_gpu_error)?;
        Ok(policy.decode(&categories)?)
    })
}

#[cfg(not(all(
    target_os = "linux",
    any(feature = "rocm", feature = "cuda")
)))]
fn native(
    _stdin: impl BufRead,
    _stdout: impl Write,
    _policy: &Policy,
    _model: &str,
) -> Result<()> {
    bail!("native policy needs a Linux ROCm or CUDA build; use --reference")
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
                bail!("request exceeds 256 KiB");
            }
            decide(std::str::from_utf8(&line)?)
        })()
        .wrap_err_with(|| format!("policy input line {number}"))?;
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
        assert!(format!("{err:#}").contains("exceeds 256 KiB"));
    }
}
