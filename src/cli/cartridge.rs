//! Typed commands for building, inspecting, and using IKV cartridges.
use eyre::{bail, WrapErr};
use facet::Facet;
use figue as args;
use inkspren_core::guidance::Guidance;
use inkspren_core::{ikv, DrafterChoice};
use jane_eyre::Result as CliResult;
use std::path::PathBuf;
#[cfg(all(target_os = "macos", feature = "metal"))]
mod metal;
#[cfg(all(target_os = "linux", feature = "cartridge"))]
mod native;

#[derive(Debug, Facet)]
pub(crate) struct CartridgeArgs {
    #[facet(args::subcommand)]
    command: Action,
}

#[derive(Debug, Facet)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
enum Action {
    /// Inspect one or more cartridges without a model (all builds).
    Inspect {
        #[facet(args::positional, default)]
        paths: Vec<String>,
    },
    /// Compile source files behind the canonical sink (ROCm cartridge or Metal).
    Pack(PackArgs),
    /// Batch-compile every eligible text file in a directory into per-file `.ikv` cartridges (ROCm cartridge).
    PackDir(PackDirArgs),
    /// Answer a question from mounted cartridges or raw sources (ROCm cartridge or Metal).
    Read(ReadArgs),
    /// Verify native dense FP16 cartridge round-trip and continuation (ROCm cartridge).
    Verify(VerifyArgs),
    /// Check Metal round-trip and multi-cartridge stitching parity (Metal).
    Check,
    /// Run the long-context cartridge task benchmark (Metal).
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    TaskBench(BenchArgs),
    /// Launch the interactive cartridge harness (Metal).
    Harness(HarnessArgs),
    /// Launch the interactive cartridge harness (Metal).
    Tui(HarnessArgs),
}

#[derive(Debug, Facet)]
struct PackArgs {
    /// File or directory to compile.
    #[facet(args::named)]
    input: String,
    /// Output cartridge path.
    #[facet(args::named)]
    output: String,
    /// On-disk codec: 3, 4, or 16 (ROCm defaults to 16; Metal defaults to 3).
    #[facet(args::named, default)]
    kv_bits: Option<u32>,
    /// Store one file's text alone, with no frame line and no conditioning prefix, so that
    /// a stream made from the cartridge holds what a prefill of the text holds (Linux cartridge).
    #[facet(args::named, default)]
    plain: bool,
}

#[derive(Debug, Facet)]
struct PackDirArgs {
    /// Directory of source files to pre-index.
    #[facet(args::named)]
    input: String,
    /// Output directory for per-file `.ikv` cartridges.
    #[facet(args::named)]
    output: String,
    /// On-disk codec: 3, 4, or 16 (default 4).
    #[facet(args::named, default)]
    kv_bits: Option<u32>,
    /// Minimum file size in bytes to pack (default 512).
    #[facet(args::named, default = 512)]
    min_bytes: usize,
    /// Maximum tokens per single file to pack (default 65536).
    #[facet(args::named, default = 65536)]
    max_file_tokens: usize,
    /// Wrap each file with `=== FILE: ... ===` header instead of packing raw text.
    #[facet(args::named, default)]
    framed: bool,
}

#[derive(Debug, Facet)]
struct ReadArgs {
    /// Cartridge path; repeat to stitch multiple cartridges in order.
    #[facet(args::named, default)]
    ikv: Vec<String>,
    /// Original file (ROCm); repeat in cartridge order.
    #[facet(args::named, default)]
    source: Vec<String>,
    /// Read a source line range FIRST:LAST, inclusive and 1-based (ROCm).
    #[facet(args::named, default)]
    lines: Option<String>,
    /// Read original sources directly without mounting a cartridge (ROCm).
    #[facet(args::named, default)]
    raw_source: bool,
    /// Confirm that the cartridge was made with these weights, guidance and layout (ROCm).
    #[facet(args::named, default)]
    import_known_cartridge: bool,
    /// Ask an additional question with retained state (ROCm, repeatable).
    #[facet(args::named, default)]
    follow_up: Vec<String>,
    /// Number of tokens to recompute at each seam (Metal).
    #[facet(args::named, default)]
    seam: Option<usize>,
}

#[derive(Debug, Facet)]
struct VerifyArgs {
    /// Small source file to verify.
    #[facet(args::named)]
    input: String,
    /// New cartridge path; never overwrites an existing file.
    #[facet(args::named)]
    output: String,
}

#[derive(Debug, Facet)]
struct BenchArgs {
    /// Sparse attention page budget; zero selects it automatically.
    #[facet(args::named, default)]
    top_k_pages: usize,
    /// JSON report output path.
    #[facet(args::named, default = "/tmp/inkling_task_bench_results.json")]
    output: String,
    /// Also evaluate KV4 cartridges.
    #[facet(args::named, default)]
    with_kv4: bool,
}

#[derive(Debug, Facet)]
struct HarnessArgs {
    /// Workspace root directory.
    #[facet(args::named, default = ".")]
    dir: String,
    /// Shadow cartridge directory; defaults to <dir>/.shadow-ikv.
    #[facet(args::named, default)]
    shadow: Option<String>,
    /// Use dense FP16 rather than sparse live K/V.
    #[facet(args::named, default)]
    dense: bool,
    /// On-disk codec: 3, 4, or 16.
    #[facet(args::named, default = 3)]
    kv_bits: u32,
    /// Sparse in-RAM pool codec: 3 or 4.
    #[facet(args::named, default = 4)]
    pool_bits: u32,
    /// Sparse attention page budget; zero selects it automatically.
    #[facet(args::named, default)]
    top_k_pages: usize,
    /// Allow only file listing and reading.
    #[facet(args::named, default)]
    no_tools: bool,
    /// Disable cartridge caching, background packing, and mounting.
    #[facet(args::named, default)]
    no_ikv: bool,
    /// Disable range slicing but keep whole-file cartridges.
    #[facet(args::named, default)]
    no_slice_ikv: bool,
    /// Enable shell tools in Seatbelt, or disable them with --no-sandbox.
    #[facet(args::named, default)]
    sandbox: Option<bool>,
    /// Also ask approval for read, list, search and delete operations.
    #[facet(args::named, default)]
    strict_edits_only: bool,
    /// Disable idle shadow compilation.
    #[facet(args::named, default)]
    no_shadow: bool,
    /// Use the plain REPL instead of the full-screen terminal UI.
    #[facet(args::named, default)]
    plain: bool,
}

/// Shared layered fields, with None denoting an unset field (not its runtime default).
#[derive(Debug, Default)]
pub(crate) struct CartridgeSettings {
    pub(crate) model: Option<String>,
    pub(crate) ctx: Option<usize>,
    pub(crate) max_tokens: Option<usize>,
    pub(crate) prompt: Option<String>,
    pub(crate) file: Option<PathBuf>,
    pub(crate) system: Option<String>,
    pub(crate) temp: Option<f32>,
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) top_p: Option<f32>,
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) effort: Option<String>,
    pub(crate) loopcd: Option<Guidance>,
    #[cfg_attr(
        not(all(target_os = "linux", feature = "cartridge")),
        allow(dead_code)
    )]
    pub(crate) drafter: Option<DrafterChoice>,
}

impl CartridgeSettings {
    #[cfg(any(
        all(target_os = "linux", feature = "cartridge"),
        all(target_os = "macos", feature = "metal")
    ))]
    fn question(&self) -> CliResult<String> {
        if let Some(path) = &self.file {
            return std::fs::read_to_string(path)
                .wrap_err_with(|| format!("failed to read prompt file `{}`", path.display()));
        }
        Ok(self.prompt.clone().unwrap_or_default())
    }
}

impl CartridgeArgs {
    pub(crate) fn name(&self) -> &'static str {
        match &self.command {
            Action::Inspect { .. } => "inspect",
            Action::Pack(_) => "pack",
            Action::PackDir(_) => "pack-dir",
            Action::Read(_) => "read",
            Action::Verify(_) => "verify",
            Action::Check => "check",
            Action::TaskBench(_) => "task-bench",
            Action::Harness(_) => "harness",
            Action::Tui(_) => "tui",
        }
    }

    /// Whether this action consumes or validates an explicitly set shared field.
    pub(crate) fn uses_setting(&self, setting: &str) -> bool {
        let metal = cfg!(all(target_os = "macos", feature = "metal"));
        let native = cfg!(all(
            target_os = "linux",
            feature = "cartridge"
        ));
        let used = match &self.command {
            Action::Pack(_) | Action::PackDir(_) if native => &["model", "ctx", "loopcd"][..],
            Action::Read(_) if native => &[
                "model",
                "ctx",
                "loopcd",
                "drafter",
                "max_tokens",
                "prompt",
                "file",
                "system",
                "effort",
                "temp",
            ],
            Action::Verify(_) if native => &["model", "ctx", "loopcd", "prompt", "file"],
            Action::Pack(_) if metal => &["model", "ctx", "loopcd"],
            Action::Read(_) if metal => &[
                "model",
                "ctx",
                "loopcd",
                "max_tokens",
                "prompt",
                "file",
                "system",
                "temp",
            ],
            Action::Check if metal => &["model", "ctx", "loopcd", "max_tokens"],
            Action::TaskBench(_) if metal => &["model", "ctx", "loopcd", "max_tokens", "effort"],
            Action::Harness(_) | Action::Tui(_) if metal => &[
                "model",
                "ctx",
                "loopcd",
                "max_tokens",
                "effort",
                "temp",
                "top_p",
            ],
            _ => &[],
        };
        used.contains(&setting)
    }

    pub(crate) fn validate(&self, settings: &CartridgeSettings) -> Result<(), String> {
        let native = cfg!(all(
            target_os = "linux",
            feature = "cartridge"
        ));
        let metal = cfg!(all(target_os = "macos", feature = "metal"));
        let needs_native = native
            && matches!(
                &self.command,
                Action::Pack(_) | Action::PackDir(_) | Action::Read(_) | Action::Verify(_)
            );
        if needs_native {
            if settings.model.as_deref() == Some("") {
                return Err("--model cannot be empty".into());
            }
            if settings.loopcd == Some(Guidance::Off) {
                return Err("ROCm cartridge commands require --loopcd hidden".into());
            }
        }
        if metal && !matches!(&self.command, Action::Inspect { .. }) {
            if settings.loopcd == Some(Guidance::Hidden) {
                return Err("--loopcd hidden is unavailable for Metal cartridge commands".into());
            }
            if settings.ctx.is_some_and(|ctx| ctx > usize::MAX - 63) {
                return Err("--ctx is too large to round up to a multiple of 64".into());
            }
        }
        match &self.command {
            Action::Inspect { paths } if paths.is_empty() => {
                Err("inspect requires at least one cartridge path".into())
            }
            Action::Pack(args) if args.kv_bits.is_some_and(|bits| !matches!(bits, 3 | 4 | 16)) => {
                Err("--kv-bits expects 3, 4, or 16".into())
            }
            Action::Pack(args) if metal && args.plain => {
                Err("--plain requires Linux cartridge pack".into())
            }
            Action::Read(args) if native || metal => {
                if (settings.prompt.as_deref().is_none_or(str::is_empty) && settings.file.is_none())
                    || (metal && args.ikv.is_empty())
                {
                    return Err(
                        "read requires --prompt TEXT or --file PATH, and Metal requires --ikv PATH"
                            .into(),
                    );
                }
                if native {
                    if args.seam.is_some() {
                        return Err("--seam requires Metal cartridge read".into());
                    }
                    if settings.temp.is_some_and(|temp| temp != 0.0) {
                        return Err("ROCm cartridge read is greedy; --temp must be zero".into());
                    }
                    if args.follow_up.iter().any(String::is_empty) {
                        return Err("--follow-up must not be empty".into());
                    }
                    if let Some(lines) = &args.lines {
                        #[cfg(all(
                            target_os = "linux",
                            feature = "cartridge"
                        ))]
                        native::parse_lines(lines).map_err(|error| error.to_string())?;
                        #[cfg(not(all(
                            target_os = "linux",
                            feature = "cartridge"
                        )))]
                        let _ = lines;
                    }
                    if args.raw_source
                        && (args.source.is_empty()
                            || !args.ikv.is_empty()
                            || args.import_known_cartridge)
                    {
                        return Err(
                            "--raw-source requires --source and cannot import or mount cartridges"
                                .into(),
                        );
                    }
                    if !args.raw_source && (args.ikv.is_empty() || !args.import_known_cartridge) {
                        return Err("explicit --ikv import needs --import-known-cartridge and same weights/guidance/layout provenance".into());
                    }
                    if !args.raw_source
                        && !args.source.is_empty()
                        && args.source.len() != args.ikv.len()
                    {
                        return Err(
                            "use one --source per --ikv, in matching attachment order".into()
                        );
                    }
                    if args.lines.is_some() && (args.source.len() != 1 || args.ikv.len() > 1) {
                        return Err("--lines needs one --source and at most one --ikv".into());
                    }
                } else if args.raw_source
                    || args.import_known_cartridge
                    || args.lines.is_some()
                    || !args.source.is_empty()
                    || !args.follow_up.is_empty()
                {
                    return Err("--raw-source, --import-known-cartridge, --lines, --source and --follow-up require ROCm cartridge read".into());
                }
                Ok(())
            }
            Action::Verify(_)
                if native
                    && settings.prompt.as_deref().is_none_or(str::is_empty)
                    && settings.file.is_none() =>
            {
                Err("verify requires --prompt TEXT or --file PATH".into())
            }
            Action::Harness(args) | Action::Tui(args)
                if !matches!(args.kv_bits, 3 | 4 | 16) || !matches!(args.pool_bits, 3 | 4) =>
            {
                Err("--kv-bits expects 3, 4, or 16; --pool-bits expects 3 or 4".into())
            }
            Action::Harness(args) | Action::Tui(args) if args.dense && args.top_k_pages != 0 => {
                Err("--top-k-pages requires the sparse Metal harness".into())
            }
            _ => Ok(()),
        }
    }
}

fn inspect(paths: Vec<String>) -> CliResult<()> {
    let mut failed = false;
    for (index, path) in paths.iter().enumerate() {
        if index != 0 {
            println!();
        }
        if let Err(error) = ikv::inspect_ikv(path) {
            eprintln!("[ikv] inspect {path}: {error}");
            failed = true;
        }
    }
    if failed {
        return Err(crate::cli::startup::StartupError::Reported.into());
    }
    Ok(())
}

pub(crate) fn run(args: CartridgeArgs, settings: CartridgeSettings) -> CliResult<()> {
    let action = args.name();
    match (args.command, settings) {
        (Action::Inspect { paths }, _) => inspect(paths),
        #[cfg(all(target_os = "linux", feature = "cartridge"))]
        (Action::Pack(args), settings) => native::pack_command(args, settings),
        #[cfg(all(target_os = "linux", feature = "cartridge"))]
        (Action::PackDir(args), settings) => native::pack_dir_command(args, settings),
        #[cfg(all(target_os = "linux", feature = "cartridge"))]
        (Action::Read(args), settings) => native::read_command(args, settings),
        #[cfg(all(target_os = "linux", feature = "cartridge"))]
        (Action::Verify(args), settings) => native::verify_command(args, settings),
        #[cfg(all(target_os = "macos", feature = "metal"))]
        (Action::Pack(args), settings) => metal::pack(args, settings).map_err(crate::cli::enrich_core_error),
        #[cfg(all(target_os = "macos", feature = "metal"))]
        (Action::Read(args), settings) => metal::read(args, settings).map_err(crate::cli::enrich_core_error),
        #[cfg(all(target_os = "macos", feature = "metal"))]
        (Action::Check, settings) => metal::check(settings).map_err(crate::cli::enrich_core_error),
        #[cfg(all(target_os = "macos", feature = "metal"))]
        (Action::TaskBench(args), settings) => metal::task_bench(args, settings).map_err(crate::cli::enrich_core_error),
        #[cfg(all(target_os = "macos", feature = "metal"))]
        (Action::Harness(args) | Action::Tui(args), settings) => metal::harness(args, settings).map_err(crate::cli::enrich_core_error),
        _ => bail!("cartridge {action} is unavailable on this backend; see cartridge --help for backend requirements"),
    }
}

#[cfg(all(
    test,
    target_os = "linux",
    feature = "cartridge"
))]
mod tests {
    use super::*;

    #[test]
    fn read_requires_explicit_import_and_does_not_mix_raw_sources_with_mounts() {
        let settings = CartridgeSettings {
            model: Some("model.gguf".into()),
            prompt: Some("Summarize the source.".into()),
            ..CartridgeSettings::default()
        };
        let validate = |raw_source, import_known_cartridge, ikv: Vec<String>| {
            CartridgeArgs {
                command: Action::Read(ReadArgs {
                    ikv,
                    source: vec!["source.txt".into()],
                    lines: None,
                    raw_source,
                    import_known_cartridge,
                    follow_up: vec![],
                    seam: None,
                }),
            }
            .validate(&settings)
        };

        let cartridge = || vec!["source.ikv".into()];
        assert!(validate(true, false, vec![]).is_ok());
        assert!(validate(true, false, cartridge()).is_err());
        assert!(validate(false, false, cartridge()).is_err());
        assert!(validate(false, true, cartridge()).is_ok());
    }

    #[test]
    fn pack_plain_refuses_a_directory_before_it_loads_a_model() {
        let args = |plain| PackArgs {
            input: env!("CARGO_MANIFEST_DIR").into(),
            output: "/nonexistent/out.ikv".into(),
            kv_bits: None,
            plain,
        };
        // The model does not exist, so an error that names the input came before the load.
        let settings = || CartridgeSettings {
            model: Some("/nonexistent/model.gguf".into()),
            ..Default::default()
        };
        let error = native::pack_command(args(true), settings()).unwrap_err().to_string();
        assert!(error.contains("--plain packs one file"), "{error}");
        let error = native::pack_command(args(false), settings()).unwrap_err().to_string();
        assert!(!error.contains("--plain"), "{error}");
    }
}
