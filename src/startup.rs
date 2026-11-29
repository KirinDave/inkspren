//! Typed, layered startup configuration for the executable.
//!
//! Figue derives the command line from [`Cli`]. Every field of [`Startup`] is a flag, an environment
//! variable (`INKSPREN__<FIELD>`), and a key of the optional JSONC config file; the command line wins
//! over the environment, the environment over the file, and the file over the defaults declared here.
//! `--cfg PATH` names a file explicitly and fails when it does not exist; without it the XDG path
//! `$XDG_CONFIG_HOME/inkspren/config.jsonc` is used when present. Sampling overrides that arrive with an
//! HTTP request are the service's own concern and never touch this module.

use facet::Facet;
use figue::{self as args, Driver, DriverError, HelpConfig, MockEnv};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// The optional configuration file, relative to the XDG configuration home.
pub(crate) const CONFIG_FILE: &str = "inkspren/config.jsonc";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Facet)]
#[repr(u8)]
pub(crate) enum Command {
    /// interactive multi-turn chat (KV cache reused across turns)
    Chat,
    /// one prompt, streamed
    Run,
    /// opt-in loopback service (Messages on Linux; Multi-Stream on Metal)
    Serve,
    /// greedy prefill + decode benchmark
    Bench,
    /// compare logits against a llama.cpp reference dump (tools/ref_logits)
    Check,
    /// print this help
    Help,
}

impl Command {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Run => "run",
            Self::Serve => "serve",
            Self::Bench => "bench",
            Self::Check => "check",
            Self::Help => "help",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Facet)]
#[repr(u8)]
pub(crate) enum DrafterChoice {
    #[facet(rename = "auto")]
    #[default]
    Auto,
    #[facet(rename = "dspark")]
    DSpark,
    #[facet(rename = "dflash2")]
    DFlash2,
    #[facet(rename = "off")]
    Off,
}

impl DrafterChoice {
    pub(crate) fn explicit(self) -> bool {
        matches!(self, Self::DSpark | Self::DFlash2)
    }
}

/// Every startup option. Doc comments are the help text; defaults are the lowest layer.
#[derive(Debug, Facet)]
pub(crate) struct Startup {
    /// named quant (auto, iq3, iq2, q4) or local GGUF path (`-m`)
    #[facet(default = "auto")]
    pub(crate) model: String,
    /// prompt text for run/bench (`-p`)
    #[facet(default = "Write a haiku about the ocean.")]
    pub(crate) prompt: String,
    /// read the prompt from this file instead (`-f`)
    #[facet(default)]
    pub(crate) file: Option<PathBuf>,
    /// max new tokens (`-n`); omitted means the command's own default (2048, bench 128)
    #[facet(default)]
    pub(crate) n: Option<usize>,
    /// logical context cap (`-c`), at least 64; omitted means no configured cap
    #[facet(default)]
    pub(crate) ctx: Option<usize>,
    /// reasoning effort: none|minimal|low|medium|high|xhigh|<0..0.99>
    #[facet(default = "high")]
    pub(crate) effort: String,
    /// system prompt
    #[facet(default)]
    pub(crate) system: String,
    /// temperature; omitted means 1.0, 0 means greedy
    #[facet(default)]
    pub(crate) temp: Option<f32>,
    /// same as --temp 0
    #[facet(default)]
    pub(crate) greedy: bool,
    /// nucleus sampling threshold
    #[facet(default = 0.95f32)]
    pub(crate) top_p: f32,
    /// nucleus sampling candidate count
    #[facet(default = 64)]
    pub(crate) top_k: usize,
    /// sampling seed; 0 (the default) draws one from the clock
    #[facet(default)]
    pub(crate) seed: u64,
    /// do not print the reasoning stream
    #[facet(default)]
    pub(crate) hide_thinking: bool,
    /// do not apply the chat template; print special tokens
    #[facet(default)]
    pub(crate) raw: bool,
    /// suppress token output (`-q`)
    #[facet(default)]
    pub(crate) quiet: bool,
    /// llama.cpp reference dump prefix for check
    #[facet(rename = "ref")]
    #[facet(default)]
    pub(crate) reference: String,
    /// Metal diagnostics: stop after this many steps
    #[facet(default = 1)]
    pub(crate) stop: usize,
    /// 8-bit K/V cache: half the cache memory, NOT exact (Metal's default fp16 cache is exact)
    #[facet(default)]
    pub(crate) kv8: bool,
    /// (Metal) keep half of the exact K/V cache in memory and the older half in a temporary file
    #[facet(default)]
    pub(crate) kv_disk: bool,
    /// attach a runtime implant/patch, repeatable (loop-escape, loopcd, policy:<path>, off, ...)
    #[facet(default)]
    pub(crate) patch: Vec<String>,
    /// disable default runtime implants (e.g. loop-escape)
    #[facet(default)]
    pub(crate) no_patch: bool,
    /// native drafter: auto, dspark, dflash2, or off
    #[facet(default)]
    pub(crate) drafter: DrafterChoice,
    /// up to four private RAM-backed chats with independent sampling (native GPU chat)
    #[facet(default)]
    pub(crate) local_slots: bool,
    /// keep this many tokens' state across /reuse (native GPU chat; positive multiple of 16)
    #[facet(default)]
    pub(crate) reuse_prefix_tokens: Option<usize>,
    /// ROCm/CUDA run/chat/serve guidance: hidden or off
    #[cfg(all(target_os = "linux", target_arch = "x86_64", any(feature = "rocm", feature = "cuda")))]
    #[facet(default)]
    pub(crate) loopcd: Option<crate::guidance::Guidance>,
    /// ROCm/CUDA inference profile: fast or reference
    #[cfg(all(target_os = "linux", target_arch = "x86_64", any(feature = "rocm", feature = "cuda")))]
    #[facet(default)]
    pub(crate) profile: Option<crate::gpu::Profile>,
    /// ROCm/CUDA run/chat/serve: allow lossy V8 on old GPU pages before spill
    #[cfg(all(target_os = "linux", target_arch = "x86_64", any(feature = "rocm", feature = "cuda")))]
    #[facet(default)]
    pub(crate) kv_v8_on_spill: bool,
    /// ROCm run: lossy Full-attention K/V (full or sparse), FP16 sliding window
    #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "rocm"))]
    #[facet(default)]
    pub(crate) kv4: Option<crate::gpu::Kv4Selection>,
    /// ROCm: keep FP16 KV at all context lengths (may page to RAM/file)
    #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "rocm"))]
    #[facet(default)]
    pub(crate) kv_exact: bool,
    /// serve on 127.0.0.1 (0 selects a free port)
    #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
    #[facet(default = 8899)]
    pub(crate) port: u16,
    /// authorize one file snapshot for idle tool-prefix preparation (serve; repeatable)
    #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
    #[facet(default)]
    pub(crate) tool_prefix_file: Vec<PathBuf>,
    /// total host checkpoint budget in MiB (serve; 0 disables)
    #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
    #[facet(default = 512)]
    pub(crate) parking_ram_mib: u64,
    /// retained checkpoint count (serve; at most 64)
    #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
    #[facet(default = 8)]
    pub(crate) parking_sessions: usize,
    /// release idle device KV after this many seconds (serve; 0 disables)
    #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
    #[facet(default = 60)]
    pub(crate) parking_device_after: u64,
    /// opt in to anonymous temporary checkpoints in this directory (serve)
    #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
    #[facet(default)]
    pub(crate) parking_disk: Option<PathBuf>,
    /// total temporary checkpoint budget in MiB (serve)
    #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
    #[facet(default = 2048)]
    pub(crate) parking_disk_mib: u64,
    /// demote after this many seconds idle, or under RAM pressure (serve)
    #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
    #[facet(default = 900)]
    pub(crate) parking_disk_after: u64,
    /// maximum live requests (serve; 1 selects serial)
    #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
    #[facet(default = 3)]
    pub(crate) active_requests: usize,
    /// charged KV/state budget for overlapping requests in MiB (serve)
    #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
    #[facet(default = 2048)]
    pub(crate) active_kv_mib: usize,
    /// cap aggregate live device KV/state in MiB (serve; default: device headroom)
    #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
    #[facet(default)]
    pub(crate) active_device_kv_mib: Option<usize>,
    /// total active and waiting HTTP requests in concurrent mode (serve)
    #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
    #[facet(default = 8)]
    pub(crate) admitted_requests: usize,
    /// per-response queued text bytes in concurrent mode (serve), in KiB
    #[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
    #[facet(default = 64)]
    pub(crate) output_buffer_kib: usize,
}

/// a native inference engine for Thinking Machines Inkling 2 Mini
#[derive(Debug, Facet)]
pub(crate) struct Cli {
    /// print this help and exit
    #[facet(args::named, args::short = 'h', args::help, default)]
    help: bool,
    #[facet(args::subcommand)]
    command: Command,
    #[facet(args::config, args::env_prefix = "INKSPREN")]
    #[facet(flatten)]
    pub(crate) cfg: Startup,
}

/// What `parse` hands back: the typed layers, plus where each field came from.
#[derive(Debug)]
pub(crate) struct Parsed {
    pub(crate) command: Command,
    pub(crate) startup: Startup,
    /// The layers that were read, lowest priority first: file, environment, command line.
    layers: [Option<figue::ConfigValue>; 3],
}

impl Parsed {
    const CLI: usize = 2;

    fn layer<'a>(&'a self, field: &'a str) -> impl Iterator<Item = (usize, &'a figue::ConfigValue)> + 'a {
        self.layers.iter().enumerate().filter_map(move |(index, layer)| {
            layer
                .as_ref()
                .and_then(|layer| layer.get_by_path(&vec!["cfg".to_string(), field.to_string()]))
                .map(|value| (index, value))
        })
    }

    /// Whether `--field` (or its short alias) was given on the command line, as opposed to
    /// coming from the environment, the config file, or a default.
    pub(crate) fn given_on_cli(&self, field: &str) -> bool {
        self.layer(field).any(|(index, _)| index == Self::CLI)
    }

    /// The highest layer that set `field` (0 when none did): file 1, environment 2, command line 3.
    fn rank(&self, field: &str) -> usize {
        self.layer(field).map(|(index, _)| index + 1).max().unwrap_or(0)
    }

    /// Where in its layer `field` was written, in the order the layer was read; ties are impossible.
    fn position(&self, field: &str) -> usize {
        self.layer(field)
            .find_map(|(index, _)| {
                let object = self.layers[index].as_ref()?.get_by_path(&vec!["cfg".to_string()])?;
                let figue::ConfigValue::Object(object) = object else { return None };
                object.value.keys().position(|key| key == field)
            })
            .unwrap_or(usize::MAX)
    }

    /// Whether the prompt comes from `--file` rather than `--prompt`: when both are set, the one
    /// from the higher layer wins and, within one layer, the one written last, as the sequential
    /// parser's last assignment did.
    pub(crate) fn prompt_from_file(&self) -> bool {
        match self.rank("file").cmp(&self.rank("prompt")) {
            std::cmp::Ordering::Greater => true,
            std::cmp::Ordering::Less => false,
            std::cmp::Ordering::Equal => self.rank("file") > 0 && self.position("file") > self.position("prompt"),
        }
    }

    /// The temperature to run with. `--greedy` means 0; when both it and `--temp` are set, the
    /// one from the higher layer wins and, within one layer, the one written last.
    pub(crate) fn temperature(&self) -> f32 {
        match (self.startup.greedy, self.startup.temp) {
            (false, temp) => temp.unwrap_or(1.0),
            (true, None) => 0.0,
            (true, Some(temp)) => match self.rank("greedy").cmp(&self.rank("temp")) {
                std::cmp::Ordering::Greater => 0.0,
                std::cmp::Ordering::Less => temp,
                std::cmp::Ordering::Equal if self.position("greedy") > self.position("temp") => 0.0,
                std::cmp::Ordering::Equal => temp,
            },
        }
    }
}

/// Why parsing stopped before producing a [`Parsed`].
#[derive(Debug)]
pub(crate) enum ParseError {
    /// `--help`, `help`, or no command at all: the caller prints [`help_text`] and exits 0.
    Help,
    /// An invalid invocation; the rendered diagnostics are meant for stderr, exit code 2.
    Usage(String),
    /// Anything else that stopped the configured layers from being read.
    Other(String),
}

/// Short aliases kept from the handwritten parser. Figue 4.0.5 cannot attach a short flag to a
/// field of a flattened configuration root, so these are expanded to their long forms first.
const SHORT_FLAGS: &[(char, &str)] = &[
    ('m', "model"),
    ('p', "prompt"),
    ('f', "file"),
    ('n', "n"),
    ('c', "ctx"),
    ('q', "quiet"),
];

/// Flags that take no value; a token after any other flag is that flag's value, never an alias.
const VALUELESS_FLAGS: &[&str] = &[
    "help",
    "greedy",
    "hide-thinking",
    "raw",
    "quiet",
    "kv8",
    "kv-disk",
    "no-patch",
    "local-slots",
    "kv-v8-on-spill",
    "kv-exact",
];

/// Repeatable list flags. Figue 4.0.5 reads a lone `--patch loop-escape` as a scalar rather than a
/// one-element list, so a flag given exactly once is rewritten to the indexed override it accepts.
const LIST_FLAGS: &[&str] = &["patch", "tool-prefix-file"];

/// The name of a long flag, without `--` and any inline value.
fn flag_name(arg: &str) -> Option<&str> {
    let flag = arg.strip_prefix("--")?;
    Some(flag.split('=').next().unwrap_or(flag))
}

/// Whether the token after `arg` is that flag's value.
fn takes_value(arg: &str) -> bool {
    match flag_name(arg) {
        Some(flag) => !arg.contains('=') && !VALUELESS_FLAGS.contains(&flag) && !flag.starts_with("no-"),
        None => false,
    }
}

/// Rewrite `-m VALUE` as `--model VALUE` (and `-m=VALUE` as `--model=VALUE`).
fn expand_short_flags(argv: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut expects_value = false;
    argv.into_iter()
        .map(|arg| {
            let expanded = (!expects_value)
                .then(|| {
                    let rest = arg.strip_prefix('-')?;
                    if rest.starts_with('-') {
                        return None;
                    }
                    let (letter, inline) = match rest.split_once('=') {
                        Some((letter, inline)) => (letter, Some(inline)),
                        None => (rest, None),
                    };
                    let long = SHORT_FLAGS
                        .iter()
                        .find(|(short, _)| letter.chars().eq(core::iter::once(*short)))
                        .map(|(_, long)| long)?;
                    Some(match inline {
                        Some(inline) => format!("--{long}={inline}"),
                        None => format!("--{long}"),
                    })
                })
                .flatten()
                .unwrap_or(arg);
            expects_value = takes_value(&expanded);
            expanded
        })
        .collect()
}

/// Where each flag was last written, and how often, counting only tokens in flag position.
fn flag_positions(argv: &[String]) -> (HashMap<String, usize>, HashMap<String, usize>) {
    let mut last = HashMap::new();
    let mut count = HashMap::new();
    let mut expects_value = false;
    for (index, arg) in argv.iter().enumerate() {
        if !expects_value {
            if let Some(flag) = flag_name(arg) {
                last.insert(flag.to_string(), index);
                *count.entry(flag.to_string()).or_insert(0) += 1;
            }
        }
        expects_value = takes_value(arg);
    }
    (last, count)
}

/// Rewrite the spellings Figue 4.0.5 cannot derive from a flattened configuration root, keeping the
/// sequential parser's semantics: `-m VALUE` becomes `--model VALUE` (and `-m=VALUE` becomes
/// `--model=VALUE`); a repeatable flag given once becomes `--cfg.patch.0 VALUE`; a scalar or boolean
/// flag given more than once keeps only its last occurrence. Nothing else changes: bundles such as
/// `-qm` and attached values such as `-n7` stay unknown, as before.
fn adapt_argv(argv: impl IntoIterator<Item = String>) -> Vec<String> {
    let argv: Vec<String> = expand_short_flags(argv);
    let (last, count) = flag_positions(&argv);
    let mut expects_value = false;
    let mut skip_value = false;
    argv.into_iter()
        .enumerate()
        .filter_map(|(index, arg)| {
            let flag = (!expects_value).then(|| flag_name(&arg)).flatten().map(str::to_string);
            expects_value = takes_value(&arg);
            if skip_value {
                skip_value = false;
                return None;
            }
            let Some(flag) = flag else { return Some(arg) };
            let repeated = count.get(&flag).copied().unwrap_or(0) > 1;
            if repeated && !LIST_FLAGS.contains(&flag.as_str()) {
                if last[&flag] != index {
                    skip_value = takes_value(&arg);
                    return None;
                }
                return Some(arg);
            }
            let rewrite = (count.get(&flag).copied() == Some(1))
                .then(|| LIST_FLAGS.iter().position(|name| *name == flag))
                .flatten()
                .map(|_| arg.replacen(&format!("--{flag}"), &format!("--cfg.{flag}.0"), 1));
            Some(rewrite.unwrap_or(arg))
        })
        .collect()
}

/// The directory holding [`CONFIG_FILE`] when the XDG convention applies.
pub(crate) fn xdg_config_home() -> Option<PathBuf> {
    std::env::var_os("XDG_CONFIG_HOME")
        .filter(|dir| Path::new(dir).is_absolute())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".config")))
}

/// Help for the whole command line, rendered from the same schema that parses it.
pub(crate) fn help_text() -> String {
    let mut notes = String::from(
        "Configuration layers, highest first: this command line; INKSPREN__<FIELD> environment \
         variables in SCREAMING_SNAKE_CASE (INKSPREN__TEMP; escape a comma inside a text value as \\,); \
         --cfg FILE or $XDG_CONFIG_HOME/inkspren/config.jsonc (JSON with comments); then the defaults \
         shown. A missing explicit --cfg file is an error and the XDG file is optional. A value \
         replaces a lower one as a whole, so a repeated --patch does not extend a list from the \
         environment.",
    );
    #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "rocm"))]
    notes.push_str(" Subcommands with their own options: `inkspren multistream --help`");
    #[cfg(all(
        feature = "serve",
        feature = "rocm-iq3",
        target_os = "linux",
        target_arch = "x86_64"
    ))]
    notes.push_str(", `inkspren fork-exact --help`");
    notes.push_str("; `inkspren policy --help` reads typed policy JSONL.");
    #[cfg(all(target_os = "macos", feature = "metal"))]
    notes.push_str(" Apple Metal release modes (docs/metal-upstream.md): multistream, serve, persona-serve, persona-check, batch, bench-batch, check-batch, prof-batch, kbatch, bench-offload, bench-moe-opt, bench-256k, needle-10m, kv-probe, kv-share-probe.");
    let help = figue::generate_help::<Cli>(&HelpConfig {
        program_name: Some("inkspren".into()),
        version: None,
        description: Some(notes),
        width: 80,
    })
    .replace("Supported file formats: .json.", "Supported file formats: .json, .jsonc (comments).");
    // For a flattened root figue 4.0.5 lists every field twice, as `--field` and again as the
    // dotted override `--cfg.field`; the second list only repeats the first, so it is dropped.
    // It also colours its section headers regardless of the terminal; piped help stays plain.
    let plain = !std::io::IsTerminal::is_terminal(&std::io::stdout());
    let mut help = help
        .lines()
        .fold((String::new(), false), |(mut out, skipping), line| {
            let dotted = line.starts_with("        --cfg.");
            let description = skipping && line.starts_with("            ");
            if dotted || description {
                (out, true)
            } else {
                out.push_str(line.trim_end_matches(['\n', '\r']));
                out.push('\n');
                (out, false)
            }
        })
        .0;
    if plain {
        help = strip_ansi_escapes::strip_str(&help);
    }
    help
}

/// Parse the command line against the environment and the optional config file.
///
/// `None` reads the process environment and looks for no default file; tests pass a [`MockEnv`]
/// and a temporary directory so nothing leaks in from the machine running them.
pub(crate) fn parse(
    argv: impl IntoIterator<Item = String>,
    env: Option<MockEnv>,
    config_home: Option<PathBuf>,
) -> Result<Parsed, ParseError> {
    let builder = args::builder::<Cli>()
        .map_err(|error| ParseError::Other(error.to_string()))?
        .cli(|cli| cli.args(adapt_argv(argv)))
        .env(|env_layer| {
            let env_layer = env_layer.strict();
            match env {
                Some(env) => env_layer.source(env),
                None => env_layer,
            }
        })
        .file(|file| {
            let file = file.format(args::JsoncFormat).strict();
            match config_home.and_then(|dir| dir.join(CONFIG_FILE).into_os_string().into_string().ok()) {
                Some(path) => file.default_paths([path]),
                None => file,
            }
        })
        .build();
    match Driver::new(builder).run().into_result() {
        Ok(output) => {
            output.print_warnings();
            let report = output.report;
            let layers = report.layers;
            Ok(Parsed {
                command: output.value.command,
                startup: output.value.cfg,
                layers: [layers.file.value, layers.env.value, layers.cli.value],
            })
        }
        Err(DriverError::Help { .. }) => Err(ParseError::Help),
        Err(DriverError::Failed { report }) => Err(ParseError::Usage(report.render_pretty())),
        Err(error) => Err(ParseError::Other(error.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn argv(args: &[&str]) -> Vec<String> {
        args.iter().map(|s| s.to_string()).collect()
    }

    fn parse_ok(args: &[&str], env: &[(&str, &str)], config_home: Option<PathBuf>) -> Parsed {
        parse(
            argv(args),
            Some(MockEnv::from_pairs(env.iter().map(|(k, v)| (k.to_string(), v.to_string())))),
            config_home,
        )
        .unwrap_or_else(|error| panic!("{}: {error:?}", args.join(" ")))
    }

    fn parse_err(args: &[&str], env: &[(&str, &str)], config_home: Option<PathBuf>) -> ParseError {
        parse(
            argv(args),
            Some(MockEnv::from_pairs(env.iter().map(|(k, v)| (k.to_string(), v.to_string())))),
            config_home,
        )
        .unwrap_err()
    }

    #[test]
    fn short_aliases_and_lone_list_flags_are_rewritten_only_where_a_flag_is_expected() {
        assert_eq!(
            adapt_argv(argv(&[
                "run", "-m", "q4", "-p", "-m", "-n=7", "-c", "64", "-qm", "-n7", "--prompt=-c", "-f",
                "p.txt", "--patch", "a", "--patch", "b",
            ])),
            // `-p -m` expands to `--prompt -m`, but the later `--prompt=-c` is the one that counts
            argv(&[
                "run", "--model", "q4", "--n=7", "--ctx", "64", "-qm", "-n7",
                "--prompt=-c", "--file", "p.txt", "--patch", "a", "--patch", "b",
            ])
        );
        assert_eq!(
            adapt_argv(argv(&["serve", "--patch=loop-escape", "--system", "--tool-prefix-file"])),
            argv(&[
                "serve", "--cfg.patch.0=loop-escape", "--system", "--tool-prefix-file",
            ])
        );
        assert_eq!(
            adapt_argv(argv(&["serve", "--tool-prefix-file", "f.txt"])),
            argv(&["serve", "--cfg.tool-prefix-file.0", "f.txt"])
        );
        assert_eq!(
            adapt_argv(argv(&["run", "--temp", "0.1", "--ctx=8", "--temp=0.2", "--temp", "0.3", "--ctx", "64", "--raw", "--raw"])),
            argv(&["run", "--temp", "0.3", "--ctx", "64", "--raw"])
        );
    }

    #[test]
    fn no_command_is_help_and_unknown_commands_name_a_suggestion() {
        assert!(matches!(parse_err(&[], &[], None), ParseError::Help));
        match parse_err(&["chatt"], &[], None) {
            ParseError::Usage(report) => assert!(report.contains("chatt"), "{report}"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn explicit_cfg_must_exist_while_the_xdg_file_is_optional() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("missing.jsonc");
        match parse_err(&["run", "--cfg", missing.to_str().unwrap()], &[], None) {
            ParseError::Usage(report) => {
                assert!(report.contains("config file not found"), "{report}")
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(parse_ok(&["run"], &[], Some(dir.path().to_path_buf())).command, Command::Run);
        std::fs::create_dir_all(dir.path().join("inkspren")).unwrap();
        std::fs::write(dir.path().join(CONFIG_FILE), "{ // comments allowed\n \"temp\": 0.25 }").unwrap();
        let parsed = parse_ok(&["run"], &[], Some(dir.path().to_path_buf()));
        assert_eq!(parsed.startup.temp, Some(0.25));
    }

    #[test]
    fn cli_beats_env_beats_file_beats_defaults() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("inkspren")).unwrap();
        std::fs::write(dir.path().join(CONFIG_FILE), r#"{"temp": 0.7, "top_p": 0.1, "n": 5}"#).unwrap();
        let parsed = parse_ok(
            &["run", "--temp", "0"],
            &[("INKSPREN__TEMP", "0.8"), ("INKSPREN__N", "9")],
            Some(dir.path().to_path_buf()),
        );
        assert_eq!(parsed.startup.temp, Some(0.0), "an explicit zero on the CLI wins");
        assert_eq!(parsed.startup.top_p, 0.1, "untouched by the higher layers");
        assert_eq!(parsed.startup.n, Some(9), "the environment beats the file");
        assert!(parsed.given_on_cli("temp") && !parsed.given_on_cli("n") && !parsed.given_on_cli("top_p"));
    }

    #[test]
    fn omitted_optional_values_stay_omitted_and_explicit_zero_is_kept() {
        let parsed = parse_ok(&["run"], &[], None);
        assert_eq!(parsed.startup.temp, None);
        assert_eq!(parsed.startup.n, None);
        assert_eq!(parsed.startup.ctx, None);
        assert_eq!(parse_ok(&["run", "--temp", "0", "-n", "0"], &[], None).startup.temp, Some(0.0));
        assert_eq!(parse_ok(&["run", "-n", "0"], &[], None).startup.n, Some(0));
    }

    #[test]
    fn strict_layers_reject_unknown_keys_and_mistyped_values() {
        match parse_err(&["run"], &[("INKSPREN__TEMPP", "1")], None) {
            ParseError::Usage(report) => assert!(report.contains("INKSPREN__TEMPP"), "{report}"),
            other => panic!("{other:?}"),
        }
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("inkspren")).unwrap();
        std::fs::write(dir.path().join(CONFIG_FILE), r#"{"tempp": 1}"#).unwrap();
        match parse_err(&["run"], &[], Some(dir.path().to_path_buf())) {
            ParseError::Usage(report) => assert!(report.contains("tempp"), "{report}"),
            other => panic!("{other:?}"),
        }
        match parse_err(&["run", "--temp", "abc"], &[], None) {
            ParseError::Usage(report) => assert!(report.contains("abc"), "{report}"),
            other => panic!("{other:?}"),
        }
        match parse_err(&["run", "--bogus"], &[], None) {
            ParseError::Usage(report) => assert!(report.contains("--bogus"), "{report}"),
            other => panic!("{other:?}"),
        }
    }
}
