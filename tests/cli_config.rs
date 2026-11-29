//! The executable's command line, checked from the outside without a model: help scopes and exit
//! codes, the precedence of the command line over `INKSPREN__*` over `inkspren/config.jsonc`, the
//! per-origin warnings for settings the backend ignores, and the typed subcommands. The GPU is
//! masked, the asset cache is offline, and every model path is missing, so nothing loads.

use std::path::PathBuf;
use std::process::{Command, Output};

const MISSING_MODEL: &str = "/nonexistent/inkspren-cli-config-test.gguf";

/// One scratch configuration directory per test.
struct Scratch {
    dir: PathBuf,
}

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("inkspren-cli-config-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self { dir }
    }

    /// `inkspren <args>` with an empty environment for the layers: no inherited `INKSPREN__*`, this
    /// scratch directory as `XDG_CONFIG_HOME`, no asset downloads, and no visible GPU.
    fn inkspren(&self, args: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_inkspren"));
        command
            .args(args)
            .env("XDG_CONFIG_HOME", &self.dir)
            .env("INK_OFFLINE", "1")
            .env("HIP_VISIBLE_DEVICES", "")
            .env("ROCR_VISIBLE_DEVICES", "")
            .env("CUDA_VISIBLE_DEVICES", "");
        for (key, _) in std::env::vars_os() {
            if key.to_string_lossy().starts_with("INKSPREN__") {
                command.env_remove(key);
            }
        }
        command
    }

    fn config(&self, body: &str) -> PathBuf {
        let path = self.dir.join("inkspren").join("config.jsonc");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, body).unwrap();
        path
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.dir).ok();
    }
}

fn run(command: &mut Command) -> Output {
    command.output().unwrap()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

/// Help as a reader sees it: figue 4.0.5 colours its section headers even when stdout is not a
/// terminal, so matching strips those escapes here rather than rewriting the runtime's help.
fn plain(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            for c in chars.by_ref() {
                if c == 'm' {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

#[test]
fn help_is_generated_from_the_schema_at_every_scope_and_exits_zero() {
    let scratch = Scratch::new("help");
    let root = run(&mut scratch.inkspren(&["--help"]));
    assert!(root.status.success(), "{}", stderr(&root));
    let text = plain(&stdout(&root));
    for expected in [
        "USAGE:",
        "--model",
        "--max-tokens",
        "--temp",
        "--patch",
        "--[no-]kv-disk",
        "INKSPREN__",
        "config.jsonc",
        "--cfg <FILE>",
        "--adapter",
        "--port",
        "--parking-ram-mib",
        "run",
        "chat",
        "serve",
        "bench",
        "check",
        "policy",
        "multistream",
        "fork-exact",
    ] {
        assert!(text.contains(expected), "root help lacks {expected:?}");
    }
    for args in [&["-h"][..], &["help"], &[]] {
        let output = run(&mut scratch.inkspren(args));
        assert!(output.status.success(), "{args:?}");
        assert!(plain(&stdout(&output)).contains("USAGE:"), "{args:?}");
    }
    // a subcommand's help is scoped to it and names the settings it uses
    let serve = plain(&stdout(&run(&mut scratch.inkspren(&["serve", "--help"]))));
    assert!(serve.starts_with("inkspren serve"), "{serve}");
    assert!(serve.contains("--parking-") && serve.contains("--adapter"), "{serve}");
    let policy = plain(&stdout(&run(&mut scratch.inkspren(&["policy", "--help"]))));
    assert!(policy.contains("--policy <PATHBUF>") && policy.contains("--[no-]reference") && policy.contains("-m, --model"), "{policy}");
    let multistream = plain(&stdout(&run(&mut scratch.inkspren(&["multistream", "--help"]))));
    assert!(multistream.contains("--tick-script") && multistream.contains("--max-ticks") && multistream.contains("--[no-]base"), "{multistream}");
    let fork = plain(&stdout(&run(&mut scratch.inkspren(&["fork-exact", "--help"]))));
    assert!(fork.contains("--plan <PATHBUF>"), "{fork}");
}

#[test]
fn usage_errors_exit_two_on_stderr_with_stdout_clean() {
    let scratch = Scratch::new("usage");
    for (args, expected) in [
        (vec!["run", "--bogus"], "--bogus"),
        (vec!["frobnicate"], "frobnicate"),
        (vec!["run", "-n", "7"], "unknown flag"),
        (vec!["run", "--temp"], "requires a value"),
        (vec!["run", "--temp", "abc"], "abc"),
        (vec!["run", "--drafter", "bogus"], "bogus"),
        (vec!["run", "--cfg", "/nonexistent/inkspren-cli-config-test.jsonc"], "config file not found"),
        (vec!["policy"], "--policy"),
        (vec!["fork-exact"], "missing required"),
        (vec!["multistream"], "one of --adapter PATH or --base is required"),
        (vec!["run", "--port", "9"], "--port is only supported by serve and multistream"),
        (vec!["run", "--kv-exact", "--kv8"], "--kv-exact cannot be combined with lossy cache options"),
    ] {
        let output = run(&mut scratch.inkspren(&args));
        assert_eq!(output.status.code(), Some(2), "{args:?}");
        assert!(stderr(&output).contains(expected), "{args:?}: {}", stderr(&output));
        assert!(stdout(&output).is_empty(), "{args:?}: stdout must stay clean");
    }
    // unknown keys in the strict layers are errors too
    let output = run(&mut scratch.inkspren(&["run"]).env("INKSPREN__TEMPP", "1"));
    assert_eq!(output.status.code(), Some(2));
    assert!(stderr(&output).contains("INKSPREN__TEMPP") && stderr(&output).contains("Did you mean"), "{}", stderr(&output));
    assert!(stdout(&output).is_empty());
    scratch.config(r#"{"tempp": 1}"#);
    let output = run(&mut scratch.inkspren(&["run"]));
    assert_eq!(output.status.code(), Some(2));
    assert!(stderr(&output).contains("tempp") && stderr(&output).contains("config.jsonc"), "{}", stderr(&output));
}

#[test]
fn command_line_beats_environment_beats_config_file() {
    let scratch = Scratch::new("precedence");
    scratch.config(r#"{"reuse_prefix_tokens": 8}"#);
    let output = run(&mut scratch.inkspren(&["chat", "--model", MISSING_MODEL]));
    assert_eq!(output.status.code(), Some(2), "validation failures are usage errors");
    assert!(stderr(&output).contains("positive multiple of 16"), "{}", stderr(&output));

    let output = run(&mut scratch.inkspren(&["run", "--model", MISSING_MODEL]).env("INKSPREN__REUSE_PREFIX_TOKENS", "32"));
    assert_eq!(output.status.code(), Some(2));
    assert!(stderr(&output).contains("only supported by native GPU chat"), "{}", stderr(&output));

    let output = run(&mut scratch.inkspren(&["chat", "--model", MISSING_MODEL, "--reuse-prefix-tokens", "48"]).env("INKSPREN__REUSE_PREFIX_TOKENS", "8"));
    assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
    assert!(!stderr(&output).contains("multiple of 16"), "{}", stderr(&output));
    assert!(stderr(&output).contains(MISSING_MODEL), "{}", stderr(&output));
}

#[test]
fn an_explicit_cfg_file_is_read_but_the_xdg_file_is_optional() {
    let scratch = Scratch::new("cfg");
    let output = run(&mut scratch.inkspren(&["run", "--model", MISSING_MODEL]));
    assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
    assert!(stderr(&output).contains(MISSING_MODEL), "{}", stderr(&output));
    let path = scratch.config("{ // JSONC: comments allowed\n \"local_slots\": true }");
    let output = run(&mut scratch.inkspren(&["run", "--cfg", path.to_str().unwrap(), "--model", MISSING_MODEL]));
    assert_eq!(output.status.code(), Some(2));
    assert!(stderr(&output).contains("--local-slots is only supported by native GPU chat"), "{}", stderr(&output));
}

#[test]
fn ignored_settings_warn_once_per_origin_and_defaults_never_do() {
    let scratch = Scratch::new("warnings");
    // command line
    let output = run(&mut scratch.inkspren(&["run", "--model", MISSING_MODEL, "--kv-disk"]));
    assert_eq!(output.status.code(), Some(1));
    let err = stderr(&output);
    assert!(err.contains("[inkspren] --kv-disk (command line) is ignored on ROCm; the GPU pager keeps exact K/V"), "{err}");
    assert_eq!(err.matches("is ignored on").count(), 1, "{err}");
    assert!(stdout(&output).is_empty());
    // environment
    let output = run(&mut scratch.inkspren(&["run", "--model", MISSING_MODEL]).env("INKSPREN__KV_DISK", "true"));
    assert!(stderr(&output).contains("[inkspren] INKSPREN__KV_DISK (environment) is ignored on ROCm;"), "{}", stderr(&output));
    // config file
    scratch.config(r#"{"kv_disk": true}"#);
    let output = run(&mut scratch.inkspren(&["run", "--model", MISSING_MODEL]));
    let err = stderr(&output);
    assert!(err.contains("[inkspren] kv_disk (config.jsonc) is ignored on ROCm;"), "{err}");
    assert!(stdout(&output).is_empty());
    // defaults: nothing to report
    std::fs::remove_file(scratch.dir.join("inkspren").join("config.jsonc")).unwrap();
    let output = run(&mut scratch.inkspren(&["run", "--model", MISSING_MODEL]));
    assert!(!stderr(&output).contains("is ignored on"), "{}", stderr(&output));
    // a setting the backend uses never warns
    let output = run(&mut scratch.inkspren(&["serve", "--model", MISSING_MODEL, "--port", "0", "--adapter", "a.imsa"]));
    assert!(stderr(&output).contains("--adapter (command line) is ignored on ROCm"), "{}", stderr(&output));
    assert!(!stderr(&output).contains("--port"), "{}", stderr(&output));
}

#[test]
fn an_unreadable_prompt_file_reports_path_and_cause() {
    let scratch = Scratch::new("prompt-file");
    let output = run(&mut scratch.inkspren(&["run", "--model", MISSING_MODEL, "--file", "/nonexistent/inkspren-prompt.txt"]));
    assert_eq!(output.status.code(), Some(1));
    let err = stderr(&output);
    assert!(err.contains("/nonexistent/inkspren-prompt.txt") && err.contains("No such file or directory (os error 2)"), "{err}");
    assert!(stdout(&output).is_empty());
}

#[test]
fn legacy_invocations_parse_in_full_spellings_without_a_model() {
    let scratch = Scratch::new("legacy");
    let prompt_file = scratch.dir.join("prompt.txt");
    std::fs::write(&prompt_file, "hello from a file").unwrap();
    for args in [
        vec!["run", "--model", MISSING_MODEL, "--max-tokens", "7", "--temp", "0", "--greedy", "--ctx", "64", "--quiet", "--kv8", "--patch", "loop-escape", "--patch", "off", "--drafter", "off", "--effort", "low", "--system", "s", "--top-p", "0.5", "--top-k", "7", "--seed", "41", "--hide-thinking", "--raw"],
        vec!["run", "--prompt", "hi", "--ctx", "64", "--file", prompt_file.to_str().unwrap(), "--model", MISSING_MODEL],
        vec!["bench", "--model", MISSING_MODEL, "--max-tokens", "0"],
        vec!["chat", "--model", MISSING_MODEL, "--loopcd", "off"],
        vec!["check", "--model", MISSING_MODEL, "--reference", "ref/dump"],
        vec!["run", "--model", MISSING_MODEL, "--profile", "reference", "--kv4", "sparse"],
        vec!["run", "--model", MISSING_MODEL, "--kv-exact"],
        vec!["run", "--model", MISSING_MODEL, "--kv-v8-on-spill", "--no-patch"],
    ] {
        let output = run(&mut scratch.inkspren(&args));
        assert_eq!(output.status.code(), Some(1), "{args:?}: {}", stderr(&output));
        let stderr = stderr(&output);
        assert!(stderr.contains(MISSING_MODEL), "{args:?}: {}", stderr);
        assert!(!stderr.contains("unknown flag") && !stderr.contains("unexpected argument"), "{args:?}: {}", stderr);
    }
}

#[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
#[test]
fn serve_settings_and_multistream_scope() {
    let scratch = Scratch::new("serve");
    let output = run(&mut scratch.inkspren(&[
        "serve", "--model", MISSING_MODEL, "--port", "0", "--parking-ram-mib", "1", "--parking-sessions", "2",
        "--parking-device-after", "3", "--parking-disk", "/tmp", "--parking-disk-mib", "4", "--parking-disk-after", "5",
        "--active-requests", "2", "--active-kv-mib", "100", "--admitted-requests", "4", "--output-buffer-kib", "8",
        "--tool-prefix-file", "f.txt",
    ]));
    assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
    assert!(stderr(&output).contains(MISSING_MODEL), "{}", stderr(&output));
    for (flag, takes_value) in [
        ("--system", true), ("--raw", false), ("--prompt", true), ("--file", true),
        ("-q", false), ("--hide-thinking", false), ("--stop", true),
    ] {
        let mut args = vec!["serve", "--model", MISSING_MODEL, flag];
        if takes_value {
            args.push("x");
        }
        let output = run(&mut scratch.inkspren(&args));
        assert_eq!(output.status.code(), Some(2), "{flag}");
        assert!(stderr(&output).contains("unknown flag") || stderr(&output).contains("not supported by serve"), "{flag}: {}", stderr(&output));
    }
    scratch.config(r#"{"system": "from the file", "quiet": true}"#);
    let output = run(&mut scratch.inkspren(&["serve", "--model", MISSING_MODEL]));
    assert!(!stderr(&output).contains("not supported by serve"), "{}", stderr(&output));
    let output = run(&mut scratch.inkspren(&["multistream", "--base", "--model", MISSING_MODEL]));
    assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
}

#[test]
fn cartridge_actions_report_ignored_settings_by_origin_and_name_the_unreadable_path() {
    let scratch = Scratch::new("cartridge");
    let output = run(&mut scratch.inkspren(&["cartridge", "inspect", "/nonexistent/cartridge.ikv", "--temp", "0.7"]));
    assert_eq!(output.status.code(), Some(1));
    let err = stderr(&output);
    assert!(err.contains("[inkspren] --temp (command line) is ignored by cartridge inspect;"), "{err}");
    assert!(err.contains("/nonexistent/cartridge.ikv") && err.contains("No such file or directory (os error 2)"), "{err}");
    assert!(stdout(&output).is_empty());
    let output = run(&mut scratch.inkspren(&["cartridge", "inspect"]).env("INKSPREN__MODEL", "q4"));
    assert_eq!(output.status.code(), Some(2), "inspect without paths is a usage error");
    assert!(!stderr(&output).contains("is ignored by cartridge"), "a validation failure comes first: {}", stderr(&output));
    scratch.config(r#"{"model": "q4", "effort": "low"}"#);
    let output = run(&mut scratch.inkspren(&["cartridge", "inspect", "/nonexistent/cartridge.ikv"]));
    let err = stderr(&output);
    assert!(err.contains("[inkspren] model (config.jsonc) is ignored by cartridge inspect;") && err.contains("[inkspren] effort (config.jsonc) is ignored by cartridge inspect;"), "{err}");
    let output = run(&mut scratch.inkspren(&["cartridge", "--help"]));
    assert!(output.status.success());
    let help = plain(&stdout(&output));
    for action in ["inspect", "pack", "read", "verify"] {
        assert!(help.contains(action), "{action}");
    }
    assert!(help.contains("task-bench\n            Run the long-context cartridge task benchmark (Metal)."), "actions name their backend: {help}");
    let output = run(&mut scratch.inkspren(&["cartridge", "task-bench"]));
    assert_eq!(output.status.code(), Some(1));
    assert!(stderr(&output).contains("unavailable on this backend"), "{}", stderr(&output));
}

#[test]
fn the_cli_document_names_real_flags_and_every_setting_is_documented() {
    let scratch = Scratch::new("docs");
    let mut help = plain(&stdout(&run(&mut scratch.inkspren(&["--help"]))));
    for scope in ["serve", "policy", "multistream", "fork-exact", "cartridge"] {
        help.push_str(&plain(&stdout(&run(&mut scratch.inkspren(&[scope, "--help"])))));
    }
    let help = help.replace("--[no-]", "--");
    // the migration section names the old flags on purpose; everything else must be live
    let documented = include_str!("../docs/cli.md").split("## Grammar changes").next().unwrap();
    fn flag(text: &str) -> &str {
        text.split(|c: char| !c.is_ascii_alphanumeric() && c != '-').next().unwrap_or("")
    }
    for token in documented.split(|c: char| c.is_whitespace() || c == '`' || c == '|') {
        let name = flag(token);
        if name.len() > 2 && name.starts_with("--") && name[2..].contains(|c: char| c.is_ascii_alphabetic()) {
            assert!(help.contains(name), "docs/cli.md names {name}, which the executable does not have");
        }
    }
    let source = include_str!("../src/startup.rs");
    let fields = source.split("pub(crate) struct Settings {").nth(1).unwrap().split("pub(crate) struct Cli").next().unwrap();
    for line in fields.lines().filter(|l| l.trim_start().starts_with("pub(crate) ")) {
        let field = line.trim_start().strip_prefix("pub(crate) ").unwrap().split(':').next().unwrap();
        assert!(documented.contains(&format!("--{}", field.replace('_', "-"))), "setting {field} is not in docs/cli.md");
    }
}
