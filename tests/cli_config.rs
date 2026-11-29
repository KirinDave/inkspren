//! The executable's configuration layers, checked from the outside without a model: help and exit
//! codes, and the precedence of the command line over `INKSPREN__*` over `inkspren/config.jsonc`, observed
//! through the validation the parser applies before anything is loaded.

use std::path::PathBuf;
use std::process::{Command, Output};

/// One scratch configuration directory per test, with the asset cache offline so `auto` never
/// downloads and a local model path that does not exist stops the run after parsing.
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
    /// scratch directory as `XDG_CONFIG_HOME`, no asset downloads.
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

const MISSING_MODEL: &str = "/nonexistent/inkling-cli-config-test.gguf";

fn run(command: &mut Command) -> Output {
    command.output().unwrap()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

#[test]
fn help_is_generated_from_the_schema_and_exits_zero() {
    let scratch = Scratch::new("help");
    for args in [&["--help"][..], &["-h"], &["help"], &[], &["serve", "--help"], &["run", "--help"]] {
        let output = run(&mut scratch.inkspren(args));
        let text = stdout(&output);
        assert!(output.status.success(), "{args:?}: {}", stderr(&output));
        assert!(!text.contains('\x1b'), "{args:?}: piped help must be plain text");
        assert!(text.contains(".jsonc"), "{args:?}: help names the JSONC config format");
        assert!(!text.contains("--cfg.temp"), "{args:?}: help must not repeat every flag as --cfg.*");
        for expected in [
            "USAGE:",
            "--model",
            "--temp",
            "--n <USIZE>",
            "--patch",
            "--[no-]kv-disk",
            "INKSPREN__",
            "config.jsonc",
            "--cfg <FILE>",
            "run",
            "chat",
            "serve",
            "bench",
            "check",
            "policy",
        ] {
            assert!(text.contains(expected), "{args:?}: help lacks {expected:?}\n{text}");
        }
    }
}

#[test]
fn invalid_invocations_exit_two_with_the_offending_input() {
    let scratch = Scratch::new("invalid");
    for (args, expected) in [
        (vec!["run", "--bogus"], "--bogus"),
        (vec!["frobnicate"], "frobnicate"),
        (vec!["run", "--temp"], "requires a value"),
        (vec!["run", "--temp", "abc"], "abc"),
        (vec!["run", "--drafter", "bogus"], "bogus"),
        (vec!["run", "--cfg", "/nonexistent/inky-cli-config-test.jsonc"], "config file not found"),
    ] {
        let output = run(&mut scratch.inkspren(&args));
        assert_eq!(output.status.code(), Some(2), "{args:?}");
        assert!(stderr(&output).contains(expected), "{args:?}: {}", stderr(&output));
    }
    let output = run(scratch.inkspren(&["run"]).env("INKSPREN__TEMPP", "1"));
    assert_eq!(output.status.code(), Some(2));
    assert!(stderr(&output).contains("INKSPREN__TEMPP"), "{}", stderr(&output));
    scratch.config(r#"{"tempp": 1}"#);
    let output = run(&mut scratch.inkspren(&["run", "-m", MISSING_MODEL]));
    assert_eq!(output.status.code(), Some(2));
    assert!(stderr(&output).contains("tempp"), "{}", stderr(&output));
}

#[test]
fn command_line_beats_environment_beats_config_file() {
    let scratch = Scratch::new("precedence");
    scratch.config(r#"{"reuse_prefix_tokens": 8}"#);
    let output = run(&mut scratch.inkspren(&["chat", "-m", MISSING_MODEL]));
    assert_eq!(output.status.code(), Some(2), "validation failures are usage errors");
    assert!(stderr(&output).contains("positive multiple of 16"), "{}", stderr(&output));

    let output = run(scratch.inkspren(&["run", "-m", MISSING_MODEL]).env("INKSPREN__REUSE_PREFIX_TOKENS", "32"));
    assert_eq!(output.status.code(), Some(2));
    assert!(stderr(&output).contains("only supported by native GPU chat"), "{}", stderr(&output));

    let output = run(scratch.inkspren(&["chat", "-m", MISSING_MODEL, "--reuse-prefix-tokens", "48"]).env("INKSPREN__REUSE_PREFIX_TOKENS", "8"));
    assert_eq!(output.status.code(), Some(1));
    assert!(!stderr(&output).contains("multiple of 16"), "{}", stderr(&output));
    assert!(stderr(&output).contains(MISSING_MODEL), "{}", stderr(&output));
}

#[test]
fn an_explicit_cfg_file_is_read_but_the_xdg_file_is_optional() {
    let scratch = Scratch::new("cfg");
    let output = run(&mut scratch.inkspren(&["run", "-m", MISSING_MODEL]));
    assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
    assert!(stderr(&output).contains(MISSING_MODEL), "{}", stderr(&output));
    let path = scratch.config("{ // JSONC: comments allowed\n \"local_slots\": true }");
    let output = run(&mut scratch.inkspren(&["run", "--cfg", path.to_str().unwrap(), "-m", MISSING_MODEL]));
    assert_eq!(output.status.code(), Some(2));
    assert!(stderr(&output).contains("--local-slots is only supported by native GPU chat"), "{}", stderr(&output));
}

#[test]
fn legacy_invocations_parse_without_a_model() {
    let scratch = Scratch::new("legacy");
    let prompt_file = scratch.dir.join("prompt.txt");
    std::fs::write(&prompt_file, "hello from a file").unwrap();
    for args in [
        vec!["run", "-m", MISSING_MODEL, "-n", "7", "--temp", "0", "--greedy", "-c", "64", "-q", "--kv8", "--patch", "loop-escape", "--patch", "off", "--drafter", "off", "--effort", "low", "--system", "s", "--top-p", "0.5", "--top-k", "7", "--seed", "41", "--hide-thinking", "--stop", "3", "--raw"],
        vec!["run", "--model", MISSING_MODEL, "--prompt", "hi", "--ctx", "64", "--file", prompt_file.to_str().unwrap()],
        vec!["--temp", "0.3", "run", "-m", MISSING_MODEL, "-n=7"],
        vec!["bench", "-m", MISSING_MODEL, "-n", "0"],
        vec!["chat", "-m", MISSING_MODEL, "--loopcd", "off"],
        vec!["check", "-m", MISSING_MODEL, "--ref", "ref/dump"],
        vec!["run", "-m", MISSING_MODEL, "--profile", "reference", "--kv4", "sparse"],
        vec!["run", "-m", MISSING_MODEL, "--kv-exact"],
        vec!["run", "-m", MISSING_MODEL, "--kv-v8-on-spill", "--no-patch"],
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
fn serve_options_and_its_command_line_only_restrictions() {
    let scratch = Scratch::new("serve");
    let output = run(&mut scratch.inkspren(&[
        "serve", "-m", MISSING_MODEL, "--port", "0", "--parking-ram-mib", "1", "--parking-sessions", "2",
        "--parking-device-after", "3", "--parking-disk", "/tmp", "--parking-disk-mib", "4", "--parking-disk-after", "5",
        "--active-requests", "2", "--active-kv-mib", "100", "--admitted-requests", "4", "--output-buffer-kib", "8",
        "--tool-prefix-file", "f.txt",
    ]));
    assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
    assert!(stderr(&output).contains(MISSING_MODEL), "{}", stderr(&output));

    for (flag, long, takes_value) in [
        ("--system", "--system", true),
        ("--raw", "--raw", false),
        ("-p", "--prompt", true),
        ("--prompt", "--prompt", true),
        ("-f", "--file", true),
        ("-q", "--quiet", false),
        ("--hide-thinking", "--hide-thinking", false),
        ("--ref", "--ref", true),
        ("--stop", "--stop", true),
    ] {
        let mut args = vec!["serve", "-m", MISSING_MODEL, flag];
        if takes_value {
            args.push(if flag == "--stop" { "3" } else { "x" });
        }
        let output = run(&mut scratch.inkspren(&args));
        assert_eq!(output.status.code(), Some(2), "{flag}");
        let stderr = stderr(&output);
        assert!(stderr.contains(&format!("{long} is not supported by serve")), "{flag}: {}", stderr);
    }
    // the same values from the config file are merely unused by serve, not rejected
    scratch.config(r#"{"system": "from the file", "quiet": true}"#);
    let output = run(&mut scratch.inkspren(&["serve", "-m", MISSING_MODEL]));
    assert!(!stderr(&output).contains("not supported by serve"), "{}", stderr(&output));

    let output = run(&mut scratch.inkspren(&["serve", "-m", MISSING_MODEL, "--active-requests", "9"]));
    assert!(stderr(&output).contains("--active-requests cannot exceed --admitted-requests"), "{}", stderr(&output));
    let output = run(&mut scratch.inkspren(&["serve", "-m", MISSING_MODEL, "--output-buffer-kib", "0"]));
    assert!(stderr(&output).contains("--output-buffer-kib expects a value from 1 to 1024"), "{}", stderr(&output));
}

#[test]
fn policy_keeps_its_own_command_line() {
    let scratch = Scratch::new("policy");
    let output = run(&mut scratch.inkspren(&["policy", "--help"]));
    assert!(output.status.success(), "{}", stderr(&output));
    assert!(stdout(&output).contains("usage: inkspren policy --policy FILE"), "{}", stdout(&output));
}
