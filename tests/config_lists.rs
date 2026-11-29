//! The configured base lists against the real executable, without a model: a JSONC array is
//! accepted for every command that may use it, a command-line repeat keeps its command scope,
//! and a scalar where an array is expected stays a usage error. The merged order and the
//! replacement rule are checked on the resolved options in `cli::parse_tests`.

use std::process::{Command, Output};

struct Scratch {
    dir: tempfile::TempDir,
}

impl Scratch {
    /// A scratch configuration directory, optionally holding a JSONC config file.
    fn with_config(body: Option<&str>) -> Self {
        let dir = tempfile::tempdir().unwrap();
        if let Some(body) = body {
            let path = dir.path().join("inkspren").join("config.jsonc");
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, body).unwrap();
        }
        Self { dir }
    }

    /// `inkspren <args>` with no inherited `INKSPREN__*`, this scratch `XDG_CONFIG_HOME`, the
    /// asset cache offline, the GPU masked, and nothing on stdout worth keeping.
    fn run(&self, args: &[&str]) -> Output {
        self.command(args).output().unwrap()
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_inkspren"));
        command
            .args(args)
            .env("XDG_CONFIG_HOME", self.dir.path())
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
}

const MISSING_MODEL: &str = "/nonexistent/inkspren-config-lists.gguf";

/// Exit codes: 0 help, 2 usage (scope, strict layers), 1 runtime (here: the missing model).
fn code(output: &Output) -> i32 {
    output.status.code().unwrap_or(-1)
}

#[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
#[test]
fn configured_lists_singleton_repeats_and_both_through_the_executable() {
    let arrays = r#"{"patches": ["loopcd", "policy:p.json"], "tool_prefix_files": ["b.txt", "a.txt"]}"#;
    let scratch = Scratch::with_config(Some(arrays));
    // config only: run never scopes configured files, serve uses them; both reach the model step
    assert_eq!(code(&scratch.run(&["run", "--model", MISSING_MODEL])), 1);
    assert_eq!(code(&scratch.run(&["serve", "--model", MISSING_MODEL])), 1);
    // singleton command-line repeats: --tool-prefix-file keeps its serve scope
    assert_eq!(code(&scratch.run(&["run", "--model", MISSING_MODEL, "--patch", "loopcd"])), 1);
    assert_eq!(code(&scratch.run(&["run", "--model", MISSING_MODEL, "--tool-prefix-file", "x.txt"])), 2);
    assert_eq!(code(&scratch.run(&["serve", "--model", MISSING_MODEL, "--patch", "loopcd", "--tool-prefix-file", "x.txt"])), 1);
    // repeated command-line lists
    assert_eq!(code(&scratch.run(&["serve", "--model", MISSING_MODEL, "--patch", "a", "--patch", "b", "--tool-prefix-file", "x.txt", "--tool-prefix-file", "y.txt"])), 1);
    // both layers at once
    assert_eq!(code(&scratch.run(&["serve", "--model", MISSING_MODEL, "--patch", "c", "--tool-prefix-file", "z.txt"])), 1);
    // a configured list is strict about its shape and its keys
    let scratch = Scratch::with_config(Some(r#"{"patches": "loopcd"}"#));
    assert_eq!(code(&scratch.run(&["run", "--model", MISSING_MODEL])), 2);
    let scratch = Scratch::with_config(Some(r#"{"tool_prefix_file": ["a.txt"]}"#));
    assert_eq!(code(&scratch.run(&["serve", "--model", MISSING_MODEL])), 2, "the singular key is not a configured list");
    // the configured environment list behaves like the file
    let scratch = Scratch::with_config(None);
    let output = scratch
        .command(&["run", "--model", MISSING_MODEL])
        .env("INKSPREN__PATCHES", "loopcd,policy:p.json")
        .output()
        .unwrap();
    assert_eq!(code(&output), 1);
}
