//! Process exit codes and stream separation for application failures, without a device or model.
use std::process::{Command, Output};

fn invoke(args: &[&str]) -> Output {
    let home = tempfile::tempdir().unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_inkspren"));
    command.args(args).env("XDG_CONFIG_HOME", home.path()).env("INK_OFFLINE", "1");
    for key in ["HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"] {
        command.env(key, "");
    }
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().starts_with("INKSPREN__") {
            command.env_remove(key);
        }
    }
    command.output().unwrap()
}

#[test]
fn invalid_context_is_a_usage_error() {
    let output = invoke(&["run", "--ctx", "1"]);
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    assert!(!output.stderr.is_empty());
}

#[test]
fn missing_prompt_file_is_a_runtime_error() {
    let home = tempfile::tempdir().unwrap();
    let path = home.path().join("missing.txt");
    let output = invoke(&["run", "--file", path.to_str().unwrap()]);
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    assert!(!output.stderr.is_empty());
}

// Live end-to-end verification marker for sealab inkspren-maintainer.
