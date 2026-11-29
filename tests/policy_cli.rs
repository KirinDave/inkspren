use serde_json::Value;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Output, Stdio};

const EXAMPLES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/policies");

fn reference(policy: &str, input: &str) -> Output {
    let file = Path::new(EXAMPLES).join(policy);
    let mut child = Command::new(env!("CARGO_BIN_EXE_inkspren"))
        .args(["policy", "--reference", "--policy"])
        .arg(file)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    child.wait_with_output().unwrap()
}

fn json_lines(text: &[u8]) -> Vec<Value> {
    std::str::from_utf8(text)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

#[test]
fn reference_examples() {
    for (policy, input, expected) in [
        (
            "shopkeeper.json",
            include_str!("../examples/policies/shopkeeper.input.jsonl"),
            include_bytes!("../examples/policies/shopkeeper.expected.jsonl").as_slice(),
        ),
        (
            "lift.json",
            include_str!("../examples/policies/lift.input.jsonl"),
            include_bytes!("../examples/policies/lift.expected.jsonl").as_slice(),
        ),
    ] {
        let result = reference(policy, input);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert_eq!(json_lines(&result.stdout), json_lines(expected), "{policy}");
    }
}

#[test]
fn invalid_input_keeps_only_completed_rows() {
    let lift = include_str!("../examples/policies/lift.input.jsonl");
    let good = lift.lines().next().unwrap();
    let mut invalid: Value = serde_json::from_str(good).unwrap();
    invalid["observation"]["destination"] = Value::Bool(true);
    let input = format!("{good}\n{invalid}\n{lift}");
    let result = reference("lift.json", &input);
    assert!(!result.status.success());
    let expected = json_lines(include_bytes!("../examples/policies/lift.expected.jsonl"));
    assert_eq!(json_lines(&result.stdout), expected[..1]);
    assert!(String::from_utf8_lossy(&result.stderr).contains("line 2"));
}
