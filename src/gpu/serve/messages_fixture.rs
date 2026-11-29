//! Host-driven fixture for the single-active Messages worker: the production serial job
//! loop and the real router run in-process (no listener, no tool execution) from a JSONL
//! script. The GPU leg is `messages_oneshot_fixture_worker`, run by the parent driver.
//!
//! The script (env `INK_219_MESSAGES_FIXTURE`) holds one JSON object per line:
//!
//! - `{"comment": "…"}` is skipped.
//! - `{"send": {…POST /v1/messages body…}, "expect": {…}}` runs one real round.
//!
//! Before parsing, the literal `"INK_219_ASSISTANT_CONTENT"` (quote-inclusive) is
//! replaced with the previous response's content array and `INK_219_TOOL_USE_ID` with
//! its first `tool_use` id, so the recorded inert tool result carries the exact actual
//! id and the actual assistant turn is replayed, never fabricated. Expectations (all
//! optional): `status`, `stop_reason`, `text_contains`, `tool_uses`, `tool_name`, and
//! `prefix` (`matched`) checked against the read-only pre-request claim probe. Rounds
//! must repeat the previous system, tools and leading turns byte-for-byte to be able to
//! hit the parked prefix; the probe and the worker's `Messages prefix:` log line (kept
//! as evidence in `<script>.results.jsonl`) record the actual capture/bypass status.

use super::{encode_request, prefix, DeviceIdle, Protocol, Serial, SerialState, Session};
use crate::serve::PrefixAccess;
use crate::serve::prefix::{CONVERSATION_HEADER, SESSION_HEADER};
use crate::{effort_str, Opts, Result, Tokenizer};
use serde_json::{json, Value};
use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::io::Write as _;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::mpsc as sync_mpsc;
use std::time::Duration;

const ASSISTANT_CONTENT_PLACEHOLDER: &str = "INK_219_ASSISTANT_CONTENT";
const TOOL_ID_PLACEHOLDER: &str = "INK_219_TOOL_USE_ID";
const SESSION: &str = "work219-fixture";
const CONVERSATION: &str = "work219-fixture";
const DEFAULT_ROUND_TIMEOUT: Duration = Duration::from_secs(300);

/// The GPU worker leg: loads the engine through the ordinary CLI helpers and drives the
/// production single-active worker from the fixture script. The parent driver acquires
/// the GPU, sets `INK_219_MESSAGES_FIXTURE` (and optionally `INK_219_DRAFTER`), and runs
/// this test.
#[test]
#[ignore = "GPU worker: needs INK_219_MESSAGES_FIXTURE and the engine"]
fn messages_oneshot_fixture_worker() -> Result<()> {
    let script = std::env::var("INK_219_MESSAGES_FIXTURE").map_err(|error| error.to_string())?;
    let mut args = vec![
        "serve".to_owned(),
        "--active-requests".to_owned(),
        "1".to_owned(),
        "--port".to_owned(),
        "0".to_owned(),
        "--temp".to_owned(),
        "0".to_owned(),
        "--ctx".to_owned(),
        "8192".to_owned(),
        "--no-patch".to_owned(),
        "--effort".to_owned(),
        "none".to_owned(),
    ];
    if let Ok(drafter) = std::env::var("INK_219_DRAFTER") {
        args.push("--drafter".into());
        args.push(drafter);
    }
    let (command, mut options) = crate::cli::parse_args(args.into_iter()).map_err(|error| error.to_string())?;
    crate::cli::resolve_startup(&command, &mut options).map_err(|error| error.to_string())?;
    let (mut engine, tk) = crate::gpu::load_command_engine(&command, &options)?;
    let mut session = crate::gpu::fresh_session(&mut engine, tk.eos);
    run(&options, &tk, &mut session, Path::new(&script))
}

/// Drives the production single-active worker with the real router from `script` and
/// checks the script's expectations against the actual responses. Called by
/// `messages_oneshot_fixture_worker` or directly by the parent driver with identical
/// `Opts` (single-active: `--active-requests 1`).
pub(crate) fn run(
    options: &Opts,
    tk: &Tokenizer,
    session: &mut Session<'_>,
    script: &Path,
) -> Result<()> {
    if options.concurrency.active_requests != 1 {
        return Err(
            "the Messages fixture drives the single-active worker; pass --active-requests 1"
                .into(),
        );
    }
    let steps = parse_script(
        &std::fs::read_to_string(script)
            .map_err(|error| format!("fixture script {}: {error}", script.display()))?,
    )?;
    let protocol = Protocol::load(tk)?;
    let effort = effort_str(&options.effort);
    let serial = Serial::new(options, tk, &protocol, &effort);
    // Reuse observations per request id, filled by the worker-side adapter before each
    // real inference; plain `Rc` because the serial loop never leaves this thread.
    let observed: Rc<RefCell<HashMap<String, bool>>> = Rc::default();
    let observer = observed.clone();
    let (router, worker, shutdown_wake) = crate::serve::offline_serial(
        (
            &mut *session,
            prefix::cache(options.parking.limits()?),
            DeviceIdle::new(options.parking.device_idle_after()?),
        ),
        |state, request, output, request_id| {
            let (tokens, bounds) = encode_request(&protocol, tk, &request, &effort)?;
            let matched = observe_prefix(state, request.prefix_access.clone(), &tokens, &bounds);
            observer.borrow_mut().insert(request_id.to_owned(), matched);
            serial.infer(state, request, output, request_id)
        },
        |state| serial.idle(state),
    )?;

    let (records_tx, records_rx) = sync_mpsc::channel();
    let timeout = round_timeout();
    let client = std::thread::Builder::new()
        .name("inkling-fixture-client".into())
        .spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("fixture tokio runtime");
            let records = runtime.block_on(drive_rounds(router, steps, timeout));
            shutdown_wake.notify();
            let _ = records_tx.send(records);
        })
        .map_err(|error| format!("spawning fixture client: {error}"))?;

    // The worker's `Messages prefix:` lines are the capture evidence; fd 2 is captured
    // for the records only and never decides pass/fail.
    let stderr =
        StderrCapture::start().map_err(|error| format!("capturing worker stderr: {error}"))?;
    let loop_result = worker.drive();
    let captured = stderr.finish();
    eprint!("{captured}");
    let records = records_rx
        .recv_timeout(timeout + Duration::from_secs(30))
        .map_err(|_| "fixture client did not return records")?;
    client.join().map_err(|_| "fixture client panicked")?;

    let mut records = records;
    attach_prefix_events(&mut records, &observed.borrow(), &captured);
    write_results(script, &records)?;
    loop_result?;
    assert_records(&records)?;
    Ok(())
}

/// Read-only reuse probe: would this request restore a parked checkpoint? Uses the real
/// claim machinery; a claim only clones the matched image, so dropping it leaves the
/// cache untouched and the request's own claim still hits.
fn observe_prefix(
    state: &mut SerialState<'_, '_>,
    access: PrefixAccess,
    tokens: &[u32],
    bounds: &prefix::Boundaries,
) -> bool {
    let (session, cache, _device_idle) = state;
    let probe = prefix::claim(cache, access, tokens, bounds, session.engine, false);
    let matched = probe
        .as_ref()
        .and_then(|claim| claim.checkpoint())
        .is_some();
    drop(probe);
    matched
}

fn round_timeout() -> Duration {
    std::env::var("INK_219_MESSAGES_TIMEOUT_SECS")
        .ok()
        .and_then(|secs| secs.parse().ok())
        .map_or(DEFAULT_ROUND_TIMEOUT, Duration::from_secs)
}

struct Step {
    send: Value,
    expect: Option<Expect>,
}

struct Expect {
    status: Option<u16>,
    stop_reason: Option<String>,
    text_contains: Vec<String>,
    tool_uses: Option<usize>,
    tool_name: Option<String>,
    prefix: Option<PrefixExpect>,
}

struct PrefixExpect {
    matched: Option<bool>,
}

fn parse_script(text: &str) -> Result<Vec<Step>> {
    let mut steps = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let fail = |message: String| format!("fixture line {}: {message}", index + 1);
        let value: Value =
            serde_json::from_str(line).map_err(|error| fail(error.to_string()))?;
        let obj = value
            .as_object()
            .ok_or_else(|| fail("must be a JSON object".into()))?;
        if let Some(comment) = obj.get("comment") {
            if obj.len() != 1 || !comment.is_string() {
                return Err(fail("a comment line holds only a \"comment\" string".into()).into());
            }
            continue;
        }
        if let Some(extra) = obj.keys().find(|key| !matches!(key.as_str(), "send" | "expect")) {
            return Err(fail(format!("unknown fixture key {extra:?}")).into());
        }
        let send = obj
            .get("send")
            .ok_or_else(|| fail("needs \"send\" or a lone \"comment\"".into()))?
            .clone();
        let expect = match obj.get("expect") {
            None => None,
            Some(expect) => Some(decode_expect(expect).map_err(fail)?),
        };
        steps.push(Step { send, expect });
    }
    Ok(steps)
}

fn decode_expect(value: &Value) -> std::result::Result<Expect, String> {
    let obj = value
        .as_object()
        .ok_or_else(|| "expect must be an object".to_string())?;
    let mut expect = Expect {
        status: None,
        stop_reason: None,
        text_contains: Vec::new(),
        tool_uses: None,
        tool_name: None,
        prefix: None,
    };
    for (key, value) in obj {
        match key.as_str() {
            "status" => {
                expect.status = Some(
                    u16::try_from(value.as_u64().ok_or("'status' must be an HTTP status")?)
                        .map_err(|_| "'status' must be an HTTP status")?,
                );
            }
            "stop_reason" => {
                expect.stop_reason =
                    Some(value.as_str().ok_or("'stop_reason' must be a string")?.to_owned());
            }
            "text_contains" => {
                let list = value
                    .as_array()
                    .ok_or("'text_contains' must be a string array")?;
                expect.text_contains = list
                    .iter()
                    .map(|value| value.as_str().map(str::to_owned))
                    .collect::<Option<_>>()
                    .ok_or("'text_contains' must be a string array")?;
            }
            "tool_uses" => {
                expect.tool_uses = Some(
                    usize::try_from(value.as_u64().ok_or("'tool_uses' must be a count")?)
                        .map_err(|_| "'tool_uses' must be a count")?,
                );
            }
            "tool_name" => {
                expect.tool_name =
                    Some(value.as_str().ok_or("'tool_name' must be a string")?.to_owned());
            }
            "prefix" => expect.prefix = Some(decode_prefix_expect(value)?),
            _ => return Err(format!("unknown expectation {key:?}")),
        }
    }
    Ok(expect)
}

fn decode_prefix_expect(value: &Value) -> std::result::Result<PrefixExpect, String> {
    let obj = value
        .as_object()
        .ok_or_else(|| "'prefix' must be an object".to_string())?;
    let mut expect = PrefixExpect { matched: None };
    for (key, value) in obj {
        match key.as_str() {
            "matched" => {
                expect.matched = Some(value.as_bool().ok_or("'prefix.matched' must be a boolean")?);
            }
            _ => return Err(format!("unknown prefix expectation {key:?}")),
        }
    }
    Ok(expect)
}

/// Splices the previous actual response into a `send`: the assistant content array for
/// `"INK_219_ASSISTANT_CONTENT"` and its first tool_use id for `INK_219_TOOL_USE_ID`.
fn substitute(send: &Value, previous: Option<&Value>) -> std::result::Result<String, String> {
    let raw = serde_json::to_string(send).expect("serializing to memory cannot fail");
    if !raw.contains(ASSISTANT_CONTENT_PLACEHOLDER) && !raw.contains(TOOL_ID_PLACEHOLDER) {
        return Ok(raw);
    }
    let previous = previous.ok_or_else(|| {
        format!("a {ASSISTANT_CONTENT_PLACEHOLDER} or {TOOL_ID_PLACEHOLDER} placeholder needs a previous response")
    })?;
    let content = previous
        .get("content")
        .ok_or("previous response has no content array")?;
    let content = serde_json::to_string(content).expect("serializing to memory cannot fail");
    let id = first_tool_use(previous)
        .map(|(id, _)| id.to_owned())
        .ok_or_else(|| format!("previous response offered no tool_use id for {TOOL_ID_PLACEHOLDER}"))?;
    let raw = raw.replace(
        &format!("\"{ASSISTANT_CONTENT_PLACEHOLDER}\""),
        &content,
    );
    Ok(raw.replace(TOOL_ID_PLACEHOLDER, &id))
}

/// The first actionable call of an actual response, as `(id, name)`.
fn first_tool_use(response: &Value) -> Option<(&str, &str)> {
    response
        .get("content")?
        .as_array()?
        .iter()
        .find_map(|block| {
            let block = block.as_object()?;
            if block.get("type")?.as_str()? != "tool_use" {
                return None;
            }
            Some((block.get("id")?.as_str()?, block.get("name")?.as_str()?))
        })
}

fn build_request(body: String) -> std::result::Result<axum::extract::Request, String> {
    axum::http::Request::post("/v1/messages")
        .header(axum::http::header::HOST, "127.0.0.1:9")
        .header(axum::http::header::CONTENT_TYPE, "application/json")
        .header(SESSION_HEADER, SESSION)
        .header(CONVERSATION_HEADER, CONVERSATION)
        .body(axum::body::Body::from(body))
        .map_err(|error| format!("building fixture request: {error}"))
}

struct StepRecord {
    step: usize,
    expect: Option<Expect>,
    request_id: Option<String>,
    status: Option<u16>,
    response: Option<Value>,
    error: Option<String>,
    prefix: Option<Value>,
}

impl StepRecord {
    fn stalled(step: usize, expect: Option<Expect>, error: String) -> Self {
        Self {
            step,
            expect,
            request_id: None,
            status: None,
            response: None,
            error: Some(error),
            prefix: None,
        }
    }
}

async fn drive_rounds(
    router: axum::Router,
    steps: Vec<Step>,
    timeout: Duration,
) -> Vec<StepRecord> {
    use tower::ServiceExt;

    let mut records = Vec::new();
    let mut previous: Option<Value> = None;
    for (step, Step { send, expect }) in steps.into_iter().enumerate() {
        let body = match substitute(&send, previous.as_ref()) {
            Ok(body) => body,
            Err(error) => {
                records.push(StepRecord::stalled(step, expect, error));
                return records;
            }
        };
        let request = match build_request(body) {
            Ok(request) => request,
            Err(error) => {
                records.push(StepRecord::stalled(step, expect, error));
                return records;
            }
        };
        let response =
            match tokio::time::timeout(timeout, router.clone().oneshot(request)).await {
                Ok(Ok(response)) => response,
                Ok(Err(error)) => {
                    records.push(StepRecord::stalled(
                        step,
                        expect,
                        format!("router request failed: {error}"),
                    ));
                    return records;
                }
                Err(_) => {
                    records.push(StepRecord::stalled(
                        step,
                        expect,
                        format!("no response within {timeout:?}"),
                    ));
                    return records;
                }
            };
        let status = response.status().as_u16();
        let request_id = response
            .headers()
            .get("request-id")
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let bytes = match axum::body::to_bytes(response.into_body(), 1024 * 1024).await {
            Ok(bytes) => bytes,
            Err(error) => {
                records.push(StepRecord::stalled(
                    step,
                    expect,
                    format!("reading response body: {error}"),
                ));
                return records;
            }
        };
        let response = serde_json::from_slice::<Value>(&bytes).ok();
        if let Some(response) = &response {
            previous = Some(response.clone());
        }
        records.push(StepRecord {
            step,
            expect,
            request_id,
            status: Some(status),
            response,
            error: None,
            prefix: None,
        });
    }
    records
}

/// Joins each record with the worker-side reuse probe and the `Messages prefix:` log
/// line (evidence) for its request id.
fn attach_prefix_events(
    records: &mut [StepRecord],
    observed: &HashMap<String, bool>,
    captured: &str,
) {
    let mut logged: HashMap<&str, Value> = HashMap::new();
    for line in captured.lines() {
        let Some(fields) = line.strip_prefix("[inkspren] Messages prefix: ") else {
            continue;
        };
        let fields: HashMap<&str, &str> = fields
            .split_whitespace()
            .filter_map(|pair| pair.split_once('='))
            .collect();
        let Some(request_id) = fields.get("request") else {
            continue;
        };
        let number = |key: &str| fields.get(key).and_then(|value| value.parse::<usize>().ok());
        logged.insert(
            request_id,
            json!({
                "outcome": fields.get("outcome").copied(),
                "logical": number("logical"),
                "processed": number("processed"),
                "restored": number("restored"),
                "captured": number("captured"),
            }),
        );
    }
    for record in records.iter_mut() {
        let Some(request_id) = record.request_id.as_deref() else {
            continue;
        };
        record.prefix = Some(json!({
            "matched": observed.get(request_id).copied(),
            "log": logged.get(request_id),
        }));
    }
}

fn write_results(script: &Path, records: &[StepRecord]) -> Result<()> {
    let path = results_path(script);
    let mut out =
        File::create(&path).map_err(|error| format!("creating {}: {error}", path.display()))?;
    for record in records {
        serde_json::to_writer(
            &mut out,
            &json!({
                "step": record.step + 1,
                "request_id": record.request_id,
                "status": record.status,
                "prefix": record.prefix,
                "response": record.response,
                "error": record.error,
            }),
        )
        .map_err(|error| format!("writing {}: {error}", path.display()))?;
        writeln!(out).map_err(|error| format!("writing {}: {error}", path.display()))?;
    }
    eprintln!("[inkspren] fixture results: {}", path.display());
    Ok(())
}

fn results_path(script: &Path) -> PathBuf {
    let mut name = script.as_os_str().to_owned();
    name.push(".results.jsonl");
    PathBuf::from(name)
}

fn assert_records(records: &[StepRecord]) -> Result<()> {
    for record in records {
        let Some(expect) = record.expect.as_ref() else {
            continue;
        };
        let fail = |detail: String| -> Box<dyn std::error::Error> {
            format!(
                "fixture step {}: {detail} (status {:?}, error {:?})",
                record.step + 1,
                record.status,
                record.error
            )
            .into()
        };
        let response = record.response.as_ref().ok_or_else(|| {
            fail(format!(
                "no JSON response; {}",
                record.error.as_deref().unwrap_or("transport gave no detail")
            ))
        })?;
        if let Some(status) = expect.status {
            if record.status != Some(status) {
                return Err(fail(format!("expected HTTP {status}")));
            }
        }
        if let Some(reason) = &expect.stop_reason {
            let actual = response.get("stop_reason").and_then(Value::as_str);
            if actual != Some(reason.as_str()) {
                return Err(fail(format!(
                    "expected stop_reason {reason:?}, got {actual:?}"
                )));
            }
        }
        let text = response_text(response);
        for needle in &expect.text_contains {
            if !text.contains(needle) {
                return Err(fail(format!("text {text:?} does not contain {needle:?}")));
            }
        }
        let calls: Vec<&Value> = response
            .get("content")
            .and_then(Value::as_array)
            .map(|blocks| {
                blocks
                    .iter()
                    .filter(|block| block.get("type").and_then(Value::as_str) == Some("tool_use"))
                    .collect()
            })
            .unwrap_or_default();
        if let Some(count) = expect.tool_uses {
            if calls.len() != count {
                return Err(fail(format!(
                    "expected {count} tool_use blocks, got {}",
                    calls.len()
                )));
            }
        }
        if let Some(name) = &expect.tool_name {
            let actual = calls
                .first()
                .and_then(|call| call.get("name"))
                .and_then(Value::as_str);
            if actual != Some(name.as_str()) {
                return Err(fail(format!(
                    "expected first tool named {name:?}, got {actual:?}"
                )));
            }
        }
        if let Some(prefix) = &expect.prefix {
            let matched = record
                .prefix
                .as_ref()
                .and_then(|prefix| prefix.get("matched"))
                .and_then(Value::as_bool);
            if matched != prefix.matched {
                return Err(fail(format!(
                    "expected prefix matched {:?}, got {matched:?}",
                    prefix.matched
                )));
            }
        }
    }
    Ok(())
}

/// The concatenated text blocks of an actual response.
fn response_text(response: &Value) -> String {
    response
        .get("content")
        .and_then(Value::as_array)
        .map(|blocks| {
            blocks
                .iter()
                .filter(|block| block.get("type").and_then(Value::as_str) == Some("text"))
                .filter_map(|block| block.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("")
        })
        .unwrap_or_default()
}

/// Redirects fd 2 to a private file until `finish`, capturing the worker's log lines as
/// evidence. Pass/fail never depends on this.
struct StderrCapture {
    file: File,
    saved: std::os::raw::c_int,
    path: PathBuf,
}

impl StderrCapture {
    fn start() -> std::io::Result<Self> {
        let path = std::env::temp_dir().join(format!(
            "ink219-messages-fixture-{}.stderr",
            std::process::id()
        ));
        let file = File::create(&path)?;
        let saved = unsafe { libc::dup(2) };
        if saved < 0 || unsafe { libc::dup2(file.as_raw_fd(), 2) } < 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Self {
            file,
            saved,
            path,
        })
    }

    /// Restores fd 2 and returns everything written meanwhile.
    fn finish(self) -> String {
        unsafe { libc::dup2(self.saved, 2) };
        unsafe { libc::close(self.saved) };
        drop(self.file);
        let captured = std::fs::read_to_string(&self.path).expect("reading captured stderr");
        let _ = std::fs::remove_file(&self.path);
        captured
    }
}

// The parent driver's frozen fixture, embedded verbatim for the host parser tests.
const FROZEN_FIXTURE: &str = r#"{"send": {"model": "inkling-2-mini", "max_tokens": 256, "system": "Use the lookup_audit tool when asked. Once a tool result arrives, reply with its audit code exactly, without calling the tool again.", "tools": [{"name": "lookup_audit", "description": "Look up the current audit code.", "input_schema": {"type": "object", "properties": {}, "additionalProperties": false}}], "messages": [{"role": "user", "content": "Use lookup_audit once to get the current audit code. Do not guess."}]}, "expect": {"status": 200, "stop_reason": "tool_use", "tool_uses": 1, "tool_name": "lookup_audit"}}
{"send": {"model": "inkling-2-mini", "max_tokens": 256, "system": "Use the lookup_audit tool when asked. Once a tool result arrives, reply with its audit code exactly, without calling the tool again.", "tools": [{"name": "lookup_audit", "description": "Look up the current audit code.", "input_schema": {"type": "object", "properties": {}, "additionalProperties": false}}], "messages": [{"role": "user", "content": "Use lookup_audit once to get the current audit code. Do not guess."}, {"role": "assistant", "content": "INK_219_ASSISTANT_CONTENT"}, {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "INK_219_TOOL_USE_ID", "content": "The audit code is Marigold Seven."}]}]}, "expect": {"status": 200, "stop_reason": "end_turn", "text_contains": ["Marigold Seven"]}}
"#;

#[test]
fn frozen_fixture_parses_and_substitutes_actual_assistant_content() -> Result<()> {
    let steps = parse_script(FROZEN_FIXTURE)?;
    assert_eq!(steps.len(), 2);
    assert!(steps[1].expect.as_ref().unwrap().prefix.is_none());

    // A placeholder without a previous response fails clearly.
    assert!(substitute(&steps[1].send, None).is_err());

    let previous = json!({
        "id": "msg_x",
        "content": [
            {"type": "text", "text": "Checking the audit code."},
            {"type": "tool_use", "id": "toolu_feed_face_1", "name": "lookup_audit", "input": {}}
        ],
        "stop_reason": "tool_use"
    });
    let body = substitute(&steps[1].send, Some(&previous))?;
    let parsed: Value = serde_json::from_str(&body).expect("substituted body is JSON");
    let messages = parsed["messages"].as_array().expect("messages array");
    assert_eq!(messages.len(), 3);
    assert_eq!(messages[1]["role"], "assistant");
    assert_eq!(messages[1]["content"], previous["content"]);
    assert_eq!(messages[2]["content"][0]["tool_use_id"], "toolu_feed_face_1");
    assert_eq!(parsed["model"], "inkling-2-mini");
    Ok(())
}

#[test]
fn prefix_log_lines_join_their_request_ids() {
    let captured = "[inkspren] Messages prefix: outcome=miss logical=120 processed=120 request=req_aaaa restored=0 captured=1\n\
                    [inkspren] Messages prefix: outcome=ram logical=137 processed=17 request=req_bbbb restored=40 captured=0\n";
    let observed = HashMap::from([
        ("req_aaaa".to_owned(), false),
        ("req_bbbb".to_owned(), true),
    ]);
    let mut records = vec![
        StepRecord {
            step: 0,
            expect: None,
            request_id: Some("req_bbbb".into()),
            status: Some(200),
            response: None,
            error: None,
            prefix: None,
        },
        StepRecord {
            step: 1,
            expect: None,
            request_id: Some("req_cccc".into()),
            status: Some(200),
            response: None,
            error: None,
            prefix: None,
        },
    ];
    attach_prefix_events(&mut records, &observed, captured);
    let prefix = records[0].prefix.as_ref().expect("prefix evidence");
    assert_eq!(prefix["matched"], true);
    assert_eq!(prefix["log"]["restored"], 40);
    assert_eq!(prefix["log"]["outcome"], "ram");
    assert_eq!(
        records[1].prefix.as_ref().expect("prefix evidence")["matched"],
        Value::Null
    );
}

#[test]
fn expectations_fail_with_the_step_and_actual_values() {
    let record = StepRecord {
        step: 1,
        expect: Some(Expect {
            status: Some(200),
            stop_reason: Some("tool_use".into()),
            text_contains: Vec::new(),
            tool_uses: None,
            tool_name: None,
            prefix: None,
        }),
        request_id: Some("req_aaaa".into()),
        status: Some(200),
        response: Some(json!({"stop_reason": "end_turn", "content": []})),
        error: None,
        prefix: None,
    };
    let error = assert_records(&[record]).unwrap_err().to_string();
    assert!(error.contains("step 2"), "{error}");
    assert!(error.contains("tool_use"), "{error}");
}
