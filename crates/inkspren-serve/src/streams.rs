//! Loopback HTTP routes and typed worker messages for stateful incremental KV streams
//! (`/v1/streams`, `/v1/streams/{id}/append`, `/v1/streams/{id}/tap`, `/v1/streams/{id}/probe`,
//! `/v1/heads`).

use crate::{check_fields, id_suffix, json_response, object, ApiError, App, BODY_TIMEOUT, MAX_BODY_BYTES};
use axum::body::Body;
use axum::extract::{FromRequest, Path, Request as HttpRequest, State};
use axum::http::StatusCode;
use axum::response::Response;
use axum::Json;
use serde_json::{Map, Value};
use tokio::sync::oneshot;

pub const STREAM_QUEUE_CAP: usize = 64;

#[derive(Clone, Debug)]
pub struct CreateStreamReq {
    pub stream_id: Option<String>,
    pub cartridges: Vec<String>,
    pub preamble_text: Option<String>,
    pub preamble_tokens: Option<Vec<u32>>,
    pub parse_special: bool,
    pub taps: Vec<String>,
    pub default_head: Option<String>,
    pub ttl_secs: Option<u64>,
}

#[derive(Clone, Debug)]
pub struct TapStreamReq {
    pub head: Option<String>,
    pub rubrics: Option<Vec<String>>,
    pub return_hidden: bool,
    pub taps: Option<Vec<String>>,
}

#[derive(Clone, Debug)]
pub struct AppendStreamReq {
    pub text: Option<String>,
    pub tokens: Option<Vec<u32>>,
    pub parse_special: bool,
    pub tap: Option<TapStreamReq>,
}

#[derive(Clone, Debug)]
pub struct ChoiceProbeSpec {
    pub question: String,
    pub options: Vec<String>,
    pub symmetric: bool,
}

#[derive(Clone, Debug)]
pub enum ProbeMode {
    Choice(ChoiceProbeSpec),
    Suffix {
        text: Option<String>,
        tokens: Option<Vec<u32>>,
        parse_special: bool,
        rubrics: Option<Vec<String>>,
    },
}

#[derive(Clone, Debug)]
pub struct ProbeStreamReq {
    pub head: Option<String>,
    pub mode: ProbeMode,
    pub return_hidden: bool,
    pub taps: Option<Vec<String>>,
}

#[derive(Debug)]
pub enum StreamOp {
    Create(CreateStreamReq),
    Append { id: String, req: AppendStreamReq },
    Tap { id: String, req: TapStreamReq },
    Probe { id: String, req: ProbeStreamReq },
    List,
    Delete { id: String },
    ListHeads,
}

#[derive(Debug)]
pub struct StreamReply {
    pub status: StatusCode,
    pub body: Value,
}

impl StreamReply {
    pub fn ok(body: Value) -> Self {
        Self {
            status: StatusCode::OK,
            body,
        }
    }

    pub fn created(body: Value) -> Self {
        Self {
            status: StatusCode::CREATED,
            body,
        }
    }
}

#[derive(Debug)]
pub struct StreamError {
    pub status: StatusCode,
    pub kind: &'static str,
    pub message: String,
}

impl StreamError {
    pub fn invalid(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            kind: "invalid_request_error",
            message: message.into(),
        }
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            kind: "not_found_error",
            message: message.into(),
        }
    }

    pub fn conflict(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::CONFLICT,
            kind: "conflict_error",
            message: message.into(),
        }
    }

    pub fn overloaded(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::TOO_MANY_REQUESTS,
            kind: "overloaded_error",
            message: message.into(),
        }
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            kind: "api_error",
            message: message.into(),
        }
    }

    pub fn not_implemented(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_IMPLEMENTED,
            kind: "invalid_request_error",
            message: message.into(),
        }
    }
}

impl From<StreamError> for ApiError {
    fn from(err: StreamError) -> Self {
        ApiError::new(err.status, err.kind, err.message)
    }
}

pub struct StreamJob {
    pub op: StreamOp,
    pub reply: oneshot::Sender<Result<StreamReply, StreamError>>,
}

impl StreamJob {
    pub fn finish(self, outcome: Result<StreamReply, StreamError>) {
        let _ = self.reply.send(outcome);
    }
}

pub fn valid_stream_id(id: &str) -> bool {
    (1..=64).contains(&id.len())
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
}

async fn read_json_body(req: HttpRequest) -> Result<Value, ApiError> {
    let (parts, body) = req.into_parts();
    let limited = Body::from(
        tokio::time::timeout(
            BODY_TIMEOUT,
            axum::body::to_bytes(body, MAX_BODY_BYTES),
        )
        .await
        .map_err(|_| {
            ApiError::new(
                StatusCode::REQUEST_TIMEOUT,
                "invalid_request_error",
                "request body timed out",
            )
        })?
        .map_err(|err| {
            ApiError::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                "request_too_large",
                format!("request body exceeds {MAX_BODY_BYTES} bytes: {err}"),
            )
        })?,
    );
    let Json(value) = Json::<Value>::from_request(HttpRequest::from_parts(parts, limited), &())
        .await
        .map_err(|err| ApiError::new(err.status(), "invalid_request_error", err.body_text()))?;
    Ok(value)
}

async fn read_optional_json_body(req: HttpRequest) -> Result<Value, ApiError> {
    let (parts, body) = req.into_parts();
    let bytes = tokio::time::timeout(
        BODY_TIMEOUT,
        axum::body::to_bytes(body, MAX_BODY_BYTES),
    )
    .await
    .map_err(|_| {
        ApiError::new(
            StatusCode::REQUEST_TIMEOUT,
            "invalid_request_error",
            "request body timed out",
        )
    })?
    .map_err(|err| {
        ApiError::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "request_too_large",
            format!("request body exceeds {MAX_BODY_BYTES} bytes: {err}"),
        )
    })?;
    if bytes.iter().all(|b| b.is_ascii_whitespace()) {
        return Ok(Value::Object(Map::new()));
    }
    let Json(value) = Json::<Value>::from_request(
        HttpRequest::from_parts(parts, Body::from(bytes)),
        &(),
    )
    .await
    .map_err(|err| ApiError::new(err.status(), "invalid_request_error", err.body_text()))?;
    Ok(value)
}

async fn dispatch_stream(app: &App, op: StreamOp) -> Result<Response, ApiError> {
    if app.streams.is_closed() {
        return Err(ApiError::unavailable());
    }
    let (tx, rx) = oneshot::channel();
    app.streams
        .try_send(StreamJob { op, reply: tx })
        .map_err(|err| match err {
            tokio::sync::mpsc::error::TrySendError::Full(_) => ApiError::new(
                StatusCode::TOO_MANY_REQUESTS,
                "overloaded_error",
                "stream control queue is full",
            ),
            tokio::sync::mpsc::error::TrySendError::Closed(_) => ApiError::unavailable(),
        })?;
    app.wake.notify();
    let reply = rx.await.map_err(|_| ApiError::unavailable())??;
    let request_id = format!("req_{}", id_suffix());
    Ok(json_response(reply.status, &request_id, reply.body))
}

pub(crate) async fn create_stream(
    State(app): State<App>,
    req: HttpRequest,
) -> Result<Response, ApiError> {
    let body = read_optional_json_body(req).await?;
    let parsed = decode_create_req(&body)?;
    dispatch_stream(&app, StreamOp::Create(parsed)).await
}

pub(crate) async fn list_streams(State(app): State<App>) -> Result<Response, ApiError> {
    dispatch_stream(&app, StreamOp::List).await
}

pub(crate) async fn delete_stream(
    State(app): State<App>,
    Path(id): Path<String>,
) -> Result<Response, ApiError> {
    if !valid_stream_id(&id) {
        return Err(ApiError::invalid("invalid stream_id"));
    }
    dispatch_stream(&app, StreamOp::Delete { id }).await
}

pub(crate) async fn append_stream(
    State(app): State<App>,
    Path(id): Path<String>,
    req: HttpRequest,
) -> Result<Response, ApiError> {
    if !valid_stream_id(&id) {
        return Err(ApiError::invalid("invalid stream_id"));
    }
    let body = read_json_body(req).await?;
    let parsed = decode_append_req(&body)?;
    dispatch_stream(&app, StreamOp::Append { id, req: parsed }).await
}

pub(crate) async fn tap_stream(
    State(app): State<App>,
    Path(id): Path<String>,
    req: HttpRequest,
) -> Result<Response, ApiError> {
    if !valid_stream_id(&id) {
        return Err(ApiError::invalid("invalid stream_id"));
    }
    let body = read_optional_json_body(req).await?;
    let parsed = decode_tap_req(&body)?;
    dispatch_stream(&app, StreamOp::Tap { id, req: parsed }).await
}

pub(crate) async fn probe_stream(
    State(app): State<App>,
    Path(id): Path<String>,
    req: HttpRequest,
) -> Result<Response, ApiError> {
    if !valid_stream_id(&id) {
        return Err(ApiError::invalid("invalid stream_id"));
    }
    let body = read_json_body(req).await?;
    let parsed = decode_probe_req(&body)?;
    dispatch_stream(&app, StreamOp::Probe { id, req: parsed }).await
}

pub(crate) async fn list_heads(State(app): State<App>) -> Result<Response, ApiError> {
    dispatch_stream(&app, StreamOp::ListHeads).await
}

fn decode_string_array(val: &Value, field: &str) -> Result<Vec<String>, ApiError> {
    let arr = val
        .as_array()
        .ok_or_else(|| ApiError::invalid(format!("{field} must be an array of strings")))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let s = item
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| ApiError::invalid(format!("{field}[{i}] must be a non-empty string")))?;
        out.push(s.to_string());
    }
    Ok(out)
}

fn decode_u32_array(val: &Value, field: &str) -> Result<Vec<u32>, ApiError> {
    let arr = val
        .as_array()
        .ok_or_else(|| ApiError::invalid(format!("{field} must be an array of token integers")))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let n = item
            .as_u64()
            .and_then(|u| u32::try_from(u).ok())
            .ok_or_else(|| ApiError::invalid(format!("{field}[{i}] must be a u32 token id")))?;
        out.push(n);
    }
    Ok(out)
}

fn decode_opt_string(obj: &Map<String, Value>, key: &str) -> Result<Option<String>, ApiError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(ApiError::invalid(format!("{key} must be a string or null"))),
    }
}

fn decode_create_req(body: &Value) -> Result<CreateStreamReq, ApiError> {
    let obj = object(body, "create stream body")?;
    check_fields(
        obj,
        &[
            "stream_id",
            "cartridges",
            "preamble_text",
            "preamble_tokens",
            "parse_special",
            "taps",
            "default_head",
            "ttl_secs",
        ],
        "create stream request",
    )?;
    let stream_id = decode_opt_string(obj, "stream_id")?;
    if let Some(id) = &stream_id {
        if !valid_stream_id(id) {
            return Err(ApiError::invalid(
                "stream_id must be 1..=64 ASCII letters, digits, '.', '-', or '_'",
            ));
        }
    }
    let cartridges = match obj.get("cartridges") {
        None | Some(Value::Null) => Vec::new(),
        Some(v) => decode_string_array(v, "cartridges")?,
    };
    let preamble_text = decode_opt_string(obj, "preamble_text")?;
    let preamble_tokens = match obj.get("preamble_tokens") {
        None | Some(Value::Null) => None,
        Some(v) => Some(decode_u32_array(v, "preamble_tokens")?),
    };
    if preamble_text.is_some() && preamble_tokens.is_some() {
        return Err(ApiError::invalid(
            "preamble_text and preamble_tokens are mutually exclusive",
        ));
    }
    let parse_special = match obj.get("parse_special") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err(ApiError::invalid("parse_special must be a boolean")),
    };
    let taps = match obj.get("taps") {
        None | Some(Value::Null) => vec!["fout".to_string()],
        Some(v) => {
            let list = decode_string_array(v, "taps")?;
            if list.is_empty() {
                return Err(ApiError::invalid("taps must not be empty"));
            }
            for t in &list {
                if !matches!(t.as_str(), "fout" | "loop2" | "loop3") {
                    return Err(ApiError::invalid(format!(
                        "unsupported tap `{t}` (expected fout, loop2, or loop3)"
                    )));
                }
            }
            list
        }
    };
    let default_head = decode_opt_string(obj, "default_head")?;
    if let Some(h) = &default_head {
        if !valid_stream_id(h) {
            return Err(ApiError::invalid("default_head must be a valid identifier"));
        }
    }
    let ttl_secs = match obj.get("ttl_secs") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_u64()
                .ok_or_else(|| ApiError::invalid("ttl_secs must be a non-negative integer"))?,
        ),
    };
    Ok(CreateStreamReq {
        stream_id,
        cartridges,
        preamble_text,
        preamble_tokens,
        parse_special,
        taps,
        default_head,
        ttl_secs,
    })
}

fn decode_tap_obj(obj: &Map<String, Value>, context: &str) -> Result<TapStreamReq, ApiError> {
    check_fields(obj, &["head", "rubrics", "return_hidden", "taps"], context)?;
    let head = decode_opt_string(obj, "head")?;
    if let Some(h) = &head {
        if !valid_stream_id(h) {
            return Err(ApiError::invalid("head must be a valid identifier"));
        }
    }
    let rubrics = match obj.get("rubrics") {
        None | Some(Value::Null) => None,
        Some(v) => Some(decode_string_array(v, "rubrics")?),
    };
    let return_hidden = match obj.get("return_hidden") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err(ApiError::invalid("return_hidden must be a boolean")),
    };
    let taps = match obj.get("taps") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let list = decode_string_array(v, "taps")?;
            if list.is_empty() {
                return Err(ApiError::invalid("taps must not be empty"));
            }
            for t in &list {
                if !matches!(t.as_str(), "fout" | "loop2" | "loop3") {
                    return Err(ApiError::invalid(format!(
                        "unsupported tap `{t}` (expected fout, loop2, or loop3)"
                    )));
                }
            }
            Some(list)
        }
    };
    if taps.is_some() && !return_hidden {
        return Err(ApiError::invalid(
            "`taps` filter is only valid when `return_hidden: true`",
        ));
    }
    Ok(TapStreamReq {
        head,
        rubrics,
        return_hidden,
        taps,
    })
}

fn decode_tap_req(body: &Value) -> Result<TapStreamReq, ApiError> {
    let obj = object(body, "tap body")?;
    decode_tap_obj(obj, "tap request")
}

fn decode_append_req(body: &Value) -> Result<AppendStreamReq, ApiError> {
    let obj = object(body, "append body")?;
    check_fields(
        obj,
        &["text", "tokens", "parse_special", "tap"],
        "append request",
    )?;
    let text = decode_opt_string(obj, "text")?;
    let tokens = match obj.get("tokens") {
        None | Some(Value::Null) => None,
        Some(v) => Some(decode_u32_array(v, "tokens")?),
    };
    match (&text, &tokens) {
        (Some(_), Some(_)) => {
            return Err(ApiError::invalid(
                "text and tokens are mutually exclusive",
            ));
        }
        (None, None) => {
            return Err(ApiError::invalid(
                "append requires either non-empty `text` or non-empty `tokens`",
            ));
        }
        (Some(s), None) if s.is_empty() => {
            return Err(ApiError::invalid("text must not be empty"));
        }
        (None, Some(ids)) if ids.is_empty() => {
            return Err(ApiError::invalid("tokens must not be empty"));
        }
        _ => {}
    }
    let parse_special = match obj.get("parse_special") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err(ApiError::invalid("parse_special must be a boolean")),
    };
    let tap = match obj.get("tap") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let tobj = object(v, "tap")?;
            Some(decode_tap_obj(tobj, "append.tap")?)
        }
    };
    Ok(AppendStreamReq {
        text,
        tokens,
        parse_special,
        tap,
    })
}

fn decode_probe_req(body: &Value) -> Result<ProbeStreamReq, ApiError> {
    let obj = object(body, "probe body")?;
    check_fields(
        obj,
        &[
            "head",
            "choice",
            "suffix_text",
            "suffix_tokens",
            "parse_special",
            "rubrics",
            "return_hidden",
            "taps",
        ],
        "probe request",
    )?;
    let head = decode_opt_string(obj, "head")?;
    if let Some(h) = &head {
        if !valid_stream_id(h) {
            return Err(ApiError::invalid("head must be a valid identifier"));
        }
    }
    let has_choice = obj.get("choice").is_some_and(|v| !v.is_null());
    let suffix_text = decode_opt_string(obj, "suffix_text")?;
    let suffix_tokens = match obj.get("suffix_tokens") {
        None | Some(Value::Null) => None,
        Some(v) => Some(decode_u32_array(v, "suffix_tokens")?),
    };
    let mode_count = usize::from(has_choice)
        + usize::from(suffix_text.is_some())
        + usize::from(suffix_tokens.is_some());
    if mode_count != 1 {
        return Err(ApiError::invalid(
            "probe requires exactly one of `choice`, `suffix_text`, or `suffix_tokens`",
        ));
    }
    let parse_special = match obj.get("parse_special") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err(ApiError::invalid("parse_special must be a boolean")),
    };
    let rubrics = match obj.get("rubrics") {
        None | Some(Value::Null) => None,
        Some(v) => Some(decode_string_array(v, "rubrics")?),
    };
    let return_hidden = match obj.get("return_hidden") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err(ApiError::invalid("return_hidden must be a boolean")),
    };
    let taps = match obj.get("taps") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let list = decode_string_array(v, "taps")?;
            if list.is_empty() {
                return Err(ApiError::invalid("taps must not be empty"));
            }
            for t in &list {
                if !matches!(t.as_str(), "fout" | "loop2" | "loop3") {
                    return Err(ApiError::invalid(format!(
                        "unsupported tap `{t}` (expected fout, loop2, or loop3)"
                    )));
                }
            }
            Some(list)
        }
    };
    if taps.is_some() && !return_hidden {
        return Err(ApiError::invalid(
            "`taps` filter is only valid when `return_hidden: true`",
        ));
    }
    let mode = if has_choice {
        if rubrics.is_some() {
            return Err(ApiError::invalid(
                "`rubrics` cannot be combined with `choice` probe",
            ));
        }
        let cobj = object(obj.get("choice").unwrap(), "choice")?;
        check_fields(cobj, &["question", "options", "symmetric"], "probe.choice")?;
        let question = decode_opt_string(cobj, "question")?
            .filter(|q| !q.trim().is_empty())
            .ok_or_else(|| ApiError::invalid("choice.question must be a non-empty string"))?;
        let options = match cobj.get("options") {
            Some(v) => decode_string_array(v, "choice.options")?,
            None => return Err(ApiError::invalid("choice.options is required")),
        };
        if !(2..=8).contains(&options.len()) {
            return Err(ApiError::invalid(format!(
                "choice.options must contain 2..=8 items, got {}",
                options.len()
            )));
        }
        if options.iter().any(|o| o.trim().is_empty()) {
            return Err(ApiError::invalid(
                "choice.options entries must not be blank",
            ));
        }
        let symmetric = match cobj.get("symmetric") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            Some(_) => return Err(ApiError::invalid("choice.symmetric must be a boolean")),
        };
        if symmetric && options.len() != 2 {
            return Err(ApiError::invalid(format!(
                "choice.symmetric is only supported when choice.options has exactly 2 items, got {}",
                options.len()
            )));
        }
        ProbeMode::Choice(ChoiceProbeSpec {
            question,
            options,
            symmetric,
        })
    } else {
        if let Some(s) = &suffix_text {
            if s.is_empty() {
                return Err(ApiError::invalid("suffix_text must not be empty"));
            }
        }
        if let Some(ids) = &suffix_tokens {
            if ids.is_empty() {
                return Err(ApiError::invalid("suffix_tokens must not be empty"));
            }
        }
        ProbeMode::Suffix {
            text: suffix_text,
            tokens: suffix_tokens,
            parse_special,
            rubrics,
        }
    };
    Ok(ProbeStreamReq {
        head,
        mode,
        return_hidden,
        taps,
    })
}
