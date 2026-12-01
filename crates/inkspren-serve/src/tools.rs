use std::collections::{HashMap, HashSet};

use serde_json::{Map, Value};

use super::media::{self, Part};
use super::{
    cache_control::{self, Builder, Site},
    check_fields, object, text, ApiError,
};

#[derive(Debug, Clone, PartialEq)]
pub struct Tool {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Call {
    pub name: String,
    pub input: Value,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Turn {
    User(String),
    /// A plain user turn with at least one image block, as ordered content parts.
    UserMedia(Vec<Part>),
    Assistant {
        thinking: String,
        text: String,
        calls: Vec<Call>,
    },
    Result {
        name: String,
        text: String,
        is_error: bool,
    },
    /// A tool result with at least one image block, as ordered content parts.
    ResultMedia {
        name: String,
        parts: Vec<Part>,
        is_error: bool,
    },
}

pub(super) fn decode_tools(
    obj: &Map<String, Value>,
    marks: &mut Builder,
) -> Result<Vec<Tool>, ApiError> {
    if let Some(value) = obj.get("tool_choice") {
        let choice = object(value, "tool_choice")?;
        if choice.get("type").and_then(Value::as_str) != Some("auto") {
            return Err(ApiError::invalid(
                "only automatic tool choice (type: auto) is supported",
            ));
        }
        check_fields(choice, &["type", "disable_parallel_tool_use"], "tool_choice")?;
        if let Some(disable) = choice.get("disable_parallel_tool_use") {
            if !disable.is_boolean() {
                return Err(ApiError::invalid(
                    "tool_choice.disable_parallel_tool_use must be a boolean",
                ));
            }
        }
    }
    let tools = match obj.get("tools") {
        Some(value) => value
            .as_array()
            .ok_or_else(|| ApiError::invalid("tools must be an array"))?
            .iter()
            .enumerate()
            .map(|(index, tool)| decode_tool(tool, &format!("tools[{index}]"), index, marks))
            .collect::<Result<Vec<_>, _>>()?,
        None => Vec::new(),
    };
    let mut declared = HashSet::new();
    for tool in &tools {
        if !declared.insert(tool.name.as_str()) {
            return Err(ApiError::invalid(format!(
                "duplicate tool name {:?}",
                tool.name
            )));
        }
    }
    Ok(tools)
}

pub(super) fn decode_messages(
    obj: &Map<String, Value>,
    tools: &[Tool],
    marks: &mut Builder,
) -> Result<Vec<Turn>, ApiError> {
    let declared = tools.iter().map(|tool| tool.name.as_str()).collect();
    let messages = obj
        .get("messages")
        .and_then(Value::as_array)
        .filter(|list| !list.is_empty())
        .ok_or_else(|| ApiError::invalid("messages must be a non-empty array"))?;
    decode_turns(messages, &declared, marks)
}

fn decode_tool(
    value: &Value,
    field: &str,
    index: usize,
    marks: &mut Builder,
) -> Result<Tool, ApiError> {
    let tool = object(value, field)?;
    check_fields(
        tool,
        &[
            "type",
            "name",
            "description",
            "input_schema",
            "cache_control",
            "eager_input_streaming",
        ],
        field,
    )?;
    if let Some(eager) = tool.get("eager_input_streaming") {
        if !eager.is_boolean() {
            return Err(ApiError::invalid(format!(
                "{field}.eager_input_streaming must be a boolean"
            )));
        }
    }
    if let Some(kind) = tool.get("type") {
        if kind.as_str() != Some("custom") {
            return Err(ApiError::invalid(format!(
                "{field}.type: only custom tools are supported"
            )));
        }
    }
    let name = string(tool, "name", field)?;
    if name.len() > 64 || !identifier(name) {
        return Err(ApiError::invalid(format!(
            "{field}.name must contain 1–64 ASCII letters, digits, underscores or hyphens"
        )));
    }
    let description = match tool.get("description") {
        Some(_) => string(tool, "description", field)?,
        None => "",
    };
    let input_schema = tool
        .get("input_schema")
        .filter(|schema| schema.get("type").and_then(Value::as_str) == Some("object"))
        .ok_or_else(|| {
            ApiError::invalid(format!("{field}.input_schema must describe an object"))
        })?;
    marks.block(Site::Tool(index), 0, cache_control::ttl(tool, field)?)?;
    Ok(Tool {
        name: name.to_owned(),
        description: description.to_owned(),
        input_schema: input_schema.clone(),
    })
}

fn decode_turns(
    messages: &[Value],
    declared: &HashSet<&str>,
    marks: &mut Builder,
) -> Result<Vec<Turn>, ApiError> {
    let mut turns = Vec::with_capacity(messages.len());
    let mut seen_ids = HashSet::new();
    let mut pending = HashMap::new();
    for (index, value) in messages.iter().enumerate() {
        let field = format!("messages[{index}]");
        let turn = object(value, &field)?;
        check_fields(turn, &["role", "content"], &field)?;
        let content = turn.get("content").unwrap_or(&Value::Null);
        let role = turn.get("role").and_then(Value::as_str);
        let field = format!("{field}.content");
        let turn = turns.len();
        match role {
            Some("user") if pending.is_empty() => {
                turns.push(decode_user(content, &field, turn, marks)?)
            }
            Some("user") => decode_results(content, &field, &mut pending, &mut turns, marks)?,
            Some("assistant") if pending.is_empty() => turns.push(decode_assistant(
                content,
                &field,
                declared,
                &mut seen_ids,
                &mut pending,
                turn,
                marks,
            )?),
            Some("assistant") => {
                return Err(ApiError::invalid(format!(
                    "{field}: assistant tool calls must be followed by user tool results"
                )));
            }
            _ => {
                return Err(ApiError::invalid(format!(
                    "messages[{index}].role must be user or assistant"
                )));
            }
        }
    }
    if !pending.is_empty() {
        return Err(ApiError::invalid(
            "assistant tool calls are missing their tool results",
        ));
    }
    Ok(turns)
}

/// Text turns stay as a single joined string; any image block turns the whole
/// content into ordered parts.
fn decode_user(
    content: &Value,
    field: &str,
    turn: usize,
    marks: &mut Builder,
) -> Result<Turn, ApiError> {
    if is_media_content(content) {
        return Ok(Turn::UserMedia(decode_parts(
            content.as_array().unwrap(),
            field,
            turn,
            marks,
        )?));
    }
    Ok(Turn::User(text(content, field, Site::Text(turn), marks)?))
}

/// A media turn renders every block, text or image, as one ordered part.
fn decode_parts(
    blocks: &[Value],
    field: &str,
    turn: usize,
    marks: &mut Builder,
) -> Result<Vec<Part>, ApiError> {
    blocks
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let field = format!("{field}[{index}]");
            let block = object(value, &field)?;
            marks.block(Site::MediaPart(turn, index), 0, cache_control::ttl(block, &field)?)?;
            match string(block, "type", &field)? {
                "text" => {
                    check_fields(block, &["type", "text", "cache_control"], &field)?;
                    Ok(Part::Text(string(block, "text", &field)?.to_owned()))
                }
                "image" => {
                    check_fields(block, &["type", "source", "cache_control"], &field)?;
                    Ok(Part::Image(media::decode_image(block, &field)?))
                }
                kind => Err(ApiError::invalid(format!(
                    "{field}: content type {kind:?} is not supported"
                ))),
            }
        })
        .collect()
}

fn is_media_content(content: &Value) -> bool {
    content
        .as_array()
        .is_some_and(|blocks| blocks.iter().any(is_image_block))
}

fn is_image_block(block: &Value) -> bool {
    block.get("type").and_then(Value::as_str) == Some("image")
}

/// Returns compressed image bytes and their canonical Base64 length on the wire.
pub(super) fn media_bytes(turns: &[Turn]) -> (usize, usize) {
    turns.iter().flat_map(|turn| match turn {
        Turn::UserMedia(parts) | Turn::ResultMedia { parts, .. } => parts.as_slice(),
        _ => &[],
    }).fold((0, 0), |(compressed, wire), part| match part {
        Part::Image(image) => {
            let bytes = image.encoded.len();
            (compressed + bytes, wire + 4 * bytes.div_ceil(3))
        }
        Part::Text(_) => (compressed, wire),
    })
}

fn decode_assistant<'a>(
    content: &'a Value,
    field: &str,
    declared: &HashSet<&str>,
    seen_ids: &mut HashSet<&'a str>,
    pending: &mut HashMap<&'a str, (usize, &'a str)>,
    turn: usize,
    marks: &mut Builder,
) -> Result<Turn, ApiError> {
    let Some(blocks) = content.as_array() else {
        return Ok(Turn::Assistant {
            thinking: String::new(),
            text: text(content, field, Site::Text(turn), marks)?,
            calls: Vec::new(),
        });
    };
    let mut thinking = String::new();
    let mut text = String::new();
    let mut calls = Vec::new();
    for (index, value) in blocks.iter().enumerate() {
        let field = format!("{field}[{index}]");
        let block = object(value, &field)?;
        match string(block, "type", &field)? {
            "thinking" if text.is_empty() && calls.is_empty() => {
                check_fields(
                    block,
                    &["type", "thinking", "signature", "cache_control"],
                    &field,
                )?;
                thinking.push_str(string(block, "thinking", &field)?);
                if let Some(sig) = block.get("signature") {
                    if !sig.is_string() {
                        return Err(ApiError::invalid(format!(
                            "{field}.signature must be a string"
                        )));
                    }
                }
                let _ = cache_control::ttl(block, &field)?;
            }
            "thinking" => {
                return Err(ApiError::invalid(format!(
                    "{field}: assistant thinking must precede text and tool calls"
                )));
            }
            "text" if calls.is_empty() => {
                check_fields(block, &["type", "text", "cache_control"], &field)?;
                text.push_str(string(block, "text", &field)?);
                marks.block(
                    Site::Text(turn),
                    text.len(),
                    cache_control::ttl(block, &field)?,
                )?;
            }
            "text" => {
                return Err(ApiError::invalid(format!(
                    "{field}: assistant text must precede tool calls"
                )));
            }
            "tool_use" => {
                check_fields(
                    block,
                    &["type", "name", "input", "id", "cache_control"],
                    &field,
                )?;
                let id = tool_id(block, "id", &field)?;
                if !seen_ids.insert(id) {
                    return Err(ApiError::invalid(format!(
                        "{field}: duplicate tool_use ID {id:?}"
                    )));
                }
                let name = string(block, "name", &field)?;
                if declared.is_empty() {
                    return Err(ApiError::invalid(format!(
                        "{field}: undeclared tool {name:?}"
                    )));
                }
                if name.is_empty() {
                    return Err(ApiError::invalid(format!("{field}.name must not be empty")));
                }
                let input = block
                    .get("input")
                    .filter(|input| input.is_object())
                    .ok_or_else(|| ApiError::invalid(format!("{field}.input must be an object")))?;
                pending.insert(id, (calls.len(), name));
                marks.block(
                    Site::Call(turn, calls.len()),
                    0,
                    cache_control::ttl(block, &field)?,
                )?;
                calls.push(Call {
                    name: name.to_owned(),
                    input: input.clone(),
                });
            }
            kind => {
                return Err(ApiError::invalid(format!(
                    "{field}: assistant content type {kind:?} is not supported"
                )));
            }
        }
    }
    Ok(Turn::Assistant { thinking, text, calls })
}

fn decode_results(
    content: &Value,
    field: &str,
    pending: &mut HashMap<&str, (usize, &str)>,
    turns: &mut Vec<Turn>,
    marks: &mut Builder,
) -> Result<(), ApiError> {
    let blocks = content.as_array().ok_or_else(|| {
        ApiError::invalid(format!("{field} must be an array of tool_result blocks"))
    })?;
    // Once wire IDs are dropped, call order preserves pairing even for same-name calls.
    // Anthropic Messages allows trailing user text/image blocks in the same user turn
    // after tool_result blocks (e.g. Claude Code reminders, LiteLLM merged user turns).
    let mut results = vec![None; pending.len()];
    let mut trailing = Vec::new();
    let mut reordered = false;
    let mut result_index = 0usize;
    for (index, value) in blocks.iter().enumerate() {
        let field = format!("{field}[{index}]");
        let block = object(value, &field)?;
        if string(block, "type", &field)? != "tool_result" {
            trailing.push(value.clone());
            continue;
        }
        check_fields(
            block,
            &[
                "type",
                "tool_use_id",
                "content",
                "is_error",
                "cache_control",
            ],
            &field,
        )?;
        let is_error = match block.get("is_error") {
            None => false,
            Some(value) => value.as_bool().ok_or_else(|| {
                ApiError::invalid(format!("{field}.is_error must be a boolean"))
            })?,
        };
        let id = tool_id(block, "tool_use_id", &field)?;
        let (call_index, name) = pending.remove(id).ok_or_else(|| {
            ApiError::invalid(format!(
                "{field}: unmatched or duplicate tool result ID {id:?}"
            ))
        })?;
        reordered |= call_index != result_index;
        result_index += 1;
        results[call_index] = Some((block, field, name, is_error));
    }
    if !pending.is_empty() {
        return Err(ApiError::invalid(format!(
            "{field}: missing results for the preceding assistant tool calls"
        )));
    }
    let before = marks.explicit_count();
    for (block, field, name, is_error) in results.into_iter().flatten() {
        let site = Site::Text(turns.len());
        let media = block
            .get("content")
            .and_then(Value::as_array)
            .filter(|blocks| blocks.iter().any(is_image_block));
        if let Some(blocks) = media {
            let turn = turns.len();
            let parts = decode_parts(blocks, &format!("{field}.content"), turn, marks)?;
            if let Some(ttl) = cache_control::ttl(block, &field)? {
                marks.block(Site::MediaPart(turn, parts.len() - 1), 0, Some(ttl))?;
            }
            turns.push(Turn::ResultMedia { name: name.to_owned(), parts, is_error });
            continue;
        }
        let result = match block.get("content") {
            Some(value) => text(value, &format!("{field}.content"), site, marks)?,
            None => String::new(),
        };
        if let Some(ttl) = cache_control::ttl(block, &field)? {
            marks.block(site, result.len(), Some(ttl))?;
        } else if block.get("content").is_none() {
            marks.block(site, 0, None)?;
        }
        turns.push(Turn::Result {
            name: name.to_owned(),
            text: result,
            is_error,
        });
    }
    if reordered && marks.explicit_count() != before {
        return Err(ApiError::invalid(
            "cache_control on parallel tool results requires call order",
        ));
    }
    if !trailing.is_empty() {
        let user_turn = decode_user(&Value::Array(trailing), field, turns.len(), marks)?;
        turns.push(user_turn);
    }
    Ok(())
}

pub(super) fn string<'a>(
    obj: &'a Map<String, Value>,
    key: &str,
    field: &str,
) -> Result<&'a str, ApiError> {
    obj.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::invalid(format!("{field}.{key} must be a string")))
}

fn tool_id<'a>(obj: &'a Map<String, Value>, key: &str, field: &str) -> Result<&'a str, ApiError> {
    let id = string(obj, key, field)?;
    if !identifier(id) {
        return Err(ApiError::invalid(format!(
            "{field}.{key} must contain only ASCII letters, digits, underscores or hyphens"
        )));
    }
    Ok(id)
}

fn identifier(value: &str) -> bool {
    !value.is_empty()
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::StatusCode;
    use serde_json::json;

    fn parse(body: Value) -> Result<(Vec<Tool>, Vec<Turn>), ApiError> {
        let mut marks = Builder::default();
        let tools = decode_tools(body.as_object().unwrap(), &mut marks)?;
        let turns = decode_messages(body.as_object().unwrap(), &tools, &mut marks)?;
        Ok((tools, turns))
    }

    fn invalid(body: Value) {
        let error = parse(body.clone()).expect_err(&format!("unexpectedly accepted {body}"));
        assert_eq!(error.status, StatusCode::BAD_REQUEST);
    }

    fn tool(name: &str) -> Value {
        json!({"name": name, "input_schema": {"type": "object"}})
    }

    fn call(id: &Value) -> Value {
        json!({"type": "tool_use", "id": id, "name": "lookup", "input": {}})
    }

    fn result(id: &Value) -> Value {
        json!({"type": "tool_result", "tool_use_id": id})
    }

    fn assistant(content: Value) -> Value {
        json!({"role": "assistant", "content": content})
    }

    fn user(content: Value) -> Value {
        json!({"role": "user", "content": content})
    }

    fn history(messages: Value) -> Value {
        json!({"tools": [tool("lookup")], "messages": messages})
    }

    #[test]
    fn keeps_text_turns_with_no_tools() {
        let messages = json!([
            user(json!([{"type":"text", "text":" a"}, {"type":"text", "text":"b "}])),
            assistant(json!([{"type":"text", "text":"c\n"}, {"type":"text", "text":"d"}])),
            user(json!("e")),
            assistant(json!([])),
        ]);
        let expected = [
            Turn::User(" ab ".into()),
            Turn::Assistant {
                thinking: String::new(),
                text: "c\nd".into(),
                calls: vec![],
            },
            Turn::User("e".into()),
            Turn::Assistant {
                thinking: String::new(),
                text: String::new(),
                calls: vec![],
            },
        ];
        for body in [
            json!({"messages": messages}),
            json!({"messages": messages, "tools": [], "tool_choice": {"type": "auto"}}),
        ] {
            let (tools, turns) = parse(body).unwrap();
            assert!(tools.is_empty());
            assert_eq!(turns, expected);
        }
    }

    #[test]
    fn pairs_parallel_same_name_calls_by_id_before_dropping_ids() {
        let schema = json!({
            "type": "object", "properties": {"number": {"type": "integer"}},
            "required": ["number"], "additionalProperties": false,
        });
        let (tools, turns) = parse(json!({
            "tools": [{"type":"custom", "name":"lookup", "description":"Look up a number", "input_schema":schema}],
            "tool_choice": {"type":"auto"},
            "messages": [
                user(json!("Look up two numbers")),
                assistant(json!([
                    {"type":"text", "text":"Checking."},
                    {"type":"tool_use", "id":"toolu-first", "name":"lookup", "input":{"number":1}},
                    {"type":"tool_use", "id":"toolu_second", "name":"lookup", "input":{}},
                ])),
                user(json!([
                    {"type":"tool_result", "tool_use_id":"toolu_second", "content":" second failed 雪\n", "is_error":true},
                    {"type":"tool_result", "tool_use_id":"toolu-first", "content":[
                        {"type":"text", "text":"fir"}, {"type":"text", "text":"st"}
                    ], "is_error":false},
                ])),
                assistant(json!([call(&json!("z"))])),
                user(json!([result(&json!("z"))])),
            ],
        })).unwrap();
        assert_eq!(
            tools,
            [Tool {
                name: "lookup".into(),
                description: "Look up a number".into(),
                input_schema: schema
            }]
        );
        assert_eq!(
            turns,
            [
                Turn::User("Look up two numbers".into()),
                Turn::Assistant {
                    thinking: String::new(),
                    text: "Checking.".into(),
                    calls: vec![
                        Call {
                            name: "lookup".into(),
                            input: json!({"number":1})
                        },
                        Call {
                            name: "lookup".into(),
                            input: json!({})
                        },
                    ],
                },
                Turn::Result {
                    name: "lookup".into(),
                    text: "first".into(),
                    is_error: false,
                },
                Turn::Result {
                    name: "lookup".into(),
                    text: " second failed 雪\n".into(),
                    is_error: true,
                },
                Turn::Assistant {
                    thinking: String::new(),
                    text: String::new(),
                    calls: vec![Call {
                        name: "lookup".into(),
                        input: json!({})
                    }]
                },
                Turn::Result {
                    name: "lookup".into(),
                    text: String::new(),
                    is_error: false,
                },
            ]
        );
    }

    #[test]
    fn preserves_assistant_thinking_blocks_in_history() {
        let (_, turns) = parse(json!({
            "tools": [{"name": "lookup", "input_schema": {"type": "object"}}],
            "messages": [
                user(json!("hi")),
                assistant(json!([
                    {"type": "thinking", "thinking": "step 1", "signature": "sig-1"},
                    {"type": "text", "text": "checking"},
                    {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}},
                ])),
                user(json!([{"type": "tool_result", "tool_use_id": "toolu_1", "content": "ok"}])),
            ],
        }))
        .unwrap();
        assert_eq!(
            turns[1],
            Turn::Assistant {
                thinking: "step 1".into(),
                text: "checking".into(),
                calls: vec![Call {
                    name: "lookup".into(),
                    input: json!({}),
                }],
            }
        );
    }

    #[test]
    fn accepts_only_eager_custom_tools_and_unadorned_auto_choice() {
        let name = format!("{}_-1", "a".repeat(61));
        let (tools, _) =
            parse(json!({"tools":[tool(&name)], "messages":[user(json!("hi"))]})).unwrap();
        assert_eq!(tools[0].name, name);
        assert!(tools[0].description.is_empty());
        for tools in [
            json!(null),
            json!([false]),
            json!([tool("lookup"), tool("lookup")]),
            json!([tool("")]),
            json!([tool("lookup?")]),
            json!([tool("あ")]),
            json!([tool(&"a".repeat(65))]),
            json!([{"name":1, "input_schema":{"type":"object"}}]),
            json!([{"name":"lookup", "description":null, "input_schema":{"type":"object"}}]),
            json!([{"name":"lookup", "input_schema":[]}]),
            json!([{"name":"lookup", "input_schema":{"type":"array"}}]),
            json!([{"name":"lookup", "type":"web_search_20250305", "input_schema":{"type":"object"}}]),
            json!([{"name":"lookup", "defer_loading":true, "input_schema":{"type":"object"}}]),
            json!([{"name":"lookup", "strict":true, "input_schema":{"type":"object"}}]),
        ] {
            invalid(json!({"tools": tools, "messages":[user(json!("hi"))]}));
        }
        for choice in [
            json!("auto"),
            json!({"type":true}),
            json!({"type":"tool", "name":"lookup"}),
            json!({"type":"any"}),
            json!({"type":"none"}),
            json!({"type":"auto", "disable_parallel_tool_use":"yes"}),
        ] {
            invalid(json!({"tool_choice": choice, "messages":[user(json!("hi"))]}));
        }
    }

    #[test]
    fn rejects_bad_ids_and_unresolved_call_sets() {
        let a = json!("a");
        let b = json!("b");
        for id in [json!(null), json!(12), json!(""), json!("a b"), json!("é")] {
            invalid(history(json!([
                assistant(json!([call(&id)])),
                user(json!([result(&a)]))
            ])));
            invalid(history(json!([
                assistant(json!([call(&a)])),
                user(json!([result(&id)]))
            ])));
        }
        for messages in [
            json!([user(json!([result(&a)]))]),
            json!([assistant(json!([call(&a)]))]),
            json!([assistant(json!([call(&a)])), user(json!([result(&b)]))]),
            json!([
                assistant(json!([call(&a), call(&b)])),
                user(json!([result(&a)]))
            ]),
            json!([
                assistant(json!([call(&a), call(&a)])),
                user(json!([result(&a)]))
            ]),
            json!([
                assistant(json!([call(&a)])),
                user(json!([result(&a), result(&a)]))
            ]),
            json!([
                assistant(json!([call(&a)])),
                user(json!([result(&a)])),
                assistant(json!([call(&a)])),
                user(json!([result(&a)]))
            ]),
            json!([
                assistant(json!([call(&a), call(&b)])),
                user(json!([result(&a)])),
                user(json!([result(&b)]))
            ]),
            json!([
                assistant(json!([call(&a)])),
                user(json!("intervening message")),
                user(json!([result(&a)]))
            ]),
            json!([assistant(json!([call(&a)])), assistant(json!([result(&a)]))]),
            json!([user(json!([call(&a)])), user(json!([result(&a)]))]),
        ] {
            invalid(history(messages));
        }
        invalid(json!({"messages":[assistant(json!([call(&a)])), user(json!([result(&a)]))]}));
    }

    #[test]
    fn rejects_unsupported_history_content_instead_of_flattening_it() {
        let a = json!("a");
        let text_block = json!({"type":"text", "text":"extra"});
        for messages in [
            json!([
                assistant(json!([call(&a), text_block])),
                user(json!([result(&a)]))
            ]),
        ] {
            invalid(history(messages));
        }
        for messages in [
            json!([
                assistant(json!([call(&a)])),
                user(json!([result(&a), text_block]))
            ]),
            json!([
                assistant(json!([call(&a)])),
                user(json!([text_block, result(&a)]))
            ]),
        ] {
            let (_, turns) = parse(history(messages)).expect("mixed tool_result + text user turn should succeed");
            assert_eq!(turns.len(), 3);
            assert!(matches!(&turns[1], Turn::Result { name, .. } if name == "lookup"));
            assert!(matches!(&turns[2], Turn::User(t) if t == "extra"));
        }
        for block in [
            json!({"type":"tool_use", "name":"lookup", "input":{}}),
            json!({"type":"tool_use", "id":a, "name":"", "input":{}}),
            json!({"type":"tool_use", "id":a, "name":"lookup", "input":"{}"}),
            json!({"type":"tool_use", "id":a, "name":"lookup", "input":{}, "caller":{}}),
        ] {
            invalid(history(json!([
                assistant(json!([block])),
                user(json!([result(&a)]))
            ])));
        }
        for block in [
            json!({"type":"tool_result"}),
            json!({"type":"tool_result", "tool_use_id":a, "is_error":"false"}),
            json!({"type":"tool_result", "tool_use_id":a, "is_error":null}),
            json!({"type":"tool_result", "tool_use_id":a, "is_error":1}),
            json!({"type":"tool_result", "tool_use_id":a, "content":null}),
            json!({"type":"tool_result", "tool_use_id":a, "content":[{"type":"image"}]}),
            json!({"type":"tool_result", "tool_use_id":a, "cache_control":{}}),
        ] {
            invalid(history(json!([
                assistant(json!([call(&a)])),
                user(json!([block]))
            ])));
        }
    }
}
