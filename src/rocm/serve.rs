use super::Session;
use crate::cli_runtime::{InferenceSession, Stats};
use crate::sampler::Sampler;
use crate::serve::tools::Turn;
use crate::serve::{Failure, Reply, Request};
use crate::{effort_str, Opts, Result, Tokenizer};

mod parking;
mod prefix;
mod tool_codec;

struct Protocol {
    system: u32,
    user: u32,
    model: u32,
    tool: u32,
    text: u32,
    thinking: u32,
    xml: u32,
    invoke: u32,
    end_message: u32,
    eos: u32,
}

impl Protocol {
    fn load(tk: &Tokenizer) -> Result<Self> {
        let special = |name: &str| match tk.encode(name, true).as_slice() {
            &[id] if tk.is_special(id) => Ok(id),
            _ => Err(format!("Inkling tokenizer is missing special token {name}")),
        };
        let eos = special("<|content_model_end_sampling|>")?;
        if eos != tk.eos {
            return Err("Inkling tokenizer EOS is not content_model_end_sampling".into());
        }
        Ok(Self {
            system: special("<|message_system|>")?,
            user: special("<|message_user|>")?,
            model: special("<|message_model|>")?,
            tool: special("<|message_tool|>")?,
            text: special("<|content_text|>")?,
            thinking: special("<|content_thinking|>")?,
            xml: special("<|content_xml|>")?,
            invoke: special("<|content_invoke_tool_json|>")?,
            end_message: special("<|end_message|>")?,
            eos,
        })
    }

    // The model supplies its own role and content headers at generation time.
    fn prompt(
        &self,
        request: &Request,
        effort: &str,
        mut encode_text: impl FnMut(&str) -> std::result::Result<Vec<u32>, Failure>,
    ) -> std::result::Result<Vec<u32>, Failure> {
        let mut tokens = Vec::new();
        let mut message = |tokens: &mut Vec<u32>,
                           role,
                           name: Option<&str>,
                           kind,
                           content: &str|
         -> std::result::Result<(), Failure> {
            tokens.push(role);
            if let Some(name) = name {
                tokens.extend(encode_text(name)?);
            }
            tokens.push(kind);
            tokens.extend(encode_text(content)?);
            tokens.push(self.end_message);
            Ok(())
        };
        if !request.tools.is_empty() {
            message(
                &mut tokens,
                self.system,
                Some("tool_declare"),
                self.xml,
                &tool_codec::declarations(&request.tools),
            )?;
        }
        if let Some(system) = &request.system {
            message(&mut tokens, self.system, None, self.text, system)?;
        }
        let effort_message = format!("Thinking effort level: {effort}");
        message(&mut tokens, self.system, None, self.text, &effort_message)?;
        for turn in &request.messages {
            match turn {
                Turn::User(text) => message(&mut tokens, self.user, None, self.text, text)?,
                Turn::Assistant { text, calls } => {
                    if !text.is_empty() || calls.is_empty() {
                        message(&mut tokens, self.model, None, self.text, text)?;
                    }
                    for call in calls {
                        message(
                            &mut tokens,
                            self.model,
                            Some(&call.name),
                            self.invoke,
                            &tool_codec::invocation(call),
                        )?;
                    }
                    tokens.push(self.eos);
                }
                Turn::Result { name, text } => {
                    message(&mut tokens, self.tool, Some(name), self.text, text)?;
                }
            }
        }
        Ok(tokens)
    }

    fn reply(
        &self,
        decoder: tool_codec::Decoder<'_>,
        stats: Stats,
        pending: Option<u32>,
        emit: impl FnOnce(&str) -> bool,
    ) -> std::result::Result<Reply, Failure> {
        let capped = pending != Some(self.eos);
        let (text, calls) = decoder.finish(capped, emit)?;
        Ok(Reply {
            text,
            calls,
            input_tokens: stats.prompt_tokens,
            output_tokens: stats.gen_tokens,
            capped,
        })
    }
}

#[derive(Default)]
struct VisibleText {
    active: bool,
    // A trailing incomplete UTF-8 scalar is at most three bytes.
    carry: Vec<u8>,
    text: String,
}

impl VisibleText {
    fn boundary(&mut self, active: bool, emit: impl FnOnce(&str) -> bool) -> bool {
        self.active = active;
        if self.carry.is_empty() {
            return true;
        }
        self.carry.clear();
        self.text.push('�');
        emit("�")
    }

    fn push(&mut self, decode: impl FnOnce() -> Vec<u8>, emit: impl FnOnce(&str) -> bool) -> bool {
        if !self.active {
            return true;
        }
        let mut bytes = decode();
        if !self.carry.is_empty() {
            drop(bytes.splice(..0, self.carry.drain(..)));
        }
        let start = self.text.len();
        let mut chunks = bytes.utf8_chunks().peekable();
        while let Some(chunk) = chunks.next() {
            self.text.push_str(chunk.valid());
            let invalid = chunk.invalid();
            if invalid.is_empty() {
                continue;
            }
            // Only an incomplete suffix can be repaired by a later token.
            if chunks.peek().is_none()
                && std::str::from_utf8(invalid).is_err_and(|err| err.error_len().is_none())
            {
                self.carry.extend_from_slice(invalid);
            } else {
                self.text.push('�');
            }
        }
        start == self.text.len() || emit(&self.text[start..])
    }
}

fn check_budget(
    input: usize,
    output: usize,
    cap: usize,
    ctx: usize,
) -> std::result::Result<(), Failure> {
    if output > cap {
        return Err(Failure::Invalid(format!(
            "max_tokens exceeds server limit of {cap}"
        )));
    }
    if input.checked_add(output).is_none_or(|total| total > ctx) {
        return Err(Failure::Invalid(format!(
            "input ({input} tokens) plus max_tokens ({output}) exceeds context limit of {ctx}"
        )));
    }
    Ok(())
}

pub(super) fn run(options: &Opts, tk: &Tokenizer, session: &mut Session<'_>) -> Result<()> {
    let protocol = Protocol::load(tk)?;
    let effort = effort_str(&options.effort);
    let internal = |err: Box<dyn std::error::Error>| Failure::Internal(err.to_string());
    let origin = std::time::Instant::now();
    let cache = prefix::cache(options.parking.limits()?);
    let device_after = options.parking.device_idle_after()?;
    let device_idle = DeviceIdle::new(device_after);
    crate::serve::run(
        options.port,
        (&mut *session, cache, device_idle),
        |state, mut request, output| {
            let (session, cache, device_idle) = state;
            let tokens = protocol.prompt(&request, &effort, |text| {
                // Parse each text field in isolation so actual reserved tokens can be rejected, never spliced in.
                let tokens = tk.encode(text, true);
                if tokens.iter().any(|&id| tk.is_special(id)) {
                    return Err(Failure::Invalid(
                        "text contains a reserved model token".into(),
                    ));
                }
                Ok(tokens)
            })?;
            check_budget(
                tokens.len(),
                request.max_tokens,
                options.n,
                session.max_ctx(),
            )?;
            if !output.start(tokens.len()) {
                return Err(Failure::Cancelled);
            }
            let result = (|| {
                // Always reset before reuse, including after an interrupted prefill or decode.
                session.reset().map_err(internal)?;
                let mut parked = request.prefix_scope.take().map(|scope| {
                    let bytes = scope.bytes();
                    cache.turn(scope, bytes)
                });
                let first =
                    prefix::prefill(session, parked.as_mut(), &tokens, || output.cancelled())
                        .map_err(internal)?
                        .ok_or(Failure::Cancelled)?;
                let mut sampler = Sampler::new(
                    options.temp,
                    options.top_k,
                    options.top_p,
                    session.softcap(),
                    options.seed,
                );
                let mut decoder = tool_codec::Decoder::new(&request.tools);
                let mut status = Ok(());
                session
                    .generate(first, request.max_tokens, &mut sampler, |token| {
                        status = if output.cancelled() {
                            Err(Failure::Cancelled)
                        } else {
                            decoder
                                .push(
                                    &protocol,
                                    token,
                                    tk.is_special(token),
                                    || tk.decode_bytes(token),
                                    |delta| output.delta(delta),
                                )
                                .and_then(|keep_going| {
                                    keep_going.then_some(()).ok_or(Failure::Cancelled)
                                })
                        };
                        status.is_ok()
                    })
                    .map_err(internal)?;
                status?;
                if output.cancelled() {
                    return Err(Failure::Cancelled);
                }
                let reply = protocol.reply(decoder, session.stats(), session.pending, |delta| {
                    output.delta(delta)
                })?;
                if output.cancelled() {
                    return Err(Failure::Cancelled);
                }
                if let Some(parked) = parked {
                    parked.complete(origin.elapsed());
                }
                Ok(reply)
            })();
            // Even an interrupted engine request held the workspace until this point.
            device_idle.finish(origin.elapsed());
            result
        },
        |(session, cache, device_idle)| {
            let now = origin.elapsed();
            if device_idle.take_due(now) {
                session.engine.release_idle_kv()?;
            }
            cache.maintain(now);
            Ok(cache
                .next_deadline()
                .into_iter()
                .chain(device_idle.deadline)
                .min()
                .and_then(|deadline| origin.checked_add(deadline)))
        },
    )
}

struct DeviceIdle {
    after: Option<std::time::Duration>,
    deadline: Option<std::time::Duration>,
}

impl DeviceIdle {
    fn new(after: Option<std::time::Duration>) -> Self {
        Self {
            after,
            deadline: after,
        }
    }

    fn finish(&mut self, now: std::time::Duration) {
        self.deadline = self.after.map(|after| now.saturating_add(after));
    }

    fn take_due(&mut self, now: std::time::Duration) -> bool {
        if self.deadline.is_some_and(|at| now >= at) {
            self.deadline = None;
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_idle_release_is_once_until_the_next_request_finishes() {
        let sec = std::time::Duration::from_secs;
        let mut idle = DeviceIdle::new(Some(sec(5)));
        assert!(!idle.take_due(sec(4)));
        idle.finish(sec(4));
        assert!(!idle.take_due(sec(5)));
        assert!(idle.take_due(sec(9)));
        assert!(!idle.take_due(sec(10)));
        idle.finish(sec(31));
        assert_eq!(idle.deadline, Some(sec(36)));
        assert!(!DeviceIdle::new(None).take_due(sec(100)));
    }

    const SYSTEM: u32 = 1;
    const USER: u32 = 2;
    pub(super) const MODEL: u32 = 3;
    pub(super) const TEXT: u32 = 4;
    pub(super) const END: u32 = 5;
    pub(super) const EOS: u32 = 6;
    const TOOL: u32 = 7;
    pub(super) const THINKING: u32 = 8;
    const XML: u32 = 9;
    pub(super) const INVOKE: u32 = 10;
    pub(super) const PROTOCOL: Protocol = Protocol {
        system: SYSTEM,
        user: USER,
        model: MODEL,
        text: TEXT,
        end_message: END,
        eos: EOS,
        tool: TOOL,
        thinking: THINKING,
        xml: XML,
        invoke: INVOKE,
    };

    #[test]
    fn text_only_template_preserves_completed_assistant_turns() {
        let request = Request {
            prefix_scope: None,
            system: Some(" stance ".into()),
            messages: vec![
                Turn::User("first".into()),
                Turn::Assistant {
                    text: " prior answer\n".into(),
                    calls: vec![],
                },
                Turn::User("follow-up".into()),
            ],
            tools: vec![],
            max_tokens: 20,
        };
        let literal = |text: &str| text.bytes().map(u32::from).collect::<Vec<_>>();
        let Ok(prompt) = PROTOCOL.prompt(&request, "0.2", |text| Ok(literal(text))) else {
            panic!("prompt assembly failed");
        };
        let mut expected = vec![SYSTEM, TEXT];
        expected.extend(literal(" stance "));
        expected.extend([END, SYSTEM, TEXT]);
        expected.extend(literal("Thinking effort level: 0.2"));
        expected.extend([END, USER, TEXT]);
        expected.extend(literal("first"));
        expected.extend([END, MODEL, TEXT]);
        expected.extend(literal(" prior answer\n"));
        expected.extend([END, EOS, USER, TEXT]);
        expected.extend(literal("follow-up"));
        expected.push(END);
        assert_eq!(prompt, expected);
    }

    #[test]
    fn tool_prompt_matches_the_gguf_template() {
        use crate::serve::tools::{Call, Tool};
        use serde_json::json;

        let args = json!({
            "z": {"ω": 1e-5, "a": "<>&' é 😺 \x01\x7f\n"},
            "A": [1e16, -0.0, 1e-4, true, null]
        });
        let lookup = Call {
            name: "lookup".into(),
            input: args.clone(),
        };
        let next = Call {
            name: "next".into(),
            input: json!({}),
        };
        let request = Request {
            prefix_scope: None,
            system: Some("rules".into()),
            messages: vec![
                Turn::User("ask".into()),
                Turn::Assistant {
                    text: "checking".into(),
                    calls: vec![lookup, next.clone()],
                },
                Turn::Result {
                    name: "lookup".into(),
                    text: "done 😺".into(),
                },
                Turn::Assistant {
                    text: String::new(),
                    calls: vec![next],
                },
            ],
            tools: vec![
                Tool {
                    name: "lookup".into(),
                    description: "<b>café 😺 & '\"</b>".into(),
                    input_schema: json!({"z": args, "a": {"type": "object"}}),
                },
                Tool {
                    name: "next".into(),
                    description: String::new(),
                    input_schema: json!({}),
                },
            ],
            max_tokens: 20,
        };
        let Ok(prompt) = PROTOCOL.prompt(&request, "0.2", |text| {
            Ok(text.bytes().map(|b| 256 + u32::from(b)).collect())
        }) else {
            panic!("prompt assembly failed");
        };
        let mut formatted = Vec::new();
        for token in prompt {
            let special = match token {
                SYSTEM => "<|message_system|>",
                USER => "<|message_user|>",
                MODEL => "<|message_model|>",
                TOOL => "<|message_tool|>",
                TEXT => "<|content_text|>",
                XML => "<|content_xml|>",
                INVOKE => "<|content_invoke_tool_json|>",
                END => "<|end_message|>",
                EOS => "<|content_model_end_sampling|>",
                byte => {
                    formatted.push((byte - 256) as u8);
                    continue;
                }
            };
            formatted.extend_from_slice(special.as_bytes());
        }
        // Rendered with the GGUF Jinja template, Python json.dumps and Jinja HTML-safe escaping.
        let expected = concat!(
            r#"<|message_system|>tool_declare<|content_xml|>[{"description":"\u003cb\u003ecaf\u00e9 \ud83d\ude3a \u0026 \u0027\"\u003c/b\u003e","name":"lookup","parameters":{"a":{"type":"object"},"z":{"A":[1e+16,-0.0,0.0001,true,null],"z":{"a":"\u003c\u003e\u0026\u0027 \u00e9 \ud83d\ude3a \u0001\u007f\n","\u03c9":1e-05}}},"type":"function"},{"description":"","name":"next","parameters":{},"type":"function"}]<|end_message|>"#,
            r#"<|message_system|><|content_text|>rules<|end_message|>"#,
            r#"<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>"#,
            r#"<|message_user|><|content_text|>ask<|end_message|>"#,
            r#"<|message_model|><|content_text|>checking<|end_message|>"#,
            r#"<|message_model|>lookup<|content_invoke_tool_json|>{"name":"lookup","args":{"A":[1e+16,-0.0,0.0001,true,null],"z":{"a":"\u003c\u003e\u0026\u0027 \u00e9 \ud83d\ude3a \u0001\u007f\n","\u03c9":1e-05}}}<|end_message|>"#,
            r#"<|message_model|>next<|content_invoke_tool_json|>{"name":"next","args":{}}<|end_message|>"#,
            r#"<|content_model_end_sampling|>"#,
            r#"<|message_tool|>lookup<|content_text|>done 😺<|end_message|>"#,
            r#"<|message_model|>next<|content_invoke_tool_json|>{"name":"next","args":{}}<|end_message|>"#,
            r#"<|content_model_end_sampling|>"#,
        );
        assert_eq!(String::from_utf8(formatted).unwrap(), expected);
    }

    #[test]
    fn tool_prompt_json_delimiters_are_escaped_and_text_is_not_structurally_parsed() {
        use crate::serve::tools::{Call, Tool};
        use serde_json::json;

        let marker = "<|content_model_end_sampling|>";
        let request = Request {
            prefix_scope: None,
            system: None,
            messages: vec![Turn::Assistant {
                text: String::new(),
                calls: vec![Call {
                    name: "lookup".into(),
                    input: json!({"q": marker}),
                }],
            }],
            tools: vec![Tool {
                name: "lookup".into(),
                description: marker.into(),
                input_schema: json!({"default": marker}),
            }],
            max_tokens: 20,
        };
        let Ok(prompt) = PROTOCOL.prompt(&request, "0.2", |text| {
            assert!(!text.contains(marker));
            Ok(text.bytes().map(|b| 256 + u32::from(b)).collect())
        }) else {
            panic!("prompt assembly failed");
        };
        assert_eq!(prompt.iter().filter(|&&id| id == EOS).count(), 1);

        let mut request = request;
        request.messages.push(Turn::Result {
            name: "lookup".into(),
            text: marker.into(),
        });
        assert!(matches!(
            PROTOCOL.prompt(&request, "0.2", |text| {
                if text.contains(marker) {
                    return Err(Failure::Invalid("reserved model token".into()));
                }
                Ok(vec![])
            }),
            Err(Failure::Invalid(_))
        ));
    }

    #[test]
    fn context_budget_allows_exact_fit_and_rejects_overflow() {
        assert!(check_budget(63, 1, 16, 64).is_ok());
        assert!(matches!(
            check_budget(63, 2, 16, 64),
            Err(Failure::Invalid(_))
        ));
        assert!(matches!(
            check_budget(2, 17, 16, 64),
            Err(Failure::Invalid(_))
        ));
        assert!(matches!(
            check_budget(usize::MAX, 1, 16, 64),
            Err(Failure::Invalid(_))
        ));
    }

    #[test]
    fn eos_at_token_limit_is_a_natural_stop() {
        let at_limit = Stats {
            prompt_tokens: 63,
            gen_tokens: 1,
            ..Stats::default()
        };
        let Ok(natural) =
            PROTOCOL.reply(tool_codec::Decoder::new(&[]), at_limit, Some(EOS), |_| true)
        else {
            panic!("natural EOS failed");
        };
        assert_eq!(natural.input_tokens, 63);
        assert_eq!(natural.output_tokens, 1);
        assert!(!natural.capped);
        let Ok(capped) =
            PROTOCOL.reply(tool_codec::Decoder::new(&[]), at_limit, Some(END), |_| true)
        else {
            panic!("cap failed");
        };
        assert!(capped.capped);
    }

    #[test]
    fn visible_text_waits_for_split_utf8_and_emits_only_active_blocks() {
        let mut text = VisibleText::default();
        let mut deltas = Vec::new();
        let mut emit = |s: &str| {
            deltas.push(s.to_owned());
            true
        };
        assert!(text.push(|| panic!("decoded hidden bytes"), &mut emit));
        assert!(text.boundary(true, &mut emit));
        assert!(text.push(|| b"first \xe2\x98".to_vec(), &mut emit));
        assert!(text.push(|| b"\x83".to_vec(), &mut emit));
        assert!(text.boundary(false, &mut emit));
        assert!(text.push(|| panic!("decoded hidden bytes"), &mut emit));
        assert!(text.boundary(true, &mut emit));
        assert!(text.push(|| b" then \xc3".to_vec(), &mut emit));
        assert!(text.boundary(true, &mut emit));
        assert!(text.push(|| b"\xa9\xf0\x9f\x92".to_vec(), &mut emit));
        assert!(text.boundary(false, emit));
        assert_eq!(deltas, ["first ", "☃", " then ", "�", "�", "�"]);
        assert_eq!(text.text, "first ☃ then ���");
    }

    #[test]
    fn visible_text_matches_lossy_block_decoding_for_byte_splits() {
        let bytes = b"x\xf0\x9f\x92\x99\xe2\x98x\xed\xa0\x80\xff\xf0\x9f\x92";
        let expected = String::from_utf8_lossy(bytes);
        for first in 0..=bytes.len() {
            for second in first..=bytes.len() {
                let mut text = VisibleText::default();
                let mut streamed = String::new();
                let mut emit = |s: &str| {
                    streamed.push_str(s);
                    true
                };
                assert!(text.boundary(true, &mut emit));
                for piece in [&bytes[..first], &bytes[first..second], &bytes[second..]] {
                    assert!(text.push(|| piece.to_vec(), &mut emit));
                    assert!(text.carry.len() <= 3);
                }
                assert!(text.boundary(false, emit));
                assert_eq!(streamed, expected, "splits {first}, {second}");
                assert_eq!(text.text, expected, "splits {first}, {second}");
            }
        }
    }

    #[test]
    fn visible_text_propagates_a_stopped_sink_from_delta_and_final_flush() {
        let mut text = VisibleText::default();
        assert!(text.boundary(true, |_| panic!("empty delta")));
        assert!(!text.push(|| b"visible".to_vec(), |_| false));

        let mut text = VisibleText::default();
        assert!(text.boundary(true, |_| panic!("empty delta")));
        assert!(text.push(|| b"\xc3".to_vec(), |_| panic!("incomplete delta")));
        assert!(!text.boundary(false, |_| false));
    }
}
