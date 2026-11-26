use super::{id_suffix, message, tool_block, with_request_id, ApiError, Failure, Outcome, Reply};
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use futures_util::{stream, StreamExt};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::thread;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot};

const DELTA_CAPACITY: usize = 8;
const STALL_TIMEOUT: Duration = Duration::from_secs(5);
const STALL_RETRY: Duration = Duration::from_millis(2);

type Startup = Result<usize, Failure>;

pub(super) struct Producer {
    startup: Option<oneshot::Sender<Startup>>,
    deltas: mpsc::Sender<String>,
    stalled: bool,
}

pub(super) struct Consumer {
    startup: oneshot::Receiver<Startup>,
    deltas: mpsc::Receiver<String>,
}

pub(super) fn channel() -> (Producer, Consumer) {
    let (startup, started) = oneshot::channel();
    let (deltas, events) = mpsc::channel(DELTA_CAPACITY);
    (
        Producer {
            startup: Some(startup),
            deltas,
            stalled: false,
        },
        Consumer {
            startup: started,
            deltas: events,
        },
    )
}

impl Producer {
    pub(super) fn start(&mut self, input_tokens: usize) -> bool {
        self.startup
            .take()
            .expect("inference starts once")
            .send(Ok(input_tokens))
            .is_ok()
    }

    pub(super) fn finish(self, completion: oneshot::Sender<Outcome>, outcome: Outcome) {
        drop(self.deltas);
        if let Some(startup) = self.startup {
            let failure = outcome.err().unwrap_or_else(|| {
                Failure::Internal("stream did not start before inference finished".into())
            });
            let _ = startup.send(Err(failure));
        } else {
            let _ = completion.send(outcome);
        }
    }

    pub(super) fn cancelled(&self) -> bool {
        self.stalled || self.deltas.is_closed()
    }

    pub(super) fn delta(&mut self, text: &str) -> bool {
        debug_assert!(self.startup.is_none(), "start before emitting text");
        self.send_delta(text, STALL_TIMEOUT)
    }

    fn send_delta(&mut self, text: &str, timeout: Duration) -> bool {
        let mut text = text.to_owned();
        let mut deadline = None;
        // Only wait on a full queue; inference never needs an async runtime.
        loop {
            match self.deltas.try_send(text) {
                Ok(()) => return true,
                Err(mpsc::error::TrySendError::Closed(_)) => return false,
                Err(mpsc::error::TrySendError::Full(value)) => text = value,
            }
            let deadline = *deadline.get_or_insert_with(|| Instant::now() + timeout);
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                self.stalled = true;
                return false;
            }
            thread::sleep(remaining.min(STALL_RETRY));
        }
    }
}

impl Consumer {
    pub(super) async fn into_response(
        self,
        completion: oneshot::Receiver<Outcome>,
        tools_enabled: bool,
    ) -> Result<Response, ApiError> {
        let input_tokens = self.startup.await.map_err(|_| ApiError::unavailable())??;
        let suffix = id_suffix();
        let request_id = format!("req_{suffix}");
        let start = event(
            "message_start",
            json!({ "message": message(&suffix, json!([]), None, input_tokens, 0) }),
        );
        let content = stream::once(async move {
            let mut deltas = self.deltas;
            // Preserve the eager start for text-only requests, but don't create
            // a text block ahead of a possibly tool-only response.
            let first = if tools_enabled {
                deltas.recv().await
            } else {
                None
            };
            let has_text_block = !tools_enabled || first.is_some();
            let initial = stream::iter(
                [has_text_block.then(text_block_start), first.map(text_delta)]
                    .into_iter()
                    .flatten(),
            );
            let deltas = stream::unfold(deltas, |mut deltas| async {
                let text = deltas.recv().await?;
                Some((text_delta(text), deltas))
            });
            let finale = stream::once(async move {
                let outcome = completion
                    .await
                    .map_err(|_| ApiError::unavailable())
                    .and_then(|outcome| outcome.map_err(ApiError::from));
                closing_events(outcome, &suffix, has_text_block)
            })
            .flat_map(stream::iter);
            initial.chain(deltas).chain(finale)
        })
        .flatten();
        let events = stream::iter([start])
            .chain(content)
            .map(Ok::<_, Infallible>);
        Ok(with_request_id(
            Sse::new(events).into_response(),
            &request_id,
        ))
    }
}

fn closing_events(
    outcome: Result<Reply, ApiError>,
    suffix: &str,
    has_text_block: bool,
) -> Vec<Event> {
    let reply = match outcome {
        Ok(reply) => reply,
        Err(error) => {
            return vec![event(
                "error",
                json!({ "error": { "type": error.kind, "message": error.message } }),
            )];
        }
    };

    let calls = reply.tool_calls();
    let mut events = Vec::new();
    let first_tool = if has_text_block || calls.is_empty() {
        if !has_text_block {
            events.push(text_block_start());
        }
        events.push(block_stop(0));
        1
    } else {
        0
    };
    for (index, call) in calls.iter().enumerate() {
        let index = first_tool + index;
        let content_block = tool_block(suffix, index, &call.name, &json!({}));
        let partial_json = call.input.to_string();
        events.extend([
            event(
                "content_block_start",
                json!({ "index": index, "content_block": content_block }),
            ),
            event(
                "content_block_delta",
                json!({
                    "index": index,
                    "delta": { "type": "input_json_delta", "partial_json": partial_json },
                }),
            ),
            block_stop(index),
        ]);
    }
    events.extend([
        event(
            "message_delta",
            json!({
                "delta": { "stop_reason": reply.stop_reason(), "stop_sequence": null },
                "usage": { "output_tokens": reply.output_tokens },
            }),
        ),
        event("message_stop", json!({})),
    ]);
    events
}

fn text_block_start() -> Event {
    event(
        "content_block_start",
        json!({ "index": 0, "content_block": { "type": "text", "text": "" } }),
    )
}

fn text_delta(text: String) -> Event {
    event(
        "content_block_delta",
        json!({ "index": 0, "delta": { "type": "text_delta", "text": text } }),
    )
}

fn block_stop(index: usize) -> Event {
    event("content_block_stop", json!({ "index": index }))
}

fn event(kind: &'static str, mut fields: Value) -> Event {
    fields["type"] = Value::from(kind);
    Event::default().event(kind).data(fields.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn producer_stops_at_the_deadline_when_the_queue_stays_full() {
        let (mut producer, _consumer) = channel();
        assert!(producer.start(56));
        for _ in 0..DELTA_CAPACITY {
            assert!(producer.delta("unread"));
        }
        assert!(!producer.send_delta("stalled", Duration::from_millis(10)));
        assert!(producer.cancelled());
    }
}
