use super::{message, tool_block, with_request_id, ApiError, Failure, Outcome, Reply};
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use futures_util::{stream, StreamExt};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{Duration, Instant};
use super::Wake;
use tokio::sync::{mpsc, oneshot, OwnedSemaphorePermit, Semaphore};

const DELTA_CAPACITY: usize = 8;
const STALL_TIMEOUT: Duration = Duration::from_secs(5);

type Startup = Result<usize, Failure>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum OutputReady {
    Ready,
    Blocked(Instant),
    Cancelled,
}

struct Delta {
    text: String,
    _bytes: OwnedSemaphorePermit,
}

pub(super) struct Producer {
    startup: Option<oneshot::Sender<Startup>>,
    deltas: mpsc::Sender<Delta>,
    trailing: oneshot::Sender<Option<String>>,
    available: Arc<Semaphore>,
    max_delta: usize,
    pending: Option<(String, Instant)>,
    stalled: bool,
}

pub(super) struct Consumer {
    startup: oneshot::Receiver<Startup>,
    deltas: mpsc::Receiver<Delta>,
    trailing: oneshot::Receiver<Option<String>>,
    wake: Arc<Wake>,
}

pub(super) fn channel(bytes: usize, wake: Arc<Wake>) -> (Producer, Consumer) {
    let (startup, started) = oneshot::channel();
    let (deltas, events) = mpsc::channel(DELTA_CAPACITY);
    let (trailing, last) = oneshot::channel();
    // Reserve half the byte budget for one delta from the in-flight step.
    // The ready queue plus that delta never exceed the configured byte limit.
    let max_delta = bytes / 2;
    (
        Producer {
            startup: Some(startup),
            deltas,
            trailing,
            available: Arc::new(Semaphore::new(max_delta)),
            max_delta,
            pending: None,
            stalled: false,
        },
        Consumer {
            startup: started,
            deltas: events,
            trailing: last,
            wake,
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
        let _ = self.trailing.send(self.pending.map(|(text, _)| text));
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
        if text.len() > self.max_delta || self.cancelled() || self.pending.is_some() {
            self.stalled = true;
            return false;
        }
        if let Err(text) = self.send(text.to_owned()) {
            self.pending = Some((text, Instant::now() + STALL_TIMEOUT));
        }
        !self.cancelled()
    }

    pub(super) fn ready(&mut self, now: Instant) -> OutputReady {
        if self.cancelled() {
            return OutputReady::Cancelled;
        }
        if let Some((text, deadline)) = self.pending.take() {
            if now >= deadline {
                self.stalled = true;
                return OutputReady::Cancelled;
            }
            if let Err(text) = self.send(text) {
                if self.cancelled() {
                    return OutputReady::Cancelled;
                }
                self.pending = Some((text, deadline));
                return OutputReady::Blocked(deadline);
            }
        }
        OutputReady::Ready
    }

    /// The legacy serial engine cannot yield in the middle of inference. Keep
    /// its bounded wait; the resumable worker instead calls `ready` between steps.
    pub(super) fn drain_serial(&mut self) -> bool {
        loop {
            let now = Instant::now();
            match self.ready(now) {
                OutputReady::Ready => return true,
                OutputReady::Cancelled => return false,
                OutputReady::Blocked(deadline) => std::thread::sleep(
                    deadline
                        .saturating_duration_since(now)
                        .min(Duration::from_millis(2)),
                ),
            }
        }
    }

    fn send(&self, text: String) -> Result<(), String> {
        let bytes = match self
            .available
            .clone()
            .try_acquire_many_owned(text.len() as u32)
        {
            Ok(bytes) => bytes,
            Err(_) => return Err(text),
        };
        self.deltas
            .try_send(Delta {
                text,
                _bytes: bytes,
            })
            .map_err(|error| error.into_inner().text)
    }
}

impl Consumer {
    pub(super) async fn into_response(
        self,
        completion: oneshot::Receiver<Outcome>,
        tools_enabled: bool,
        suffix: String,
    ) -> Result<Response, ApiError> {
        let input_tokens = self.startup.await.map_err(|_| ApiError::unavailable())??;
        let request_id = format!("req_{suffix}");
        let start = event(
            "message_start",
            json!({ "message": message(&suffix, json!([]), None, input_tokens, 0) }),
        );
        let content = stream::once(async move {
            let deltas = stream::unfold((self.deltas, self.wake), |(mut deltas, wake)| async {
                let Delta { text, _bytes } = deltas.recv().await?;
                drop(_bytes);
                wake.notify();
                Some((text, (deltas, wake)))
            });
            let trailing = stream::once(async move { self.trailing.await.ok().flatten() })
                .filter_map(std::future::ready);
            let mut deltas = Box::pin(deltas.chain(trailing));
            // Preserve the eager start for text-only requests, but don't create
            // a text block ahead of a possibly tool-only response.
            let first = if tools_enabled {
                deltas.next().await
            } else {
                None
            };
            let has_text_block = !tools_enabled || first.is_some();
            let initial = stream::iter(
                [has_text_block.then(text_block_start), first.map(text_delta)]
                    .into_iter()
                    .flatten(),
            );
            let deltas = deltas.map(text_delta);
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
    fn producer_parks_and_times_out_without_waiting_on_the_consumer() {
        let (mut producer, _consumer) = channel(1024, Arc::new(Wake::default()));
        assert!(producer.start(56));
        for _ in 0..=DELTA_CAPACITY {
            assert!(producer.delta("unread"));
        }
        let OutputReady::Blocked(deadline) = producer.ready(Instant::now()) else {
            panic!("expected pressure")
        };
        assert_eq!(producer.ready(deadline), OutputReady::Cancelled);
        assert!(producer.cancelled());
    }

    #[test]
    fn byte_credit_is_bounded_independently_of_frame_capacity() {
        let (mut producer, mut consumer) = channel(12, Arc::new(Wake::default()));
        assert!(producer.start(56));
        assert!(producer.delta("1234"));
        assert!(producer.delta("next"));
        assert!(matches!(
            producer.ready(Instant::now()),
            OutputReady::Blocked(_)
        ));
        let delta = consumer.deltas.try_recv().unwrap();
        assert_eq!(delta.text, "1234");
        drop(delta);
        assert_eq!(producer.ready(Instant::now()), OutputReady::Ready);
        assert_eq!(consumer.deltas.try_recv().unwrap().text, "next");
        assert!(!producer.delta("too large"));
    }
}
