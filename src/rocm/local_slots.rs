use super::device::PrefixState;
use super::{InferenceSession, Result, Session, Stats};
use crate::sampler::Sampler;
use std::collections::BTreeMap;

const MAX_NAMES: usize = 4;
const HOST_BUDGET: usize = 2 << 30;

struct Parked<S> {
    state: Option<S>,
    position: usize,
    pending: Option<u32>,
    stats: Stats,
    bytes: usize,
}

struct Slots<S> {
    active: String,
    parked: BTreeMap<String, Parked<S>>,
}

impl<S> Default for Slots<S> {
    fn default() -> Self {
        Self {
            active: "main".into(),
            parked: BTreeMap::new(),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Switch {
    Done,
    AlreadyActive,
    NameLimit,
    Paged,
    Budget,
}

impl<S> Slots<S> {
    fn switch(
        &mut self,
        name: &str,
        outgoing_bytes: Option<usize>,
        exchange: impl FnOnce(Option<&Parked<S>>) -> Result<Parked<S>>,
    ) -> Result<Switch> {
        if name == self.active {
            return Ok(Switch::AlreadyActive);
        }
        let Some(outgoing_bytes) = outgoing_bytes else {
            return Ok(Switch::Paged);
        };
        let incoming = self.parked.get(name);
        if incoming.is_none() && self.parked.len() + 1 == MAX_NAMES {
            return Ok(Switch::NameLimit);
        }
        // The incoming checkpoint must stay live while the outgoing one is captured.
        let retained = self.parked.values().map(|slot| slot.bytes).sum::<usize>();
        if outgoing_bytes > HOST_BUDGET - retained {
            return Ok(Switch::Budget);
        }
        let outgoing = exchange(incoming)?;
        debug_assert_eq!(outgoing.bytes, outgoing_bytes);
        self.parked.remove(name);
        self.parked
            .insert(std::mem::replace(&mut self.active, name.into()), outgoing);
        Ok(Switch::Done)
    }
}

pub(super) struct LocalSlots<'a> {
    session: Session<'a>,
    slots: Slots<PrefixState>,
}

impl<'a> LocalSlots<'a> {
    pub(super) fn new(session: Session<'a>) -> Self {
        Self {
            session,
            slots: Slots::default(),
        }
    }

    fn select(&mut self, name: &str) -> Result<()> {
        let s = &mut self.session;
        let bytes = s.engine.dense_covers(s.pos).then(|| {
            if s.pos == 0 {
                0
            } else {
                s.engine.device.prefix_state_bytes(&s.engine.cache, s.pos)
            }
        });
        let outcome = self.slots.switch(name, bytes, |incoming| {
            let engine = &mut *s.engine;
            let state = (s.pos != 0)
                .then(|| engine.device.capture_prefix_state(&engine.cache, s.pos))
                .transpose()?;
            let bytes = state.as_ref().map_or(0, PrefixState::bytes);
            let outgoing = Parked {
                state,
                position: s.pos,
                pending: s.pending,
                stats: s.stats,
                bytes,
            };
            if let Some((incoming, checkpoint)) =
                incoming.and_then(|slot| Some((slot, slot.state.as_ref()?)))
            {
                engine
                    .device
                    .restore_prefix_state(&engine.cache, checkpoint)?;
                s.pos = incoming.position;
                s.pending = incoming.pending;
                s.stats = incoming.stats;
            } else {
                s.reset()?;
            }
            Ok(outgoing)
        })?;
        match outcome {
            Switch::Done => eprintln!("[slot {name}: {} tokens]", s.pos),
            Switch::NameLimit => eprintln!("[four-slot limit; still in {}]", self.slots.active),
            Switch::Paged => eprintln!(
                "[cannot park paged context; still in {}]",
                self.slots.active
            ),
            Switch::Budget => eprintln!(
                "[switch would exceed 2 GiB of saved context; still in {}]",
                self.slots.active
            ),
            Switch::AlreadyActive => {}
        }
        Ok(())
    }
}

fn valid_name(name: &str) -> bool {
    (1..=32).contains(&name.len())
        && name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_'))
}

impl InferenceSession for LocalSlots<'_> {
    fn chat_command(&mut self, line: &str) -> Result<bool> {
        let mut words = line.split_whitespace();
        match words.next() {
            Some("/slots") => {
                if words.next().is_some() {
                    eprintln!("[usage: /slots]");
                } else {
                    eprintln!(
                        "[{}: active, {} tokens]",
                        self.slots.active, self.session.pos
                    );
                    for (name, slot) in &self.slots.parked {
                        eprintln!("[{name}: parked, {} tokens]", slot.position);
                    }
                }
            }
            Some(command @ ("/slot" | "/drop")) => {
                let name = words.next().filter(|name| valid_name(name));
                if let Some(name) = name.filter(|_| words.next().is_none()) {
                    if command == "/slot" {
                        self.select(name)?;
                    } else if self.slots.parked.remove(name).is_some() {
                        eprintln!("[dropped {name}]");
                    } else {
                        eprintln!("[{name} is not a parked slot]");
                    }
                } else {
                    eprintln!("[usage: {command} NAME (1–32 ASCII letters, digits, '-' or '_')]");
                }
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn reset(&mut self) -> Result<()> {
        self.session.reset()
    }
    fn ctx_left(&self) -> usize {
        self.session.ctx_left()
    }
    fn position(&self) -> usize {
        self.session.position()
    }
    fn max_ctx(&self) -> usize {
        self.session.max_ctx()
    }
    fn softcap(&self) -> f32 {
        self.session.softcap()
    }
    fn prepare(&mut self, tokens: usize) -> Result<()> {
        self.session.prepare(tokens)
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<u32> {
        self.session.prefill(tokens)
    }
    fn generate(
        &mut self,
        first: u32,
        max: usize,
        sampler: &mut Sampler,
        on_token: impl FnMut(u32) -> bool,
    ) -> Result<()> {
        self.session.generate(first, max, sampler, on_token)
    }
    fn stats(&self) -> Stats {
        self.session.stats()
    }
    fn memory_note(&self, bench: bool) -> String {
        self.session.memory_note(bench)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parked(id: u32, bytes: usize) -> Parked<u32> {
        Parked {
            state: Some(id),
            position: id as usize,
            pending: Some(id + 1),
            stats: Stats {
                prompt_tokens: id as usize,
                ..Stats::default()
            },
            bytes,
        }
    }

    #[test]
    fn switch_counts_target_during_capture_and_keeps_state_on_refusal() -> Result<()> {
        let mut slots = Slots::default();
        slots.switch("b", Some(HOST_BUDGET - 2), |incoming| {
            assert!(incoming.is_none());
            Ok(parked(19, HOST_BUDGET - 2))
        })?;
        assert_eq!(
            slots.switch("main", Some(3), |_| panic!(
                "over-budget switch touched state"
            ))?,
            Switch::Budget
        );
        assert_eq!(slots.active, "b");
        assert_eq!(slots.parked["main"].state, Some(19));
        assert_eq!(
            slots.switch("main", None, |_| panic!("paged switch touched state"))?,
            Switch::Paged
        );
        assert_eq!(slots.active, "b");
        assert_eq!(slots.parked["main"].state, Some(19));
        assert!(slots
            .switch("main", Some(2), |_| Err("capture failed".into()))
            .is_err());
        assert_eq!(slots.active, "b");
        assert_eq!(slots.parked["main"].state, Some(19));
        assert_eq!(
            slots.switch("main", Some(2), |incoming| {
                let a = incoming.unwrap();
                assert_eq!(
                    (a.position, a.pending, a.stats.prompt_tokens),
                    (19, Some(20), 19)
                );
                Ok(parked(8, 2))
            })?,
            Switch::Done
        );
        assert_eq!(slots.active, "main");
        assert_eq!(slots.parked["b"].pending, Some(9));
        assert!(!slots.parked.contains_key("main"));
        Ok(())
    }

    #[test]
    fn four_names_include_active_and_allow_returning_to_an_existing_slot() -> Result<()> {
        let mut slots = Slots::default();
        for name in ["b", "c", "d"] {
            assert_eq!(
                slots.switch(name, Some(1), |_| Ok(parked(1, 1)))?,
                Switch::Done
            );
        }
        assert_eq!(
            slots.switch("e", Some(0), |_| panic!("created fifth slot"))?,
            Switch::NameLimit
        );
        assert_eq!(
            slots.switch("d", Some(0), |_| panic!("reloaded active slot"))?,
            Switch::AlreadyActive
        );
        assert_eq!(
            slots.switch("main", Some(1), |_| Ok(parked(2, 1)))?,
            Switch::Done
        );
        assert!(slots.parked.remove("d").is_some());
        assert_eq!(
            slots.switch("e", Some(1), |_| Ok(parked(3, 1)))?,
            Switch::Done
        );
        assert!(valid_name("work_42-log"));
        for name in [
            "",
            "contains a space",
            "../main",
            "othér",
            "123456789012345678901234567890123",
        ] {
            assert!(!valid_name(name));
        }
        Ok(())
    }
}
