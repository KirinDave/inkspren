use super::device::PrefixState;
use super::{InferenceSession, Result, Session, Stats};
use crate::sampler::{Sampler, SamplerRng};
use smol_str::SmolStr;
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

struct Saved<S> {
    conversation: Parked<S>,
    rng: SamplerRng,
}

struct Slots<S> {
    active: SmolStr,
    parked: BTreeMap<SmolStr, Saved<S>>,
    rng: SamplerRng,
    initial_rng: SamplerRng,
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
    fn new(seed: u64) -> Self {
        let rng = SamplerRng::seeded(seed);
        Self {
            active: "main".into(),
            parked: BTreeMap::new(),
            rng,
            initial_rng: rng,
        }
    }

    fn reset_rng(&mut self) {
        self.rng = self.initial_rng;
    }

    fn generate<T>(&mut self, sampler: &mut Sampler, run: impl FnOnce(&mut Sampler) -> T) -> T {
        sampler.set_rng(self.rng);
        let result = run(sampler);
        self.rng = sampler.rng();
        result
    }

    fn switch(
        &mut self,
        name: &str,
        outgoing_bytes: Option<usize>,
        exchange: impl FnOnce(Option<&Parked<S>>) -> Result<Parked<S>>,
    ) -> Result<Switch> {
        if self.active == name {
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
        let retained = self
            .parked
            .values()
            .map(|slot| slot.conversation.bytes)
            .sum::<usize>();
        if outgoing_bytes > HOST_BUDGET - retained {
            return Ok(Switch::Budget);
        }
        let conversation = exchange(incoming.map(|slot| &slot.conversation))?;
        debug_assert_eq!(conversation.bytes, outgoing_bytes);
        let next_rng = self
            .parked
            .remove(name)
            .map_or(self.initial_rng, |slot| slot.rng);
        let rng = std::mem::replace(&mut self.rng, next_rng);
        let old_name = std::mem::replace(&mut self.active, name.into());
        self.parked.insert(old_name, Saved { conversation, rng });
        Ok(Switch::Done)
    }
}

pub(super) struct LocalSlots<'a> {
    session: Session<'a>,
    slots: Slots<PrefixState>,
}

impl<'a> LocalSlots<'a> {
    pub(super) fn new(session: Session<'a>, seed: u64) -> Self {
        Self {
            session,
            slots: Slots::new(seed),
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
                        eprintln!("[{name}: parked, {} tokens]", slot.conversation.position);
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
        self.session.reset()?;
        self.slots.reset_rng();
        Ok(())
    }
    fn ctx_left(&self) -> usize {
        self.session.ctx_left()
    }
    fn position(&self) -> usize {
        self.session.position()
    }
    fn context_cap(&self) -> Option<usize> {
        self.session.context_cap()
    }
    fn softcap(&self) -> f32 {
        self.session.softcap()
    }
    fn prepare(&mut self, tokens: usize) -> Result<()> {
        self.session.prepare(tokens)
    }
    fn prefill(&mut self, tokens: &[u32], greedy: bool) -> Result<Option<u32>> {
        self.session.prefill(tokens, greedy)
    }
    fn generate(
        &mut self,
        first: Option<u32>,
        max: usize,
        sampler: &mut Sampler,
        on_token: impl FnMut(u32) -> bool,
    ) -> Result<()> {
        self.slots.generate(sampler, |sampler| {
            self.session.generate(first, max, sampler, on_token)
        })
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
        let mut slots = Slots::new(7);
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
        assert_eq!(slots.parked["main"].conversation.state, Some(19));
        assert_eq!(
            slots.switch("main", None, |_| panic!("paged switch touched state"))?,
            Switch::Paged
        );
        assert_eq!(slots.active, "b");
        assert_eq!(slots.parked["main"].conversation.state, Some(19));
        assert!(slots
            .switch("main", Some(2), |_| Err("capture failed".into()))
            .is_err());
        assert_eq!(slots.active, "b");
        assert_eq!(slots.parked["main"].conversation.state, Some(19));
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
        assert_eq!(slots.parked["b"].conversation.pending, Some(9));
        assert!(!slots.parked.contains_key("main"));
        Ok(())
    }

    #[test]
    fn four_names_include_active_and_allow_returning_to_an_existing_slot() -> Result<()> {
        let mut slots = Slots::new(7);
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

    #[test]
    fn sampled_slots_match_independent_seeded_runs_across_switch_and_reset() -> Result<()> {
        const SEED: u64 = 402;
        fn sampler(seed: u64) -> Sampler {
            Sampler::new(0.75, 8, 0.95, 12.0, seed)
        }
        fn sample_turn(
            sampler: &mut Sampler,
            pending: Option<u32>,
            salt: u32,
            count: usize,
        ) -> Vec<u32> {
            let mut history = pending.unwrap_or(0);
            (0..count)
                .map(|step| {
                    let logits = std::array::from_fn::<_, 12, _>(|i| {
                        ((i as u32 * 3 + history * (i as u32 + 1) + salt + step as u32) % 19) as f32
                            / 7.0
                    });
                    history = sampler.sample(&logits);
                    history
                })
                .collect()
        }
        fn switch(slots: &mut Slots<()>, to: &str, pending: &mut Option<u32>) -> Result<()> {
            assert_eq!(
                slots.switch(to, Some(0), |incoming| {
                    let empty = Parked {
                        state: None,
                        position: 0,
                        pending: std::mem::replace(pending, incoming.and_then(|slot| slot.pending)),
                        stats: Stats::default(),
                        bytes: 0,
                    };
                    Ok(empty)
                })?,
                Switch::Done
            );
            Ok(())
        }

        let (mut isolated_a, mut isolated_b) = (sampler(SEED), sampler(SEED));
        let a1 = sample_turn(&mut isolated_a, None, 2, 7);
        let a2 = sample_turn(&mut isolated_a, a1.last().copied(), 3, 8);
        let b1 = sample_turn(&mut isolated_b, None, 6, 13);
        let b2 = sample_turn(&mut isolated_b, b1.last().copied(), 8, 9);
        let mut slots = Slots::new(SEED);
        let mut work = sampler(1); // CLI scratch; each slot supplies its own cursor.
        let mut pending = None;
        let actual = slots.generate(&mut work, |s| sample_turn(s, pending, 2, 7));
        assert_eq!(actual, a1);
        pending = actual.last().copied();
        switch(&mut slots, "other", &mut pending)?;
        assert_eq!(pending, None);
        let actual = slots.generate(&mut work, |s| sample_turn(s, pending, 6, 13));
        assert_eq!(actual, b1);
        pending = actual.last().copied();
        switch(&mut slots, "main", &mut pending)?;
        assert_eq!(pending, a1.last().copied());
        assert_eq!(
            slots.switch("paged-refusal", None, |_| panic!("must not switch"))?,
            Switch::Paged
        );
        assert_eq!(
            slots.generate(&mut work, |s| sample_turn(s, pending, 3, 8)),
            a2
        );
        slots.reset_rng();
        pending = None;
        assert_eq!(
            slots.generate(&mut work, |s| sample_turn(s, pending, 2, 7)),
            a1
        );
        switch(&mut slots, "other", &mut pending)?;
        assert_eq!(pending, b1.last().copied());
        assert_eq!(
            slots.generate(&mut work, |s| sample_turn(s, pending, 8, 9)),
            b2
        );
        Ok(())
    }
}
