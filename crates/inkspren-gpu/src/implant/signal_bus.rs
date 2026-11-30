//! Device-side named signal bus (`f32` values + `u32` trigger/fire counters)
//! enabling zero-host-sync cross-hook communication between implant sensors and
//! actuators.

use crate::driver::{Buffer, Stream};
use crate::Result;
use smol_str::SmolStr;
use std::collections::BTreeMap;
use std::sync::Arc;

pub(super) const MAX_SLOTS: usize = 64;

/// Named values, triggers and fires read back after a turn.
pub(crate) type Snapshot = (BTreeMap<SmolStr, f32>, BTreeMap<SmolStr, u32>, BTreeMap<SmolStr, u32>);

pub(crate) struct SignalBus {
    signal_slots: BTreeMap<SmolStr, u32>,
    sensor_slots: BTreeMap<SmolStr, u32>,
    actuator_slots: BTreeMap<SmolStr, u32>,
    pub(crate) values: Buffer<f32>,
    pub(crate) sensor_triggers: Buffer<u32>,
    pub(crate) actuator_fires: Buffer<u32>,
}

const CYCLE_RING: usize = 512;
const CYCLE_MASK: usize = CYCLE_RING - 1;

/// Exact verbatim token-cycle fallback for closed-loop `loop-escape`.
/// Runs strictly on host-side committed token IDs (<150 ns/tok, zero GPU syncs),
/// stays 100% dormant on normal text and 3-row verbatim copies, and pulses the
/// gated `TOP16` attention-zeroing signal bus when an exact cycle locks in
/// (periods 1..=128 tokens, covering short token loops through period-60+ list loops).
#[derive(Clone, Debug)]
pub(crate) struct CycleEscape {
    ring: [u32; CYCLE_RING],
    head: usize,
    len: usize,
    cooldown: u32,
    armed: bool,
    pub(crate) triggers: u32,
}

impl Default for CycleEscape {
    fn default() -> Self {
        Self {
            ring: [0; CYCLE_RING],
            head: 0,
            len: 0,
            cooldown: 0,
            armed: false,
            triggers: 0,
        }
    }
}

impl CycleEscape {
    pub(crate) fn reset(&mut self) {
        self.head = 0;
        self.len = 0;
        self.cooldown = 0;
        self.armed = false;
        self.triggers = 0;
    }

    pub(crate) fn observe(&mut self, token: u32) {
        self.ring[self.head] = token;
        self.head = (self.head + 1) & CYCLE_MASK;
        if self.len < CYCLE_RING {
            self.len += 1;
        }
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return;
        }
        let last = token;
        for p in 1..=128 {
            let (min_reps, min_span) = if p <= 8 {
                (6, 18)
            } else if p <= 32 {
                (4, 36)
            } else {
                (3, 99)
            };
            let need = (p * min_reps).max(min_span);
            if self.len < need {
                continue;
            }
            // Fast-reject on the newest token before scanning the full period.
            if self.ring[(self.head + CYCLE_RING - 1 - p) & CYCLE_MASK] != last {
                continue;
            }
            let mut matched = true;
            for i in 1..(need - p) {
                let a = self.ring[(self.head + CYCLE_RING - 1 - i) & CYCLE_MASK];
                let b = self.ring[(self.head + CYCLE_RING - 1 - i - p) & CYCLE_MASK];
                if a != b {
                    matched = false;
                    break;
                }
            }
            if matched {
                self.armed = true;
                self.cooldown = 20;
                self.triggers += 1;
                return;
            }
        }
    }

    pub(crate) fn take_armed(&mut self) -> bool {
        std::mem::take(&mut self.armed)
    }
}

#[cfg(all(feature = "serve", all(feature = "rocm", feature = "iq3")))]
pub(crate) struct SignalState {
    values: Buffer<f32>,
    sensor_triggers: Buffer<u32>,
    actuator_fires: Buffer<u32>,
    pub(crate) writer_diag: Option<super::WriterDiag>,
    pub(crate) cycle: CycleEscape,
}

#[cfg(all(feature = "serve", all(feature = "rocm", feature = "iq3")))]
impl SignalState {
    pub(crate) const BASE_BYTES: usize = MAX_SLOTS * (size_of::<f32>() + 2 * size_of::<u32>());

    /// The writer diagnostic pair is charged only when writers are installed.
    pub(crate) const WRITER_BYTES: usize = 4 * size_of::<u32>() + 2 * size_of::<f32>();

    pub(crate) fn new(stream: &Arc<Stream>, writer_diag: bool) -> Result<Self> {
        let writer_diag = if writer_diag {
            Some(super::WriterDiag {
                counts: stream.alloc_zeros(4)?,
                amps: stream.alloc_zeros(2)?,
            })
        } else {
            None
        };
        Ok(Self {
            values: stream.alloc_zeros(MAX_SLOTS)?,
            sensor_triggers: stream.alloc_zeros(MAX_SLOTS)?,
            actuator_fires: stream.alloc_zeros(MAX_SLOTS)?,
            writer_diag,
            cycle: CycleEscape::default(),
        })
    }

    pub(crate) fn bytes(&self) -> usize {
        Self::BASE_BYTES + self.writer_diag.as_ref().map_or(0, |_| Self::WRITER_BYTES)
    }
}

impl SignalBus {
    #[cfg(all(feature = "serve", all(feature = "rocm", feature = "iq3")))]
    pub(super) fn has_state(&self) -> bool {
        !(self.signal_slots.is_empty() && self.sensor_slots.is_empty() && self.actuator_slots.is_empty())
    }

    #[cfg(all(feature = "serve", all(feature = "rocm", feature = "iq3")))]
    pub(super) fn swap_state(&mut self, state: &mut SignalState) {
        std::mem::swap(&mut self.values, &mut state.values);
        std::mem::swap(&mut self.sensor_triggers, &mut state.sensor_triggers);
        std::mem::swap(&mut self.actuator_fires, &mut state.actuator_fires);
    }

    pub fn new(stream: &Arc<Stream>) -> Result<Self> {
        Ok(Self {
            signal_slots: BTreeMap::new(),
            sensor_slots: BTreeMap::new(),
            actuator_slots: BTreeMap::new(),
            values: stream.alloc_zeros(MAX_SLOTS)?,
            sensor_triggers: stream.alloc_zeros(MAX_SLOTS)?,
            actuator_fires: stream.alloc_zeros(MAX_SLOTS)?,
        })
    }

    pub fn clear_registry(&mut self, stream: &Arc<Stream>) -> Result<()> {
        self.signal_slots.clear();
        self.sensor_slots.clear();
        self.actuator_slots.clear();
        self.reset(stream)
    }

    pub fn intern_signal(&mut self, name: &str) -> Result<u32> {
        if let Some(&id) = self.signal_slots.get(name) {
            return Ok(id);
        }
        let id = self.signal_slots.len();
        if id >= MAX_SLOTS {
            return Err(crate::ImplantGpuError::SignalBusFull {
                kind: "signal",
                limit: MAX_SLOTS,
            }
            .into());
        }
        self.signal_slots.insert(name.into(), id as u32);
        Ok(id as u32)
    }

    pub fn intern_sensor(&mut self, name: &str) -> Result<u32> {
        if let Some(&id) = self.sensor_slots.get(name) {
            return Ok(id);
        }
        let id = self.sensor_slots.len();
        if id >= MAX_SLOTS {
            return Err(crate::ImplantGpuError::SignalBusFull {
                kind: "sensor",
                limit: MAX_SLOTS,
            }
            .into());
        }
        self.sensor_slots.insert(name.into(), id as u32);
        Ok(id as u32)
    }

    pub fn intern_actuator(&mut self, name: &str) -> Result<u32> {
        if let Some(&id) = self.actuator_slots.get(name) {
            return Ok(id);
        }
        let id = self.actuator_slots.len();
        if id >= MAX_SLOTS {
            return Err(crate::ImplantGpuError::SignalBusFull {
                kind: "actuator",
                limit: MAX_SLOTS,
            }
            .into());
        }
        self.actuator_slots.insert(name.into(), id as u32);
        Ok(id as u32)
    }

    pub fn reset(&mut self, stream: &Arc<Stream>) -> Result<()> {
        stream.memset_zeros(&mut self.values)?;
        stream.memset_zeros(&mut self.sensor_triggers)?;
        stream.memset_zeros(&mut self.actuator_fires)?;
        Ok(())
    }

    pub fn write_signal(&mut self, stream: &Arc<Stream>, slot: u32, value: f32) -> Result<()> {
        let idx = slot as usize;
        if idx < MAX_SLOTS {
            stream.memcpy_htod(&[value], &mut self.values.slice_mut(idx..idx + 1))?;
        }
        Ok(())
    }

    pub fn snapshot(
        &self,
        stream: &Arc<Stream>,
    ) -> Result<Snapshot> {
        let mut vals = vec![0.0f32; MAX_SLOTS];
        let mut strig = vec![0u32; MAX_SLOTS];
        let mut afires = vec![0u32; MAX_SLOTS];
        if !self.signal_slots.is_empty() {
            stream.memcpy_dtoh(&self.values, &mut vals)?;
        }
        if !self.sensor_slots.is_empty() {
            stream.memcpy_dtoh(&self.sensor_triggers, &mut strig)?;
        }
        if !self.actuator_slots.is_empty() {
            stream.memcpy_dtoh(&self.actuator_fires, &mut afires)?;
        }
        let signals = self
            .signal_slots
            .iter()
            .map(|(k, &id)| (k.clone(), vals[id as usize]))
            .collect();
        let sensors = self
            .sensor_slots
            .iter()
            .map(|(k, &id)| (k.clone(), strig[id as usize]))
            .collect();
        let actuators = self
            .actuator_slots
            .iter()
            .map(|(k, &id)| (k.clone(), afires[id as usize]))
            .collect();
        Ok((signals, sensors, actuators))
    }
}

#[cfg(test)]
mod tests {
    use super::CycleEscape;

    #[test]
    fn cycle_escape_ignores_three_row_copy_and_catches_six_rep_period_four() {
        let mut det = CycleEscape::default();
        // 3-row verbatim JSON copy: must stay dormant.
        for _ in 0..3 {
            for tok in [10, 20, 30, 40, 50] {
                det.observe(tok);
                assert!(!det.take_armed());
            }
        }
        assert_eq!(det.triggers, 0);

        // Period-4 token loop ("k=l=?"): 5 reps = 20 tok -> dormant; 6th rep = 24 tok -> fires.
        det.reset();
        for rep in 0..6 {
            for (j, tok) in [100, 200, 300, 400].into_iter().enumerate() {
                det.observe(tok);
                let fired = det.take_armed();
                if rep == 5 && j == 3 {
                    assert!(fired, "expected trigger on 6th period-4 repeat");
                } else {
                    assert!(!fired, "unexpected early trigger at rep={rep} j={j}");
                }
            }
        }
        assert_eq!(det.triggers, 1);
        // Cooldown prevents re-triggering during the 16-step EMA decay window.
        for _ in 0..4 {
            for tok in [100, 200, 300, 400] {
                det.observe(tok);
                assert!(!det.take_armed());
            }
        }
    }

    #[test]
    fn cycle_escape_catches_four_rep_sentence_loop() {
        let mut det = CycleEscape::default();
        let sentence: [u32; 15] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        for rep in 0..4 {
            for (j, tok) in sentence.into_iter().enumerate() {
                det.observe(tok);
                let fired = det.take_armed();
                if rep == 3 && j == 14 {
                    assert!(fired, "expected trigger on 4th period-15 repeat");
                } else {
                    assert!(!fired);
                }
            }
        }
        assert_eq!(det.triggers, 1);
    }

    #[test]
    fn cycle_escape_catches_three_rep_period_sixty_bullet_loop() {
        let mut det = CycleEscape::default();
        let unit: Vec<u32> = (1000..1060).collect();
        for rep in 0..3 {
            for (j, &tok) in unit.iter().enumerate() {
                det.observe(tok);
                let fired = det.take_armed();
                if rep == 2 && j == 59 {
                    assert!(fired, "expected trigger on 3rd period-60 repeat");
                } else {
                    assert!(!fired);
                }
            }
        }
        assert_eq!(det.triggers, 1);
    }
}
