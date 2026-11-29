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

#[cfg(all(feature = "serve", all(feature = "rocm", feature = "iq3")))]
pub(crate) struct SignalState {
    values: Buffer<f32>,
    sensor_triggers: Buffer<u32>,
    actuator_fires: Buffer<u32>,
    pub(crate) writer_diag: Option<super::WriterDiag>,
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

    #[allow(dead_code)]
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
