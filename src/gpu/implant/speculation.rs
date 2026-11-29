use super::{GpuAttnActuator, GpuPatchStack, GpuSparseSensor, NH};
use crate::gpu::Result;
use crate::gpu::driver::{Buffer, LaunchConfig, PushKernelArg, Stream};
use crate::gpu::schedule::verify_graph::{DETECTOR, WIDTH};
use crate::traversal::{execution_slots, physical_layer};
use std::sync::Arc;

const SLOTS: usize = super::signal_bus::MAX_SLOTS;
const PLANES: usize = 3;
const SENSOR: u32 = 0;
const GATE: u32 = 1;
const FIRE: u32 = 2;

struct Program {
    ops: Vec<[u32; 4]>,
    initial_gates: Vec<(usize, f32)>,
}

impl Program {
    fn new(
        sensors: &[GpuSparseSensor],
        actuators: &[GpuAttnActuator],
        persona_fires: impl Fn(usize) -> Option<(u32, u32)>,
    ) -> Result<Self> {
        let mut ops = Vec::new();
        let mut written = [false; SLOTS];
        let mut initial_gates = Vec::new();
        let mut fires = [0u32; SLOTS];
        for slot in execution_slots() {
            let layer = physical_layer(slot);
            if let Some((slot, launches)) = persona_fires(layer) {
                fires[slot as usize] += launches;
            }
            // The scalar traversal applies attention hooks before its MoE sensors.
            for act in actuators
                .iter()
                .filter(|a| a.scaled_heads[layer] != 0 && a.visits.matches(slot, true))
            {
                if let Some((signal, gt)) = act.gate {
                    if !written[signal as usize] {
                        initial_gates.push((signal as usize, gt));
                    }
                    ops.push([GATE, signal, 0, gt.to_bits()]);
                } else {
                    fires[act.fire_slot as usize] += u32::from(act.scaled_heads[layer]);
                }
            }
            for (i, sensor) in sensors
                .iter()
                .enumerate()
                .filter(|(_, s)| s.slot == slot && s.layer == layer)
            {
                let index = u32::from(u16::try_from(i)?) | (sensor.trigger_slot << 16);
                ops.push([SENSOR, sensor.signal_slot, index, sensor.decay.to_bits()]);
                written[sensor.signal_slot as usize] = true;
            }
        }
        // The grouped target omits gated scales. A true gate invalidates that
        // row and its suffix; nothing at or after the cutoff is sampled.
        // Static counter updates commute because no hook reads them.
        for (slot, count) in fires
            .into_iter()
            .enumerate()
            .filter(|&(_, count)| count != 0)
        {
            ops.push([FIRE, slot as u32, 0, count]);
        }
        Ok(Self { ops, initial_gates })
    }
}

pub(super) struct Transaction {
    ops: Buffer<u32>,
    initial_gates: Vec<(usize, f32)>,
    can_cut: bool,
    excitation: Buffer<f32>,
    snapshots: Buffer<u32>,
}

impl Transaction {
    pub(super) fn bind(
        stream: &Arc<Stream>,
        sensors: &[GpuSparseSensor],
        actuators: &[GpuAttnActuator],
        persona_fires: impl Fn(usize) -> Option<(u32, u32)>,
    ) -> Result<Option<Self>> {
        let Program { ops, initial_gates } = Program::new(sensors, actuators, persona_fires)?;
        if ops.is_empty() {
            return Ok(None);
        }
        Ok(Some(Self {
            ops: stream.clone_htod(ops.as_flattened())?,
            can_cut: ops.iter().any(|op| op[0] == GATE),
            initial_gates,
            excitation: stream.alloc_zeros((sensors.len() * WIDTH).max(1))?,
            snapshots: stream.alloc_zeros(WIDTH * PLANES * SLOTS)?,
        }))
    }
}

impl GpuPatchStack {
    pub(in crate::gpu) fn has_verify_transaction(&self) -> bool {
        self.transaction.is_some() || self.writer_tx.is_some()
    }

    pub(in crate::gpu) fn can_cut_verify(&self) -> bool {
        self.transaction.as_ref().is_some_and(|tx| tx.can_cut)
    }

    pub(in crate::gpu) fn initial_verify_gate(&self, stream: &Arc<Stream>) -> Result<bool> {
        let Some(tx) = &self.transaction else {
            return Ok(false);
        };
        if tx.initial_gates.is_empty() {
            return Ok(false);
        }
        let values = stream.clone_dtoh(&self.bus.values)?;
        Ok(tx.initial_gates.iter().any(|&(slot, gt)| {
            !matches!(
                values[slot].partial_cmp(&gt),
                Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
            )
        }))
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu) fn stage_verify_sensors(
        &mut self,
        stream: &Arc<Stream>,
        arena: &Buffer<f32>,
        act: &Buffer<f32>,
        layer: usize,
        slot: usize,
        routes: u32,
        stride: i32,
        width: u32,
    ) -> Result<()> {
        let Some(tx) = self.transaction.as_mut() else {
            return Ok(());
        };
        let k = self.kernels.as_ref().unwrap();
        for (i, sensor) in self
            .sensors
            .iter()
            .enumerate()
            .filter(|(_, s)| s.layer == layer && s.slot == slot)
        {
            let table = sensor.layer_idx;
            let index = i as u32;
            unsafe {
                stream
                    .launch_builder(&k.excitation_fn)
                    .arg(arena)
                    .arg(act)
                    .arg(&k.experts[table])
                    .arg(&k.channels[table])
                    .arg(&k.coeffs[table])
                    .arg(&mut tx.excitation)
                    .arg(&routes)
                    .arg(&stride)
                    .arg(&index)
                    .arg(&sensor.tau)
                    .launch(LaunchConfig {
                        grid_dim: (width, 1, 1),
                        block_dim: (64, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        Ok(())
    }

    pub(in crate::gpu) fn finish_verify_trial(
        &mut self,
        stream: &Arc<Stream>,
        receipt: &mut Buffer<u32>,
        width: u32,
    ) -> Result<()> {
        if let Some(tx) = self.transaction.as_mut() {
            let k = self.kernels.as_ref().unwrap();
            let mut cutoff = receipt.slice_mut(DETECTOR..=DETECTOR);
            let nops = u32::try_from(tx.ops.len() / 4)?;
            unsafe {
                stream
                    .launch_builder(&k.fold_trial_fn)
                    .arg(&tx.ops)
                    .arg(&tx.excitation)
                    .arg(&self.bus.values)
                    .arg(&self.bus.sensor_triggers)
                    .arg(&self.bus.actuator_fires)
                    .arg(&mut tx.snapshots)
                    .arg(&mut cutoff)
                    .arg(&nops)
                    .arg(&width)
                    .launch(LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (1, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        self.writer_trial_fold(stream, receipt, width, self.can_cut_verify())
    }

    pub(in crate::gpu) fn publish_verify_trial(
        &mut self,
        stream: &Arc<Stream>,
        keep: u32,
    ) -> Result<()> {
        if let Some(tx) = self.transaction.as_ref() {
            let k = self.kernels.as_ref().unwrap();
            unsafe {
                stream
                    .launch_builder(&k.publish_trial_fn)
                    .arg(&tx.snapshots)
                    .arg(&mut self.bus.values)
                    .arg(&mut self.bus.sensor_triggers)
                    .arg(&mut self.bus.actuator_fires)
                    .arg(&keep)
                    .launch(LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (64, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        self.writer_trial_publish(stream, keep as usize)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu) fn scale_verify_heads(
        &self,
        stream: &Arc<Stream>,
        arena: &mut Buffer<f32>,
        layer: usize,
        slot: usize,
        base: u32,
        stride: u32,
        rows: u32,
    ) -> Result<()> {
        if self.attn_actuators.is_empty() {
            return Ok(());
        }
        let last_end = base as usize + (rows - 1) as usize * stride as usize + NH * super::HD;
        if last_end > arena.len() {
            return Err("grouped attention scale exceeds the target arena".into());
        }
        let k = self.kernels.as_ref().unwrap();
        for act in self.attn_actuators.iter().filter(|a| {
            a.gate.is_none() && a.scaled_heads[layer] != 0 && a.visits.matches(slot, true)
        }) {
            let layer = layer as u32;
            unsafe {
                stream
                    .launch_builder(&k.scale_trial_fn)
                    .arg(&mut *arena)
                    .arg(&act.head_scales)
                    .arg(&layer)
                    .arg(&base)
                    .arg(&stride)
                    .launch(LaunchConfig {
                        grid_dim: (NH as u32, rows, 1),
                        block_dim: (super::HD as u32, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub(in crate::gpu) fn verify_trace(
        &self,
        stream: &Arc<Stream>,
    ) -> Result<(Vec<f32>, Vec<u32>)> {
        let tx = self.transaction.as_ref().unwrap();
        Ok((
            stream.clone_dtoh(&tx.excitation)?,
            stream.clone_dtoh(&tx.snapshots)?,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aliased_writes_follow_visits_then_installation_order() {
        let bind = |layer, slot, trigger_slot| GpuSparseSensor {
            name: format!("sensor{trigger_slot}"),
            layer_idx: layer - 16,
            layer,
            slot,
            tau: 0.,
            decay: 0.75,
            signal_slot: 2,
            trigger_slot,
        };
        let installed = [bind(17, 47, 0), bind(16, 46, 1), bind(17, 47, 2)];
        let program = Program::new(&installed, &[], |_| None).unwrap();
        assert_eq!(program.ops, [
            [SENSOR, 2, (1 << 16) | 1, 0.75_f32.to_bits()],
            [SENSOR, 2, 0, 0.75_f32.to_bits()],
            [SENSOR, 2, (2 << 16) | 2, 0.75_f32.to_bits()],
        ]);
        assert!(program.initial_gates.is_empty());
    }
}
