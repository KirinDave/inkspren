//! Metal runtime execution layer for the unified [`inkspren_core::implant::PatchPlan`].
//!
//! Mirrors `src/gpu/implant/` on Apple Silicon Metal so `--patch loop-escape`,
//! `--patch persona:...`, custom JSON manifests, `SignalBus`, `cache_key()`,
//! live `set_param()`, and `[implant] fired: ...` traces behave identically
//! across ROCm, CUDA, and Metal.

use crate::engine::{Engine, HD, NH, N_PHYS as NL};
use inkspren_core::implant::tables::{CHANNELS, COEFFS, EXPERTS, WSP_K};
use inkspren_core::implant::{FireTrace, HookMask, HookSite, PatchPlan, PatchSpec, VisitFilter};
use smol_str::SmolStr;
use crate::metal::{Buf, Enc, Gpu};
use objc2_metal::MTLBuffer;
use std::collections::BTreeMap;

const MAX_SLOTS: usize = 64;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ImplantSensorArgs {
    routes_off: u32,
    act_off: u32,
    signal_slot: u32,
    trigger_slot: u32,
    tau: f32,
    decay: f32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ImplantAttnArgs {
    layer: u32,
    base_off: u32,
    row_stride: u32,
    use_gate: u32,
    signal_slot: u32,
    fire_slot: u32,
    is_half: u32,
    pad0: u32,
    gate_gt: f32,
    pad1: u32,
    pad2: u32,
    pad3: u32,
}

struct MetalSignalBus {
    signal_slots: BTreeMap<SmolStr, u32>,
    sensor_slots: BTreeMap<SmolStr, u32>,
    actuator_slots: BTreeMap<SmolStr, u32>,
    values: Buf,
    sensor_triggers: Buf,
    actuator_fires: Buf,
}

impl MetalSignalBus {
    fn new(gpu: &Gpu) -> Self {
        let b = Self {
            signal_slots: BTreeMap::new(),
            sensor_slots: BTreeMap::new(),
            actuator_slots: BTreeMap::new(),
            values: gpu.buffer(MAX_SLOTS * size_of::<f32>()),
            sensor_triggers: gpu.buffer(MAX_SLOTS * size_of::<u32>()),
            actuator_fires: gpu.buffer(MAX_SLOTS * size_of::<u32>()),
        };
        b.reset();
        b
    }

    fn reset(&self) {
        unsafe {
            std::ptr::write_bytes(self.values.contents().as_ptr() as *mut u8, 0, self.values.length());
            std::ptr::write_bytes(
                self.sensor_triggers.contents().as_ptr() as *mut u8,
                0,
                self.sensor_triggers.length(),
            );
            std::ptr::write_bytes(
                self.actuator_fires.contents().as_ptr() as *mut u8,
                0,
                self.actuator_fires.length(),
            );
        }
    }

    fn clear_registry(&mut self) {
        self.signal_slots.clear();
        self.sensor_slots.clear();
        self.actuator_slots.clear();
        self.reset();
    }

    fn intern_signal(&mut self, name: &str) -> Result<u32, String> {
        if let Some(&id) = self.signal_slots.get(name) {
            return Ok(id);
        }
        let id = self.signal_slots.len();
        if id >= MAX_SLOTS {
            return Err(format!("SignalBus exceeded {MAX_SLOTS} signal slots"));
        }
        self.signal_slots.insert(name.into(), id as u32);
        Ok(id as u32)
    }

    fn intern_sensor(&mut self, name: &str) -> Result<u32, String> {
        if let Some(&id) = self.sensor_slots.get(name) {
            return Ok(id);
        }
        let id = self.sensor_slots.len();
        if id >= MAX_SLOTS {
            return Err(format!("SignalBus exceeded {MAX_SLOTS} sensor slots"));
        }
        self.sensor_slots.insert(name.into(), id as u32);
        Ok(id as u32)
    }

    fn intern_actuator(&mut self, name: &str) -> Result<u32, String> {
        if let Some(&id) = self.actuator_slots.get(name) {
            return Ok(id);
        }
        let id = self.actuator_slots.len();
        if id >= MAX_SLOTS {
            return Err(format!("SignalBus exceeded {MAX_SLOTS} actuator slots"));
        }
        self.actuator_slots.insert(name.into(), id as u32);
        Ok(id as u32)
    }

    fn snapshot(&self) -> FireTrace {
        let vals = unsafe {
            std::slice::from_raw_parts(self.values.contents().as_ptr() as *const f32, MAX_SLOTS)
        };
        let strig = unsafe {
            std::slice::from_raw_parts(
                self.sensor_triggers.contents().as_ptr() as *const u32,
                MAX_SLOTS,
            )
        };
        let afires = unsafe {
            std::slice::from_raw_parts(
                self.actuator_fires.contents().as_ptr() as *const u32,
                MAX_SLOTS,
            )
        };
        FireTrace {
            signals: self
                .signal_slots
                .iter()
                .map(|(k, &id)| (k.clone(), vals[id as usize]))
                .collect(),
            sensor_triggers: self
                .sensor_slots
                .iter()
                .map(|(k, &id)| (k.clone(), strig[id as usize]))
                .collect(),
            actuator_fires: self
                .actuator_slots
                .iter()
                .map(|(k, &id)| (k.clone(), afires[id as usize]))
                .collect(),
            writer_triggers: [0, 0],
        }
    }
}

struct MetalSparseSensor {
    layer_idx: usize,
    layer: usize,
    slot: usize,
    tau: f32,
    decay: f32,
    signal_slot: u32,
    trigger_slot: u32,
}

struct MetalAttnActuator {
    name: String,
    visits: VisitFilter,
    gate: Option<(u32, f32)>,
    fire_slot: u32,
    heads: Vec<(u8, u8)>,
    head_scales: Buf,
    layer_has_scales: [bool; NL],
}

fn slice_bytes<T>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

pub struct MetalPatchStack {
    plan: PatchPlan,
    hook_mask: HookMask,
    cache_key: u64,
    bus: MetalSignalBus,
    experts: [Buf; 2],
    channels: [Buf; 2],
    coeffs: [Buf; 2],
    sensors: Vec<MetalSparseSensor>,
    attn_actuators: Vec<MetalAttnActuator>,
}

impl MetalPatchStack {
    pub fn new(eng: &Engine, plan: PatchPlan) -> Result<Self, String> {
        let gpu = &eng.gpu;
        let experts = [
            gpu.buffer_with(slice_bytes(&EXPERTS[0])),
            gpu.buffer_with(slice_bytes(&EXPERTS[1])),
        ];
        let channels = [
            gpu.buffer_with(slice_bytes(&CHANNELS[0])),
            gpu.buffer_with(slice_bytes(&CHANNELS[1])),
        ];
        let coeffs = [
            gpu.buffer_with(slice_bytes(&COEFFS[0])),
            gpu.buffer_with(slice_bytes(&COEFFS[1])),
        ];
        let mut stack = Self {
            plan: PatchPlan::default(),
            hook_mask: HookMask::EMPTY,
            cache_key: 0,
            bus: MetalSignalBus::new(gpu),
            experts,
            channels,
            coeffs,
            sensors: Vec::new(),
            attn_actuators: Vec::new(),
        };
        stack.set_plan(eng, plan)?;
        Ok(stack)
    }

    pub fn plan(&self) -> &PatchPlan {
        &self.plan
    }

    pub fn cache_key(&self) -> u64 {
        self.cache_key
    }

    pub fn reset(&self) {
        self.bus.reset();
    }

    pub fn read_fire_trace(&self) -> FireTrace {
        self.bus.snapshot()
    }

    pub fn set_plan(&mut self, eng: &Engine, plan: PatchPlan) -> Result<(), String> {
        self.bus.clear_registry();
        self.sensors.clear();
        self.attn_actuators.clear();

        for patch in plan.patches() {
            match patch {
                PatchSpec::SparseMoeSensor {
                    name,
                    layer,
                    slot,
                    tau,
                    decay,
                    out_signal,
                } => {
                    let layer_idx = match *layer {
                        16 => 0,
                        17 => 1,
                        other => {
                            return Err(format!(
                                "SparseMoeSensor {name:?} supports physical layer 16 or 17, got {other}"
                            ));
                        }
                    };
                    let signal_slot = self.bus.intern_signal(out_signal)?;
                    let trigger_slot = self.bus.intern_sensor(name)?;
                    self.sensors.push(MetalSparseSensor {
                        layer_idx,
                        layer: *layer,
                        slot: *slot,
                        tau: *tau,
                        decay: *decay,
                        signal_slot,
                        trigger_slot,
                    });
                }
                PatchSpec::AttnHeadScale {
                    name,
                    visits,
                    scale,
                    gate,
                    heads,
                } => {
                    let mut scales = [1.0f32; NL * NH];
                    let mut layer_has_scales = [false; NL];
                    for &(l, h) in heads {
                        let li = l as usize;
                        let hi = h as usize;
                        if li < NL && hi < NH {
                            scales[li * NH + hi] = *scale;
                            if *scale != 1.0 {
                                layer_has_scales[li] = true;
                            }
                        }
                    }
                    let gate_slot = match gate {
                        Some(g) => Some((self.bus.intern_signal(&g.signal)?, g.gt)),
                        None => None,
                    };
                    let fire_slot = self.bus.intern_actuator(name)?;
                    let head_scales = eng.gpu.buffer_with(slice_bytes(&scales));
                    self.attn_actuators.push(MetalAttnActuator {
                        name: name.clone(),
                        visits: *visits,
                        gate: gate_slot,
                        fire_slot,
                        heads: heads.clone(),
                        head_scales,
                        layer_has_scales,
                    });
                }
                PatchSpec::PersonaBlend {
                    eris_path,
                    ziz_path,
                    mix,
                    strength,
                    parts,
                    ..
                } => {
                    let ad0 = if eris_path.is_empty() {
                        crate::multistream::persona::PersonaAdapter::empty(eng, "empty0")
                    } else {
                        crate::multistream::persona::PersonaAdapter::load(eng, eris_path)?
                    };
                    let ad1 = if ziz_path.is_empty() {
                        crate::multistream::persona::PersonaAdapter::empty(eng, "empty1")
                    } else {
                        crate::multistream::persona::PersonaAdapter::load(eng, ziz_path)?
                    };
                    let mut hook = crate::multistream::persona::PersonaHook::new(eng, ad0, ad1);
                    hook.set_blend(eng, *mix, *strength, *parts);
                    eng.attach_persona(hook);
                }
                PatchSpec::LoopCd { .. }
                | PatchSpec::SparseMoeWriter { .. }
                | PatchSpec::PolicyCircuit { .. }
                | PatchSpec::MultistreamImsa { .. } => {}
            }
        }

        if !self.sensors.is_empty() {
            eng.gpu.pso("k_implant_sparse_sensor");
        }
        if !self.attn_actuators.is_empty() {
            eng.gpu.pso("k_implant_attn_scale");
        }

        self.hook_mask = plan.hook_mask();
        self.cache_key = plan.cache_key();
        self.plan = plan;
        Ok(())
    }

    pub fn set_param(
        &mut self,
        eng: &Engine,
        patch_name: &str,
        key: &str,
        value: f32,
    ) -> Result<bool, String> {
        let changed = self.plan.set_param(patch_name, key, value)?;
        if !changed {
            return Ok(false);
        }
        self.cache_key = self.plan.cache_key();
        for p in self.plan.patches() {
            match p {
                PatchSpec::AttnHeadScale {
                    name, scale, gate, ..
                } if name == patch_name || self.plan.active.iter().any(|b| b.name == patch_name) => {
                    for act in &mut self.attn_actuators {
                        if act.name == *name {
                            if key == "scale" {
                                let mut scales = [1.0f32; NL * NH];
                                let mut layer_has_scales = [false; NL];
                                for &(l, h) in &act.heads {
                                    let li = l as usize;
                                    let hi = h as usize;
                                    if li < NL && hi < NH {
                                        scales[li * NH + hi] = *scale;
                                        if *scale != 1.0 {
                                            layer_has_scales[li] = true;
                                        }
                                    }
                                }
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        scales.as_ptr() as *const u8,
                                        act.head_scales.contents().as_ptr() as *mut u8,
                                        std::mem::size_of_val(&scales),
                                    );
                                }
                                act.layer_has_scales = layer_has_scales;
                            }
                            if matches!(key, "thresh" | "gt") {
                                if let (Some((_, gt)), Some(g)) = (&mut act.gate, gate) {
                                    *gt = g.gt;
                                }
                            }
                        }
                    }
                }
                PatchSpec::PersonaBlend {
                    mix,
                    strength,
                    parts,
                    ..
                } => {
                    eng.set_persona_blend(*mix, *strength, *parts);
                }
                _ => {}
            }
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_pre_attn_out_proj(
        &self,
        eng: &Engine,
        e: &Enc,
        layer: usize,
        slot: usize,
        generation: bool,
        base_off: u32,
        row_stride: u32,
        tokens: usize,
        is_half: bool,
    ) {
        if tokens == 0 || !self.hook_mask.contains(HookSite::PreAttnOutProj) {
            return;
        }
        let mut dispatched = false;
        for act in &self.attn_actuators {
            if !act.layer_has_scales[layer] || !act.visits.matches(slot, generation) {
                continue;
            }
            let (use_gate, signal_slot, gate_gt) = match act.gate {
                Some((s, gt)) => (1u32, s, gt),
                None => (0u32, 0u32, 0.0f32),
            };
            let args = ImplantAttnArgs {
                layer: layer as u32,
                base_off,
                row_stride,
                use_gate,
                signal_slot,
                fire_slot: act.fire_slot,
                is_half: is_half as u32,
                pad0: 0,
                gate_gt,
                pad1: 0,
                pad2: 0,
                pad3: 0,
            };
            e.pso(&eng.gpu.pso("k_implant_attn_scale"));
            e.buf(&act.head_scales, 0, 8);
            e.buf(&self.bus.values, 0, 9);
            e.buf(&self.bus.actuator_fires, 0, 10);
            e.bytes(&args, 5);
            e.dispatch((NH, tokens, 1), HD);
            e.barrier();
            dispatched = true;
        }
        if dispatched {
            restore_persona_buffers(eng, e);
        }
    }

    pub fn encode_moe_sensors_decode(
        &self,
        eng: &Engine,
        e: &Enc,
        layer: usize,
        slot: usize,
        routes_off: u32,
        act_off: u32,
    ) {
        if self.sensors.is_empty() || !self.hook_mask.contains(HookSite::PostMoeExperts) {
            return;
        }
        let mut dispatched = false;
        for s in &self.sensors {
            if s.layer != layer || s.slot != slot {
                continue;
            }
            let args = ImplantSensorArgs {
                routes_off,
                act_off,
                signal_slot: s.signal_slot,
                trigger_slot: s.trigger_slot,
                tau: s.tau,
                decay: s.decay,
                pad0: 0,
                pad1: 0,
            };
            e.pso(&eng.gpu.pso("k_implant_sparse_sensor"));
            e.buf(&self.experts[s.layer_idx], 0, 8);
            e.buf(&self.channels[s.layer_idx], 0, 9);
            e.buf(&self.coeffs[s.layer_idx], 0, 10);
            e.buf(&self.bus.values, 0, 11);
            e.buf(&self.bus.sensor_triggers, 0, 12);
            e.bytes(&args, 5);
            e.dispatch((1, 1, 1), WSP_K);
            e.barrier();
            dispatched = true;
        }
        if dispatched {
            restore_persona_buffers(eng, e);
        }
    }
}

#[inline]
fn restore_persona_buffers(eng: &Engine, e: &Enc) {
    if let Some(p) = eng.persona.borrow().as_ref() {
        e.buf(&p.ad0.ad_buf, 0, 10);
        e.buf(&p.ad1.ad_buf, 0, 11);
    }
}
