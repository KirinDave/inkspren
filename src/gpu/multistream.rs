use super::device::multistream::AdapterKernels;
use super::model::{EXT, NKV};

pub(in crate::gpu) mod adapter;
#[cfg(test)]
pub(super) mod prefix_trace;
#[cfg(test)]
pub(super) mod tests;
use super::*;
use adapter::BoundAdapter;
use inkspren::implant::{FireTrace, ModelFingerprint, PatchPlan};
use inkspren::multistream_tick::{ChannelLayout, MsSamplerCfg, Row, TickOut, TickState, OUTPUTS};
use inkspren::webui::{AdapterMeta, MultistreamBackend};
use serde_json::{json, Value};

const INKLING_SILENCE: u32 = 200007;
const INKLING_EOM: u32 = 200010;
const INKLING_TOOL: u32 = 200049;
const INKLING_PEER: u32 = 200009;

pub(in crate::gpu) struct NativeAdapter {
    pub path: String,
    pub spec: BoundAdapter,
    pub kernels: AdapterKernels,
}

// This opt-in dense FP16 schedule uses u32 device offsets; it never spills.
const MAX_KEYS: usize = 32768;

pub(super) struct TickReceipt {
    pub tick: u32,
    pub emitted: Vec<u32>,
    pub n_kv: usize,
    pub rows: Vec<Row>,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, facet::Facet)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub(crate) enum Scheduling {
    #[default]
    Adaptive,
    Strict,
}

impl Scheduling {
    fn name(self) -> &'static str {
        match self {
            Self::Adaptive => "adaptive",
            Self::Strict => "strict",
        }
    }
}

pub(super) struct Multistream {
    model: RuntimeModel,
    device: Device,
    cache: Geometry,
    arena: Arena,
    prefill: PrefillPolicy,
    tokenizer: Tokenizer,
    clock: TickState,
    scheduling: Scheduling,
    cap: usize,
    broken: bool,
    extra_patches: Vec<String>,
    no_patch: bool,
    #[cfg(test)]
    prefix_trace: Option<prefix_trace::PrefixTrace>,
}

impl Multistream {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn load(
        path: &str,
        adapter: Option<&str>,
        cap: usize,
        ordinal: usize,
        layout: Option<ChannelLayout>,
        scheduling: Scheduling,
    ) -> Result<Self> {
        Self::load_with_patches(path, adapter, cap, ordinal, layout, scheduling, &[], true)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn load_with_patches(
        path: &str,
        adapter: Option<&str>,
        cap: usize,
        ordinal: usize,
        layout: Option<ChannelLayout>,
        scheduling: Scheduling,
        explicit_patches: &[String],
        no_patch: bool,
    ) -> Result<Self> {
        if !(64..=MAX_KEYS).contains(&cap) {
            return Err(format!("multistream --max-kv must be between 64 and {MAX_KEYS}").into());
        }
        if adapter.is_some() && layout.is_some() {
            return Err("an IMSA adapter owns its channel layout".into());
        }
        let model = RuntimeModel::load_runtime(path)?;
        let parsed = adapter
            .map(|p| -> Result<_> {
                Ok((
                    p.to_string(),
                    inkspren::multistream_imsa::Adapter::parse(fs::read(p)?)?,
                ))
            })
            .transpose()?;
        Self::load_bound_inner(
            model,
            parsed,
            cap,
            ordinal,
            layout,
            scheduling,
            explicit_patches,
            no_patch,
        )
    }

    #[cfg(test)]
    fn load_bound(
        model: RuntimeModel,
        adapter: Option<inkspren::multistream_imsa::Adapter>,
        cap: usize,
        ordinal: usize,
        layout: Option<ChannelLayout>,
        scheduling: Scheduling,
    ) -> Result<Self> {
        Self::load_bound_inner(
            model,
            adapter.map(|raw| ("<bound>".to_string(), raw)),
            cap,
            ordinal,
            layout,
            scheduling,
            &[],
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn load_bound_inner(
        model: RuntimeModel,
        adapter: Option<(String, inkspren::multistream_imsa::Adapter)>,
        cap: usize,
        ordinal: usize,
        layout: Option<ChannelLayout>,
        scheduling: Scheduling,
        explicit_patches: &[String],
        no_patch: bool,
    ) -> Result<Self> {
        if model.uses_mixed_iq() {
            return Err("mixed IQ multistream is not supported".into());
        }
        let silence = adapter
            .as_ref()
            .map_or(INKLING_SILENCE, |(_, raw)| raw.silence_id);
        let adapter_bytes = adapter.as_ref().map_or(0, |(_, raw)| raw.payload.len());
        let tokenizer = Tokenizer::load(&model.g);
        if (silence as usize >= model.n_vocab)
            || !tokenizer.is_special(silence)
            || tokenizer.eos == silence
        {
            return Err("model lacks the Inkling multistream silence token".into());
        }
        let layout = adapter
            .as_ref()
            .map(|(_, raw)| raw.layout.clone())
            .or(layout)
            .unwrap_or_else(ChannelLayout::legacy);
        let channels = layout.channels().len();
        let prefill = Profile::Fast.resolve(false);
        // The embedding tile and shared expert workspaces are sized for this prefill width.
        assert!(channels <= prefill.width());
        let arena = Arena::new(8, model.output.rows as usize, channels, Guidance::Hidden);
        let cache = Geometry::new(&model, cache::Encoding::Fp16);
        // Charge the growing shared cache against optional weight residency,
        // not admission. The minimum KV storage is small and grows as needed.
        let mut device = Device::new(
            &model,
            ordinal,
            arena,
            channels * N_SLOT * NCH * 3,
            cache.allocation(),
            cache.encoding(),
            cap * N_SLOT * 2 * NKV * model::HD * size_of::<u16>() + adapter_bytes,
            prefill,
            reload::Placement::Untracked,
        )?;
        #[cfg(feature = "iq3")]
        if model.uses_packed_iq() && !device.uses_native_iq3_prefill() {
            return Err("multistream requires native IQ3 experts".into());
        }
        device.load_multistream_attention()?;

        let mut ms = Self {
            model,
            device,
            cache,
            arena,
            prefill,
            tokenizer,
            clock: TickState::with_layout(silence, cap, EXT, layout),
            scheduling,
            cap,
            broken: false,
            extra_patches: explicit_patches.to_vec(),
            no_patch,
            #[cfg(test)]
            prefix_trace: None,
        };
        ms.install_plan_with_raw(adapter, explicit_patches, no_patch)?;
        ms.device.stream.synchronize()?;
        ms.warm_preamble()?;
        Ok(ms)
    }

    fn install_plan_with_raw(
        &mut self,
        adapter: Option<(String, inkspren::multistream_imsa::Adapter)>,
        explicit_patches: &[String],
        no_patch: bool,
    ) -> Result<()> {
        let fp = ModelFingerprint::from_gguf(&self.model.g);
        let non_imsa: Vec<String> = explicit_patches
            .iter()
            .filter(|s| !s.trim().starts_with("imsa:"))
            .cloned()
            .collect();
        let plan = PatchPlan::resolve_for_cli("multistream", &non_imsa, no_patch, &fp)
            .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
        for (name, reason) in &plan.skipped {
            eprintln!("[implant] skipped {name:?} (incompatible): {reason}");
        }
        self.device.set_patch_plan(&self.model, plan)?;
        if let Some((path, raw)) = adapter {
            self.device.attach_imsa_raw(&self.model, path, raw)?;
        }
        let active = self.device.patch_plan();
        if !active.is_empty() {
            eprintln!(
                "[implant] active: {} (cache_key=0x{:016x})",
                active.summary(),
                self.device.patch_cache_key()
            );
        }
        Ok(())
    }

    #[cfg(feature = "rocm")]
    pub(super) fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub(super) fn layout(&self) -> &ChannelLayout {
        self.clock.layout()
    }

    #[cfg(feature = "rocm")]
    pub(super) fn clone_tokenizer(&self) -> Tokenizer {
        self.tokenizer.clone()
    }

    pub(super) fn report_config(&self) -> Value {
        let ad = self.device.imsa_adapter();
        json!({"backend":driver::BACKEND_NAME,"guidance":if self.arena.loopcd_reference.is_some(){"Hidden"}else{"Off"},
            "profile":"Fast","mode":if self.layout() == &ChannelLayout::legacy() {"seven-channel"} else {"multistream"},"channels":self.layout().json(),"kv":"fp16-compact","scheduling":self.scheduling.name(),"n_vocab":self.model.n_vocab,
            "silence_id":self.silence(),"eom_id":ad.map_or(INKLING_EOM,|a|a.spec.raw.eom_id),"eos_id":self.tokenizer.eos,
            "max_kv":self.cap,"adapter":ad.map(|a|json!({"native_framing":a.spec.raw.native_framing,"lora_alpha":a.spec.raw.lora_alpha})),
            "patch_cache_key":format!("0x{:016x}", self.device.patch_cache_key()),
            "output_initialisation":"silence-feedback; greedy independent outputs"})
    }

    pub(super) fn reset(&mut self) -> Result<()> {
        self.device.reset_implants()?;
        self.device.reset()?;
        self.device.stream.synchronize()?;
        self.clock.reset();
        self.broken = false;
        self.warm_preamble()
    }

    fn silence(&self) -> u32 {
        self.device
            .imsa_adapter()
            .map_or(INKLING_SILENCE, |a| a.spec.raw.silence_id)
    }

    fn warm_preamble(&mut self) -> Result<()> {
        let preamble = self.device.imsa_adapter().and_then(|ad| {
            if ad.spec.raw.native_framing && !ad.spec.raw.preamble.is_empty() {
                Some(ad.spec.raw.preamble.clone())
            } else {
                None
            }
        });
        if let Some(pre) = preamble {
            let ids = self.tokenizer.encode(&pre, true);
            let mut input = vec![None; self.layout().inputs().len()];
            let silence = vec![self.silence(); self.layout().outputs().len()];
            for id in ids {
                input[0] = Some(id);
                self.step_inner(&input, Some(&silence), false)?;
            }
        }
        Ok(())
    }

    #[cfg(any(feature = "rocm", test))]
    pub(super) fn step(&mut self, inputs: &[Option<u32>]) -> Result<TickReceipt> {
        Ok(self.step_inner(inputs, None, true)?.0)
    }

    fn step_inner(
        &mut self,
        inputs: &[Option<u32>],
        forced: Option<&[u32]>,
        project: bool,
    ) -> Result<(TickReceipt, Vec<Vec<f32>>)> {
        let (receipt, logits, _sil_probs) = self.step_with_sampler(inputs, forced, None, project)?;
        Ok((receipt, logits))
    }

    fn step_with_sampler(
        &mut self,
        inputs: &[Option<u32>],
        forced: Option<&[u32]>,
        sampler: Option<&mut MsSamplerCfg>,
        project: bool,
    ) -> Result<(TickReceipt, Vec<Vec<f32>>, Vec<f32>)> {
        if inputs.len() != self.layout().inputs().len()
            || forced.is_some_and(|ids| ids.len() != self.layout().outputs().len())
        {
            return Err("multistream tick axes do not match the channel layout".into());
        }
        if self.broken {
            return Err("previous multistream tick failed; reset required".into());
        }
        if inputs
            .iter()
            .flatten()
            .any(|&token| token as usize >= self.model.n_vocab)
        {
            return Err("multistream input token outside vocabulary".into());
        }
        let plan = self.clock.plan(inputs)?;
        let tick_i32 =
            i32::try_from(plan.tick).map_err(|_| "multistream tick counter exhausted")?;
        self.cache
            .reserve_multistream(plan.key_count, self.cap, &mut self.device)?;
        if plan.key_count != plan.past_keys {
            self.device.reserve_tokens(plan.key_count, self.cap)?;
            let ticks = [tick_i32; inkspren::multistream_tick::MAX_CHANNELS];
            self.device.stream.memcpy_htod(
                &ticks[..plan.key_count - plan.past_keys],
                &mut self.device.toks.slice_mut(plan.past_keys..plan.key_count),
            )?;
        }
        // Don't commit the host clock if a launch/readback fails. Convolution
        // may already have advanced on the device, so refuse another tick until reset.
        self.broken = true;
        let mut step = Step::new(
            &self.model,
            &mut self.device,
            &self.cache,
            self.arena,
            self.prefill,
        );
        let strict =
            (self.scheduling == Scheduling::Strict).then_some(self.clock.layout().channels().len());
        #[cfg(test)]
        {
            step.prefix_trace = self.prefix_trace.take();
        }
        let mut logits = step.multistream_tick(&plan, project, strict)?;
        #[cfg(test)]
        {
            self.prefix_trace = step.prefix_trace.take();
            let silence = self.silence();
            if let Some(trace) = &mut self.prefix_trace {
                let targets = forced.ok_or("prefix trace requires teacher-forced outputs")?;
                trace.attach_logits(plan.first_output, &logits, targets, silence)?;
            }
        }
        let mut sil_probs = vec![0.0f32; self.layout().outputs().len()];
        let sil = self.silence();
        let emitted = match (forced, sampler) {
            (Some(ids), _) => ids.to_vec(),
            (None, Some(s)) => {
                let mut next = vec![sil; logits.len()];
                for (i, row) in logits.iter_mut().enumerate() {
                    let (tok, sp) = s
                        .sample_one(row, self.model.softcap, sil)
                        .ok_or("non-finite multistream logits")?;
                    next[i] = tok;
                    sil_probs[i] = sp;
                }
                next
            }
            (None, None) => sample_heads(&logits, self.model.softcap)?,
        };
        self.broken = false;
        self.clock.commit(&plan, &emitted);
        let receipt = TickReceipt {
            tick: plan.tick,
            n_kv: plan.key_count,
            rows: plan.rows,
            emitted,
        };
        Ok((receipt, logits, sil_probs))
    }
}

impl MultistreamBackend for Multistream {
    fn adapter_meta(&self) -> AdapterMeta {
        if let Some(ad) = self.device.imsa_adapter() {
            let name = std::path::Path::new(&ad.path)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("adapter")
                .to_string();
            AdapterMeta {
                name,
                silence_id: ad.spec.raw.silence_id,
                eom_id: ad.spec.raw.eom_id,
                tool_id: ad.spec.raw.tool_id,
                peer_id: ad.spec.raw.peer_id,
                native_framing: ad.spec.raw.native_framing,
                preamble: ad.spec.raw.preamble.clone(),
            }
        } else {
            AdapterMeta {
                name: "base".to_string(),
                silence_id: INKLING_SILENCE,
                eom_id: INKLING_EOM,
                tool_id: INKLING_TOOL,
                peer_id: INKLING_PEER,
                native_framing: false,
                preamble: String::new(),
            }
        }
    }

    fn cur_tick(&self) -> u32 {
        self.clock.tick()
    }

    fn kv_len(&self) -> usize {
        self.clock.key_ticks().len()
    }

    fn kv_near_full(&self) -> bool {
        self.clock.key_ticks().len() + self.layout().channels().len() >= self.cap
    }

    fn mem_bytes(&self) -> usize {
        let kv_bytes = self.clock.key_ticks().len() * N_SLOT * 2 * NKV * model::HD * size_of::<u16>();
        let ad_bytes = self
            .device
            .imsa_adapter()
            .map_or(0, |a| a.spec.raw.payload.len());
        kv_bytes + ad_bytes + self.arena.allocation_words() * size_of::<f32>()
    }

    fn reset(&mut self) -> std::result::Result<(), String> {
        Multistream::reset(self).map_err(|e| e.to_string())
    }

    fn warm_preamble(&mut self, preamble_toks: &[u32]) -> std::result::Result<(), String> {
        let mut input = vec![None; self.layout().inputs().len()];
        let silence = vec![self.silence(); self.layout().outputs().len()];
        for &id in preamble_toks {
            input[0] = Some(id);
            self.step_inner(&input, Some(&silence), false)
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn swap_adapter(&mut self, path: &str) -> std::result::Result<(), String> {
        let raw = inkspren::multistream_imsa::Adapter::parse(
            fs::read(path).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        if raw.layout != *self.layout() {
            return Err(format!(
                "adapter {path} has a different channel layout than the active session"
            ));
        }
        let silence = raw.silence_id;
        let layout = raw.layout.clone();
        let extra = self.extra_patches.clone();
        let no_patch = self.no_patch;
        self.install_plan_with_raw(Some((path.to_string(), raw)), &extra, no_patch)
            .map_err(|e| e.to_string())?;
        self.clock = TickState::with_layout(silence, self.cap, EXT, layout);
        Multistream::reset(self).map_err(|e| e.to_string())
    }

    fn step_tick(
        &mut self,
        inputs: [Option<u32>; 3],
        sampler: &mut MsSamplerCfg,
    ) -> std::result::Result<TickOut, String> {
        if self.layout().inputs().len() != 3 || self.layout().outputs().len() != OUTPUTS {
            return Err("WebUI requires the 7-channel multistream layout (3 inputs, 4 outputs)".into());
        }
        let t0 = Instant::now();
        let (receipt, _, sil_probs_vec) = self
            .step_with_sampler(&inputs, None, Some(sampler), true)
            .map_err(|e| e.to_string())?;
        let emitted: [u32; OUTPUTS] = receipt
            .emitted
            .try_into()
            .map_err(|_| "unexpected multistream output count")?;
        let sil_probs: [f32; OUTPUTS] = sil_probs_vec
            .try_into()
            .map_err(|_| "unexpected multistream silence-prob count")?;
        Ok(TickOut {
            tick: receipt.tick,
            inputs,
            emitted,
            sil_probs,
            n_kv: receipt.n_kv,
            active_m: receipt.rows.len(),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }

    fn read_implant_trace(&self) -> Option<FireTrace> {
        self.device.read_implant_trace().ok()
    }
}

fn sample_heads(logits: &[Vec<f32>], softcap_value: f32) -> Result<Vec<u32>> {
    let mut next = vec![0; logits.len()];
    for (row, out) in logits.iter().zip(&mut next) {
        // The cap is monotonic: only a raw record can win, and it is capped once.
        let mut best_raw = f32::NEG_INFINITY;
        let mut best = f32::NEG_INFINITY;
        for (i, &v) in row.iter().enumerate() {
            if !v.is_finite() {
                return Err("non-finite multistream logits".into());
            }
            if v > best_raw {
                best_raw = v;
                let value = softcap(v, softcap_value);
                if value > best {
                    best = value;
                    *out = i as u32;
                }
            }
        }
    }
    Ok(next)
}
