use super::device::multistream::AdapterKernels;
use super::model::{EXT, NKV};

pub(super) mod adapter;
#[cfg(test)]
pub(super) mod prefix_trace;
#[cfg(test)]
pub(super) mod tests;
use super::*;
use adapter::BoundAdapter;
use inkling::multistream_tick::{ChannelLayout, Row, TickState};
use serde_json::{Value, json};

const INKLING_SILENCE: u32 = 200007;
const INKLING_EOM: u32 = 200010;

pub(super) struct NativeAdapter {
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

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) enum Scheduling {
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
    adapter: Option<NativeAdapter>,
    #[cfg(test)]
    prefix_trace: Option<prefix_trace::PrefixTrace>,
}

impl Multistream {
    pub(super) fn load(
        path: &str,
        adapter: Option<&str>,
        cap: usize,
        ordinal: usize,
        layout: Option<ChannelLayout>,
        scheduling: Scheduling,
    ) -> Result<Self> {
        if !(64..=MAX_KEYS).contains(&cap) {
            return Err(format!("multistream --max-kv must be between 64 and {MAX_KEYS}").into());
        }
        if adapter.is_some() && layout.is_some() {
            return Err("an IMSA adapter owns its channel layout".into());
        }
        let model = RuntimeModel::load_runtime(path)?;
        let adapter = adapter
            .map(|path| -> Result<_> {
                Ok(inkling::multistream_imsa::Adapter::parse(fs::read(path)?)?)
            })
            .transpose()?;
        Self::load_bound(model, adapter, cap, ordinal, layout, scheduling)
    }

    fn load_bound(
        mut model: RuntimeModel,
        adapter: Option<inkling::multistream_imsa::Adapter>,
        cap: usize,
        ordinal: usize,
        layout: Option<ChannelLayout>,
        scheduling: Scheduling,
    ) -> Result<Self> {
        let spec = adapter
            .map(|raw| BoundAdapter::bind(raw, &mut model))
            .transpose()?;
        let silence = spec.as_ref().map_or(INKLING_SILENCE, |a| a.raw.silence_id);
        let adapter_bytes = spec.as_ref().map_or(0, |a| a.raw.payload.len());
        let tokenizer = Tokenizer::load(&model.g);
        if (silence as usize >= model.n_vocab)
            || !tokenizer.is_special(silence)
            || tokenizer.eos == silence
        {
            return Err("model lacks the Inkling multistream silence token".into());
        }
        let layout = spec
            .as_ref()
            .map(|a| a.raw.layout.clone())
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
        if model.is_iq3() && !device.uses_native_iq3_prefill() {
            return Err("multistream requires native IQ3 experts".into());
        }
        device.load_multistream_attention()?;
        let adapter = spec
            .map(|spec| {
                device
                    .load_multistream_adapter(&spec.raw.payload)
                    .map(|kernels| NativeAdapter { spec, kernels })
            })
            .transpose()?;
        device.stream.synchronize()?;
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
            adapter,
            #[cfg(test)]
            prefix_trace: None,
        };
        ms.warm_preamble()?;
        Ok(ms)
    }

    #[cfg(feature = "rocm")]
    pub(super) fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub(super) fn layout(&self) -> &ChannelLayout {
        self.clock.layout()
    }

    pub(super) fn report_config(&self) -> Value {
        json!({"backend":driver::BACKEND_NAME,"guidance":if self.arena.loopcd_reference.is_some(){"Hidden"}else{"Off"},
            "profile":"Fast","mode":if self.layout() == &ChannelLayout::legacy() {"seven-channel"} else {"multistream"},"channels":self.layout().json(),"kv":"fp16-compact","scheduling":self.scheduling.name(),"n_vocab":self.model.n_vocab,
            "silence_id":self.silence(),"eom_id":self.adapter.as_ref().map_or(INKLING_EOM,|a|a.spec.raw.eom_id),"eos_id":self.tokenizer.eos,
            "max_kv":self.cap,"adapter":self.adapter.as_ref().map(|a|json!({"native_framing":a.spec.raw.native_framing,"lora_alpha":a.spec.raw.lora_alpha})),
            "output_initialisation":"silence-feedback; greedy independent outputs"})
    }

    pub(super) fn reset(&mut self) -> Result<()> {
        self.device.reset()?;
        self.device.stream.synchronize()?;
        self.clock.reset();
        self.broken = false;
        self.warm_preamble()
    }

    fn silence(&self) -> u32 {
        self.adapter
            .as_ref()
            .map_or(INKLING_SILENCE, |a| a.spec.raw.silence_id)
    }

    fn warm_preamble(&mut self) -> Result<()> {
        if let Some(adapter) = &self.adapter {
            if adapter.spec.raw.native_framing {
                let ids = self.tokenizer.encode(&adapter.spec.raw.preamble, true);
                let mut input = vec![None; self.layout().inputs().len()];
                let silence = vec![self.silence(); self.layout().outputs().len()];
                for id in ids {
                    input[0] = Some(id);
                    self.step_inner(&input, Some(&silence), false)?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn step(&mut self, inputs: &[Option<u32>]) -> Result<TickReceipt> {
        Ok(self.step_inner(inputs, None, true)?.0)
    }

    fn step_inner(
        &mut self,
        inputs: &[Option<u32>],
        forced: Option<&[u32]>,
        project: bool,
    ) -> Result<(TickReceipt, Vec<Vec<f32>>)> {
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
            let ticks = [tick_i32; inkling::multistream_tick::MAX_CHANNELS];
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
        let logits = step.multistream_tick(&plan, self.adapter.as_ref(), project, strict)?;
        #[cfg(test)]
        {
            self.prefix_trace = step.prefix_trace.take();
            let silence = self.silence();
            if let Some(trace) = &mut self.prefix_trace {
                let targets = forced.ok_or("prefix trace requires teacher-forced outputs")?;
                trace.attach_logits(plan.first_output, &logits, targets, silence)?;
            }
        }
        let emitted = match forced {
            Some(ids) => ids.to_vec(),
            None => sample_heads(&logits, self.model.softcap)?,
        };
        self.broken = false;
        self.clock.commit(plan.clone(), &emitted);
        let receipt = TickReceipt {
            tick: plan.tick,
            n_kv: plan.key_count,
            rows: plan.rows,
            emitted,
        };
        Ok((receipt, logits))
    }
}

fn sample_heads(logits: &[Vec<f32>], softcap_value: f32) -> Result<Vec<u32>> {
    let mut next = vec![0; logits.len()];
    for (row, out) in logits.iter().zip(&mut next) {
        let mut best = f32::NEG_INFINITY;
        for (i, &v) in row.iter().enumerate() {
            if !v.is_finite() {
                return Err("non-finite multistream logits".into());
            }
            let value = softcap(v, softcap_value);
            if value > best {
                best = value;
                *out = i as u32;
            }
        }
    }
    Ok(next)
}
