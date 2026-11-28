use super::device::multistream::AdapterKernels;
use super::model::{EXT, NKV};

pub(super) mod adapter;
#[cfg(test)]
mod tests;
use super::*;
use adapter::BoundAdapter;
use inkling::multistream_tick::{Row, TickState, CHANNELS, OUTPUTS};
use serde_json::{json, Value};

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
    pub emitted: [u32; OUTPUTS],
    pub n_kv: usize,
    pub rows: Vec<Row>,
}

pub(super) struct Multistream {
    model: RuntimeModel,
    device: Device,
    cache: Geometry,
    arena: Arena,
    prefill: PrefillPolicy,
    tokenizer: Tokenizer,
    clock: TickState,
    cap: usize,
    broken: bool,
    adapter: Option<NativeAdapter>,
}

impl Multistream {
    pub(super) fn load(
        path: &str,
        adapter: Option<&str>,
        cap: usize,
        ordinal: usize,
    ) -> Result<Self> {
        if !(64..=MAX_KEYS).contains(&cap) {
            return Err(format!("multistream --max-kv must be between 64 and {MAX_KEYS}").into());
        }
        let mut model = RuntimeModel::load_runtime(path)?;
        let spec = adapter
            .map(|path| -> Result<BoundAdapter> {
                let raw = inkling::multistream_imsa::Adapter::parse(fs::read(path)?)?;
                BoundAdapter::bind(raw, &mut model)
            })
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
        let prefill = Profile::Fast.resolve(false);
        let arena = Arena::new(8, model.output.rows as usize, CHANNELS, Guidance::Hidden);
        let cache = Geometry::new(&model, cache::Encoding::Fp16);
        // Charge the growing shared cache against optional weight residency,
        // not admission. The minimum KV storage is small and grows as needed.
        let mut device = Device::new(
            &model,
            ordinal,
            arena,
            CHANNELS * N_SLOT * NCH * 3,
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
            clock: TickState::new(silence, cap, EXT),
            cap,
            broken: false,
            adapter,
        };
        ms.warm_preamble()?;
        Ok(ms)
    }

    pub(super) fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub(super) fn report_config(&self) -> Value {
        json!({"backend":driver::BACKEND_NAME,"guidance":if self.arena.loopcd_reference.is_some(){"Hidden"}else{"Off"},
            "profile":"Fast","mode":"seven-channel","kv":"fp16-compact","n_vocab":self.model.n_vocab,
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
                for id in ids {
                    self.step_inner(
                        [Some(id), None, None],
                        Some([self.silence(); OUTPUTS]),
                        false,
                    )?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn step(&mut self, inputs: [Option<u32>; 3]) -> Result<TickReceipt> {
        Ok(self.step_inner(inputs, None, true)?.0)
    }

    fn step_inner(
        &mut self,
        inputs: [Option<u32>; 3],
        forced: Option<[u32; OUTPUTS]>,
        project: bool,
    ) -> Result<(TickReceipt, [Vec<f32>; OUTPUTS])> {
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
            let ticks = [tick_i32; CHANNELS];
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
        let logits = step.multistream_tick(&plan, self.adapter.as_ref(), project)?;
        let emitted = match forced {
            Some(ids) => ids,
            None => sample_heads(&logits, self.model.softcap)?,
        };
        self.broken = false;
        let receipt = TickReceipt {
            tick: plan.tick,
            n_kv: plan.key_count,
            rows: plan.rows.clone(),
            emitted,
        };
        self.clock.commit(plan, emitted);
        Ok((receipt, logits))
    }
}

fn sample_heads(logits: &[Vec<f32>; OUTPUTS], softcap_value: f32) -> Result<[u32; OUTPUTS]> {
    let mut next = [0; OUTPUTS];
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
