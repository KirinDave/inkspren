use super::super::model::{E, HD, LOOP_END, LOOP_START, NKV, N_PHYS};
use super::*;
use inkspren_core::multistream::imsa::{Adapter, Dtype, LoraPass};

pub(crate) struct BoundAdapter {
    pub(crate) raw: Adapter,
    deltas: [Option<(Vec<f32>, f32)>; 3],
    /// `[layer][site][pass]`, resolved once so the tick loop formats no names.
    loras: Box<[[[Option<LoraPass>; PASSES]; LoraSite::COUNT]; N_PHYS]>,
    /// Channel embedding deltas for the silence, tool and peer ids.
    embed_deltas: [u32; 3],
    pub(crate) offsets: Offsets,
}

/// Traversal passes an adapter LoRA can be bound to: first, second and third loop pass.
const PASSES: usize = 3;

/// Every LoRA the native schedule visits, by layer.
#[derive(Clone, Copy)]
pub(crate) enum LoraSite {
    Wq,
    Gate,
    Wr,
    Sink,
    Wk,
    Wv,
    Wo,
    /// Loop controller `0..4` (`q`, `k`, `v`, `mlp`), matrix `0..3` (`down`, `gain`, `forget`).
    Ctrl(u8, u8),
}

impl LoraSite {
    const COUNT: usize = 19;

    const fn index(self) -> usize {
        match self {
            Self::Wq => 0,
            Self::Gate => 1,
            Self::Wr => 2,
            Self::Sink => 3,
            Self::Wk => 4,
            Self::Wv => 5,
            Self::Wo => 6,
            Self::Ctrl(controller, matrix) => 7 + controller as usize * 3 + matrix as usize,
        }
    }
}

/// Tensor suffix of every [`LoraSite`], in its index order.
const SITE_NAMES: [&str; LoraSite::COUNT] = [
    "wq",
    "gate_attn",
    "wr",
    "attn_sink_proj",
    "wk",
    "wv",
    "wo",
    "ctrl_q.down",
    "ctrl_q.gain",
    "ctrl_q.forget",
    "ctrl_k.down",
    "ctrl_k.gain",
    "ctrl_k.forget",
    "ctrl_v.down",
    "ctrl_v.gain",
    "ctrl_v.forget",
    "ctrl_mlp.down",
    "ctrl_mlp.gain",
    "ctrl_mlp.forget",
];

/// Parameter offsets the output path reads on every tick.
#[derive(Clone, Copy)]
pub(crate) struct Offsets {
    pub channel_embedding: u32,
    pub output_channel_embedding: u32,
    pub head_w1: u32,
    pub head_b1: u32,
    pub head_w2: u32,
}

fn offset(raw: &Adapter, name: &str) -> u32 {
    raw.tensor(name).map_or(u32::MAX, |t| t.offset)
}

pub(crate) fn adapter_pass(slot: usize) -> usize {
    if slot < N_PHYS {
        0
    } else {
        1 + (slot - N_PHYS) / (LOOP_END - LOOP_START)
    }
}

impl BoundAdapter {
    pub(crate) fn validate(raw: Adapter, model: &RuntimeModel) -> Result<Self> {
        let mut controls = [raw.silence_id, raw.tool_id, raw.peer_id, raw.eom_id];
        controls.sort_unstable();
        if controls.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(crate::MultistreamGpuError::AdapterControlIdsNotDistinct.into());
        }
        for id in controls {
            if id as usize >= model.n_vocab {
                return Err(crate::MultistreamGpuError::AdapterControlIdOutOfVocab {
                    id,
                    vocab: model.n_vocab,
                }
                .into());
            }
        }
        let rank = raw.out_head_rank as usize;
        let channels = raw.layout.channels().len();
        let outputs = raw.layout.outputs().len();
        let shapes: [(&str, &[usize]); 11] = [
            ("channel_embedding.weight", &[channels, E]),
            ("output_channel_embedding.weight", &[channels, E]),
            ("output_channel_head.w1", &[outputs, rank, E]),
            ("output_channel_head.b1", &[outputs, rank]),
            ("output_channel_head.w2", &[outputs, E, rank]),
            ("silence_adapter.embed_delta", &[E]),
            ("tool_adapter.embed_delta", &[E]),
            ("peer_adapter.embed_delta", &[E]),
            ("silence_adapter.unembed_delta", &[E]),
            ("tool_adapter.unembed_delta", &[E]),
            ("peer_adapter.unembed_delta", &[E]),
        ];
        for (name, shape) in shapes {
            if let Some(t) = raw.tensor(name) {
                if t.shape != shape {
                    return Err(crate::MultistreamGpuError::InvalidAdapterTensorShape {
                        name: name.into(),
                        expected: shape.to_vec(),
                        got: t.shape.clone(),
                    }
                    .into());
                }
            }
        }
        let check_pb = |name: &str, offset: u32, shape: &[usize]| -> Result<()> {
            if let Some(t) = raw.tensor(name) {
                if t.dtype != Dtype::F32 || t.shape != shape {
                    return Err(crate::MultistreamGpuError::InvalidAdapterTensorShape {
                        name: name.into(),
                        expected: shape.to_vec(),
                        got: t.shape.clone(),
                    }
                    .into());
                }
                if offset as usize + t.nbytes > model.pb.len() {
                    return Err(crate::MultistreamGpuError::AdapterTensorPastPb {
                        name: name.into(),
                    }
                    .into());
                }
            }
            Ok(())
        };
        let validate_lora = |name: &str, input: u32, output: u32| -> Result<()> {
            if let Some(l) = raw.lora(name, 0) {
                if l.rank > 64 {
                    return Err(crate::MultistreamGpuError::AdapterLoraRankTooLarge {
                        name: name.into(),
                        rank: l.rank,
                        limit: 64,
                    }
                    .into());
                }
                if l.in_dim != input || l.out_dim != output {
                    return Err(crate::MultistreamGpuError::AdapterLoraDimsMismatch {
                        name: name.into(),
                        want_in: input,
                        want_out: output,
                        got_in: l.in_dim,
                        got_out: l.out_dim,
                    }
                    .into());
                }
            }
            Ok(())
        };
        for (ip, layer) in model.layers.iter().enumerate() {
            let p = format!("layers.{ip}");
            for (name, dst, dim) in [
                ("k_sconv", layer.k_conv, NKV * HD),
                ("v_sconv", layer.v_conv, NKV * HD),
                ("attn_sconv", layer.attn_post_conv, E),
                ("mlp_sconv", layer.ffn_post_conv, E),
            ] {
                check_pb(&format!("{p}.{name}.weight"), dst, &[dim, 4])?;
            }
            check_pb(
                &format!("attn_res_mlp_queries.{ip}"),
                layer.ffn_res_query,
                &[E],
            )?;
            if ip > 0 && layer.attn_res_query >= 0 {
                check_pb(
                    &format!("attn_res_attn_queries.{}", ip - 1),
                    layer.attn_res_query as u32,
                    if layer.n_attn_q == 1 {
                        &[E][..]
                    } else {
                        &[3, E][..]
                    },
                )?;
            }
            for (name, w) in [
                ("wq", &layer.wq),
                ("wk", &layer.wk),
                ("wv", &layer.wv),
                ("wo", &layer.wo),
                ("gate_attn", &layer.wgate),
                ("wr", &layer.wrel),
                ("attn_sink_proj", &layer.wsink),
            ] {
                validate_lora(&format!("{p}.{name}"), w.k, w.rows)?;
            }
            if (LOOP_START..LOOP_END).contains(&ip) {
                for name in ["ctrl_q", "ctrl_k", "ctrl_v", "ctrl_mlp"] {
                    let prefix = format!("{p}.{name}");
                    validate_lora(&format!("{prefix}.down"), (2 * E) as u32, 64)?;
                    validate_lora(&format!("{prefix}.gain"), 64, E as u32)?;
                    validate_lora(&format!("{prefix}.forget"), 64, E as u32)?;
                    let gain = raw.lora(&format!("{prefix}.gain"), 0);
                    let forget = raw.lora(&format!("{prefix}.forget"), 0);
                    if gain.map(|p| p.rank) != forget.map(|p| p.rank) {
                        return Err(crate::MultistreamGpuError::ControllerRankMismatch {
                            prefix: prefix.into(),
                        }
                        .into());
                    }
                }
            }
        }
        check_pb("attn_res_output_query", model.output_res_query, &[E])?;
        let q = raw.tensor("middle_cycle_cross_pass_queries");
        let kv = raw.tensor("middle_cycle_cross_pass_kv_queries");
        match (q, kv) {
            (None, None) => {}
            (Some(q), Some(kv)) => {
                if [q, kv].iter().any(|t| {
                    t.dtype != Dtype::F32 || t.nbytes != 2 * (LOOP_END - LOOP_START) * E * 4
                }) {
                    return Err(crate::MultistreamGpuError::InvalidCrossPassQueryShape.into());
                }
            }
            _ => return Err(crate::MultistreamGpuError::MissingPairedCrossPassQueries.into()),
        }
        let values = |name: &str| -> Option<Vec<f32>> {
            let t = raw.tensor(name)?;
            let start = t.offset as usize;
            Some(
                raw.payload[start..start + t.nbytes]
                    .as_chunks::<4>().0.iter()
                    .map(|w| f32::from_le_bytes(*w))
                    .collect(),
            )
        };
        let deltas = ["silence", "tool", "peer"].map(|name| {
            let delta = values(&format!("{name}_adapter.unembed_delta"))?;
            let bias = values(&format!("{name}_adapter.unembed_bias")).map_or(0.0, |v| v[0]);
            Some((delta, bias))
        });
        let loras = std::array::from_fn(|layer| {
            std::array::from_fn(|site| {
                let prefix = format!("layers.{layer}.{}", SITE_NAMES[site]);
                std::array::from_fn(|pass| raw.lora(&prefix, pass))
            })
        });
        let embed_deltas = ["silence", "tool", "peer"]
            .map(|name| offset(&raw, &format!("{name}_adapter.embed_delta")));
        let offsets = Offsets {
            channel_embedding: offset(&raw, "channel_embedding.weight"),
            output_channel_embedding: offset(&raw, "output_channel_embedding.weight"),
            head_w1: offset(&raw, "output_channel_head.w1"),
            head_b1: offset(&raw, "output_channel_head.b1"),
            head_w2: offset(&raw, "output_channel_head.w2"),
        };
        Ok(Self {
            raw,
            deltas,
            loras: Box::new(loras),
            embed_deltas,
            offsets,
        })
    }

    pub(crate) fn apply_pb(&self, model: &RuntimeModel, live_pb: &mut [u8]) {
        let mut patch = |name: &str, offset: u32| {
            if let Some(t) = self.raw.tensor(name) {
                let start = t.offset as usize;
                live_pb[offset as usize..offset as usize + t.nbytes]
                    .copy_from_slice(&self.raw.payload[start..start + t.nbytes]);
            }
        };
        for (ip, layer) in model.layers.iter().enumerate() {
            let p = format!("layers.{ip}");
            for (name, dst) in [
                ("k_sconv", layer.k_conv),
                ("v_sconv", layer.v_conv),
                ("attn_sconv", layer.attn_post_conv),
                ("mlp_sconv", layer.ffn_post_conv),
            ] {
                patch(&format!("{p}.{name}.weight"), dst);
            }
            patch(&format!("attn_res_mlp_queries.{ip}"), layer.ffn_res_query);
            if ip > 0 && layer.attn_res_query >= 0 {
                patch(
                    &format!("attn_res_attn_queries.{}", ip - 1),
                    layer.attn_res_query as u32,
                );
            }
        }
        patch("attn_res_output_query", model.output_res_query);
        if let (Some(q), Some(kv)) = (
            self.raw.tensor("middle_cycle_cross_pass_queries"),
            self.raw.tensor("middle_cycle_cross_pass_kv_queries"),
        ) {
            for (i, w) in model.loops.iter().enumerate() {
                for (j, (t, lane)) in [(q, 0), (kv, 0), (kv, 1), (q, 1)].into_iter().enumerate() {
                    let start = t.offset as usize + (2 * i + lane) * E * 4;
                    let dst = w.msg_query as usize + j * E * 4;
                    live_pb[dst..dst + E * 4]
                        .copy_from_slice(&self.raw.payload[start..start + E * 4]);
                }
            }
        }
    }

    pub(crate) fn embed_delta(&self, token: u32) -> u32 {
        [self.raw.silence_id, self.raw.tool_id, self.raw.peer_id]
            .iter()
            .position(|&id| id == token)
            .map_or(u32::MAX, |i| self.embed_deltas[i])
    }

    pub(crate) fn lora(
        &self,
        visit: inkspren_core::traversal::Visit,
        site: LoraSite,
    ) -> Option<LoraPass> {
        self.loras[visit.layer][site.index()][adapter_pass(visit.slot)]
    }

    pub(crate) fn patch_logits(&self, hidden: &[f32], logits: &mut [f32]) {
        for (&id, d) in [self.raw.silence_id, self.raw.tool_id, self.raw.peer_id]
            .iter()
            .zip(&self.deltas)
        {
            if let Some((delta, bias)) = d {
                let dot = hidden
                    .iter()
                    .zip(delta)
                    .fold(*bias, |acc, (a, b)| acc + a * b);
                logits[id as usize] += dot;
            }
        }
    }
}
