use super::*;
use crate::gpu::device::multistream::{CtrlGf, Embed, Lora, Output};
use crate::gpu::multistream::NativeAdapter;
use inkling::multistream_imsa::LoraPass;
use inkling::multistream_tick::{TickPlan, MAX_CHANNELS};

#[repr(C)]
#[derive(Clone, Copy)]
struct MsAttnArgs {
    attn: AttnArgs,
    key_write: u32,
    tick: u32,
    ticks_off: u32,
}
const _: () = assert!(size_of::<MsAttnArgs>() == 148);
// repr(C), contiguous 32-bit POD fields.
unsafe impl Argument for MsAttnArgs {}

impl Step<'_> {
    pub(super) fn ms_channel_cs(channel: usize) -> u32 {
        (channel * N_SLOT * NCH * 3) as u32
    }
}

impl<'a> Step<'a> {
    #[cfg(test)]
    fn ms_observe(
        &self,
        plan: &TickPlan,
        visit: Option<Visit>,
        phase: &'static str,
        off: u32,
        len: usize,
    ) -> Result<()> {
        use super::super::multistream::tests::{observe_rows, RowSample};
        observe_rows(visit, phase, || {
            plan.rows
                .iter()
                .enumerate()
                .map(|(i, row)| {
                    let start = (plan.rows.len() - 1 - i) * self.ar.stride as usize + off as usize;
                    let values = self
                        .device
                        .stream
                        .clone_dtoh(&self.device.act.slice(start..start + len))?;
                    Ok(RowSample::new(
                        row.channel,
                        &values,
                        matches!(phase, "router" | "routes"),
                    ))
                })
                .collect()
        })
    }

    pub(in crate::gpu) fn multistream_tick(
        &mut self,
        plan: &'a TickPlan,
        adapter: Option<&'a NativeAdapter>,
        project: bool,
        strict_width: Option<usize>,
    ) -> Result<Vec<Vec<f32>>> {
        let count = plan.rows.len();
        self.ms_rows = Some(&plan.rows);
        self.ms_strict_width = strict_width;
        self.ms_adapter = adapter;
        self.reuse_experts = true;
        let ids: Vec<_> = plan.rows.iter().map(|row| row.token).collect();
        self.device.stage_embedding(self.model, &ids)?;
        for (i, row) in plan.rows.iter().enumerate() {
            self.arena_index = count - 1 - i;
            if let Some(ad) = adapter {
                self.device.ms_embed(
                    &ad.kernels,
                    self.act_range(),
                    &Embed {
                        emb_lo: i as u32 * self.model.tok_embd.row_bytes,
                        emb_hi: 0,
                        row_bytes: 0,
                        norm_off: self.model.tok_norm,
                        out_off: Arena::vec(0),
                        token: row.token,
                        channel: row.channel as u32,
                        ch_emb_off: ad.spec.offset("channel_embedding.weight"),
                        delta_off: ad.spec.embed_delta(row.token),
                        eps: self.model.eps,
                    },
                )?;
            } else {
                // The stage is already selected per row (zero embedding stride).
                self.embed(0, i)?;
            }
        }
        #[cfg(test)]
        self.ms_observe(plan, None, "embed", Arena::vec(0), E)?;
        let mut va = VecAlloc { next: 1, n: N_VEC };
        let (cur, mut blocks) =
            crate::traversal::execute(|visit, cur, blocks, msg, pinned| -> Result<usize> {
                self.ms_visit = Some(visit);
                self.loopcd_before(visit, count, blocks, cur)?;
                self.bind_attention(visit.layer)?;
                let xin = self.attention_prep(cur, blocks, msg, count)?;
                self.attention_projections(count, count, visit, xin)?;
                for (i, row) in plan.rows.iter().enumerate() {
                    self.arena_index = count - 1 - i;
                    if let Some(ad) = adapter {
                        let ar = self.ar;
                        for (name, x, y, flags) in [
                            ("wq", xin[0], ar.q, 3),
                            ("gate_attn", xin[0], ar.gate, 3),
                            ("wr", xin[0], ar.rel, 1),
                            ("attn_sink_proj", xin[0], ar.sink, 1),
                            ("wk", xin[1], ar.k, 1),
                            ("wv", xin[2], ar.v, 1),
                        ] {
                            if let Some(p) = ad.spec.lora(visit, name) {
                                self.ms_lora(ad, p, x, y, ar.part, flags, true)?;
                            }
                        }
                    }
                    let first = if self.sliding { plan.window_start } else { 0 };
                    let mut attn = self.attention_args(plan.past_keys, visit);
                    let keys = plan.past_keys - first + 1;
                    let (kps, nsplit) = split_work(keys);
                    attn.first_pos = first as u32;
                    attn.nkeys = keys as u32;
                    attn.kps = kps as u32;
                    attn.nsplit = nsplit as u32;
                    attn.ring = 0;
                    attn.cs_off += Self::ms_channel_cs(row.channel);
                    let args = MsAttnArgs {
                        attn,
                        key_write: row.key.map_or(u32::MAX, |key| key as u32),
                        tick: plan.tick,
                        ticks_off: 0,
                    };
                    self.go("k_ms_attn", &args, (nsplit, NKV, 1), 128)?;
                    self.attention_combine(nsplit as u32)?;
                }
                self.visit += 1;
                let (mid, wo) = self.attention_output_layout(visit, cur, blocks, &mut va, pinned);
                for (i, row) in plan.rows.iter().enumerate() {
                    self.arena_index = count - 1 - i;
                    let mut out = wo;
                    out.cs_off += Self::ms_channel_cs(row.channel);
                    if let Some(ad) = adapter {
                        if let Some(p) = ad.spec.lora(visit, "wo") {
                            let proj = Seg { epi: 0, ..out };
                            self.mv(&[proj])?;
                            self.ms_lora(ad, p, proj.in_off, proj.out_off, self.ar.part, 1, true)?;
                            self.go(
                                "k_attn_post_chunk",
                                &AttnPostArgs {
                                    out_off: out.out_off,
                                    res_off: out.res_off,
                                    cs_off: out.cs_off,
                                    convw_off: out.convw_off,
                                    arena_stride: 0,
                                    tokens: 1,
                                },
                                (E / 256, 1, 1),
                                256,
                            )?;
                            continue;
                        }
                    }
                    self.mv(&[out])?;
                }
                #[cfg(test)]
                self.ms_observe(plan, Some(visit), "attention", Arena::vec(mid), E)?;
                let x = self.ffn_prep(blocks, mid, msg.is_some(), count)?;
                self.router_projection(visit.layer, x, count)?;
                let (out, ma) = self.route_args(visit, blocks, mid, x, &mut va, pinned);
                #[cfg(test)]
                self.ms_observe(plan, Some(visit), "router", ma.logits_off, NEXP)?;
                self.router_topk(&ma, count)?;
                #[cfg(test)]
                self.ms_observe(plan, Some(visit), "routes", ma.sel_off, 2 * TOPK)?;
                let routed = [ma; MAX_CHANNELS];
                self.grouped_experts(&routed[..count], count)?;
                #[cfg(test)]
                self.ms_observe(plan, Some(visit), "expert", Arena::vec(out), E)?;
                self.loopcd_after(visit, count, blocks, out)?;
                Ok(out)
            })?;
        let mut logits = Vec::with_capacity(plan.output_rows().len());
        if project {
            blocks.push(cur);
            for (slot, output) in plan.output_rows().iter().enumerate() {
                let row = count - 1 - plan.first_output - slot;
                let head = if let Some(ad) = adapter {
                    self.ms_project_head(row, output.channel, slot, &blocks, ad)?
                } else {
                    self.project_head(row, &blocks)?;
                    self.device.read_logits(self.ar, self.model.n_vocab)?
                };
                logits.push(head);
            }
        }
        self.device.check_experts()?;
        self.device.stream.synchronize()?;
        Ok(logits)
    }

    #[allow(clippy::too_many_arguments)]
    fn ms_lora(
        &mut self,
        ad: &NativeAdapter,
        p: LoraPass,
        x: u32,
        y: u32,
        tmp: u32,
        flags: u32,
        b: bool,
    ) -> Result<()> {
        let args = Lora {
            a_off: p.a_off,
            b_off: p.b_off,
            in_dim: p.in_dim,
            out_dim: p.out_dim,
            rank: p.rank,
            x_off: x,
            y_off: y,
            tmp_off: tmp,
            flags,
            scale: ad.spec.raw.lora_alpha / p.rank as f32,
        };
        self.device.ms_lora(&ad.kernels, self.act_range(), &args, b)
    }

    pub(super) fn ms_controllers(&mut self, jobs: &[CtrlJob], tokens: usize) -> Result<()> {
        let ad = self.ms_adapter.unwrap();
        let visit = self.ms_visit.unwrap();
        let ar = self.ar;
        self.ctrl_down(jobs, tokens)?;
        for i in 0..tokens {
            self.arena_index = i;
            for job in jobs {
                let name = ["ctrl_q", "ctrl_k", "ctrl_v", "ctrl_mlp"][(job.ctr - 8) as usize];
                if let Some(p) = ad.spec.lora(visit, &format!("{name}.down")) {
                    self.ms_lora(
                        ad,
                        p,
                        ar.cat[(job.ctr - 8) as usize],
                        job.out_off,
                        ar.part,
                        3,
                        true,
                    )?;
                }
                let gain = ad.spec.lora(visit, &format!("{name}.gain"));
                let forget = ad.spec.lora(visit, &format!("{name}.forget"));
                let (gain_b_off, forget_b_off, rank) = if let (Some(g), Some(f)) = (gain, forget) {
                    self.ms_lora(ad, g, job.out_off, 0, ar.part, 1, false)?;
                    self.ms_lora(ad, f, job.out_off, 0, ar.part + 64, 1, false)?;
                    (g.b_off, f.b_off, g.rank)
                } else {
                    (0, 0, 0)
                };
                let args = CtrlGf {
                    gain_w: job.gain_off,
                    forget_w: job.forget_off,
                    gh_off: job.out_off,
                    tmp_gain_off: ar.part,
                    tmp_forget_off: ar.part + 64,
                    gain_b_off,
                    forget_b_off,
                    rank,
                    u_off: job.u_off,
                    m_off: job.m_off,
                    raw_off: job.res_out,
                };
                self.device
                    .ms_ctrl_gf(&ad.kernels, self.act_range(), &args)?;
                // Identity depth mix gives the existing 2304-wide RMSNorm.
                let mut norm = self.mix_job(&[], -1, 1, &[job.res_out], &[job.norm_w]);
                norm.n_s = 1;
                norm.s_off[0] = job.res_out;
                norm.eps = 1e-6;
                self.mix_rows(&[norm], 1)?;
            }
        }
        self.arena_index = 0;
        Ok(())
    }

    fn ms_project_head(
        &mut self,
        row: usize,
        channel: usize,
        output_slot: usize,
        states: &[usize],
        ad: &NativeAdapter,
    ) -> Result<Vec<f32>> {
        let ar = self.ar;
        let region = ar.rows(row..row + 1);
        self.weight = OUTPUT_SET;
        self.device.bind(self.model, OUTPUT_SET)?;
        let mix = self.mix_job(
            states,
            self.model.output_res_query as i32,
            1,
            &[ar.fout],
            &[self.model.output_norm as i32],
        );
        self.mix_in("k_mix", &[mix], 1, region.clone())?;
        self.device.ms_prepare_output(
            &ad.kernels,
            region.clone(),
            &Output {
                fin_off: ar.fout,
                out_half_off: ar.finc,
                channel: channel as u32,
                output_slot: output_slot as u32,
                out_ch_emb_off: ad.spec.offset("output_channel_embedding.weight"),
                head_rank: ad.spec.raw.out_head_rank,
                head_w1_off: ad.spec.offset("output_channel_head.w1"),
                head_b1_off: ad.spec.offset("output_channel_head.b1"),
                head_w2_off: ad.spec.offset("output_channel_head.w2"),
            },
        )?;
        self.mv_in(
            &[Self::seg(
                &self.model.output,
                region.start as u32 + ar.finc,
                ar.logits,
            )],
            1,
            0..ar.allocation_words(),
            0,
        )?;
        let mut logits = self.device.read_logits(ar, self.model.n_vocab)?;
        let hidden = self.device.ms_hidden(region.start + ar.fout as usize)?;
        ad.spec.patch_logits(&hidden, &mut logits);
        Ok(logits)
    }
}
