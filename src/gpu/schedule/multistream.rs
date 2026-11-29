use super::super::multistream::adapter::LoraSite;
use super::*;
use crate::gpu::device::multistream::{CtrlGf, Embed, Lora, Output};
#[cfg(test)]
use crate::gpu::multistream::prefix_trace::{
    ControllerCapture, StateVector, TARGET_LAYER, TARGET_SLOT, TargetCapture,
};
use inkspren::multistream_imsa::LoraPass;
use inkspren::multistream_tick::{MAX_CHANNELS, TickPlan};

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
        use super::super::multistream::tests::{RowSample, observe_rows};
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
        project: bool,
        strict_width: Option<usize>,
    ) -> Result<Vec<Vec<f32>>> {
        let count = plan.rows.len();
        #[cfg(test)]
        if let Some(trace) = &mut self.prefix_trace {
            trace.begin_tick(plan);
        }
        self.ms_rows = Some(&plan.rows);
        self.ms_strict_width = strict_width;
        self.reuse_experts = true;
        let ids: Vec<_> = plan.rows.iter().map(|row| row.token).collect();
        self.device.stage_embedding(self.model, &ids)?;
        let has_imsa = self.device.has_imsa();
        for (i, row) in plan.rows.iter().enumerate() {
            self.arena_index = count - 1 - i;
            if has_imsa {
                let (ch_emb_off, delta_off) = {
                    let ad = self.device.imsa_adapter().unwrap();
                    (
                        ad.spec.offsets.channel_embedding,
                        ad.spec.embed_delta(row.token),
                    )
                };
                self.device.ms_embed_imsa(
                    self.act_range(),
                    &Embed {
                        emb_lo: i as u32 * self.model.tok_embd.row_bytes,
                        emb_hi: 0,
                        row_bytes: 0,
                        norm_off: self.model.tok_norm,
                        out_off: Arena::vec(0),
                        token: row.token,
                        channel: row.channel as u32,
                        ch_emb_off,
                        delta_off,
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
                    if has_imsa {
                        let ar = self.ar;
                        for (name, x, y, flags) in [
                            (LoraSite::Wq, xin[0], ar.q, 3),
                            (LoraSite::Gate, xin[0], ar.gate, 3),
                            (LoraSite::Wr, xin[0], ar.rel, 1),
                            (LoraSite::Sink, xin[0], ar.sink, 1),
                            (LoraSite::Wk, xin[1], ar.k, 1),
                            (LoraSite::Wv, xin[2], ar.v, 1),
                        ] {
                            let pair = self
                                .device
                                .imsa_adapter()
                                .and_then(|ad| ad.spec.lora(visit, name).map(|p| (p, ad.spec.raw.lora_alpha)));
                            if let Some((p, alpha)) = pair {
                                self.ms_lora(p, alpha, x, y, ar.part, flags, true)?;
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
                    self.go(KernelId::MsAttn, &args, (nsplit, NKV, 1), 128)?;
                    self.attention_combine(nsplit as u32)?;
                    let base_off = (self.act_range().start + self.ar.attn_g as usize) as u32;
                    self.device.run_pre_attn_out_proj(
                        visit.layer,
                        visit.slot,
                        true,
                        base_off,
                        0,
                        1,
                    )?;
                }
                self.visit += 1;
                let (mid, wo) = self.attention_output_layout(visit, cur, blocks, &mut va, pinned);
                #[cfg(test)]
                let trace_target = visit.layer == TARGET_LAYER
                    && visit.slot == TARGET_SLOT
                    && self.prefix_trace.is_some();
                #[cfg(test)]
                if trace_target {
                    self.ms_trace_target(plan, wo, blocks, msg)?;
                }
                for (i, row) in plan.rows.iter().enumerate() {
                    self.arena_index = count - 1 - i;
                    let mut out = wo;
                    out.cs_off += Self::ms_channel_cs(row.channel);
                    let wo_lora = if has_imsa {
                        self.device
                            .imsa_adapter()
                            .and_then(|ad| ad.spec.lora(visit, LoraSite::Wo).map(|p| (p, ad.spec.raw.lora_alpha)))
                    } else {
                        None
                    };
                    if let Some((p, alpha)) = wo_lora {
                        let proj = Seg { epi: 0, ..out };
                        self.mv(&[proj])?;
                        self.ms_lora(p, alpha, proj.in_off, proj.out_off, self.ar.part, 1, true)?;
                        self.go(
                            KernelId::AttnPostChunk,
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
                    self.mv(&[out])?;
                }
                #[cfg(test)]
                self.ms_observe(plan, Some(visit), "attention", Arena::vec(mid), E)?;
                let x = self.ffn_prep(blocks, mid, msg.is_some(), count)?;
                #[cfg(test)]
                if trace_target {
                    self.ms_trace_controller(plan)?;
                }
                self.router_projection(visit.layer, x, count)?;
                let (out, ma) = self.route_args(visit, blocks, mid, x, &mut va, pinned);
                #[cfg(test)]
                self.ms_observe(plan, Some(visit), "router", ma.logits_off, NEXP)?;
                self.router_topk(&ma, count)?;
                #[cfg(test)]
                self.ms_observe(plan, Some(visit), "routes", ma.sel_off, 2 * TOPK)?;
                let routed = [ma; MAX_CHANNELS];
                self.grouped_experts(visit.slot, Routed::Rows(&routed), count, count)?;
                #[cfg(test)]
                self.ms_observe(plan, Some(visit), "expert", Arena::vec(out), E)?;
                #[cfg(test)]
                if self.prefix_trace.is_some() && (trace_target || (18..24).contains(&visit.layer))
                {
                    self.ms_trace_output(plan, visit, out)?;
                }
                self.loopcd_after(visit, count, blocks, out)?;
                #[cfg(test)]
                if visit.layer == TARGET_LAYER
                    && visit.slot == TARGET_LAYER
                    && self.prefix_trace.is_some()
                {
                    self.ms_trace_loopcd(plan)?;
                }
                Ok(out)
            })?;
        let mut logits = Vec::with_capacity(plan.output_rows().len());
        if project {
            blocks.push(cur);
            for (slot, output) in plan.output_rows().iter().enumerate() {
                let row = count - 1 - plan.first_output - slot;
                let head = if has_imsa {
                    self.ms_project_head(row, output.channel, slot, &blocks)?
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
        p: LoraPass,
        lora_alpha: f32,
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
            scale: lora_alpha / p.rank as f32,
        };
        self.device.ms_lora_imsa(self.act_range(), &args, b)
    }

    #[cfg(test)]
    fn ms_trace_rows(&self, plan: &TickPlan, offset: u32, width: usize) -> Result<Vec<Vec<f32>>> {
        let count = plan.rows.len();
        let stride = self.ar.stride as usize;
        let mut values = vec![vec![0.0; width]; count];
        for (i, value) in values.iter_mut().enumerate() {
            let row = count - 1 - i;
            let start = row * stride + offset as usize;
            self.device
                .stream
                .memcpy_dtoh(&self.device.act.slice(start..start + width), value)?;
        }
        self.device.stream.synchronize()?;
        Ok(values)
    }

    #[cfg(test)]
    fn ms_trace_states(&self, plan: &TickPlan, handles: &[usize]) -> Result<Vec<Vec<StateVector>>> {
        let mut rows: Vec<Vec<StateVector>> = (0..plan.rows.len())
            .map(|_| Vec::with_capacity(handles.len()))
            .collect();
        for &handle in handles {
            for (row, values) in
                rows.iter_mut()
                    .zip(self.ms_trace_rows(plan, Arena::vec(handle), E)?)
            {
                row.push(StateVector { handle, values });
            }
        }
        Ok(rows)
    }

    #[cfg(test)]
    fn ms_trace_target(
        &mut self,
        plan: &TickPlan,
        wo: Seg,
        blocks: &[usize],
        message: Option<(usize, usize)>,
    ) -> Result<()> {
        assert_eq!(
            (self.weight, self.ms_visit.unwrap().slot),
            (TARGET_LAYER, TARGET_SLOT)
        );
        assert_eq!((wo.k as usize, wo.nrows as usize), (3072, E));
        let message = message.expect("third pass has prior-pass messages");
        let input = self.ms_trace_rows(plan, wo.in_off, wo.k as usize)?;
        let residual = if wo.res_off < 0 {
            None
        } else {
            let handle = wo.res_off as usize / E;
            Some((handle, self.ms_trace_rows(plan, wo.res_off as u32, E)?))
        };
        let depth = self.ms_trace_states(plan, blocks)?;
        let prior = self.ms_trace_states(plan, &[message.0, message.1])?;
        let mlp_message = self.ms_trace_rows(plan, self.ar.msg[3], E)?;

        let raw = Seg { epi: 0, ..wo };
        for i in 0..plan.rows.len() {
            self.arena_index = plan.rows.len() - 1 - i;
            self.mv(&[raw])?;
        }
        let base = self.ms_trace_rows(plan, raw.out_off, raw.nrows as usize)?;

        let mut captures = Vec::with_capacity(plan.rows.len());
        for (i, ((((wo_input, base_wo), depth), message_bank), mlp_message)) in input
            .into_iter()
            .zip(base)
            .zip(depth)
            .zip(prior)
            .zip(mlp_message)
            .enumerate()
        {
            let message_bank: [StateVector; 2] = message_bank.try_into().unwrap();
            captures.push(TargetCapture {
                wo_input,
                base_wo,
                residual: residual.as_ref().map(|(handle, values)| StateVector {
                    handle: *handle,
                    values: values[i].clone(),
                }),
                depth,
                message_bank,
                mlp_message,
            });
        }
        self.prefix_trace.as_mut().unwrap().set_target(captures);
        Ok(())
    }

    #[cfg(test)]
    fn ms_trace_controller(&mut self, plan: &TickPlan) -> Result<()> {
        let ar = self.ar;
        let u = self.ms_trace_rows(plan, ar.fin, E)?;
        let message = self.ms_trace_rows(plan, ar.msg[3], E)?;
        let normalized = self.ms_trace_rows(plan, ar.cat[3], 2 * E)?;
        let output = self.ms_trace_rows(plan, ar.finc, E)?;
        let values = u
            .into_iter()
            .zip(message)
            .zip(normalized)
            .zip(output)
            .map(|(((u, message), normalized), output)| ControllerCapture {
                u,
                message,
                normalized,
                output,
            })
            .collect();
        self.prefix_trace.as_mut().unwrap().set_controller(values);
        Ok(())
    }

    #[cfg(test)]
    fn ms_trace_output(&mut self, plan: &TickPlan, visit: Visit, handle: usize) -> Result<()> {
        let values = self.ms_trace_rows(plan, Arena::vec(handle), E)?;
        self.prefix_trace
            .as_mut()
            .unwrap()
            .push_output(visit.layer, visit.slot, handle, values);
        Ok(())
    }

    #[cfg(test)]
    fn ms_trace_loopcd(&mut self, plan: &TickPlan) -> Result<()> {
        let reference = self
            .ar
            .loopcd_reference
            .expect("Hidden guidance has a LoopCD reference bank");
        let midpoint = self.ms_trace_rows(plan, reference, E)?;
        let endpoint = self.ms_trace_rows(plan, reference + E as u32, E)?;
        self.prefix_trace.as_mut().unwrap().set_loopcd(
            midpoint
                .into_iter()
                .zip(endpoint)
                .map(|p| [p.0, p.1])
                .collect(),
        );
        Ok(())
    }

    pub(super) fn ms_controllers(&mut self, jobs: &[CtrlJob], first: usize, tokens: usize) -> Result<()> {
        let visit = self.ms_visit.unwrap();
        let ar = self.ar;
        self.ctrl_down(jobs, first, tokens)?;
        for i in 0..tokens {
            self.arena_index = i;
            for job in jobs {
                let controller = (job.ctr - 8) as u8;
                let down = self.device.imsa_adapter().and_then(|ad| {
                    ad.spec
                        .lora(visit, LoraSite::Ctrl(controller, 0))
                        .map(|p| (p, ad.spec.raw.lora_alpha))
                });
                if let Some((p, alpha)) = down {
                    self.ms_lora(
                        p,
                        alpha,
                        ar.cat[(job.ctr - 8) as usize],
                        job.out_off,
                        ar.part,
                        3,
                        true,
                    )?;
                }
                let gf = self.device.imsa_adapter().and_then(|ad| {
                    let g = ad.spec.lora(visit, LoraSite::Ctrl(controller, 1))?;
                    let f = ad.spec.lora(visit, LoraSite::Ctrl(controller, 2))?;
                    Some((g, f, ad.spec.raw.lora_alpha))
                });
                let (gain_b_off, forget_b_off, rank) = if let Some((g, f, alpha)) = gf {
                    self.ms_lora(g, alpha, job.out_off, 0, ar.part, 1, false)?;
                    self.ms_lora(f, alpha, job.out_off, 0, ar.part + 64, 1, false)?;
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
                self.device.ms_ctrl_gf_imsa(self.act_range(), &args)?;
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
        self.mix_in(KernelId::Mix, &[mix], 1, region.clone())?;
        let out_args = {
            let ad = self.device.imsa_adapter().unwrap();
            Output {
                fin_off: ar.fout,
                out_half_off: ar.finc,
                channel: channel as u32,
                output_slot: output_slot as u32,
                out_ch_emb_off: ad.spec.offsets.output_channel_embedding,
                head_rank: ad.spec.raw.out_head_rank,
                head_w1_off: ad.spec.offsets.head_w1,
                head_b1_off: ad.spec.offsets.head_b1,
                head_w2_off: ad.spec.offsets.head_w2,
            }
        };
        self.device
            .ms_prepare_output_imsa(region.clone(), &out_args)?;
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
        if let Some(ad) = self.device.imsa_adapter() {
            ad.spec.patch_logits(&hidden, &mut logits);
        }
        #[cfg(test)]
        if let Some(trace) = &mut self.prefix_trace {
            trace.record_pre_readout(output_slot, hidden)?;
        }
        Ok(logits)
    }
}
