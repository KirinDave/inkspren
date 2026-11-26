use super::abi::*;
use super::arena::{Arena, VecAlloc, N_VEC};
use super::cache::Geometry;
use super::device::Device;
#[cfg(feature = "rocm-iq3")]
use super::iq3_bridge::ExpertRows;
use super::model::*;
use super::Result;
use crate::gguf::T_BF16;
use crate::traversal::Visit;
use rocmrc::LaunchConfig;
use std::ops::Range;

pub(super) const MAX_SPLIT: usize = 256;

mod loopcd;

pub(super) struct Step<'a> {
    model: &'a RuntimeModel,
    device: &'a mut Device,
    cache: &'a Geometry,
    pager: Option<&'a mut super::cache::pager::Pager>,
    ar: Arena,
    weight: usize,
    sliding: bool,
    visit: usize,
    arena_index: usize,
    reuse_experts: bool,
    generation: bool,
}

impl<'a> Step<'a> {
    pub(super) fn new(
        model: &'a RuntimeModel,
        device: &'a mut Device,
        cache: &'a Geometry,
        ar: Arena,
    ) -> Self {
        Self {
            model,
            device,
            cache,
            pager: None,
            ar,
            weight: EMBED_SET,
            sliding: true,
            visit: 0,
            arena_index: 0,
            reuse_experts: false,
            generation: false,
        }
    }

    pub(super) fn use_pager(
        &mut self,
        pager: Option<&'a mut super::cache::pager::Pager>,
        generation: bool,
    ) {
        self.pager = pager;
        self.generation = generation;
    }

    fn paged_attention(&mut self, slot: usize, base: AttnArgs, rows: usize) -> Result<()> {
        use super::cache::pager::TILE_ROWS;
        use super::paged_attention::{windows, HistoryTile, MultiArgs, PagedArgs, SPLITS};
        let stride = self.ar.total as usize;
        let act = if rows == 1 {
            self.act_range()
        } else {
            0..rows * stride
        };
        let arena_base = u32::try_from((rows - 1) * stride)?;
        let weight = self.weight;
        let tau = |pos| full_tau(self.model, pos);
        let pos = base.pos as usize;
        let tau: Vec<_> = (pos..pos + rows).map(tau).collect();
        let args = PagedArgs::new(base, arena_base, u32::try_from(stride)?, &tau);
        let pager = self.pager.as_deref_mut().expect("paged full attention");
        let issue = |device: &mut Device,
                     name: &str,
                     args: &PagedArgs,
                     (x, y, z): (usize, usize, usize),
                     kv: Option<&mut rocmrc::HipSlice<u16>>| {
            let config = LaunchConfig {
                grid_dim: (x as u32, y as u32, z as u32),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            device.dispatch_kv(
                name,
                &ArgPack::new(std::slice::from_ref(args)),
                config,
                weight,
                false,
                act.clone(),
                kv,
            )
        };
        let tensor = rows >= 16;
        let (history, current, grid) = if tensor {
            (
                "k_paged_tensor_history",
                "k_paged_tensor_current",
                (rows.div_ceil(16), NH, 1),
            )
        } else {
            (
                "k_paged_attn_history",
                "k_paged_attn_current",
                (rows, SPLITS, NKV),
            )
        };
        pager.check_start(slot, pos)?;
        issue(self.device, "k_paged_kv_prepare", &args, (NKV, 1, 1), None)?;
        let origin = pager.resident_rows;
        let head_stride = base.cap as usize * HD;
        let mut start = 0;
        let mut page_index = 0;
        if self.generation && rows == 1 {
            page_index = pager.device_pages(slot);
            let prefix = HistoryTile::prefix(
                0,
                origin,
                base.k_base as usize,
                base.v_base as usize,
                head_stride,
            );
            for (first, count) in windows(origin.div_ceil(TILE_ROWS) + page_index) {
                let multi = MultiArgs::new(args, origin, prefix, first, count, 0);
                let (table, scratch) = pager.window(slot);
                self.device
                    .paged_window(&multi, count, act.clone(), table, scratch)?;
            }
            start = (origin + page_index * TILE_ROWS).min(pos);
        } else {
            while start < origin {
                let n = (origin - start).min(TILE_ROWS);
                let tile = HistoryTile::prefix(
                    start,
                    n,
                    base.k_base as usize + start * HD,
                    base.v_base as usize + start * HD,
                    head_stride,
                );
                issue(
                    self.device,
                    history,
                    &args.history(tile, start == 0),
                    grid,
                    None,
                )?;
                start += n;
            }
        }
        for i in page_index..pager.page_count(slot) {
            let (page, n) = pager.page(self.device, slot, i, i % 2)?;
            issue(
                self.device,
                history,
                &args.history(HistoryTile::packed(start, n), start == 0),
                grid,
                Some(page),
            )?;
            start += n;
        }
        assert_eq!(start, pos);
        issue(self.device, current, &args.current(start == 0), grid, None)?;
        if !tensor {
            issue(
                self.device,
                "k_paged_attn_finish",
                &args,
                (NH, rows, 1),
                None,
            )?;
        }
        issue(
            self.device,
            "k_paged_kv_pack",
            &args.pack(0),
            (rows, NKV, 1),
            Some(&mut pager.current),
        )?;
        pager.commit(self.device, slot, pos..pos + rows)
    }

    fn embed(&mut self, pos: usize, tile_row: usize) -> Result<()> {
        let model = self.model;
        self.weight = EMBED_SET;
        // Stride zero makes the existing kernel use the selected tile row, not the token ID.
        let embed = EmbedArgs {
            emb_lo: tile_row as u32 * model.tok_embd.row_bytes,
            emb_hi: 0,
            row_bytes: 0,
            norm_off: model.tok_norm,
            out0: Arena::vec(0),
            out1: Arena::vec(0),
            tok_index: pos as u32,
            eps: model.eps,
        };
        self.go("k_embed", &embed, (1, 1, 1), 256)
    }

    pub(super) fn decode(
        &mut self,
        pos: usize,
        token: u32,
        logits: bool,
        argmax: bool,
    ) -> Result<()> {
        self.device.stage_embedding(self.model, &[token])?;
        self.embed(pos, 0)?;
        let mut va = VecAlloc { next: 1, n: N_VEC };
        let (cur, mut blocks) =
            crate::traversal::execute(|visit, cur, blocks, msg, pinned| -> Result<usize> {
                self.loopcd_before(visit, 1, blocks, cur)?;
                let (out, moe) =
                    self.layer_inputs(pos, visit, cur, blocks, msg, &mut va, pinned)?;
                self.experts(&moe)?;
                self.loopcd_after(visit, 1, blocks, out)?;
                Ok(out)
            })?;
        if logits {
            self.output(pos, cur, &mut blocks, argmax)?;
        } else {
            debug_assert!(!argmax);
        }
        Ok(())
    }

    pub(super) fn prefill_chunk<const GROUPED: bool>(
        &mut self,
        start: usize,
        tokens: &[u32],
        emit: bool,
    ) -> Result<()> {
        let positions = start..start + tokens.len();
        let last = positions.end - 1;
        self.reuse_experts = true;
        self.device.stage_embedding(self.model, tokens)?;
        for (tile_row, pos) in positions.clone().enumerate() {
            self.arena_index = last - pos;
            self.embed(pos, tile_row)?;
        }
        let mut va = VecAlloc { next: 1, n: N_VEC };
        let grouped = GROUPED || self.model.is_iq3();
        let mut routed = Vec::with_capacity(if grouped { positions.len() } else { 0 });
        let (cur, mut blocks) =
            crate::traversal::execute(|visit, cur, blocks, msg, pinned| -> Result<usize> {
                self.loopcd_before(visit, positions.len(), blocks, cur)?;
                let old_visit = self.visit;
                let batched = self.pager.is_some() && !self.model.layers[visit.layer].swa;
                if batched {
                    let mut first = None;
                    for pos in positions.clone() {
                        self.arena_index = last - pos;
                        self.visit = old_visit;
                        let args = self.project_attention(pos, visit, cur, blocks, msg)?;
                        first.get_or_insert(args);
                    }
                    self.paged_attention(visit.slot, first.unwrap(), positions.len())?;
                }
                let mut issue = |step: &mut Self,
                                 pos,
                                 blocks: &mut Vec<_>,
                                 va: &mut VecAlloc|
                 -> Result<usize> {
                    step.arena_index = last - pos;
                    let (out, moe) = if batched {
                        step.layer_after_attention(visit, cur, blocks, msg, va, pinned)?
                    } else {
                        step.visit = old_visit;
                        step.layer_inputs(pos, visit, cur, blocks, msg, va, pinned)?
                    };
                    if grouped {
                        routed.push(moe);
                    } else {
                        step.experts(&moe)?;
                    }
                    Ok(out)
                };
                // Each arena uses the traversal's vector layout. Only the last token commits IDs.
                for pos in positions.start..last {
                    let mut token_va = va;
                    issue(self, pos, &mut blocks.clone(), &mut token_va)?;
                }
                let out = issue(self, last, blocks, &mut va)?;
                if grouped {
                    self.grouped_experts(&routed)?;
                    routed.clear();
                }
                self.loopcd_after(visit, positions.len(), blocks, out)?;
                Ok(out)
            })?;
        if emit {
            self.output(last, cur, &mut blocks, true)?;
        }
        Ok(())
    }

    fn act_range(&self) -> Range<usize> {
        let stride = self.ar.total as usize;
        self.arena_index * stride..(self.arena_index + 1) * stride
    }

    fn output(
        &mut self,
        pos: usize,
        cur: usize,
        blocks: &mut Vec<usize>,
        argmax: bool,
    ) -> Result<()> {
        let model = self.model;
        let ar = self.ar;
        self.weight = OUTPUT_SET;
        self.device.bind(model, OUTPUT_SET)?;
        blocks.push(cur);
        let job = self.mix_job(
            blocks,
            model.output_res_query as i32,
            1,
            &[ar.fout],
            &[model.output_norm as i32],
        );
        self.mix(&[job])?;
        self.mv(&[Self::seg(&model.output, ar.fout, ar.logits)])?;
        if argmax {
            let am = ArgmaxArgs {
                logits_off: ar.logits,
                n: model.n_vocab as u32,
                part_off: ar.amax,
                nparts: 128,
                out_index: pos as u32 + 1,
                ..Default::default()
            };
            self.go("k_argmax1", &am, (128, 1, 1), 1024)?;
            self.go("k_argmax2", &am, (1, 1, 1), 32)?;
        }
        Ok(())
    }

    fn go<T: Argument>(
        &mut self,
        name: &str,
        arg: &T,
        grid: (usize, usize, usize),
        threads: u32,
    ) -> Result<()> {
        self.go_in(name, arg, grid, threads, self.act_range())
    }

    fn go_in<T: Argument>(
        &mut self,
        name: &str,
        arg: &T,
        (x, y, z): (usize, usize, usize),
        threads: u32,
        act_range: Range<usize>,
    ) -> Result<()> {
        self.device.dispatch(
            name,
            &ArgPack::new(std::slice::from_ref(arg)),
            LaunchConfig {
                grid_dim: (x as u32, y as u32, z as u32),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: 0,
            },
            self.weight,
            self.sliding,
            act_range,
        )
    }

    fn seg(w: &QW, in_off: u32, out_off: u32) -> Seg {
        Seg {
            w_lo: w.off as u32,
            w_hi: (w.off >> 32) as u32,
            row_bytes: w.row_bytes,
            wtype: w.ty,
            nrows: w.rows,
            k: w.k,
            in_off,
            in2_off: -1,
            norm_off: -1,
            ss_off: -1,
            out_off,
            ..Default::default()
        }
    }

    fn seg_pb(off: u32, rows: u32, k: u32, in_off: u32, out_off: u32) -> Seg {
        Seg {
            w_lo: off,
            row_bytes: k * 2,
            wtype: T_BF16,
            from_pb: 1,
            nrows: rows,
            k,
            in_off,
            in2_off: -1,
            norm_off: -1,
            ss_off: -1,
            out_off,
            ..Default::default()
        }
    }

    fn mv(&mut self, segs: &[Seg]) -> Result<()> {
        let mut args = MvArgs {
            nseg: segs.len() as u32,
            eps: self.model.eps,
            ..Default::default()
        };
        let mut blocks = 0u32;
        for (dst, &seg) in args.seg.iter_mut().zip(segs) {
            *dst = Seg {
                tg_start: blocks,
                ..seg
            };
            blocks += seg.nrows.div_ceil(8);
        }
        let shared_mem_bytes = if segs.iter().any(|s| s.wtype == crate::gguf::T_Q5_K) {
            (4 * 256 * size_of::<f32>()) as u32
        } else {
            0
        };
        self.device.dispatch(
            "k_mv",
            &ArgPack::new(std::slice::from_ref(&args)),
            LaunchConfig {
                grid_dim: (blocks, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes,
            },
            self.weight,
            self.sliding,
            self.act_range(),
        )
    }

    fn mix(&mut self, jobs: &[MixJob]) -> Result<()> {
        self.device.dispatch(
            "k_mix",
            &ArgPack::new(jobs),
            LaunchConfig {
                grid_dim: (jobs.len() as u32, 1, 1),
                block_dim: (768, 1, 1),
                shared_mem_bytes: 0,
            },
            self.weight,
            self.sliding,
            self.act_range(),
        )
    }

    fn mix_job(
        &self,
        states: &[usize],
        q_off: i32,
        n_q: u32,
        outs: &[u32],
        norms: &[i32],
    ) -> MixJob {
        let mut job = MixJob {
            n_s: states.len() as u32,
            n_q,
            q_off,
            eps: self.model.eps,
            norm_off: [-1; 4],
            ncopy: [[-1; 3]; 4],
            hcopy: [[-1; 3]; 4],
            hout: [-1; 4],
            hstride: (2 * E) as u32,
            ..Default::default()
        };
        for (off, &state) in job.s_off.iter_mut().zip(states) {
            *off = Arena::vec(state);
        }
        job.out_off[..outs.len()].copy_from_slice(outs);
        job.norm_off[..norms.len()].copy_from_slice(norms);
        job
    }

    fn ctrl_dec(&mut self, jobs: &[CtrlJob]) -> Result<()> {
        let ar = self.ar;
        let segs: Vec<_> = jobs
            .iter()
            .map(|j| {
                let c = ar.ctrlg.iter().position(|&o| o == j.out_off).unwrap();
                Self::seg_pb(j.d_off, 64, (2 * E) as u32, ar.cat[c], j.out_off)
            })
            .collect();
        self.mv(&segs)?;
        let mut apply = CtrlArgs {
            n_c: jobs.len() as u32,
            ..Default::default()
        };
        apply.job[..jobs.len()].copy_from_slice(jobs);
        self.go("k_ctrl_apply", &apply, (E / 32, jobs.len(), 1), 256)?;
        let mut norm = NormArgs {
            n: jobs.len() as u32,
            nparts: (E / 32) as u32,
            eps: 1e-6,
            ..Default::default()
        };
        for (d, j) in norm.job.iter_mut().zip(jobs) {
            *d = NormJob {
                in_off: j.res_out,
                out_off: j.res_out,
                w_off: j.norm_w as u32,
                ss_off: j.ss_off,
            };
        }
        self.go("k_norm", &norm, (jobs.len(), 1, 1), 256)
    }

    #[allow(clippy::too_many_arguments)]
    fn layer_inputs(
        &mut self,
        pos: usize,
        Visit { layer: ip, slot }: Visit,
        cur: usize,
        blocks: &mut Vec<usize>,
        msg: Option<(usize, usize)>,
        va: &mut VecAlloc,
        pinned: &[usize],
    ) -> Result<(usize, MoeArgs)> {
        let attention = self.project_attention(pos, Visit { layer: ip, slot }, cur, blocks, msg)?;
        if !self.sliding && self.pager.is_some() {
            self.paged_attention(slot, attention, 1)?;
        } else {
            self.contiguous_attention(attention)?;
        }
        self.layer_after_attention(Visit { layer: ip, slot }, cur, blocks, msg, va, pinned)
    }

    fn project_attention(
        &mut self,
        pos: usize,
        Visit { layer: ip, slot }: Visit,
        cur: usize,
        blocks: &[usize],
        msg: Option<(usize, usize)>,
    ) -> Result<AttnArgs> {
        self.visit += 1;
        self.weight = ip;
        let model = self.model;
        self.device.bind(model, ip)?;
        let l = &model.layers[ip];
        self.sliding = l.swa;
        let ar = self.ar;
        let ctl = msg.map(|_| &model.loops[ip - LOOP_START]);
        let cs_slot = (slot * NCH * 3) as u32;

        // ---- attention inputs: depth mix (+ loop control) -> normalized q/k/v inputs
        let norms: [i32; 3] = if l.swa {
            [l.attn_norm; 3]
        } else {
            [l.q_inp_norm, l.k_inp_norm, l.v_inp_norm]
        };
        let mut st = blocks.to_vec();
        st.push(cur);
        let nq = if l.attn_res_query >= 0 { l.n_attn_q } else { 1 };
        let xin: [u32; 3];
        if let Some(lw) = ctl {
            let (b0, b1) = msg.unwrap();
            // raw mixed inputs u_j -> inp[j]; RMSNorm'd copies -> cat[j][0:E]; messages m_j -> msg[j], normalized -> cat[j][E:2E]
            let mut ja = self.mix_job(&st, l.attn_res_query, nq, &ar.inp[..nq as usize], &[]);
            if l.swa {
                ja.ncopy[0] = [ar.cat[0] as i32, ar.cat[1] as i32, ar.cat[2] as i32];
            } else {
                for j in 0..3 {
                    ja.ncopy[j][0] = ar.cat[j] as i32;
                }
            }
            let mut jm = self.mix_job(&[b0, b1], lw.msg_query as i32, 4, &ar.msg, &[]);
            for j in 0..4 {
                jm.ncopy[j][0] = (ar.cat[j] + E as u32) as i32;
            }
            self.mix(&[ja, jm])?;
            let mut cj = Vec::new();
            for j in 0..3 {
                let u = if l.swa { ar.inp[0] } else { ar.inp[j] };
                cj.push(CtrlJob {
                    u_off: u,
                    m_off: ar.msg[j],
                    d_off: lw.down[j],
                    out_off: ar.ctrlg[j],
                    gain_off: lw.gain[j],
                    forget_off: lw.forget[j],
                    res_out: ar.cin[j],
                    ss_off: ar.ssp[j],
                    norm_w: norms[j],
                    ctr: 8 + j as u32,
                });
            }
            self.ctrl_dec(&cj)?;
            xin = ar.cin;
        } else {
            let nn: Vec<i32> = if l.swa {
                vec![l.attn_norm]
            } else {
                norms.to_vec()
            };
            self.mix(&[self.mix_job(&st, l.attn_res_query, nq, &ar.inp[..nq as usize], &nn)])?;
            xin = if l.swa {
                [ar.inp[0]; 3]
            } else {
                [ar.inp[0], ar.inp[1], ar.inp[2]]
            };
        }
        // ---- fused projections (one dispatch)
        let mut segs = vec![
            Self::seg(&l.wq, xin[0], ar.q),
            Self::seg(&l.wgate, xin[0], ar.gate),
            Self::seg(&l.wrel, xin[0], ar.rel),
            Self::seg(&l.wsink, xin[0], ar.sink),
            Self::seg(&l.wk, xin[1], ar.k),
            Self::seg(&l.wv, xin[2], ar.v),
        ];
        if let (Some(kp), Some(vp)) = (&l.kconvp, &l.vconvp) {
            segs.push(Self::seg(kp, xin[1], ar.kdyn));
            segs.push(Self::seg(vp, xin[2], ar.vdyn));
        }
        self.mv(&segs)?;
        // ---- attention (split-K) with the split combine + output gate fused into the last split per kv group
        let (kb, vb, kcap) = self.cache.slot(slot);
        let tau = if l.swa { 1.0 } else { full_tau(model, pos) };
        Ok(AttnArgs {
            pos: pos as u32,
            cap: kcap,
            k_base: kb,
            v_base: vb,
            cs_off: cs_slot,
            q_off: ar.q,
            k_off: ar.k,
            v_off: ar.v,
            r_off: ar.rel,
            sink_off: ar.sink,
            kdyn_off: if l.swa { -1 } else { ar.kdyn as i32 },
            vdyn_off: if l.swa { -1 } else { ar.vdyn as i32 },
            part_off: ar.part,
            kconv_w: l.k_conv,
            vconv_w: l.v_conv,
            qclip_w: l.q_clip,
            relclip_w: l.rel_clip,
            relbias_w: l.rel_bias,
            tau,
            ctr: 0,
            gate_off: ar.gate,
            out_off: ar.attn_g,
            gstr: kcap * HD as u32,
            istr: HD as u32,
            ..Default::default()
        })
    }

    fn contiguous_attention(&mut self, base: AttnArgs) -> Result<()> {
        let pos = base.pos as usize;
        let ar = self.ar;
        let nkeys = if self.sliding {
            (pos + 1).min(EXT)
        } else {
            pos + 1
        };
        let kps = 32 * nkeys.div_ceil(32 * 8).max(nkeys.div_ceil(32 * MAX_SPLIT));
        let nsplit = nkeys.div_ceil(kps);
        let aa = AttnArgs {
            nkeys: nkeys as u32,
            first_pos: (pos + 1 - nkeys) as u32,
            ring: self.sliding as u32,
            kps: kps as u32,
            nsplit: nsplit as u32,
            pad: 1,
            ..base
        };
        self.go("k_attn", &aa, (nsplit, NKV, 1), 128)?;
        let ca = CombineArgs {
            part_off: ar.part,
            nsplit: nsplit as u32,
            gate_off: ar.gate,
            out_off: ar.attn_g,
        };
        self.go("k_attn_combine", &ca, (NH, 1, 1), 128)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn layer_after_attention(
        &mut self,
        Visit { layer: ip, slot }: Visit,
        cur: usize,
        blocks: &mut Vec<usize>,
        msg: Option<(usize, usize)>,
        va: &mut VecAlloc,
        pinned: &[usize],
    ) -> Result<(usize, MoeArgs)> {
        let model = self.model;
        let l = &model.layers[ip];
        let ar = self.ar;
        let cs_slot = (slot * NCH * 3) as u32;
        let ctl = msg.map(|_| &model.loops[ip - LOOP_START]);
        // ---- output projection + post-conv (+ residual unless this layer starts a new block)
        let block_start = ip % BLOCK == 0;
        let mut live: Vec<usize> = blocks.clone();
        live.push(cur);
        live.extend_from_slice(pinned);
        let mid = va.alloc(&live);
        let mut so = Self::seg(&l.wo, ar.attn_g, Arena::vec(mid));
        so.epi = 1;
        so.res_off = if block_start {
            -1
        } else {
            Arena::vec(cur) as i32
        };
        so.cs_off = cs_slot + (2 * NKV * HD * 3) as u32;
        so.convw_off = l.attn_post_conv;
        self.mv(&[so])?;
        if block_start {
            blocks.push(cur);
        }
        // ---- FFN input: depth mix (+ control) -> normalized
        let mut st = blocks.clone();
        st.push(mid);
        let x_off = if let Some(lw) = ctl {
            let mut jf = self.mix_job(&st, l.ffn_res_query as i32, 1, &[ar.fin], &[]);
            jf.ncopy[0][0] = ar.cat[3] as i32;
            self.mix(&[jf])?;
            self.ctrl_dec(&[CtrlJob {
                u_off: ar.fin,
                m_off: ar.msg[3],
                d_off: lw.down[3],
                out_off: ar.ctrlg[3],
                gain_off: lw.gain[3],
                forget_off: lw.forget[3],
                res_out: ar.finc,
                ss_off: ar.ssp[3],
                norm_w: l.ffn_norm as i32,
                ctr: 11,
            }])?;
            ar.finc
        } else {
            self.mix(&[self.mix_job(
                &st,
                l.ffn_res_query as i32,
                1,
                &[ar.fin],
                &[l.ffn_norm as i32],
            )])?;
            ar.fin
        };
        // Route in a separate dispatch; HIP does not inherit Metal's last-TG visibility trick.
        let sel = ar.sel_log + ((self.visit - 1) * 16) as u32;
        self.mv(&[Self::seg_pb(
            l.router,
            NEXP as u32,
            E as u32,
            x_off,
            ar.rlog,
        )])?;
        let mut live: Vec<usize> = blocks.clone();
        live.push(mid);
        live.extend_from_slice(pinned);
        let out = va.alloc(&live);
        let topk_args = MoeArgs {
            logits_off: ar.rlog,
            bias_off: l.exp_bias,
            sel_off: sel,
            wscale: model.wscale,
            ..Default::default()
        };
        self.go("k_topk", &topk_args, (1, 1, 1), 32)?;
        let route = self.act_range().start + sel as usize;
        self.device
            .stage_experts(model, ip, route, self.reuse_experts)?;
        let mut ma = MoeArgs {
            logits_off: ar.rlog,
            bias_off: l.exp_bias,
            sel_off: sel,
            x_off,
            norm_off: -1,
            ss_off: -1,
            ss_n: 0,
            eps: model.eps,
            act_off: ar.act,
            wscale: model.wscale,
            beta: model.situ_beta,
            lbeta: model.situ_lbeta,
            out_off: Arena::vec(out),
            res_off: Arena::vec(mid) as i32,
            cs_off: cs_slot + ((2 * NKV * HD + E) * 3) as u32,
            convw_off: l.ffn_post_conv,
            ..Default::default()
        };
        if let Some(experts) = l.experts.q4() {
            ma.gu_lo = experts.gu.off as u32;
            ma.gu_hi = (experts.gu.off >> 32) as u32;
            ma.gu_expert_bytes = experts.gu.expert_bytes as u32;
            ma.gu_row_bytes = experts.gu.row_bytes;
            ma.dn_lo = experts.dn.off as u32;
            ma.dn_hi = (experts.dn.off >> 32) as u32;
            ma.dn_expert_bytes = experts.dn.expert_bytes as u32;
            ma.dn_row_bytes = experts.dn.row_bytes;
            ma.dn_type = experts.dn.ty;
        }
        Ok((out, ma))
    }

    fn experts(&mut self, moe: &MoeArgs) -> Result<()> {
        #[cfg(feature = "rocm-iq3")]
        if self.model.is_iq3() {
            return self.iq3_experts(std::slice::from_ref(moe));
        }
        self.go("k_moe_gu", moe, (FF / 4, TOPK, 1), 128)?;
        self.go("k_moe_down", moe, (E / 4, 1, 1), 64)
    }

    fn grouped_experts(&mut self, routed: &[MoeArgs]) -> Result<()> {
        #[cfg(feature = "rocm-iq3")]
        if self.model.is_iq3() {
            return self.iq3_experts(routed);
        }
        let count = routed.len();
        let stride = self.ar.total;
        let mut args = MoeBatchArgs {
            moe: routed[0],
            arena_base: (count as u32 - 1) * stride,
            arena_stride: stride,
            token_count: count as u32,
            // The attention combine was the last reader of this token-local scratch.
            sum_off: self.ar.part,
        };
        let arenas = 0..count * stride as usize;
        self.go_in(
            "k_moe_gu_batch",
            &args,
            (FF / 4, TOPK, count),
            128,
            arenas.clone(),
        )?;
        self.go_in("k_moe_down_batch", &args, (E / 4, 1, count), 64, arenas)?;

        // Only the post-convolution touches the shared FFN history; advance it in token order.
        args.arena_base = 0;
        args.token_count = 1;
        for (i, &moe) in routed.iter().enumerate() {
            self.arena_index = count - 1 - i;
            args.moe = moe;
            self.go("k_moe_post_batch", &args, (E / 128, 1, 1), 128)?;
        }
        Ok(())
    }

    #[cfg(feature = "rocm-iq3")]
    fn iq3_experts(&mut self, routed: &[MoeArgs]) -> Result<()> {
        let RuntimeExperts::Iq3(experts) = &self.model.layers[self.weight].experts else {
            unreachable!("IQ3 dispatch requires IQ3 operands")
        };
        let count = routed.len();
        let stride = self.ar.total as usize;
        let oldest = (count - 1) * stride;
        let first = routed[0];
        // The last token is arena zero. All arenas use the same visit's vector layout.
        debug_assert!(routed
            .iter()
            .all(|m| m.x_off == first.x_off && m.sel_off == first.sel_off));
        self.device.iq3_experts(
            self.model,
            self.weight,
            experts,
            ExpertRows {
                x: oldest + first.x_off as usize,
                routes: oldest + first.sel_off as usize,
                y: oldest + self.ar.part as usize,
                stride: -(stride as i32),
                tokens: count,
            },
        )?;
        let mut args = MoeBatchArgs {
            moe: first,
            arena_base: 0,
            arena_stride: self.ar.total,
            token_count: 1,
            sum_off: self.ar.part,
        };
        for (index, &moe) in routed.iter().enumerate() {
            self.arena_index = count - 1 - index;
            args.moe = moe;
            self.go("k_moe_post_batch", &args, (E / 128, 1, 1), 128)?;
        }
        Ok(())
    }
}

fn full_tau(model: &RuntimeModel, pos: usize) -> f32 {
    1.0 + model.log_alpha * (((pos + 1) as f32 / model.log_floor).max(1.0)).ln()
}
