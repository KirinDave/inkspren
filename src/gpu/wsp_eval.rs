#[cfg(all(test, feature = "serve", feature = "iq3"))]
mod tests {
    use crate::cli_runtime::InferenceSession;
    use crate::gpu::model::{FF, NH, N_PHYS as NL, TOPK};
    use crate::gpu::wsp_sparse::{host_sparse_amp, WspConfig, WspState};
    use crate::gpu::wsp_tables::{AXIS_U, CHANNELS, COEFFS, EXPERTS, ORTH_V, TAU_ALL, WSP_WIDTH};
    use crate::gpu::{cache, fresh_session, reload, Engine, Profile, SessionKind};
    use crate::guidance::Guidance;
    use crate::sampler::Sampler;
    use crate::{Result, Tokenizer};
    use serde_json::{json, Value};
    use std::fs::{self, OpenOptions};
    use std::io::{Write, stdout};
    use std::time::Instant;

    fn split_thought_and_visible(
        tk: &Tokenizer,
        ids: &[u32],
        times_s: &[f64],
    ) -> (usize, usize, String, String, Vec<(f64, usize)>) {
        let mut thinking = false;
        let mut in_text = false;
        let mut hidden = 0usize;
        let mut hidden_before_visible = 0usize;
        let mut seen_visible = false;
        let mut thought_bytes = Vec::new();
        let mut visible_bytes = Vec::new();
        let mut events = Vec::new();

        for (&id, &t_s) in ids.iter().zip(times_s.iter()) {
            if tk.is_special(id) {
                let decoded = tk.decode_bytes(id);
                let s = String::from_utf8_lossy(&decoded);
                match s.as_ref() {
                    "<|content_thinking|>" => {
                        thinking = true;
                        in_text = false;
                    }
                    "<|content_text|>" => {
                        thinking = false;
                        in_text = true;
                    }
                    "<|end_message|>" => {
                        thinking = false;
                        in_text = false;
                    }
                    _ => {}
                }
                continue;
            }
            let bytes = tk.decode_bytes(id);
            if thinking {
                hidden += 1;
                if !seen_visible {
                    hidden_before_visible += 1;
                }
                thought_bytes.extend_from_slice(&bytes);
            } else if in_text || !seen_visible {
                if !bytes.is_empty() {
                    seen_visible = true;
                    visible_bytes.extend_from_slice(&bytes);
                    events.push((t_s, visible_bytes.len()));
                }
            }
        }
        let thought = String::from_utf8_lossy(&thought_bytes).into_owned();
        let visible = String::from_utf8_lossy(&visible_bytes).into_owned();
        (hidden, hidden_before_visible, thought, visible, events)
    }

    fn preview_chars(s: &str, head: usize, tail: usize) -> (String, String) {
        let chars: Vec<char> = s.chars().collect();
        let h: String = chars.iter().take(head).collect();
        let t: String = if chars.len() > tail {
            chars[chars.len() - tail..].iter().collect()
        } else {
            s.to_string()
        };
        (h, t)
    }

    #[test]
    #[ignore = "requires GPU device"]
    fn dormancy_and_kernel_oracle() -> Result<()> {
        let ordinal = crate::gpu::driver::device_ordinal()?;
        let ctx = crate::gpu::driver::new_context(ordinal)?;
        let _ = crate::gpu::driver::validate_device(&ctx)?;
        let stream = ctx.new_stream()?;
        let mut wsp = WspState::new(&stream, WspConfig::Off)?;

        // Synthetic 5-token batch with reverse-chronological negative arena stride and `first = 1`, `post_rows = 4`
        let tokens = 5usize;
        let first = 1usize;
        let post_rows = 4usize;
        let stride_words = 4096usize;
        let stride = -(stride_words as i32);
        let oldest = (tokens - 1) * stride_words;
        let routes_off = (oldest + 64) as u32;
        let y_off = (oldest + 512) as u32;

        let mut host_arena = vec![0.0f32; tokens * stride_words];
        let mut host_act = vec![0.0f32; tokens * TOPK * FF];

        for t in 0..tokens {
            let row_base = (tokens - 1 - t) * stride_words;
            let e0 = EXPERTS[1][0];
            let c0 = CHANNELS[1][0] as usize;
            let mut used = [false; 128];
            let next_unused = |used: &mut [bool; 128]| -> u32 {
                for e in 0..128 {
                    if !used[e] && !EXPERTS[1].contains(&(e as u32)) {
                        used[e] = true;
                        return e as u32;
                    }
                }
                for e in 0..128 {
                    if !used[e] {
                        used[e] = true;
                        return e as u32;
                    }
                }
                unreachable!()
            };
            for k in 0..TOPK {
                let exp_id = if t >= 2 && k == 0 {
                    used[e0 as usize] = true;
                    e0
                } else {
                    next_unused(&mut used)
                };
                host_arena[row_base + 64 + k] = exp_id as f32;
                host_arena[row_base + 64 + TOPK + k] = 0.25;
            }
            for c in 0..WSP_WIDTH {
                host_arena[row_base + 512 + c] = ((t * 17 + c) as f32) * 0.001 - 0.5;
            }
            for k in 0..TOPK {
                for c in 0..FF {
                    host_act[(t * TOPK + k) * FF + c] = 0.0;
                }
                if t >= 3 && k == 0 {
                    host_act[(t * TOPK + k) * FF + c0] = 60.0 / COEFFS[1][0];
                } else if t == 2 && k == 0 {
                    host_act[(t * TOPK + k) * FF + c0] = 1.0 / COEFFS[1][0];
                }
            }
        }

        for (spec, layer, slot) in [
            ("static:6.0", 16usize, 16usize),
            ("rect_all:6.0", 17usize, 47usize),
            ("orth_rect_p3:6.0", 17usize, 47usize),
        ] {
            let cfg = WspConfig::parse(spec)?;
            wsp.set_config(&stream, cfg.clone())?;
            wsp.reset_stats(&stream)?;
            let vp = cfg.visit_params(layer, slot, true).unwrap();
            let mut d_arena = stream.clone_htod(&host_arena)?;
            let d_act = stream.clone_htod(&host_act)?;

            unsafe {
                wsp.apply(
                    &stream,
                    &mut d_arena,
                    &d_act,
                    first as u32,
                    post_rows as u32,
                    routes_off,
                    y_off,
                    stride,
                    vp,
                )?;
            }
            let got = stream.clone_dtoh(&d_arena)?;
            let stats = wsp.read_stats(&stream)?;
            stream.synchronize()?;

            let mut expected = host_arena.clone();
            let dir = if vp.orth {
                &ORTH_V[vp.layer_idx]
            } else {
                &AXIS_U[vp.layer_idx]
            };
            let mut exp_triggers = 0u32;
            for i in 0..post_rows {
                let t = first + i;
                let row_base = (tokens - 1 - t) * stride_words;
                let mut r_ids = [0.0f32; TOPK];
                let mut r_w = [0.0f32; TOPK];
                r_ids.copy_from_slice(&host_arena[row_base + 64..row_base + 64 + TOPK]);
                r_w.copy_from_slice(&host_arena[row_base + 64 + TOPK..row_base + 64 + 2 * TOPK]);
                let act_slice = &host_act[t * TOPK * FF..(t + 1) * TOPK * FF];
                let (_s_t, amp) = host_sparse_amp(
                    vp.layer_idx,
                    &r_ids,
                    &r_w,
                    act_slice,
                    vp.rectified,
                    vp.alpha,
                    vp.tau,
                );
                if amp == 0.0 {
                    // Must be bit-for-bit untouched!
                    for col in 0..WSP_WIDTH {
                        assert_eq!(
                            got[row_base + 512 + col].to_bits(),
                            expected[row_base + 512 + col].to_bits(),
                            "non-zero mutation when amp == 0 at spec={spec} i={i} col={col}"
                        );
                    }
                } else {
                    exp_triggers += 1;
                    for col in 0..WSP_WIDTH {
                        expected[row_base + 512 + col] -= amp * dir[col];
                        let diff =
                            (got[row_base + 512 + col] - expected[row_base + 512 + col]).abs();
                        assert!(
                            diff < 1e-5,
                            "mismatch spec={spec} i={i} col={col}: got={} exp={} diff={diff}",
                            got[row_base + 512 + col],
                            expected[row_base + 512 + col]
                        );
                    }
                }
            }
            assert_eq!(stats.calls[vp.layer_idx], post_rows as u32);
            assert_eq!(stats.triggers[vp.layer_idx], exp_triggers);
            if spec == "rect_all:6.0" {
                assert!(TAU_ALL[1] > 1.0);
                // Token 1 and token 2 must be dormant (0 triggers), while at least one of 3/4 triggers!
                assert!(exp_triggers >= 1 && exp_triggers <= 2, "exp_triggers={exp_triggers}");
            }
        }

        // Optional end-to-end model dormancy check when INK_TEST_IQ3_MODEL is provided
        if let Ok(model_path) = std::env::var("INK_TEST_IQ3_MODEL") {
            let mut engine = Engine::load_encoded(
                &model_path,
                512,
                ordinal,
                SessionKind::Command,
                Guidance::Hidden,
                Profile::Fast,
                reload::Placement::Untracked,
                cache::Encoding::Fp16,
            )?;
            let tk = Tokenizer::load(&engine.model.g);
            let prompt = "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>Compute 2 + 3.<|end_message|>";
            let p_ids = tk.encode(prompt, true);

            let mut run_spec = |spec: &str| -> Result<(Vec<u32>, Vec<f32>)> {
                engine.device.set_wsp_config(WspConfig::parse(spec)?)?;
                let mut s = fresh_session(&mut engine, tk.eos);
                s.reset()?;
                s.prepare(p_ids.len())?;
                let first_tok = s.prefill(&p_ids)?;
                let mut out_ids = Vec::new();
                let mut sampler = Sampler::new(0.0, 1, 1.0, s.softcap(), 0);
                s.generate(first_tok, 6, &mut sampler, |tok| {
                    out_ids.push(tok);
                    true
                })?;
                let logits = s.engine.logits()?;
                Ok((out_ids, logits))
            };

            let (ids_off, logits_off) = run_spec("off")?;
            let (ids_zero, logits_zero) = run_spec("static:0.0")?;
            let (ids_hi_tau, logits_hi_tau) = run_spec("rect_p3:6.0:tau=999.0,999.0")?;
            let (ids_head_one, logits_head_one) = run_spec("heads_static:1.0:12.0,15.3")?;
            let (ids_head_trig_hi, logits_head_trig_hi) =
                run_spec("heads_trig:0.0:0.8:999.0:12.0,15.3:tau=999.0")?;
            assert_eq!(ids_off, ids_zero, "static:0.0 token mismatch vs off");
            assert_eq!(ids_off, ids_hi_tau, "high-tau rect_p3 token mismatch vs off");
            assert_eq!(ids_off, ids_head_one, "heads_static:1.0 token mismatch vs off");
            assert_eq!(
                ids_off, ids_head_trig_hi,
                "high-thresh heads_trig token mismatch vs off"
            );
            let max_diff = |a: &[f32], b: &[f32]| -> f32 {
                a.iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max)
            };
            let max_diff_zero = max_diff(&logits_off, &logits_zero);
            let max_diff_tau = max_diff(&logits_off, &logits_hi_tau);
            let max_diff_head_one = max_diff(&logits_off, &logits_head_one);
            let max_diff_head_trig = max_diff(&logits_off, &logits_head_trig_hi);
            eprintln!(
                "[wsp_eval] end-to-end dormancy verified: ids={ids_off:?}, diffs=(static0={max_diff_zero:.3e}, tau999={max_diff_tau:.3e}, heads1={max_diff_head_one:.3e}, htrig999={max_diff_head_trig:.3e})"
            );
            assert!(
                max_diff_zero < 1e-4
                    && max_diff_tau < 1e-4
                    && max_diff_head_one < 1e-4
                    && max_diff_head_trig < 1e-4
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires GPU device and INK_WSP_MODEL / INK_WSP_JOBS"]
    fn run_panel() -> Result<()> {
        let model_path = std::env::var("INK_WSP_MODEL")
            .or_else(|_| std::env::var("INK_TEST_IQ3_MODEL"))?;
        let jobs_path = std::env::var("INK_WSP_JOBS")?;
        let out_path = std::env::var("INK_WSP_OUT").ok();
        let guidance = match std::env::var("INK_WSP_GUIDANCE").as_deref() {
            Ok("off") => Guidance::Off,
            _ => Guidance::Hidden,
        };
        let ctx_cap: usize = std::env::var("INK_WSP_CTX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16384);

        let jobs: Vec<Value> = serde_json::from_str(&fs::read_to_string(&jobs_path)?)?;
        let ordinal = crate::gpu::driver::device_ordinal()?;
        let kv_mode = std::env::var("INK_WSP_KV").unwrap_or_default();
        #[cfg(not(feature = "rocm"))]
        if matches!(kv_mode.as_str(), "kv4_full" | "kv4_sparse") {
            return Err("INK_WSP_KV packed KV4 modes require ROCm".into());
        }
        let kv_encoding = match kv_mode.as_str() {
            "kv8" => cache::Encoding::Kv8,
            _ => cache::Encoding::Fp16,
        };
        let mut engine = Engine::load_encoded(
            &model_path,
            ctx_cap,
            ordinal,
            SessionKind::Command,
            guidance,
            Profile::Fast,
            reload::Placement::Untracked,
            kv_encoding,
        )?;
        #[cfg(feature = "rocm")]
        match kv_mode.as_str() {
            "kv4_full" => engine.pager_policy.kv4 = Some(crate::gpu::Kv4Selection::Full),
            "kv4_sparse" => engine.pager_policy.kv4 = Some(crate::gpu::Kv4Selection::Sparse),
            _ => {}
        }
        let tk = Tokenizer::load(&engine.model.g);
        let eos = tk.eos;

        let mut out_file = match &out_path {
            Some(p) => Some(
                OpenOptions::new()
                    .create(true)
                    .write(true)
                    .truncate(true)
                    .open(p)?,
            ),
            None => None,
        };

        eprintln!(
            "[wsp_eval] running {} jobs on model={} ctx={ctx_cap} guidance={guidance:?}",
            jobs.len(),
            model_path
        );

        for (idx, job) in jobs.iter().enumerate() {
            let id = job["id"].as_str().ok_or("missing job id")?;
            let spec = job["wsp"].as_str().unwrap_or("off");
            let packed = job["packed"].as_str().ok_or("missing job packed prompt")?;
            let temp = job["temp"].as_f64().unwrap_or(0.0) as f32;
            let top_p = job["top_p"].as_f64().unwrap_or(0.95) as f32;
            let top_k = job["top_k"].as_u64().unwrap_or(64) as usize;
            let seed = job["seed"].as_u64().unwrap_or(0);
            let save_ids = job["save_ids"].as_bool().unwrap_or(false);

            engine.device.set_wsp_config(WspConfig::parse(spec)?)?;
            engine.device.reset_wsp_stats()?;

            let prompt_ids = tk.encode(packed, true);
            if prompt_ids.len() >= ctx_cap {
                return Err(format!("prompt length {} >= ctx {ctx_cap}", prompt_ids.len()).into());
            }
            let default_max = ctx_cap - prompt_ids.len();
            let max_new = job["max_tokens"]
                .as_u64()
                .map_or(default_max, |m| (m as usize).min(default_max));

            let mut session = fresh_session(&mut engine, eos);
            session.reset()?;
            session.prepare(prompt_ids.len())?;

            let wall_start = Instant::now();
            let first = session.prefill(&prompt_ids)?;
            let prefill_s = wall_start.elapsed().as_secs_f64();

            let mut sampler = Sampler::new(temp, top_k, top_p, session.softcap(), seed);
            let mut output_ids = Vec::with_capacity(max_new.min(4096));
            let mut token_times = Vec::with_capacity(max_new.min(4096));

            let dec_start = Instant::now();
            session.generate(first, max_new, &mut sampler, |tok| {
                output_ids.push(tok);
                token_times.push(wall_start.elapsed().as_secs_f64());
                true
            })?;
            let decode_s = dec_start.elapsed().as_secs_f64();
            let wall_s = wall_start.elapsed().as_secs_f64();

            let hit_eos = session.pending == Some(eos);
            if hit_eos {
                output_ids.push(eos);
                token_times.push(wall_s);
            }
            let final_pos = session.position();
            let wsp_stats = session.engine.device.read_wsp_stats()?;
            session.engine.device.stream.synchronize()?;

            let stop = if hit_eos {
                "eos"
            } else if prompt_ids.len() + output_ids.len() >= ctx_cap {
                "context"
            } else {
                "max_tokens"
            };

            let (hidden, hidden_before_visible, thought, visible, events) =
                split_thought_and_visible(&tk, &output_ids, &token_times);
            let (thought_head, thought_tail) = preview_chars(&thought, 320, 640);

            let mut row = json!({
                "index": idx,
                "id": id,
                "wsp": spec,
                "temp": temp,
                "top_p": top_p,
                "top_k": top_k,
                "seed": seed,
                "context": ctx_cap,
                "position": final_pos,
                "stop": stop,
                "prompt_ids_len": prompt_ids.len(),
                "sampled_ids": output_ids.len(),
                "hidden_ids": hidden,
                "hidden_before_visible": hidden_before_visible,
                "prefill_s": prefill_s,
                "decode_s": decode_s,
                "wall_s": wall_s,
                "decode_tps": if decode_s > 0.0 { (output_ids.len().saturating_sub(1)) as f64 / decode_s } else { 0.0 },
                "wsp_calls": wsp_stats.calls,
                "wsp_triggers": wsp_stats.triggers,
                "wsp_amp_abs_sum": wsp_stats.amp_abs_sum,
                "wsp_attn_triggers": wsp_stats.attn_triggers,
                "wsp_ema_final": wsp_stats.ema_final,
                "visible": visible,
                "events": events,
                "thought_head": thought_head,
                "thought_tail": thought_tail,
            });
            if save_ids {
                row["prompt_ids"] = json!(prompt_ids);
                row["output_ids"] = json!(output_ids);
            }
            let line = serde_json::to_string(&row)?;
            println!("WSP_ROW: {line}");
            stdout().flush()?;
            if let Some(f) = out_file.as_mut() {
                writeln!(f, "{line}")?;
                f.flush()?;
            }
            eprintln!(
                "[wsp_eval] [{}/{}] id={id} wsp={spec} stop={stop} tok={} hidden={hidden} wall={wall_s:.2}s trig={:?} attn_trig={} ema={:.2}",
                idx + 1,
                jobs.len(),
                output_ids.len(),
                wsp_stats.triggers,
                wsp_stats.attn_triggers,
                wsp_stats.ema_final
            );
        }
        Ok(())
    }

    fn logit_margin(logits: &[f32], target_id: usize) -> (f32, f32, usize) {
        let target = logits[target_id];
        let mut best_id = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        let mut best_other = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_id = i;
            }
            if i != target_id && v > best_other {
                best_other = v;
            }
        }
        (target, target - best_other, best_id)
    }

    #[test]
    #[ignore = "requires GPU device and INK_WSP_MODEL / INK_WSP_SCAN"]
    fn scan_attn_heads() -> Result<()> {
        let model_path = std::env::var("INK_WSP_MODEL")
            .or_else(|_| std::env::var("INK_TEST_IQ3_MODEL"))?;
        let scan_path = std::env::var("INK_WSP_SCAN")?;
        let out_path = std::env::var("INK_WSP_OUT").ok();
        let ctx_cap: usize = std::env::var("INK_WSP_CTX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4096);

        let ckpts: Vec<Value> = serde_json::from_str(&fs::read_to_string(&scan_path)?)?;
        let ordinal = crate::gpu::driver::device_ordinal()?;
        let mut engine = Engine::load_encoded(
            &model_path,
            ctx_cap,
            ordinal,
            SessionKind::Command,
            Guidance::Hidden,
            Profile::Fast,
            reload::Placement::Untracked,
            cache::Encoding::Fp16,
        )?;
        let tk = Tokenizer::load(&engine.model.g);
        let eos = tk.eos;

        let mut out_file = match &out_path {
            Some(p) => Some(
                OpenOptions::new()
                    .create(true)
                    .write(true)
                    .truncate(true)
                    .open(p)?,
            ),
            None => None,
        };

        eprintln!(
            "[wsp_scan] scanning {}x{}={} heads across {} checkpoints on model={}",
            NL,
            NH,
            NL * NH,
            ckpts.len(),
            model_path
        );

        for (ci, ckpt) in ckpts.iter().enumerate() {
            let id = ckpt["id"].as_str().ok_or("missing ckpt id")?;
            let kind = ckpt["kind"].as_str().unwrap_or("loop");
            let prefix_ids: Vec<u32> = if let Some(arr) = ckpt.get("prefix_ids").and_then(|v| v.as_array()) {
                arr.iter()
                    .map(|x| x.as_u64().ok_or("bad prefix_id").map(|u| u as u32))
                    .collect::<std::result::Result<Vec<_>, _>>()?
            } else {
                let text = ckpt["prefix"].as_str().ok_or("missing ckpt prefix or prefix_ids")?;
                tk.encode(text, true)
            };
            if prefix_ids.len() < 2 || prefix_ids.len() + 2 >= ctx_cap {
                return Err(format!("ckpt {id} invalid prefix len {}", prefix_ids.len()).into());
            }
            let last_tok = *prefix_ids.last().unwrap();

            engine.device.set_wsp_config(WspConfig::Off)?;
            let mut s = fresh_session(&mut engine, eos);
            s.reset()?;
            s.prepare(prefix_ids.len() + 2)?;
            let _ = s.prefill(&prefix_ids[..prefix_ids.len() - 1])?;
            let saved_pos = s.pos;
            let checkpoint = s.engine.device.capture_prefix_state(&s.engine.cache, saved_pos)?;

            let mut eval_step = |cfg: WspConfig| -> Result<Vec<f32>> {
                s.engine.device.restore_prefix_state(&s.engine.cache, &checkpoint)?;
                s.pos = saved_pos;
                s.pending = None;
                s.engine.device.set_wsp_config(cfg)?;
                s.engine.device.reset_wsp_stats()?;
                let mut sampler = Sampler::new(0.0, 1, 1.0, s.softcap(), 0);
                s.generate(last_tok, 2, &mut sampler, |_| true)?;
                s.engine.logits()
            };

            let base_logits = eval_step(WspConfig::Off)?;
            let base_top1 = base_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap();
            let target_id = ckpt
                .get("target_id")
                .and_then(|v| v.as_u64())
                .map(|u| u as usize)
                .unwrap_or(base_top1);
            let (base_logit, base_margin, _) = logit_margin(&base_logits, target_id);
            let target_str = String::from_utf8_lossy(&tk.decode_bytes(target_id as u32)).into_owned();

            let t0 = Instant::now();
            let mut delta_margins = Vec::with_capacity(NL * NH);
            let mut delta_logits = Vec::with_capacity(NL * NH);
            let mut flips = Vec::new();
            let mut ranked: Vec<(f32, usize, usize)> = Vec::with_capacity(NL * NH);

            for layer in 0..NL {
                for head in 0..NH {
                    let cfg = WspConfig::parse(&format!("head_ablate:{layer}:{head}"))?;
                    let logits = eval_step(cfg)?;
                    let (t_logit, margin, top1) = logit_margin(&logits, target_id);
                    let dm = margin - base_margin;
                    let dl = t_logit - base_logit;
                    delta_margins.push(dm);
                    delta_logits.push(dl);
                    if top1 != target_id {
                        flips.push(json!({
                            "layer": layer,
                            "head": head,
                            "new_top1": top1,
                            "new_text": String::from_utf8_lossy(&tk.decode_bytes(top1 as u32)),
                            "delta_margin": dm,
                        }));
                    }
                    ranked.push((dm, layer, head));
                }
            }

            let wall_s = t0.elapsed().as_secs_f64();
            ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
            let top10: Vec<String> = ranked
                .iter()
                .take(10)
                .map(|(dm, l, h)| format!("{l}.{h}({dm:+.2})"))
                .collect();
            eprintln!(
                "[wsp_scan] [{}/{}] id={id} kind={kind} len={} target={target_id}({target_str:?}) base_margin={base_margin:.2} flips={} wall={wall_s:.1}s top10=[{}]",
                ci + 1,
                ckpts.len(),
                prefix_ids.len(),
                flips.len(),
                top10.join(", ")
            );

            let row = json!({
                "id": id,
                "kind": kind,
                "prefix_len": prefix_ids.len(),
                "target_id": target_id,
                "target_text": target_str,
                "base_top1": base_top1,
                "base_logit": base_logit,
                "base_margin": base_margin,
                "wall_s": wall_s,
                "flips": flips,
                "delta_margins": delta_margins,
                "delta_logits": delta_logits,
            });
            let line = serde_json::to_string(&row)?;
            println!("HEAD_SCAN_CKPT: {line}");
            stdout().flush()?;
            if let Some(f) = out_file.as_mut() {
                writeln!(f, "{line}")?;
                f.flush()?;
            }
        }
        Ok(())
    }
}
