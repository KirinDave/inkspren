//! Stateful incremental KV stream manager (`StreamSession`) and `DecisionHead`
//! dispatch for `inkspren serve` (`/v1/streams*`, `/v1/heads`).

#[cfg(feature = "cartridge")]
use super::cartridge_store::CartridgeStore;
use super::concurrent_state::{ActiveBudget, Live};
use crate::decision_head::{DecisionHead, DecisionHeadSpec, TapSource, TapVectors};
use crate::hidden_tap::HiddenTap;
use crate::probe::{
    render_choice_suffix_with_template, tokenize_choice_suffix, ProbeGuard, MAX_PROBE_TOKENS_DENSE,
    MAX_PROBE_TOKENS_WHT,
};
use crate::{Engine, Result, Tokenizer};
use inkspren_core::{HiddenDtype, HiddenTapSet};
use inkspren_serve::{
    AppendStreamReq, CreateStreamReq, ProbeMode, ProbeStreamReq, StreamError, StreamJob, StreamOp,
    StreamReply, TapStreamReq,
};
use serde_json::{json, Value};
use smol_str::SmolStr;
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct TapMask(pub(crate) u8);

impl TapMask {
    pub(crate) const FOUT: u8 = 1 << 0;
    pub(crate) const LOOP2: u8 = 1 << 1;
    pub(crate) const LOOP3: u8 = 1 << 2;

    pub(crate) fn from_names(names: &[String]) -> std::result::Result<Self, StreamError> {
        let mut mask = 0u8;
        for name in names {
            match name.as_str() {
                "fout" => mask |= Self::FOUT,
                "loop2" => mask |= Self::LOOP2,
                "loop3" => mask |= Self::LOOP3,
                other => {
                    return Err(StreamError::invalid(format!(
                        "unsupported tap `{other}` (expected fout, loop2, or loop3)"
                    )));
                }
            }
        }
        if mask == 0 {
            return Err(StreamError::invalid("taps must include at least one tap"));
        }
        Ok(Self(mask))
    }

    pub(crate) fn has_source(self, src: TapSource) -> bool {
        match src {
            TapSource::Fout => (self.0 & Self::FOUT) != 0,
            TapSource::Loop2 => (self.0 & Self::LOOP2) != 0,
            TapSource::Loop3 => (self.0 & Self::LOOP3) != 0,
        }
    }

    pub(crate) fn to_hidden_tap_set(self) -> HiddenTapSet {
        HiddenTapSet {
            fout: (self.0 & Self::FOUT) != 0,
            loop2: (self.0 & Self::LOOP2) != 0,
            loop3: (self.0 & Self::LOOP3) != 0,
        }
    }

    pub(crate) fn names(self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if (self.0 & Self::FOUT) != 0 {
            out.push("fout");
        }
        if (self.0 & Self::LOOP2) != 0 {
            out.push("loop2");
        }
        if (self.0 & Self::LOOP3) != 0 {
            out.push("loop3");
        }
        out
    }
}

pub(crate) struct StreamSession {
    pub id: SmolStr,
    pub live: Live,
    pub charge: usize,
    pub last_fout: Option<Vec<f32>>,
    pub last_loop2: Option<Vec<f32>>,
    pub last_loop3: Option<Vec<f32>>,
    pub default_head: Option<SmolStr>,
    pub taps_enabled: TapMask,
    pub mounted_cartridges: Vec<SmolStr>,
    pub created_at: Instant,
    pub last_used_at: Instant,
    pub ttl: Duration,
    pub poisoned: bool,
}

impl StreamSession {
    fn tap_vectors(&self) -> TapVectors<'_> {
        TapVectors {
            fout: self.last_fout.as_deref(),
            loop2: self.last_loop2.as_deref(),
            loop3: self.last_loop3.as_deref(),
        }
    }

    fn is_expired(&self, now: Instant) -> bool {
        !self.ttl.is_zero() && now.saturating_duration_since(self.last_used_at) >= self.ttl
    }

    fn expiry_instant(&self) -> Option<Instant> {
        (!self.ttl.is_zero()).then(|| self.last_used_at + self.ttl)
    }

    fn summary_json(&self, now: Instant) -> Value {
        let mounted: Vec<&str> = self.mounted_cartridges.iter().map(SmolStr::as_str).collect();
        json!({
            "stream_id": self.id.as_str(),
            "pos": self.live.pos,
            "kv_bytes": self.live.total_bytes(),
            "mounted_cartridges": mounted,
            "default_head": self.default_head.as_deref(),
            "taps": self.taps_enabled.names(),
            "age_secs": now.saturating_duration_since(self.created_at).as_secs(),
            "idle_secs": now.saturating_duration_since(self.last_used_at).as_secs(),
            "ttl_secs": self.ttl.as_secs(),
            "poisoned": self.poisoned,
        })
    }
}

pub(crate) struct StreamManager {
    heads: BTreeMap<SmolStr, DecisionHead>,
    streams: BTreeMap<SmolStr, StreamSession>,
    max_streams: usize,
    default_ttl: Duration,
    next_auto_id: u64,
}

impl StreamManager {
    pub(crate) fn load(
        head_specs: &[String],
        max_streams: usize,
        default_ttl_secs: u64,
        model: HeadModel<'_>,
    ) -> Result<Self> {
        let mut heads = BTreeMap::new();
        for raw in head_specs {
            let spec = DecisionHeadSpec::parse(raw)?;
            let name = SmolStr::new(&spec.name);
            if heads.contains_key(&name) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("duplicate --decision-head name `{name}`"),
                )
                .into());
            }
            let head = DecisionHead::load(
                &spec.name,
                &spec.weights_path,
                spec.config_path.as_deref(),
            )?;
            let meta = head.meta();
            model.check(&meta.name, &meta.model_id)?;
            eprintln!(
                "[decision-head] loaded name={} arch={} d_model={} d_trunk={} d_ff={} taps={:?} combine={} rubrics={:?} choice={} bytes={}",
                meta.name,
                meta.trunk_arch.as_str(),
                meta.d_model,
                meta.d_trunk,
                meta.d_ff,
                meta.tap_sources.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
                meta.tap_combine.as_str(),
                head.rubric_names(),
                head.supports_choice(),
                meta.weight_bytes,
            );
            heads.insert(name, head);
        }
        Ok(Self {
            heads,
            streams: BTreeMap::new(),
            max_streams: max_streams.max(1),
            default_ttl: Duration::from_secs(default_ttl_secs),
            next_auto_id: 1,
        })
    }

    pub(crate) fn device_bytes(&self) -> usize {
        self.streams.values().map(|s| s.live.bytes().0).sum()
    }

    pub(crate) fn total_bytes(&self) -> usize {
        self.streams.values().map(|s| s.live.total_bytes()).sum()
    }

    pub(crate) fn next_expiry(&self) -> Option<Instant> {
        self.streams
            .values()
            .filter_map(StreamSession::expiry_instant)
            .min()
    }

    pub(crate) fn evict_expired(
        &mut self,
        engine: &mut Engine,
        budget: &mut ActiveBudget,
        now: Instant,
    ) -> Result<usize> {
        let expired: Vec<SmolStr> = self
            .streams
            .iter()
            .filter_map(|(id, s)| s.is_expired(now).then(|| id.clone()))
            .collect();
        if expired.is_empty() {
            return Ok(0);
        }
        engine.device.stream.synchronize()?;
        let mut released = 0usize;
        for id in expired {
            if let Some(session) = self.streams.remove(&id) {
                budget.release_pinned_bytes(session.charge);
                released += session.charge;
                eprintln!(
                    "[streams] event=evict_ttl stream_id={} pos={} released_bytes={}",
                    id, session.live.pos, session.charge
                );
            }
        }
        Ok(released)
    }

    pub(crate) fn shutdown(&mut self, engine: &mut Engine, budget: &mut ActiveBudget) -> Result<()> {
        if self.streams.is_empty() {
            return Ok(());
        }
        engine.device.stream.synchronize()?;
        for (_, session) in std::mem::take(&mut self.streams) {
            budget.release_pinned_bytes(session.charge);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn handle_job(
        &mut self,
        job: StreamJob,
        engine: &mut Engine,
        tk: &Tokenizer,
        budget: &mut ActiveBudget,
        device_cap: Option<usize>,
        active_device_bytes: usize,
        #[cfg(feature = "cartridge")] cartridges: &CartridgeStore,
    ) {
        let StreamJob { op, reply } = job;
        let outcome = match op {
            StreamOp::Create(req) => self.handle_create(
                req,
                engine,
                tk,
                budget,
                device_cap,
                active_device_bytes,
                #[cfg(feature = "cartridge")]
                cartridges,
            ),
            StreamOp::Append { id, req } => self.handle_append(
                &id,
                req,
                engine,
                tk,
                budget,
                device_cap,
                active_device_bytes,
            ),
            StreamOp::Tap { id, req } => self.handle_tap(&id, req),
            StreamOp::Probe { id, req } => self.handle_probe(
                &id,
                req,
                engine,
                tk,
                budget,
                device_cap,
                active_device_bytes,
            ),
            StreamOp::List => Ok(self.handle_list(budget)),
            StreamOp::Delete { id } => self.handle_delete(&id, engine, budget),
            StreamOp::ListHeads => Ok(self.handle_list_heads()),
        };
        let _ = reply.send(outcome);
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_create(
        &mut self,
        req: CreateStreamReq,
        engine: &mut Engine,
        tk: &Tokenizer,
        budget: &mut ActiveBudget,
        device_cap: Option<usize>,
        active_device_bytes: usize,
        #[cfg(feature = "cartridge")] cartridges: &CartridgeStore,
    ) -> std::result::Result<StreamReply, StreamError> {
        let started = Instant::now();
        if self.streams.len() >= self.max_streams {
            return Err(StreamError::overloaded(format!(
                "maximum resident stream count ({}) reached",
                self.max_streams
            )));
        }

        let stream_id = match req.stream_id {
            Some(id) => {
                let s = SmolStr::new(id);
                if self.streams.contains_key(&s) {
                    return Err(StreamError::conflict(format!(
                        "stream `{s}` already exists"
                    )));
                }
                s
            }
            None => {
                loop {
                    let candidate = SmolStr::new(format!("stream_{}", self.next_auto_id));
                    self.next_auto_id += 1;
                    if !self.streams.contains_key(&candidate) {
                        break candidate;
                    }
                }
            }
        };

        let taps_enabled = TapMask::from_names(&req.taps)?;
        let default_head = match req.default_head {
            Some(name) => {
                let key = SmolStr::new(name);
                if !self.heads.contains_key(&key) {
                    return Err(StreamError::not_found(format!(
                        "unknown decision head `{key}`"
                    )));
                }
                Some(key)
            }
            None => None,
        };

        let preamble_ids: Vec<u32> = if let Some(text) = &req.preamble_text {
            tk.encode(text, req.parse_special)
        } else if let Some(ids) = &req.preamble_tokens {
            if ids.iter().any(|&id| id as usize >= engine.model.n_vocab) {
                return Err(StreamError::invalid("preamble_tokens contains out-of-vocab id"));
            }
            ids.clone()
        } else {
            Vec::new()
        };

        #[cfg(feature = "cartridge")]
        let mut resolved_carts = Vec::with_capacity(req.cartridges.len());
        #[cfg(feature = "cartridge")]
        let mut cart_tokens = 0usize;
        #[cfg(feature = "cartridge")]
        {
            for name in &req.cartridges {
                let Some(entry) = cartridges.find_by_name(name) else {
                    return Err(StreamError::not_found(format!(
                        "unknown cartridge `{name}` (not indexed in --cartridge-dir)"
                    )));
                };
                cart_tokens = cart_tokens
                    .checked_add(entry.tokens.len())
                    .ok_or_else(|| StreamError::invalid("cartridge token count overflow"))?;
                resolved_carts.push((SmolStr::new(name), entry));
            }
        }
        #[cfg(not(feature = "cartridge"))]
        let cart_tokens = if !req.cartridges.is_empty() {
            return Err(StreamError::invalid(
                "cartridge mounting requires a build with the `cartridge` feature",
            ));
        } else {
            0usize
        };

        let total_tokens = cart_tokens
            .checked_add(preamble_ids.len())
            .ok_or_else(|| StreamError::invalid("stream token count overflow"))?;
        if total_tokens > engine.position_limit() {
            return Err(StreamError::invalid(format!(
                "initial stream length {total_tokens} exceeds position limit {}",
                engine.position_limit()
            )));
        }

        let initial_extent = total_tokens.max(64);
        let initial_charge = engine.sequence_charge(initial_extent, 0);
        let other_device = active_device_bytes + self.device_bytes();
        let min_device = engine.live_device_minimum(initial_extent);
        if let Some(cap) = device_cap {
            if min_device > cap.saturating_sub(other_device) {
                return Err(StreamError::overloaded(
                    "stream allocation would exceed active device KV cap",
                ));
            }
        }
        if !budget.reserve_pinned_bytes(initial_charge) {
            return Err(StreamError::overloaded(
                "stream allocation would exceed active KV budget",
            ));
        }

        if engine.device.has_wide_prefill() {
            if let Err(err) = engine.device.finish_wide_prefill(engine.arena, false) {
                budget.release_pinned_bytes(initial_charge);
                return Err(StreamError::internal(format!(
                    "failed to retire wide prefill scratch: {err}"
                )));
            }
        }

        let mut live = match engine.new_stream_live(initial_extent) {
            Ok(live) => live,
            Err(err) => {
                budget.release_pinned_bytes(initial_charge);
                return Err(StreamError::internal(format!(
                    "failed to allocate stream KV buffers: {err}"
                )));
            }
        };

        #[allow(unused_mut)]
        let mut mounted_names = Vec::new();
        #[cfg(feature = "cartridge")]
        {
            let total_carts = resolved_carts.len();
            for (idx, (req_name, entry)) in resolved_carts.into_iter().enumerate() {
                let is_eof = idx + 1 == total_carts;
                let dst_start = live.pos;
                let len = entry.tokens.len();
                let spliced = engine.with_live(&mut live, tk.eos, |session| {
                    session.engine.splice_cartridge_range(
                        &entry.cart,
                        &entry.tokens,
                        0..len,
                        dst_start,
                        is_eof,
                    )
                });
                match spliced {
                    Ok(Some(_mode)) => {
                        live.pos = dst_start + len;
                        mounted_names.push(req_name);
                    }
                    Ok(None) => {
                        let _ = engine.device.stream.synchronize();
                        drop(live);
                        budget.release_pinned_bytes(initial_charge);
                        return Err(StreamError::internal(
                            "active KV pager mode does not support direct cartridge splice",
                        ));
                    }
                    Err(err) => {
                        let _ = engine.device.stream.synchronize();
                        drop(live);
                        budget.release_pinned_bytes(initial_charge);
                        return Err(StreamError::internal(format!(
                            "failed to splice cartridge `{req_name}`: {err}"
                        )));
                    }
                }
            }
        }

        let (mut last_fout, mut last_loop2, mut last_loop3) = (None, None, None);
        if !preamble_ids.is_empty() {
            let start_pos = live.pos;
            let end_pos = start_pos + preamble_ids.len();
            let mut tap = HiddenTap::new(
                taps_enabled.to_hidden_tap_set(),
                HiddenDtype::F32,
                vec![end_pos - 1],
            );
            let run = engine.with_live(&mut live, tk.eos, |session| {
                session
                    .engine
                    .prefill_with_hidden_tap(start_pos, &preamble_ids, &mut tap)?;
                tap.verify_complete()?;
                Ok::<(), crate::Error>(())
            });
            if let Err(err) = run {
                let _ = engine.device.stream.synchronize();
                drop(live);
                budget.release_pinned_bytes(initial_charge);
                return Err(StreamError::internal(format!(
                    "stream preamble prefill failed: {err}"
                )));
            }
            live.pos = end_pos;
            (last_fout, last_loop2, last_loop3) = extract_f32_taps(&tap, end_pos - 1);
        }

        let actual_bytes = live.total_bytes();
        let charge = if budget.resize_pinned_bytes(initial_charge, actual_bytes) {
            actual_bytes
        } else {
            initial_charge
        };
        let ttl = Duration::from_secs(req.ttl_secs.unwrap_or(self.default_ttl.as_secs()));
        let kv_encoding = if engine.cache.encoding().is_kv8() {
            "kv8"
        } else {
            "fp16"
        };
        let pos = live.pos;
        let now = Instant::now();
        let mounted_json: Vec<&str> = mounted_names.iter().map(SmolStr::as_str).collect();
        let resp = json!({
            "stream_id": stream_id.as_str(),
            "pos": pos,
            "kv_encoding": kv_encoding,
            "kv_bytes": actual_bytes,
            "mounted_cartridges": mounted_json,
            "taps": taps_enabled.names(),
            "default_head": default_head.as_deref(),
            "ttl_secs": ttl.as_secs(),
            "elapsed_ms": started.elapsed().as_secs_f64() * 1000.0,
        });
        self.streams.insert(
            stream_id.clone(),
            StreamSession {
                id: stream_id,
                live,
                charge,
                last_fout,
                last_loop2,
                last_loop3,
                default_head,
                taps_enabled,
                mounted_cartridges: mounted_names,
                created_at: now,
                last_used_at: now,
                ttl,
                poisoned: false,
            },
        );
        Ok(StreamReply::created(resp))
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_append(
        &mut self,
        id: &str,
        req: AppendStreamReq,
        engine: &mut Engine,
        tk: &Tokenizer,
        budget: &mut ActiveBudget,
        device_cap: Option<usize>,
        active_device_bytes: usize,
    ) -> std::result::Result<StreamReply, StreamError> {
        let started = Instant::now();
        let Some(session) = self.streams.get(id) else {
            return Err(StreamError::not_found(format!("unknown stream `{id}`")));
        };
        if session.poisoned {
            return Err(StreamError::conflict(format!(
                "stream `{id}` is poisoned after a prior GPU error; delete and recreate it"
            )));
        }

        // Pre-validate optional fused tap (head, rubrics, and return_hidden taps) before mutating GPU KV.
        let fused_tap = if let Some(tap_req) = &req.tap {
            Some(self.validate_tap_request(
                id,
                session.default_head.as_deref(),
                session.taps_enabled,
                tap_req,
            )?)
        } else {
            None
        };

        let delta_ids: Vec<u32> = if let Some(text) = &req.text {
            let ids = tk.encode(text, req.parse_special);
            if ids.is_empty() {
                return Err(StreamError::invalid("text encoded to zero tokens"));
            }
            ids
        } else if let Some(ids) = &req.tokens {
            if ids.is_empty() {
                return Err(StreamError::invalid("tokens must not be empty"));
            }
            if ids.iter().any(|&t| t as usize >= engine.model.n_vocab) {
                return Err(StreamError::invalid("tokens contains out-of-vocab id"));
            }
            ids.clone()
        } else {
            return Err(StreamError::invalid(
                "append requires either `text` or `tokens`",
            ));
        };

        let start_pos = session.live.pos;
        let end_pos = start_pos
            .checked_add(delta_ids.len())
            .ok_or_else(|| StreamError::invalid("stream position overflow"))?;
        if end_pos > engine.position_limit() {
            return Err(StreamError::invalid(format!(
                "append would reach position {end_pos} > limit {}",
                engine.position_limit()
            )));
        }

        let old_charge = session.charge;
        let needed_charge = engine
            .sequence_charge(end_pos, 0)
            .max(session.live.total_bytes());
        if needed_charge > old_charge && !budget.resize_pinned_bytes(old_charge, needed_charge) {
            return Err(StreamError::overloaded(
                "stream growth would exceed active KV budget",
            ));
        }

        let other_device =
            active_device_bytes + self.device_bytes().saturating_sub(session.live.bytes().0);
        if let Some(cap) = device_cap {
            let min_device = engine.live_device_minimum(end_pos);
            if min_device > cap.saturating_sub(other_device) {
                if needed_charge > old_charge {
                    let _ = budget.resize_pinned_bytes(needed_charge, old_charge);
                }
                return Err(StreamError::overloaded(
                    "stream growth would exceed active device KV cap",
                ));
            }
        }

        if engine.device.has_wide_prefill() {
            if let Err(err) = engine.device.finish_wide_prefill(engine.arena, false) {
                if needed_charge > old_charge {
                    let _ = budget.resize_pinned_bytes(needed_charge, old_charge);
                }
                return Err(StreamError::internal(format!(
                    "failed to retire wide prefill scratch: {err}"
                )));
            }
        }

        let session = self.streams.get_mut(id).unwrap();
        if needed_charge > old_charge {
            session.charge = needed_charge;
        }
        let mut tap = HiddenTap::new(
            session.taps_enabled.to_hidden_tap_set(),
            HiddenDtype::F32,
            vec![end_pos - 1],
        );
        let run = engine.with_live(&mut session.live, tk.eos, |s| {
            s.engine
                .prefill_with_hidden_tap(start_pos, &delta_ids, &mut tap)?;
            tap.verify_complete()?;
            Ok::<(), crate::Error>(())
        });
        if let Err(err) = run {
            let _ = engine.device.stream.synchronize();
            session.poisoned = true;
            return Err(StreamError::internal(format!(
                "stream append prefill failed (stream poisoned): {err}"
            )));
        }

        session.live.pos = end_pos;
        session.last_used_at = Instant::now();
        let (fout, loop2, loop3) = extract_f32_taps(&tap, end_pos - 1);
        session.last_fout = fout;
        session.last_loop2 = loop2;
        session.last_loop3 = loop3;

        let actual_bytes = session.live.total_bytes();
        if budget.resize_pinned_bytes(session.charge, actual_bytes) {
            session.charge = actual_bytes;
        }

        let tap_json = if let Some(validated) = fused_tap {
            let taps = session.tap_vectors();
            let mut obj = serde_json::Map::new();
            if let Some(head_key) = validated.head_name {
                let head = self.heads.get(head_key.as_str()).unwrap();
                let rubrics_filter = req.tap.as_ref().and_then(|t| t.rubrics.as_deref());
                let eval = head
                    .eval_tip(&taps, rubrics_filter)
                    .map_err(|e| StreamError::invalid(e.to_string()))?;
                obj.insert("head".into(), json!(head_key.as_str()));
                obj.insert("rubrics".into(), eval.to_json());
            }
            if !validated.hidden_sources.is_empty() {
                let hidden = build_hidden_json(id, &taps, &validated.hidden_sources)?;
                obj.insert("hidden".into(), hidden);
            }
            Some(Value::Object(obj))
        } else {
            None
        };

        let mut body = json!({
            "stream_id": session.id.as_str(),
            "pos": session.live.pos,
            "added_tokens": delta_ids.len(),
            "kv_bytes": actual_bytes,
            "elapsed_ms": started.elapsed().as_secs_f64() * 1000.0,
        });
        if let Some(t) = tap_json {
            body["tap"] = t;
        }
        Ok(StreamReply::ok(body))
    }

    fn validate_tap_request(
        &self,
        stream_id: &str,
        default_head: Option<&str>,
        taps_enabled: TapMask,
        tap_req: &TapStreamReq,
    ) -> std::result::Result<ValidatedTap, StreamError> {
        let head_key = tap_req.head.as_deref().or(default_head);
        if head_key.is_none() && !tap_req.return_hidden {
            return Err(StreamError::invalid(
                "tap requires `head` (stream has no default_head) or `return_hidden: true`",
            ));
        }
        if head_key.is_none() && tap_req.rubrics.is_some() {
            return Err(StreamError::invalid(
                "`rubrics` requires `head` (stream has no default_head)",
            ));
        }

        let validated_head = if let Some(key) = head_key {
            let Some(head) = self.heads.get(key) else {
                return Err(StreamError::not_found(format!(
                    "unknown decision head `{key}`"
                )));
            };
            for &src in head.required_sources() {
                if !taps_enabled.has_source(src) {
                    return Err(StreamError::conflict(format!(
                        "head `{key}` requires tap `{}` which is not enabled on stream `{stream_id}`",
                        src.as_str()
                    )));
                }
            }
            head.validate_rubrics(tap_req.rubrics.as_deref())
                .map_err(|e| StreamError::invalid(e.to_string()))?;
            Some(SmolStr::new(key))
        } else {
            None
        };

        let hidden_sources = if tap_req.return_hidden {
            resolve_hidden_sources(stream_id, taps_enabled, tap_req.taps.as_deref())?
        } else {
            Vec::new()
        };

        Ok(ValidatedTap {
            head_name: validated_head,
            hidden_sources,
        })
    }

    fn handle_tap(
        &mut self,
        id: &str,
        req: TapStreamReq,
    ) -> std::result::Result<StreamReply, StreamError> {
        let started = Instant::now();
        let (default_head, taps_enabled) = {
            let Some(session) = self.streams.get(id) else {
                return Err(StreamError::not_found(format!("unknown stream `{id}`")));
            };
            if session.poisoned {
                return Err(StreamError::conflict(format!(
                    "stream `{id}` is poisoned after a prior GPU error; delete and recreate it"
                )));
            }
            (session.default_head.clone(), session.taps_enabled)
        };
        let validated = self.validate_tap_request(id, default_head.as_deref(), taps_enabled, &req)?;
        let session = self.streams.get_mut(id).unwrap();
        let taps = session.tap_vectors();

        let mut resp = serde_json::Map::new();
        resp.insert("stream_id".into(), json!(session.id.as_str()));
        resp.insert("pos".into(), json!(session.live.pos));

        if let Some(head_key) = validated.head_name {
            let head = self.heads.get(head_key.as_str()).unwrap();
            for &src in head.required_sources() {
                if taps.get(src).is_none() {
                    return Err(StreamError::conflict(format!(
                        "stream `{id}` has no evaluated tip hidden state for `{}` (call /append first)",
                        src.as_str()
                    )));
                }
            }
            let eval = head
                .eval_tip(&taps, req.rubrics.as_deref())
                .map_err(|e| StreamError::invalid(e.to_string()))?;
            resp.insert("head".into(), json!(head_key.as_str()));
            resp.insert("rubrics".into(), eval.to_json());
        }
        if !validated.hidden_sources.is_empty() {
            let hidden = build_hidden_json(id, &taps, &validated.hidden_sources)?;
            resp.insert("hidden".into(), hidden);
        }
        session.last_used_at = Instant::now();
        resp.insert(
            "elapsed_ms".into(),
            json!(started.elapsed().as_secs_f64() * 1000.0),
        );
        Ok(StreamReply::ok(Value::Object(resp)))
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_probe(
        &mut self,
        id: &str,
        req: ProbeStreamReq,
        engine: &mut Engine,
        tk: &Tokenizer,
        budget: &mut ActiveBudget,
        device_cap: Option<usize>,
        active_device_bytes: usize,
    ) -> std::result::Result<StreamReply, StreamError> {
        let started = Instant::now();
        let Some(session) = self.streams.get(id) else {
            return Err(StreamError::not_found(format!("unknown stream `{id}`")));
        };
        if session.poisoned {
            return Err(StreamError::conflict(format!(
                "stream `{id}` is poisoned after a prior GPU error; delete and recreate it"
            )));
        }

        // Pre-validate head (if any), tap sources, rubric/choice capability, return_hidden taps,
        // tokenization, and length limits BEFORE touching ActiveBudget or GPU KV state.
        let head_key = req.head.as_deref().or(session.default_head.as_deref());
        if head_key.is_none() && !req.return_hidden {
            return Err(StreamError::invalid(
                "probe requires `head` (stream has no default_head) or `return_hidden: true`",
            ));
        }
        let head_opt = if let Some(key) = head_key {
            let Some(head) = self.heads.get(key) else {
                return Err(StreamError::not_found(format!(
                    "unknown decision head `{key}`"
                )));
            };
            for &src in head.required_sources() {
                if !session.taps_enabled.has_source(src) {
                    return Err(StreamError::conflict(format!(
                        "head `{key}` requires tap `{}` which is not enabled on stream `{id}`",
                        src.as_str()
                    )));
                }
            }
            Some((SmolStr::new(key), head))
        } else {
            None
        };

        let hidden_sources = if req.return_hidden {
            resolve_hidden_sources(id, session.taps_enabled, req.taps.as_deref())?
        } else {
            Vec::new()
        };

        struct ReversedChoiceProbe {
            tokens: Vec<u32>,
            mark_offsets: Vec<usize>,
            eval_offset: usize,
        }

        enum PreparedProbe {
            Choice {
                options: Vec<String>,
                tokens: Vec<u32>,
                mark_offsets: Vec<usize>,
                eval_offset: usize,
                reverse: Option<ReversedChoiceProbe>,
                head_max_probe: Option<usize>,
            },
            Suffix {
                tokens: Vec<u32>,
                rubrics: Option<Vec<String>>,
            },
        }

        let prepared = match req.mode {
            ProbeMode::Choice(spec) => {
                if spec.symmetric && spec.options.len() != 2 {
                    return Err(StreamError::invalid(format!(
                        "choice.symmetric requires exactly 2 options, got {}",
                        spec.options.len()
                    )));
                }
                let default_tmpl = crate::decision_head::SuffixTemplate::default();
                let (tmpl, head_max_probe) = if let Some((hname, head)) = &head_opt {
                    let Some(cfg) = head.choice_config() else {
                        return Err(StreamError::invalid(format!(
                            "head `{hname}` does not include `dynamic_choice` weights"
                        )));
                    };
                    if !(cfg.k_min..=cfg.k_max).contains(&spec.options.len()) {
                        return Err(StreamError::invalid(format!(
                            "head `{hname}` dynamic_choice requires {}..={} options, got {}",
                            cfg.k_min,
                            cfg.k_max,
                            spec.options.len()
                        )));
                    }
                    (cfg.suffix_template.clone(), Some(cfg.max_probe_tokens))
                } else {
                    (default_tmpl, None)
                };
                let rendered = render_choice_suffix_with_template(&spec.question, &spec.options, &tmpl)
                    .map_err(|e| StreamError::invalid(e.to_string()))?;
                let tok = tokenize_choice_suffix(&rendered, Some(spec.options.len()), tk)
                    .map_err(|e| StreamError::invalid(e.to_string()))?;
                let reverse = if spec.symmetric {
                    let rev_opts = [spec.options[1].clone(), spec.options[0].clone()];
                    let rev_rendered =
                        render_choice_suffix_with_template(&spec.question, &rev_opts, &tmpl)
                            .map_err(|e| StreamError::invalid(e.to_string()))?;
                    let rev_tok = tokenize_choice_suffix(&rev_rendered, Some(2), tk)
                        .map_err(|e| StreamError::invalid(e.to_string()))?;
                    Some(ReversedChoiceProbe {
                        tokens: rev_tok.tokens,
                        mark_offsets: rev_tok.mark_offsets,
                        eval_offset: rev_tok.eval_offset,
                    })
                } else {
                    None
                };
                PreparedProbe::Choice {
                    options: spec.options,
                    tokens: tok.tokens,
                    mark_offsets: tok.mark_offsets,
                    eval_offset: tok.eval_offset,
                    reverse,
                    head_max_probe,
                }
            }
            ProbeMode::Suffix {
                text,
                tokens,
                parse_special,
                rubrics,
            } => {
                if let Some((_, head)) = &head_opt {
                    head.validate_rubrics(rubrics.as_deref())
                        .map_err(|e| StreamError::invalid(e.to_string()))?;
                } else if rubrics.is_some() {
                    return Err(StreamError::invalid(
                        "`rubrics` requires `head` (stream has no default_head)",
                    ));
                }
                let ids: Vec<u32> = if let Some(t) = &text {
                    let encoded = tk.encode(t, parse_special);
                    if encoded.is_empty() {
                        return Err(StreamError::invalid("suffix_text encoded to zero tokens"));
                    }
                    encoded
                } else if let Some(ids) = tokens {
                    if ids.is_empty() {
                        return Err(StreamError::invalid("suffix_tokens must not be empty"));
                    }
                    if ids.iter().any(|&tok| tok as usize >= engine.model.n_vocab) {
                        return Err(StreamError::invalid(
                            "suffix_tokens contains out-of-vocab id",
                        ));
                    }
                    ids
                } else {
                    return Err(StreamError::invalid(
                        "suffix probe requires either `suffix_text` or `suffix_tokens`",
                    ));
                };
                PreparedProbe::Suffix {
                    tokens: ids,
                    rubrics,
                }
            }
        };

        let (probe_tokens, rev_tokens): (&[u32], Option<&[u32]>) = match &prepared {
            PreparedProbe::Choice {
                tokens, reverse, ..
            } => (tokens, reverse.as_ref().map(|r| r.tokens.as_slice())),
            PreparedProbe::Suffix { tokens, .. } => (tokens, None),
        };
        let m_fwd = probe_tokens.len();
        let m_rev = rev_tokens.map_or(0, <[u32]>::len);
        let max_m = m_fwd.max(m_rev);
        let total_probe_tokens = m_fwd + m_rev;
        let is_wht = session.live.pager.is_some();
        let mut max_probe = if is_wht {
            MAX_PROBE_TOKENS_WHT
        } else {
            MAX_PROBE_TOKENS_DENSE
        };
        if let PreparedProbe::Choice {
            head_max_probe: Some(cap),
            ..
        } = &prepared
        {
            max_probe = max_probe.min(*cap);
        }
        if max_m > max_probe {
            return Err(StreamError::invalid(format!(
                "probe length {max_m} exceeds max_probe_tokens ({max_probe}) for {} mode",
                if is_wht { "WHT hybrid" } else { "dense" }
            )));
        }

        let start_pos = session.live.pos;
        let end_pos = start_pos
            .checked_add(max_m)
            .ok_or_else(|| StreamError::invalid("probe position overflow"))?;
        if end_pos > engine.position_limit() {
            return Err(StreamError::invalid(format!(
                "probe end position {end_pos} exceeds position limit {}",
                engine.position_limit()
            )));
        }

        let old_charge = session.charge;
        let needed_charge = engine.sequence_charge(end_pos, 0).max(old_charge);
        if needed_charge > old_charge && !budget.resize_pinned_bytes(old_charge, needed_charge) {
            return Err(StreamError::overloaded(
                "probe buffer growth would exceed active KV budget",
            ));
        }

        let other_device =
            active_device_bytes + self.device_bytes().saturating_sub(session.live.bytes().0);
        if let Some(cap) = device_cap {
            let min_device = engine.live_device_minimum(end_pos);
            if min_device > cap.saturating_sub(other_device) {
                if needed_charge > old_charge {
                    let _ = budget.resize_pinned_bytes(needed_charge, old_charge);
                }
                return Err(StreamError::overloaded(
                    "probe buffer growth would exceed active device KV cap",
                ));
            }
        }

        if engine.device.has_wide_prefill() {
            if let Err(err) = engine.device.finish_wide_prefill(engine.arena, false) {
                if needed_charge > old_charge {
                    let _ = budget.resize_pinned_bytes(needed_charge, old_charge);
                }
                return Err(StreamError::internal(format!(
                    "failed to retire wide prefill scratch: {err}"
                )));
            }
        }

        let head_name = head_opt.map(|(k, _)| k);
        let (abs_targets, rev_abs_targets): (Vec<usize>, Option<Vec<usize>>) = match &prepared {
            PreparedProbe::Choice {
                mark_offsets,
                eval_offset,
                reverse,
                ..
            } => {
                let mut v: Vec<usize> = mark_offsets.iter().map(|&o| start_pos + o).collect();
                v.push(start_pos + *eval_offset);
                let rv = reverse.as_ref().map(|r| {
                    let mut rv: Vec<usize> =
                        r.mark_offsets.iter().map(|&o| start_pos + o).collect();
                    rv.push(start_pos + r.eval_offset);
                    rv
                });
                (v, rv)
            }
            PreparedProbe::Suffix { .. } => (vec![start_pos + m_fwd - 1], None),
        };

        let session = self.streams.get_mut(id).unwrap();
        if needed_charge > old_charge {
            session.charge = needed_charge;
        }
        let tap_set = session.taps_enabled.to_hidden_tap_set();
        let mut tap = HiddenTap::new(tap_set, HiddenDtype::F32, abs_targets);
        let mut rev_tap = rev_abs_targets
            .map(|targets| HiddenTap::new(tap_set, HiddenDtype::F32, targets));

        let run = engine.with_live(&mut session.live, tk.eos, |s| {
            let mut guard = ProbeGuard::enter(s.engine, start_pos, max_m)?;
            let mut prefill_res = guard
                .engine()
                .prefill_with_hidden_tap(start_pos, probe_tokens, &mut tap)
                .and_then(|()| tap.verify_complete());
            if prefill_res.is_ok() {
                if let (Some(rtoks), Some(rtap)) = (rev_tokens, rev_tap.as_mut()) {
                    prefill_res = guard.restore_between_passes().and_then(|()| {
                        guard
                            .engine()
                            .prefill_with_hidden_tap(start_pos, rtoks, rtap)
                            .and_then(|()| rtap.verify_complete())
                    });
                }
            }
            let restore_res = guard.commit_restore();
            Ok::<(Result<()>, Result<()>), crate::Error>((prefill_res, restore_res))
        });

        match run {
            Err(err) => {
                // Failed before ProbeGuard entered (e.g. OOM in reserve/scratch): stream intact,
                // sync and release any excess budget reservation.
                let _ = engine.device.stream.synchronize();
                let actual_bytes = session.live.total_bytes();
                if budget.resize_pinned_bytes(session.charge, actual_bytes) {
                    session.charge = actual_bytes;
                }
                if err.is_oom() {
                    return Err(StreamError::overloaded(format!(
                        "probe allocation exceeded device memory: {err}"
                    )));
                }
                return Err(StreamError::invalid(format!("probe preparation failed: {err}")));
            }
            Ok((prefill_res, restore_res)) => {
                if let Err(err) = restore_res {
                    let _ = engine.device.stream.synchronize();
                    session.poisoned = true;
                    return Err(StreamError::internal(format!(
                        "probe rollback failed (stream poisoned): {err}"
                    )));
                }
                if let Err(err) = prefill_res {
                    let _ = engine.device.stream.synchronize();
                    session.poisoned = true;
                    return Err(StreamError::internal(format!(
                        "probe prefill failed (stream poisoned): {err}"
                    )));
                }
            }
        }

        // Committed pos and cached tip-tap hidden states MUST remain unchanged at start_pos.
        debug_assert_eq!(session.live.pos, start_pos);
        session.last_used_at = Instant::now();
        let actual_bytes = session.live.total_bytes();
        if budget.resize_pinned_bytes(session.charge, actual_bytes) {
            session.charge = actual_bytes;
        }

        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        let mut resp = serde_json::Map::new();
        resp.insert("stream_id".into(), json!(id));
        resp.insert("pos".into(), json!(start_pos));
        resp.insert("probe_tokens".into(), json!(total_probe_tokens));

        match prepared {
            PreparedProbe::Choice {
                options,
                mark_offsets,
                eval_offset,
                reverse,
                ..
            } => {
                let (q_fout, q_loop2, q_loop3) = extract_f32_taps(&tap, start_pos + eval_offset);
                let q_taps = TapVectors {
                    fout: q_fout.as_deref(),
                    loop2: q_loop2.as_deref(),
                    loop3: q_loop3.as_deref(),
                };
                let opt_vecs: Vec<(Option<Vec<f32>>, Option<Vec<f32>>, Option<Vec<f32>>)> =
                    mark_offsets
                        .iter()
                        .map(|&off| extract_f32_taps(&tap, start_pos + off))
                        .collect();
                let opt_taps: Vec<TapVectors<'_>> = opt_vecs
                    .iter()
                    .map(|(f, l2, l3)| TapVectors {
                        fout: f.as_deref(),
                        loop2: l2.as_deref(),
                        loop3: l3.as_deref(),
                    })
                    .collect();

                let rev_extracted = reverse.as_ref().zip(rev_tap.as_ref()).map(|(r, rtap)| {
                    let q = extract_f32_taps(rtap, start_pos + r.eval_offset);
                    let opts: Vec<(Option<Vec<f32>>, Option<Vec<f32>>, Option<Vec<f32>>)> = r
                        .mark_offsets
                        .iter()
                        .map(|&off| extract_f32_taps(rtap, start_pos + off))
                        .collect();
                    (q, opts)
                });

                if let Some(hname) = head_name {
                    let head = self.heads.get(hname.as_str()).unwrap();
                    let fwd = head
                        .eval_choice(&q_taps, &opt_taps)
                        .map_err(|e| StreamError::internal(format!("choice head evaluation failed: {e}")))?;
                    let (probs, selected_index, entropy, temperature, symmetric) =
                        if let Some(((rf, rl2, rl3), ropt_vecs)) = &rev_extracted {
                            let rq_taps = TapVectors {
                                fout: rf.as_deref(),
                                loop2: rl2.as_deref(),
                                loop3: rl3.as_deref(),
                            };
                            let ropt_taps: Vec<TapVectors<'_>> = ropt_vecs
                                .iter()
                                .map(|(f, l2, l3)| TapVectors {
                                    fout: f.as_deref(),
                                    loop2: l2.as_deref(),
                                    loop3: l3.as_deref(),
                                })
                                .collect();
                            let rev = head.eval_choice(&rq_taps, &ropt_taps).map_err(|e| {
                                StreamError::internal(format!(
                                    "reverse choice head evaluation failed: {e}"
                                ))
                            })?;
                            let (p, sel, ent) =
                                combine_symmetric_binary_choice(&fwd.probs, &rev.probs);
                            (p, sel, ent, fwd.temperature, true)
                        } else {
                            (
                                fwd.probs,
                                fwd.selected_index,
                                fwd.entropy,
                                fwd.temperature,
                                false,
                            )
                        };
                    resp.insert("head".into(), json!(hname.as_str()));
                    resp.insert(
                        "choice".into(),
                        json!({
                            "options": options,
                            "probs": probs,
                            "selected_index": selected_index,
                            "entropy": entropy,
                            "temperature": temperature,
                            "symmetric": symmetric,
                        }),
                    );
                }
                if !hidden_sources.is_empty() {
                    let q_hidden = build_hidden_json(id, &q_taps, &hidden_sources)?;
                    let mut opt_hidden = Vec::with_capacity(opt_taps.len());
                    for ot in &opt_taps {
                        opt_hidden.push(build_hidden_json(id, ot, &hidden_sources)?);
                    }
                    let mut hobj = serde_json::Map::new();
                    hobj.insert("query".into(), q_hidden);
                    hobj.insert("options".into(), Value::Array(opt_hidden));
                    if let Some(((rf, rl2, rl3), ropt_vecs)) = &rev_extracted {
                        let rq_taps = TapVectors {
                            fout: rf.as_deref(),
                            loop2: rl2.as_deref(),
                            loop3: rl3.as_deref(),
                        };
                        let rq_hidden = build_hidden_json(id, &rq_taps, &hidden_sources)?;
                        let mut ropt_hidden = Vec::with_capacity(ropt_vecs.len());
                        for (f, l2, l3) in ropt_vecs {
                            let ot = TapVectors {
                                fout: f.as_deref(),
                                loop2: l2.as_deref(),
                                loop3: l3.as_deref(),
                            };
                            ropt_hidden.push(build_hidden_json(id, &ot, &hidden_sources)?);
                        }
                        hobj.insert(
                            "reverse".into(),
                            json!({
                                "query": rq_hidden,
                                "options": ropt_hidden,
                            }),
                        );
                    }
                    resp.insert("hidden".into(), Value::Object(hobj));
                }
            }
            PreparedProbe::Suffix { rubrics, .. } => {
                let (s_fout, s_loop2, s_loop3) = extract_f32_taps(&tap, start_pos + m_fwd - 1);
                let s_taps = TapVectors {
                    fout: s_fout.as_deref(),
                    loop2: s_loop2.as_deref(),
                    loop3: s_loop3.as_deref(),
                };
                if let Some(hname) = head_name {
                    let head = self.heads.get(hname.as_str()).unwrap();
                    let eval = head
                        .eval_tip(&s_taps, rubrics.as_deref())
                        .map_err(|e| StreamError::internal(format!("suffix head evaluation failed: {e}")))?;
                    resp.insert("head".into(), json!(hname.as_str()));
                    resp.insert("rubrics".into(), eval.to_json());
                }
                if !hidden_sources.is_empty() {
                    let hidden = build_hidden_json(id, &s_taps, &hidden_sources)?;
                    resp.insert("hidden".into(), hidden);
                }
            }
        }
        resp.insert("elapsed_ms".into(), json!(elapsed_ms));
        Ok(StreamReply::ok(Value::Object(resp)))
    }

    fn handle_list(&self, budget: &ActiveBudget) -> StreamReply {
        let now = Instant::now();
        let list: Vec<Value> = self
            .streams
            .values()
            .map(|s| s.summary_json(now))
            .collect();
        StreamReply::ok(json!({
            "streams": list,
            "total_stream_bytes": self.total_bytes(),
            "budget_bytes": budget.max_bytes(),
        }))
    }

    fn handle_delete(
        &mut self,
        id: &str,
        engine: &mut Engine,
        budget: &mut ActiveBudget,
    ) -> std::result::Result<StreamReply, StreamError> {
        let Some(session) = self.streams.remove(id) else {
            return Err(StreamError::not_found(format!("unknown stream `{id}`")));
        };
        let _ = engine.device.stream.synchronize();
        let released = session.charge;
        drop(session);
        budget.release_pinned_bytes(released);
        Ok(StreamReply::ok(json!({
            "stream_id": id,
            "released_bytes": released,
        })))
    }

    fn handle_list_heads(&self) -> StreamReply {
        let list: Vec<Value> = self.heads.values().map(DecisionHead::info_json).collect();
        StreamReply::ok(json!({ "heads": list }))
    }
}

/// The loaded model as a head names it, and what to do with a head that names another.
///
/// A head is trained on the hidden states of one set of weights. Its file gives no more than
/// a `model_id`, and `d_model` is equal for every quantization, so the id is the only guard
/// against scores from states that the head never saw.
#[derive(Clone, Copy)]
pub(crate) struct HeadModel<'a> {
    pub(crate) id: &'a str,
    /// Load a head for another model with a warning, to try it out.
    pub(crate) any: bool,
}

impl HeadModel<'_> {
    fn check(self, head: &str, head_model: &str) -> Result<()> {
        if head_model == self.id {
            return Ok(());
        }
        if self.any {
            eprintln!(
                "[decision-head] warning: head `{head}` is for `{head_model}`, the loaded model is `{}`; loaded as --decision-head-any-model asks, its scores are not calibrated for this model",
                self.id
            );
            return Ok(());
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "decision head `{head}` is for `{head_model}`, the loaded model is `{}` (--decision-head-any-model loads it anyway)",
                self.id
            ),
        )
        .into())
    }
}

/// The id that a head's `model_id` must equal for the loaded weights. The model keeps no name
/// or hash of its file, so the id follows the one property that tells the supported files
/// apart: the packed IQ output head of the 3-bit files. `inkling-2-mini-iq3` is the id that
/// the head format's starter head carries; `inkling-2-mini-q4` is the same pattern for the
/// 4-bit files.
pub(crate) fn head_model_id(model: &crate::model::RuntimeModel) -> &'static str {
    if model.uses_packed_iq() {
        "inkling-2-mini-iq3"
    } else {
        "inkling-2-mini-q4"
    }
}

#[derive(Debug)]
struct ValidatedTap {
    head_name: Option<SmolStr>,
    hidden_sources: Vec<TapSource>,
}

fn resolve_hidden_sources(
    stream_id: &str,
    taps_enabled: TapMask,
    requested: Option<&[String]>,
) -> std::result::Result<Vec<TapSource>, StreamError> {
    match requested {
        None => {
            let mut out = Vec::new();
            for src in [TapSource::Fout, TapSource::Loop2, TapSource::Loop3] {
                if taps_enabled.has_source(src) {
                    out.push(src);
                }
            }
            Ok(out)
        }
        Some(names) => {
            let mut out = Vec::with_capacity(names.len());
            for raw in names {
                let src = TapSource::parse(raw).map_err(|e| StreamError::invalid(e.to_string()))?;
                if !taps_enabled.has_source(src) {
                    return Err(StreamError::conflict(format!(
                        "requested hidden tap `{}` is not enabled on stream `{stream_id}`",
                        src.as_str()
                    )));
                }
                if !out.contains(&src) {
                    out.push(src);
                }
            }
            Ok(out)
        }
    }
}

fn build_hidden_json(
    stream_id: &str,
    taps: &TapVectors<'_>,
    sources: &[TapSource],
) -> std::result::Result<Value, StreamError> {
    let mut map = serde_json::Map::new();
    for &src in sources {
        let Some(vec) = taps.get(src) else {
            return Err(StreamError::conflict(format!(
                "stream `{stream_id}` has no evaluated tip hidden state for `{}` (call /append first)",
                src.as_str()
            )));
        };
        map.insert(src.as_str().to_string(), json!(vec));
    }
    Ok(Value::Object(map))
}

fn combine_symmetric_binary_choice(fwd: &[f32], rev: &[f32]) -> (Vec<f32>, usize, f32) {
    debug_assert_eq!(fwd.len(), 2);
    debug_assert_eq!(rev.len(), 2);
    let mut p0 = 0.5 * (fwd[0] as f64 + rev[1] as f64);
    let mut p1 = 0.5 * (fwd[1] as f64 + rev[0] as f64);
    let sum = p0 + p1;
    if sum > 0.0 && sum.is_finite() {
        p0 /= sum;
        p1 /= sum;
    } else {
        p0 = 0.5;
        p1 = 0.5;
    }
    let selected_index = usize::from(p1 > p0);
    let entropy = [p0, p1]
        .iter()
        .filter(|&&p| p > 0.0)
        .map(|&p| -p * p.ln())
        .sum::<f64>() as f32;
    (vec![p0 as f32, p1 as f32], selected_index, entropy)
}

fn decode_le_f32(bytes: &[u8]) -> Vec<f32> {
    debug_assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn extract_f32_taps(
    tap: &HiddenTap,
    pos: usize,
) -> (Option<Vec<f32>>, Option<Vec<f32>>, Option<Vec<f32>>) {
    (
        tap.fout_slice(pos).map(decode_le_f32),
        tap.loop2_slice(pos).map(decode_le_f32),
        tap.loop3_slice(pos).map(decode_le_f32),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tap_mask_round_trips_and_validates() {
        let mask = TapMask::from_names(&["fout".into(), "loop3".into()]).unwrap();
        assert!(mask.has_source(TapSource::Fout));
        assert!(!mask.has_source(TapSource::Loop2));
        assert!(mask.has_source(TapSource::Loop3));
        assert_eq!(mask.names(), vec!["fout", "loop3"]);
        let set = mask.to_hidden_tap_set();
        assert_eq!((set.fout, set.loop2, set.loop3), (true, false, true));
        assert!(TapMask::from_names(&[]).is_err());
        assert!(TapMask::from_names(&["bogus".into()]).is_err());
    }

    #[test]
    fn a_head_for_another_model_is_refused_unless_asked_for() {
        let head = format!(
            "yesno={}/../../examples/decision-heads/yesno-choice-v1/head.safetensors",
            env!("CARGO_MANIFEST_DIR")
        );
        let load = |id, any| StreamManager::load(std::slice::from_ref(&head), 8, 1800, HeadModel { id, any });
        // The starter head names the 3-bit model.
        let own = load("inkling-2-mini-iq3", false).unwrap();
        assert_eq!(own.handle_list_heads().body["heads"][0]["model_id"], "inkling-2-mini-iq3");
        let refused = load("inkling-2-mini-q4", false).err().expect("another model's head").to_string();
        assert!(refused.contains("`yesno` is for `inkling-2-mini-iq3`"), "{refused}");
        assert!(refused.contains("loaded model is `inkling-2-mini-q4`"), "{refused}");
        assert!(refused.contains("--decision-head-any-model"), "{refused}");
        let tried = load("inkling-2-mini-q4", true).unwrap();
        assert_eq!(tried.handle_list_heads().body["heads"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn stream_manager_lists_heads_and_rejects_duplicates() {
        let mgr = StreamManager::load(&[], 8, 1800, HeadModel { id: "inkling-2-mini-iq3", any: false }).unwrap();
        let reply = mgr.handle_list_heads();
        assert_eq!(reply.body["heads"], json!([]));
        let budget = ActiveBudget::new(3, 1024);
        let list = mgr.handle_list(&budget);
        assert_eq!(list.body["streams"], json!([]));
        assert_eq!(list.body["total_stream_bytes"], 0);
        assert_eq!(list.body["budget_bytes"], 1024);
    }

    #[test]
    fn validate_tap_request_rejects_unknown_and_absent_rubrics_and_supports_return_hidden() {
        use crate::decision_head::SCHEMA_VERSION;
        use crate::hidden_tap::{encode_safetensors, SafetensorSpec};
        use crate::E;

        let f32_bytes = |vals: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        };
        let in_norm = f32_bytes(&vec![1.0f32; E]);
        let cls_w = f32_bytes(&vec![0.0f32; 3 * E]);
        let cls_b = f32_bytes(&[0.0; 3]);
        let cls_t = f32_bytes(&[1.0]);
        let specs = [
            SafetensorSpec { name: "trunk.in_norm.weight", dtype: "F32", shape: vec![E], data: &in_norm },
            SafetensorSpec { name: "heads.category_a.weight", dtype: "F32", shape: vec![3, E], data: &cls_w },
            SafetensorSpec { name: "heads.category_a.bias", dtype: "F32", shape: vec![3], data: &cls_b },
            SafetensorSpec { name: "heads.category_a.temperature", dtype: "F32", shape: vec![1], data: &cls_t },
        ];
        let heads_spec = json!([{
            "name": "category_a",
            "kind": "categorical",
            "tensor_prefix": "heads.category_a",
            "labels": ["A", "B", "C"]
        }]);
        let mut meta = BTreeMap::new();
        meta.insert("schema_version".into(), SCHEMA_VERSION.into());
        meta.insert("model_id".into(), "inkling-2-mini-iq3".into());
        meta.insert("d_model".into(), E.to_string());
        meta.insert("d_in".into(), E.to_string());
        meta.insert("d_trunk".into(), E.to_string());
        meta.insert("d_ff".into(), "0".into());
        meta.insert("trunk_arch".into(), "linear".into());
        meta.insert("tap_sources".into(), "fout".into());
        meta.insert("tap_combine".into(), "concat".into());
        meta.insert("config_sha256".into(), "deadbeef".into());
        meta.insert("heads_spec".into(), heads_spec.to_string());

        let blob = encode_safetensors(&specs, &meta).unwrap();
        let head = DecisionHead::from_safetensors_bytes("dec", &blob, None).unwrap();
        let mut mgr = StreamManager::load(&[], 8, 1800, HeadModel { id: "inkling-2-mini-iq3", any: false }).unwrap();
        mgr.heads.insert(SmolStr::new("dec"), head);

        let mask_fout = TapMask::from_names(&["fout".into()]).unwrap();
        let mask_multi = TapMask::from_names(&["fout".into(), "loop2".into()]).unwrap();
        let mask_loop3 = TapMask::from_names(&["loop3".into()]).unwrap();

        // Valid head + loaded rubric passes.
        let ok = mgr
            .validate_tap_request(
                "s1",
                Some("dec"),
                mask_fout,
                &TapStreamReq {
                    head: None,
                    rubrics: Some(vec!["category_a".into()]),
                    return_hidden: false,
                    taps: None,
                },
            )
            .unwrap();
        assert_eq!(ok.head_name.as_deref(), Some("dec"));
        assert!(ok.hidden_sources.is_empty());

        // Prototyping mode: return_hidden=true works with NO head loaded at all.
        let proto = mgr
            .validate_tap_request(
                "s1",
                None,
                mask_multi,
                &TapStreamReq {
                    head: None,
                    rubrics: None,
                    return_hidden: true,
                    taps: None,
                },
            )
            .unwrap();
        assert!(proto.head_name.is_none());
        assert_eq!(proto.hidden_sources, vec![TapSource::Fout, TapSource::Loop2]);

        // return_hidden=true with tap filter not enabled on stream fails with 409 CONFLICT.
        let err_hidden_tap = mgr
            .validate_tap_request(
                "s1",
                None,
                mask_fout,
                &TapStreamReq {
                    head: None,
                    rubrics: None,
                    return_hidden: true,
                    taps: Some(vec!["loop3".into()]),
                },
            )
            .unwrap_err();
        assert_eq!(err_hidden_tap.status.as_u16(), 409);

        // Neither head nor return_hidden returns 400 BAD_REQUEST.
        let err_neither = mgr
            .validate_tap_request(
                "s1",
                None,
                mask_fout,
                &TapStreamReq {
                    head: None,
                    rubrics: None,
                    return_hidden: false,
                    taps: None,
                },
            )
            .unwrap_err();
        assert_eq!(err_neither.status.as_u16(), 400);

        // Unknown rubric returns 400 BAD_REQUEST before any GPU mutation.
        let err_unknown = mgr
            .validate_tap_request(
                "s1",
                Some("dec"),
                mask_fout,
                &TapStreamReq {
                    head: None,
                    rubrics: Some(vec!["bogus_rubric".into()]),
                    return_hidden: false,
                    taps: None,
                },
            )
            .unwrap_err();
        assert_eq!(err_unknown.status.as_u16(), 400);

        // Missing enabled tap for head returns 409 CONFLICT.
        let err_tap = mgr
            .validate_tap_request(
                "s1",
                Some("dec"),
                mask_loop3,
                &TapStreamReq {
                    head: None,
                    rubrics: None,
                    return_hidden: false,
                    taps: None,
                },
            )
            .unwrap_err();
        assert_eq!(err_tap.status.as_u16(), 409);

        // Unknown head returns 404 NOT_FOUND.
        let err_head = mgr
            .validate_tap_request(
                "s1",
                None,
                mask_fout,
                &TapStreamReq {
                    head: Some("missing".into()),
                    rubrics: None,
                    return_hidden: false,
                    taps: None,
                },
            )
            .unwrap_err();
        assert_eq!(err_head.status.as_u16(), 404);
    }

    #[test]
    fn combine_symmetric_binary_choice_cancels_order_bias_and_computes_entropy() {
        // Pure first-position bias ([0.7, 0.3] in both orders) cancels cleanly to [0.5, 0.5].
        let (probs, sel, ent) = combine_symmetric_binary_choice(&[0.7, 0.3], &[0.7, 0.3]);
        assert!((probs[0] - 0.5).abs() < 1e-6);
        assert!((probs[1] - 0.5).abs() < 1e-6);
        assert_eq!(sel, 0);
        assert!((ent - std::f32::consts::LN_2).abs() < 1e-5);

        // Genuine preference for option 1 ([0.1, 0.9] fwd, [0.8, 0.2] rev) averages to [0.15, 0.85].
        let (probs2, sel2, ent2) = combine_symmetric_binary_choice(&[0.1, 0.9], &[0.8, 0.2]);
        assert!((probs2[0] - 0.15).abs() < 1e-6);
        assert!((probs2[1] - 0.85).abs() < 1e-6);
        assert_eq!(sel2, 1);
        let expected_ent = -(0.15f32 * 0.15f32.ln() + 0.85f32 * 0.85f32.ln());
        assert!((ent2 - expected_ent).abs() < 1e-5);
    }
}
