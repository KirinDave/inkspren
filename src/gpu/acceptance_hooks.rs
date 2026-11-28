use super::cache::pager::{ROW_WORDS, TILE_ROWS};
use super::{Engine, Result, Session, SessionKind, N_SLOT};
use crate::guidance::Guidance;
use serde_json::{json, Value};

impl Engine {
    pub(super) fn load_acceptance(
        path: &str,
        ceiling: usize,
        dense: Option<u64>,
        device: Option<u64>,
        contiguous_only: bool,
    ) -> Result<Self> {
        let mut engine = Self::load(path, ceiling, 0, SessionKind::Messages, Guidance::Off)?;
        engine.pager_policy.contiguous_cap = dense.map(usize::try_from).transpose()?;
        engine.pager_policy.page_device_cap = device.map(usize::try_from).transpose()?;
        engine.pager_policy.contiguous_only = contiguous_only;
        Ok(engine)
    }
}

impl Session<'_> {
    pub(super) fn acceptance_step(&mut self, input: u32) -> Result<u32> {
        if self.pending.is_some_and(|pending| pending != input) {
            return Err("forced input does not match the pending token".into());
        }
        self.engine.set_tokens(self.pos, &[input])?;
        self.engine.step_inner(self.pos, input, true, true, true)?;
        let next = self.engine.next_token(self.pos + 1)?;
        self.pos += 1;
        self.pending = None;
        Ok(next)
    }

    pub(super) fn acceptance_snapshot(&self) -> Value {
        let e = &self.engine;
        let (ids, resident, staging, embedding) = e.device.weight_report();
        let origin = e.pager.as_ref().map(|p| p.resident_rows);
        let total = e.pager.as_ref().map(|p| &p.traffic);
        let (device_workspace, host_workspace) =
            e.pager.as_ref().map_or((0, 0), |p| p.allocated_workspace());
        let first = |event: Option<(usize, usize, usize)>| {
            event.map(|(at, row, slot)| json!({"at_position":at,"first_row":row,"slot":slot}))
        };
        let slots=(0..N_SLOT).filter(|&slot|e.cache.is_full(slot)).map(|slot| {
            let [gpu,host,disk]=e.pager.as_ref().map_or([0;3], |p|p.rows_by_tier(slot));
            json!({"slot":slot,"contiguous":origin.unwrap_or(self.pos),"gpu":gpu,"host":host,"disk":disk})
        }).collect::<Vec<_>>();
        let (backend, quant) = if e.model.uses_mixed_iq() {
            ("rocm-gfx1201-native-iq2", "IQ2")
        } else if e.model.uses_packed_iq() {
            ("rocm-gfx1201-iq3-bridge", "IQ3")
        } else {
            ("rocm-gfx1201-native-q4", "Q4_K")
        };
        json!({"position":self.pos,"contiguous_capacity_rows":e.cache.capacities_now()[1],
            "backend":backend,"quant":quant,"guidance":if e.guidance()==Guidance::Hidden{"Hidden"}else{"Off"},"kv_format":"FP16",
            "resident_weight_sets":ids,"resident_weight_bytes":resident,"staging_weight_bytes":staging,
            "embedding_device_bytes":embedding,"prefill_width":e.prefill_width,"query_slice":e.prefill_width,
            "page_rows":TILE_ROWS,"bytes_per_visit_row":2*ROW_WORDS,"slots":slots,"page_origin":origin,
            "gpu_pages":total.map_or(0,|t|t.gpu_pages),"host_pages":total.map_or(0,|t|t.ram_pages),"disk_pages":total.map_or(0,|t|t.disk_pages),
            "first_gpu_page":first(total.and_then(|t|t.first_device)),"first_host_page":first(total.and_then(|t|t.first_host)),
            "traffic":{"growth_d2d":e.cache.growth_d2d,"transition_d2d":0,"h2d":total.map_or(0,|t|t.h2d),
                "d2h":total.map_or(0,|t|t.d2h),"disk_read":total.map_or(0,|t|t.disk_read),"disk_write":total.map_or(0,|t|t.disk_written)},
            "growth":e.cache.growth,"device_workspace_bytes":device_workspace,"host_workspace_bytes":host_workspace,
            "dispatch":e.device.paged_calls,
        })
    }
}
