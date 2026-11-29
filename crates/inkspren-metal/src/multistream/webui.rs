use inkspren_core::implant::FireTrace;
use inkspren_core::multistream::tick::{MsSamplerCfg, TickOut};
use inkspren_core::multistream::webui::{discover_adapters, run_server_with, AdapterMeta, MultistreamBackend};
use inkspren_core::tokenizer::Tokenizer;

// ----------------------------------------------------------------------------- Metal Adapter Bridge
impl MultistreamBackend for super::MsEngine<'_> {
    fn adapter_meta(&self) -> AdapterMeta {
        AdapterMeta {
            name: self.adapter.name.clone(),
            silence_id: self.adapter.silence_id,
            eom_id: self.adapter.eom_id,
            tool_id: self.adapter.tool_id,
            peer_id: self.adapter.peer_id,
            native_framing: self.adapter.native_framing,
            preamble: self.adapter.preamble.clone(),
        }
    }
    fn cur_tick(&self) -> u32 {
        self.cur_tick
    }
    fn kv_len(&self) -> usize {
        self.kv_ticks.len()
    }
    fn kv_near_full(&self) -> bool {
        self.kv_near_full()
    }
    fn mem_bytes(&self) -> usize {
        self.mem_bytes()
    }
    fn reset(&mut self) -> Result<(), String> {
        super::MsEngine::reset(self);
        Ok(())
    }
    fn warm_preamble(&mut self, preamble_toks: &[u32]) -> Result<(), String> {
        super::MsEngine::warm_preamble(self, preamble_toks);
        Ok(())
    }
    fn swap_adapter(&mut self, path: &str) -> Result<(), String> {
        let new_ad = super::MsAdapter::load(self.eng, path)?;
        super::MsEngine::swap_adapter(self, new_ad);
        Ok(())
    }
    fn step_tick(
        &mut self,
        inputs: [Option<u32>; 3],
        sampler: &mut MsSamplerCfg,
    ) -> Result<TickOut, String> {
        Ok(super::MsEngine::step_tick(self, inputs, sampler))
    }
    fn read_implant_trace(&self) -> Option<FireTrace> {
        self.eng.read_implant_trace()
    }
}

/// Start the Metal Multi-Stream WebUI with a learned adapter.
pub fn run_server(
    eng: &crate::engine::Engine,
    tk: Tokenizer,
    adapter_path: &str,
    port: u16,
    max_kv: usize,
    sampler: MsSamplerCfg,
) {
    let adapters = discover_adapters(adapter_path);
    assert!(!adapters.is_empty(), "no .imsa adapter found near {adapter_path}");
    let active_path = adapters[0].path.clone();
    let adapter =
        super::MsAdapter::load(eng, &active_path).expect("load .imsa adapter");
    let mut ms = super::MsEngine::new(eng, adapter, max_kv);
    run_server_with(&mut ms, tk, adapters, active_path, port, sampler);
}

