use super::{Device, RuntimeModel, WeightStorage};
use crate::gpu::{decode_graph::DecodeGraph, Result};

pub(in crate::gpu) struct WholeDecode {
    pub(in crate::gpu) graphs: [Option<DecodeGraph>; 4],
    pub(in crate::gpu) enabled: bool,
    pub(in crate::gpu) builds: u64,
    pub(in crate::gpu) replays: u64,
}

impl Default for WholeDecode {
    fn default() -> Self {
        Self { graphs: std::array::from_fn(|_| None), enabled: false, builds: 0, replays: 0 }
    }
}

impl Device {
    pub(in crate::gpu) fn can_capture_whole_decode(&self) -> bool {
        self.whole_decode.enabled
            && self.wide.is_none()
            && self.policy_head.is_none()
            && !self.implants.has_persona()
            && !self.implants.has_imsa()
            && matches!(&self.weights,
                WeightStorage::Iq3 { backend, spill: None, .. } if backend.mode().uses_native(true, 1))
    }

    pub(in crate::gpu) fn upload_whole_decode(
        &mut self,
        model: &RuntimeModel,
        token: u32,
        meta: [u32; 8],
    ) -> Result<[u32; 2]> {
        self.embedding.upload_step(&self.stream, model, token, meta)
    }

    pub(in crate::gpu) fn clear_whole_decode(&mut self) -> Result<()> {
        if self.whole_decode.graphs.iter().any(Option::is_some) {
            self.stream.synchronize()?;
            self.whole_decode.graphs = std::array::from_fn(|_| None);
        }
        Ok(())
    }
}
