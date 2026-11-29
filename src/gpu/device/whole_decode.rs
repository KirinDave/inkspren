use super::{Device, RuntimeModel, WeightStorage};
use crate::gpu::{decode_graph::DecodeGraph, Result};

#[cfg(feature = "rocm-iq3")]
use crate::gpu::schedule::verify_graph::VerifyKey;

#[cfg(feature = "rocm-iq3")]
pub(in crate::gpu) struct VerifyBuffers {
    // Drop the executable before it can lose any of its operands.
    pub graph: Option<(VerifyKey, DecodeGraph)>,
    pub table: std::sync::Arc<crate::gpu::driver::Buffer<u8>>,
    pub proposals: crate::gpu::driver::Buffer<u32>,
    pub metadata: crate::gpu::driver::Buffer<u32>,
    pub receipt: crate::gpu::driver::Buffer<u32>,
    pub builds: u64,
    pub replays: u64,
}

#[cfg(all(feature = "serve", feature = "rocm-iq3"))]
impl VerifyBuffers {
    pub(in crate::gpu) const DEVICE_BYTES: usize = (4 + 8 * 4 + crate::gpu::schedule::verify_graph::RECEIPT_WORDS) * size_of::<u32>();

    pub(in crate::gpu) fn for_sequence(&self, stream: &std::sync::Arc<crate::gpu::driver::Stream>) -> Result<Self> {
        Ok(Self {
            graph: None,
            table: self.table.clone(),
            proposals: stream.alloc_zeros(4)?,
            metadata: stream.alloc_zeros(8 * 4)?,
            receipt: stream.alloc_zeros(crate::gpu::schedule::verify_graph::RECEIPT_WORDS)?,
            builds: 0,
            replays: 0,
        })
    }
}

pub(in crate::gpu) struct WholeDecode {
    pub(in crate::gpu) graphs: [Option<DecodeGraph>; 4],
    pub(in crate::gpu) enabled: bool,
    pub(in crate::gpu) builds: u64,
    pub(in crate::gpu) replays: u64,
    #[cfg(feature = "rocm-iq3")]
    pub(in crate::gpu) verify: Option<VerifyBuffers>,
}

impl Default for WholeDecode {
    fn default() -> Self {
        Self {
            graphs: std::array::from_fn(|_| None),
            enabled: false,
            builds: 0,
            replays: 0,
            #[cfg(feature = "rocm-iq3")]
            verify: None,
        }
    }
}

impl Device {
    pub(in crate::gpu) fn can_capture_whole_decode(&self) -> bool {
        self.whole_decode.enabled
            && self.wide.is_none()
            && self.policy_head.is_none()
            && !self.implants.has_persona()
            && !self.implants.has_imsa()
            && (self.patch_plan().is_empty() || self.implants.has_stock_loop_escape())
            && matches!(&self.weights,
                WeightStorage::Iq3 { backend, spill: None, .. } if backend.mode().uses_native(true, 1))
    }

    /// Cold expert banks use an eager grouped verifier. Its router, uploads and
    /// expert kernels have to run in order for each visit on the owning stream.
    #[cfg(feature = "rocm-iq3")]
    pub(in crate::gpu) fn can_verify_staged(&self) -> bool {
        self.whole_decode.enabled
            && self.wide.is_none()
            && self.policy_head.is_none()
            && self.patch_plan().is_empty()
            && !self.implants.has_persona()
            && !self.implants.has_imsa()
            && matches!(&self.weights,
                WeightStorage::Iq3 { backend, spill: Some(_), sets }
                    if matches!(backend.as_ref(), super::Iq3Backend::Native(_))
                        && sets[crate::gpu::model::OUTPUT_SET].is_some())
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
        let has_graph = self.whole_decode.graphs.iter().any(Option::is_some);
        #[cfg(feature = "rocm-iq3")]
        let has_graph = has_graph
            || self
                .whole_decode
                .verify
                .as_ref()
                .is_some_and(|v| v.graph.is_some());
        if has_graph {
            self.stream.synchronize()?;
            self.whole_decode.graphs = std::array::from_fn(|_| None);
            #[cfg(feature = "rocm-iq3")]
            if let Some(v) = &mut self.whole_decode.verify {
                v.graph = None;
            }
        }
        Ok(())
    }

    // Invalidate a possibly-stale captured verify graph: its pack bakes the
    // journal row0 pointer of the Verify that captured it.
    #[cfg(feature = "rocm-iq3")]
    pub(in crate::gpu) fn drop_verify_graph(&mut self) -> Result<()> {
        if self
            .whole_decode
            .verify
            .as_ref()
            .is_some_and(|v| v.graph.is_some())
        {
            self.stream.synchronize()?;
            if let Some(v) = &mut self.whole_decode.verify {
                v.graph = None;
            }
        }
        Ok(())
    }

    // Capture instantiate failed before any launch: drain captured state and
    // fall back to the eager body until the device can capture again.
    #[cfg(feature = "rocm-iq3")]
    pub(in crate::gpu) fn drain_whole_decode(&mut self) -> Result<()> {
        self.stream.synchronize()?;
        self.whole_decode.graphs = std::array::from_fn(|_| None);
        if let Some(v) = &mut self.whole_decode.verify {
            v.graph = None;
        }
        self.whole_decode.enabled = false;
        Ok(())
    }

    // Drain in-flight verify replays and readbacks, then drop the executable
    // and its buffers. Call before dropping the Undo journal whose row0
    // pointer the captured graph baked in.
    #[cfg(feature = "rocm-iq3")]
    pub(in crate::gpu) fn release_verify(&mut self) -> Result<()> {
        if self.whole_decode.verify.is_some() {
            self.stream.synchronize()?;
            self.whole_decode.verify = None;
        }
        Ok(())
    }
}
