use super::{Device, RuntimeModel, WeightStorage};
use crate::gpu::{decode_graph::DecodeGraph, Result};

#[cfg(all(feature = "rocm", feature = "iq3"))]
use crate::gpu::schedule::verify_graph::{VerifyKey, WIDTH as VERIFY_MAX_WIDTH};

#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(in crate::gpu) const VERIFY_GRAPH_SLOTS: usize = VERIFY_MAX_WIDTH - 1;

#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(in crate::gpu) struct VerifyBuffers {
    // Drop executables before they can lose any of their operands.
    // Indexed by `width - 2` for widths `2..=VERIFY_MAX_WIDTH`.
    pub graphs: [Option<(VerifyKey, DecodeGraph)>; VERIFY_GRAPH_SLOTS],
    pub table: std::sync::Arc<crate::gpu::driver::Buffer<u8>>,
    pub proposals: crate::gpu::driver::Buffer<u32>,
    pub metadata: crate::gpu::driver::Buffer<u32>,
    pub receipt: crate::gpu::driver::Buffer<u32>,
    pub builds: u64,
    pub replays: u64,
}

#[cfg(all(feature = "rocm", feature = "iq3"))]
impl VerifyBuffers {
    pub(in crate::gpu) fn has_graphs(&self) -> bool {
        self.graphs.iter().any(Option::is_some)
    }

    pub(in crate::gpu) fn clear_graphs(&mut self) {
        self.graphs = std::array::from_fn(|_| None);
    }
}

#[cfg(all(feature = "serve", all(feature = "rocm", feature = "iq3")))]
impl VerifyBuffers {
    pub(in crate::gpu) const DEVICE_BYTES: usize =
        (VERIFY_MAX_WIDTH + 8 * VERIFY_MAX_WIDTH + crate::gpu::schedule::verify_graph::RECEIPT_WORDS) * size_of::<u32>();

    pub(in crate::gpu) fn for_sequence(&self, stream: &std::sync::Arc<crate::gpu::driver::Stream>) -> Result<Self> {
        Ok(Self {
            graphs: std::array::from_fn(|_| None),
            table: self.table.clone(),
            proposals: stream.alloc_zeros(VERIFY_MAX_WIDTH)?,
            metadata: stream.alloc_zeros(8 * VERIFY_MAX_WIDTH)?,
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
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(in crate::gpu) verify: Option<VerifyBuffers>,
}

impl Default for WholeDecode {
    fn default() -> Self {
        Self {
            graphs: std::array::from_fn(|_| None),
            enabled: false,
            builds: 0,
            replays: 0,
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            verify: None,
        }
    }
}

impl Device {
    pub(in crate::gpu) fn can_capture_whole_decode(&self) -> bool {
        self.whole_decode.enabled
            && self.wide.is_none()
            && !self.policy_armed()
            && !self.implants.has_persona()
            && matches!(&self.weights,
                WeightStorage::Iq3 { backend, spill: None, .. } if backend.mode().uses_native(true, 1))
    }

    /// The eager verifier also supports cold banks: routing, uploads and the
    /// expert kernels execute in order at each visit on the same stream.
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(in crate::gpu) fn can_verify_native(&self) -> bool {
        self.wide.is_none()
            && matches!(&self.weights, WeightStorage::Iq3 { backend, sets, .. }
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
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        let has_graph = has_graph
            || self
                .whole_decode
                .verify
                .as_ref()
                .is_some_and(VerifyBuffers::has_graphs);
        if has_graph {
            self.stream.synchronize()?;
            self.whole_decode.graphs = std::array::from_fn(|_| None);
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            if let Some(v) = &mut self.whole_decode.verify {
                v.clear_graphs();
            }
        }
        Ok(())
    }

    // Invalidate possibly-stale captured verify graphs: their packs bake the
    // journal row0 pointer of the Verify that captured them.
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(in crate::gpu) fn drop_verify_graph(&mut self) -> Result<()> {
        if self
            .whole_decode
            .verify
            .as_ref()
            .is_some_and(VerifyBuffers::has_graphs)
        {
            self.stream.synchronize()?;
            if let Some(v) = &mut self.whole_decode.verify {
                v.clear_graphs();
            }
        }
        Ok(())
    }

    // Capture instantiate failed before any launch: drain captured state and
    // fall back to the eager body until the device can capture again.
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(in crate::gpu) fn drain_whole_decode(&mut self) -> Result<()> {
        self.stream.synchronize()?;
        self.whole_decode.graphs = std::array::from_fn(|_| None);
        if let Some(v) = &mut self.whole_decode.verify {
            v.clear_graphs();
        }
        self.whole_decode.enabled = false;
        Ok(())
    }

    // Drain in-flight verify replays and readbacks, then drop the executable
    // and its buffers. Call before dropping the Undo journal whose row0
    // pointer the captured graph baked in.
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(in crate::gpu) fn release_verify(&mut self) -> Result<()> {
        if self.whole_decode.verify.is_some() {
            self.stream.synchronize()?;
            self.whole_decode.verify = None;
        }
        Ok(())
    }
}
