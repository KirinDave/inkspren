use super::iq3_bridge::{stack_span, ExpertRows};
use super::model::{Iq3Experts, E, FF, TOPK};
use super::Result;
use rocmrc::hiprtc::Hsaco;
use rocmrc::{DevicePtr, HipFunction, HipSlice, HipStream, LaunchConfig, PushKernelArg};
use std::sync::Arc;

#[repr(C)]
struct Rows {
    x: u32,
    routes: u32,
    y: u32,
    stride: i32,
}

// Matches the 16-byte kernel parameter in routed_gu.hip.
unsafe impl rocmrc::DeviceRepr for Rows {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct ExpertAddress {
    pub gu: u64,
    pub down: u64,
}

unsafe impl rocmrc::DeviceRepr for ExpertAddress {}

const _: () = assert!(size_of::<ExpertAddress>() == 16 && align_of::<ExpertAddress>() == 8);

struct Projection {
    direct: HipFunction,
    indirect: HipFunction,
}

impl Projection {
    fn for_addresses(&self, addresses: Option<&HipSlice<ExpertAddress>>) -> &HipFunction {
        if addresses.is_some() {
            &self.indirect
        } else {
            &self.direct
        }
    }
}

pub(super) struct NativeExperts {
    stream: Arc<HipStream>,
    gu: [Projection; 4],
    down: [Projection; 2],
    reduce: HipFunction,
    act: HipSlice<f32>,
    projected: HipSlice<f32>,
    failed: HipSlice<u32>,
    capacity: usize,
}

impl NativeExperts {
    pub fn new(stream: &Arc<HipStream>, capacity: usize) -> Result<Self> {
        let ctx = stream.context();
        let module = ctx.load_module(Hsaco::from_binary(
            include_bytes!(concat!(env!("OUT_DIR"), "/routed_gu.hsaco")).to_vec(),
            ctx.gfx_version()?,
        ))?;
        let projection = |name: &str| -> Result<Projection> {
            Ok(Projection {
                direct: module.load_function(&format!("k_routed_{name}_direct"))?,
                indirect: module.load_function(&format!("k_routed_{name}_indirect"))?,
            })
        };
        let slots = capacity * TOPK;
        Ok(Self {
            stream: stream.clone(),
            gu: [
                projection("gu_iq2_xxs")?,
                projection("gu_iq2_xs")?,
                projection("gu_iq2_s")?,
                projection("gu_iq3_xxs")?,
            ],
            down: [projection("down_nvfp4")?, projection("down_iq4_nl")?],
            reduce: module.load_function("k_routed_reduce")?,
            act: stream.alloc_zeros(slots * FF)?,
            projected: stream.alloc_zeros(slots * E)?,
            failed: stream.alloc_zeros(1)?,
            capacity,
        })
    }

    pub fn check(&self) -> Result<()> {
        let mut failed = [0u32];
        self.stream.memcpy_dtoh(&self.failed, &mut failed[..])?;
        if failed[0] != 0 {
            return Err(
                "native IQ3 experts encountered an invalid route or non-finite projection".into(),
            );
        }
        Ok(())
    }

    pub fn reset(&mut self) -> Result<()> {
        self.stream.memset_zeros(&mut self.failed)?;
        Ok(())
    }

    /// All producers, consumers and buffer retirement are on `stream`.
    /// Indirect addresses are indexed by physical ID and must point to allocations owned
    /// through the last queued use. The allocator may not retire them before a stream fence.
    /// In addressed mode `weights` is not accessed.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn submit(
        &mut self,
        weights: &HipSlice<u8>,
        pb: &HipSlice<u8>,
        experts: &Iq3Experts,
        arena: &mut HipSlice<f32>,
        rows: ExpertRows,
        beta: f32,
        linear_beta: f32,
        addresses: Option<&HipSlice<ExpertAddress>>,
    ) -> Result<()> {
        use super::model::GateUpProjection::*;
        let stream = &self.stream;
        rows.validate(arena.len(), self.capacity)?;
        let (gu, down, gi, di, gscale, dscale) = match *experts {
            Iq3Experts::Scaled {
                gu,
                gu_scale,
                down,
                down_scale,
            } => {
                let gi = match gu {
                    Iq2Xxs(_) => 0,
                    Iq2Xs(_) => 1,
                    Iq2S(_) => 2,
                    Iq3Xxs(_) => 3,
                };
                (
                    gu.matrix(),
                    down.matrix(),
                    gi,
                    0,
                    Some(gu_scale),
                    Some(down_scale),
                )
            }
            Iq3Experts::Unscaled { gu, down } => (gu.matrix(), down.matrix(), 3, 1, None, None),
        };
        let mut gu_ptr = 0u64;
        let mut down_ptr = 0u64;
        let _weight_reads = if addresses.is_none() {
            let gu = stack_span(gu, E, weights.len())?;
            let down = stack_span(down, FF, weights.len())?;
            let (base, guard) = weights.device_ptr(stream);
            gu_ptr = base as u64 + gu.start as u64;
            down_ptr = base as u64 + down.start as u64;
            Some(guard)
        } else {
            None
        };
        let (parameters, _pb_read) = pb.device_ptr(stream);
        let scale = |scale: Option<super::model::ExpertScale>| -> u64 {
            scale.map_or(0, |s| parameters as u64 + u64::from(s.pb_offset()))
        };
        let gscale = scale(gscale);
        let dscale = scale(dscale);
        let mut table = 0u64;
        let _table_read = addresses.map(|records| {
            assert_eq!(records.len(), super::model::NEXP);
            let (ptr, guard) = records.device_ptr(stream);
            table = ptr as u64;
            guard
        });
        let tokens = u32::try_from(rows.tokens)?;
        let row = Rows {
            x: u32::try_from(rows.x)?,
            routes: u32::try_from(rows.routes)?,
            y: u32::try_from(rows.y)?,
            stride: rows.stride,
        };
        let grid = |x, y, z| LaunchConfig {
            grid_dim: (x, y, z),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        // Scratch is disjoint from the arena; every projected element is written on each visit.
        unsafe {
            stream
                .launch_builder(self.gu[gi].for_addresses(addresses))
                .arg(&gu_ptr)
                .arg(&table)
                .arg(&gscale)
                .arg(&*arena)
                .arg(&mut self.act)
                .arg(&row)
                .arg(&beta)
                .arg(&linear_beta)
                .arg(&beta.recip())
                .arg(&linear_beta.recip())
                .launch(grid((FF / 4) as u32, TOPK as u32, tokens))?;
            stream
                .launch_builder(self.down[di].for_addresses(addresses))
                .arg(&down_ptr)
                .arg(&table)
                .arg(&*arena)
                .arg(&self.act)
                .arg(&mut self.projected)
                .arg(&row)
                .launch(grid((E / 4) as u32, TOPK as u32, tokens))?;
            stream
                .launch_builder(&self.reduce)
                .arg(&dscale)
                .arg(&self.projected)
                .arg(arena)
                .arg(&mut self.failed)
                .arg(&row)
                .launch(grid((E / 128) as u32, tokens, 1))?;
        }
        Ok(())
    }
}
