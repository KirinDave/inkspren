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

const GROUP_WIDTH: usize = 4;

// Sum of ceil(assignments[e] / GROUP_WIDTH) over at most NEXP populated experts.
fn max_tiles(assignments: usize) -> usize {
    let populated = assignments.min(super::model::NEXP);
    (assignments + (GROUP_WIDTH - 1) * populated) / GROUP_WIDTH
}

struct Projection {
    direct: HipFunction,
    indirect: HipFunction,
    grouped: HipFunction,
    grouped_indirect: HipFunction,
}

impl Projection {
    fn kernel(&self, grouped: bool, indirect: bool) -> &HipFunction {
        match (grouped, indirect) {
            (false, false) => &self.direct,
            (false, true) => &self.indirect,
            (true, false) => &self.grouped,
            (true, true) => &self.grouped_indirect,
        }
    }
}

pub(super) struct NativeExperts {
    stream: Arc<HipStream>,
    gu: [Projection; 4],
    down: [Projection; 2],
    reduce: HipFunction,
    route_group: HipFunction,
    assignments: HipSlice<u32>,
    tiles: HipSlice<u32>,
    tile_count: HipSlice<u32>,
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
                grouped: module.load_function(&format!("k_grouped_{name}_direct"))?,
                grouped_indirect: module.load_function(&format!("k_grouped_{name}_indirect"))?,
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
            route_group: module.load_function("k_routed_group")?,
            assignments: stream.alloc_zeros(slots)?,
            tiles: stream.alloc_zeros(max_tiles(slots) * 3)?,
            tile_count: stream.alloc_zeros(1)?,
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
        let grouped = tokens > 1;
        let assignments = u32::try_from(rows.tokens * TOPK)?;
        let indirect = addresses.is_some();
        let tiles = u32::try_from(max_tiles(assignments as usize))?;
        let proj_y = if grouped { tiles } else { TOPK as u32 };
        let inv_beta = beta.recip();
        let inv_linear_beta = linear_beta.recip();
        // All scratch belongs to this stream. Each valid reduction operand is published in its original slot.
        unsafe {
            if grouped {
                stream
                    .launch_builder(&self.route_group)
                    .arg(&*arena)
                    .arg(&row)
                    .arg(&assignments)
                    .arg(&mut self.assignments)
                    .arg(&mut self.tiles)
                    .arg(&mut self.tile_count)
                    .launch(LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            let mut call = stream.launch_builder(self.gu[gi].kernel(grouped, indirect));
            call.arg(&gu_ptr)
                .arg(&table)
                .arg(&gscale)
                .arg(&*arena)
                .arg(&mut self.act)
                .arg(&row)
                .arg(&beta)
                .arg(&linear_beta)
                .arg(&inv_beta)
                .arg(&inv_linear_beta);
            if grouped {
                call.arg(&self.assignments)
                    .arg(&self.tiles)
                    .arg(&self.tile_count);
            }
            call.launch(grid((FF / 4) as u32, proj_y, 1))?;

            let mut call = stream.launch_builder(self.down[di].kernel(grouped, indirect));
            call.arg(&down_ptr).arg(&table);
            if !grouped {
                call.arg(&*arena);
            }
            call.arg(&self.act).arg(&mut self.projected);
            if grouped {
                call.arg(&self.assignments)
                    .arg(&self.tiles)
                    .arg(&self.tile_count);
            } else {
                call.arg(&row);
            }
            call.launch(grid((E / 4) as u32, proj_y, 1))?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rocm::{Engine, SessionKind};

    #[test]
    fn grouped_tile_bound_includes_sparse_tail() {
        assert_eq!(max_tiles(32), 32);
        assert_eq!(max_tiles(128), 128);
        assert_eq!(max_tiles(2048), 608);
        // One token above each four-wide tile maximizes rounding slack.
        let counts = (0..128).map(|e| if e < 8 { 17usize } else { 13 });
        let total = counts.clone().sum();
        assert_eq!(
            counts.map(|n| n.div_ceil(4)).sum::<usize>(),
            max_tiles(total)
        );
    }

    #[test]
    #[ignore = "requires the guarded gfx1201 slot and canonical IQ3 GGUF"]
    fn grouped_matches_reversed_singletons() -> Result<()> {
        use crate::rocm::model::RuntimeExperts;
        const BATCH: usize = 16;
        let model = std::env::var("INK_TEST_IQ3_MODEL")?;
        assert_eq!(std::env::var("INK_IQ3_EXPERTS").as_deref(), Ok("native"));
        let mut e = Engine::load(
            &model,
            128,
            0,
            SessionKind::Command,
            crate::guidance::Guidance::Off,
        )?;
        let stride = e.arena.stride as usize;
        assert!(e.prefill_width >= BATCH);
        let x = e.arena.fin as usize;
        let routes = e.arena.sel_log as usize;
        let y = e.arena.part as usize;
        let mut exercised = [false; 5];
        for (layer, metadata) in e.model.layers.iter().enumerate() {
            let RuntimeExperts::Iq3(experts) = &metadata.experts else {
                unreachable!()
            };
            use crate::gguf::{T_IQ2_S, T_IQ2_XS, T_IQ2_XXS, T_IQ3_XXS};
            let family = match experts {
                Iq3Experts::Unscaled { .. } => 4,
                Iq3Experts::Scaled { gu, .. } => match gu.matrix().ty {
                    T_IQ2_XXS => 0,
                    T_IQ2_XS => 1,
                    T_IQ2_S => 2,
                    T_IQ3_XXS => 3,
                    _ => unreachable!(),
                },
            };
            if exercised[family] {
                continue;
            }
            exercised[family] = true;
            for t in 0..BATCH {
                let base = (BATCH - 1 - t) * stride;
                let input: Vec<f32> = (0..E)
                    .map(|i| (((i * 71 + t * 29) % 211) as f32 - 105.0) / 128.0)
                    .collect();
                let mut route = [0.0f32; 2 * TOPK];
                // Include expert 127 (four full tiles), expert 1 (ragged tile),
                // and many singleton tiles. Keep each token's route slots distinct.
                route[(t + 2) % TOPK] = 127.0;
                let mut j = 0;
                for s in 0..TOPK {
                    if s != (t + 2) % TOPK {
                        route[s] = if t < 3 && j == 0 {
                            1.0
                        } else {
                            (2 + t * 7 + j) as f32
                        };
                        j += 1;
                    }
                    route[s + TOPK] = (s + 1) as f32 / 36.0;
                }
                e.device
                    .stream
                    .memcpy_htod(&input, &mut e.device.act.slice_mut(base + x..base + x + E))?;
                e.device.stream.memcpy_htod(
                    &route,
                    &mut e
                        .device
                        .act
                        .slice_mut(base + routes..base + routes + 2 * TOPK),
                )?;
                e.device.iq3_experts(
                    &e.model,
                    layer,
                    experts,
                    ExpertRows {
                        x: base + x,
                        routes: base + routes,
                        y: base + y,
                        stride: -(stride as i32),
                        tokens: 1,
                    },
                    None,
                    false,
                )?;
            }
            e.device.check_experts()?;
            let read = |e: &Engine| -> Result<Vec<Vec<u32>>> {
                (0..BATCH)
                    .map(|t| {
                        let base = (BATCH - 1 - t) * stride + y;
                        let vals = e
                            .device
                            .stream
                            .clone_dtoh(&e.device.act.slice(base..base + E))?;
                        assert!(vals.iter().all(|x| x.is_finite()));
                        Ok(vals.into_iter().map(f32::to_bits).collect())
                    })
                    .collect()
            };
            let scalar = read(&e)?;
            let oldest = (BATCH - 1) * stride;
            e.device.iq3_experts(
                &e.model,
                layer,
                experts,
                ExpertRows {
                    x: oldest + x,
                    routes: oldest + routes,
                    y: oldest + y,
                    stride: -(stride as i32),
                    tokens: BATCH,
                },
                None,
                false,
            )?;
            e.device.check_experts()?;
            for (t, (want, actual)) in scalar.iter().zip(read(&e)?).enumerate() {
                assert_eq!(
                    want.iter().zip(&actual).position(|(a, b)| a != b),
                    None,
                    "layer {layer} token {t}"
                );
            }
            eprintln!("[native IQ3 witness] layer {layer} family {family}: {BATCH} reversed output rows exact");
        }
        assert_eq!(exercised, [true; 5]);
        Ok(())
    }
}
