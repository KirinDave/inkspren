use super::iq3_bridge::{stack_span, ExpertRows};
use super::model::{
    Iq3Experts, RuntimeExperts, RuntimeModel, E, FF, LOOP_END, LOOP_START, NEXP, N_PHYS, TOPK,
};
use super::native_experts::ExpertAddress;
use super::Result;
use rocmrc::{DevicePtr, HipFunction, HipSlice, HipStream, LaunchConfig, PushKernelArg};
use std::{ops::Range, sync::Arc};

const MASK_WORDS: usize = NEXP / u32::BITS as usize;
const _: () = assert!(NEXP == 128);

#[derive(Clone)]
pub(super) struct Bank {
    dense: usize,
    size: usize,
    stacks: [Stack; 2],
}

#[derive(Clone)]
struct Stack {
    at: usize,
    stride: usize,
    guard: Range<usize>,
}

impl Bank {
    fn bind(weights: &Iq3Experts, size: usize) -> Result<Self> {
        let (gu, down) = match *weights {
            Iq3Experts::Scaled { gu, down, .. } => (gu.matrix(), down.matrix()),
            Iq3Experts::Unscaled { gu, down } => (gu.matrix(), down.matrix()),
        };
        let gu = (stack_span(gu, E, size)?, gu.expert_bytes as usize);
        let down = (stack_span(down, FF, size)?, down.expert_bytes as usize);
        if gu.0.end > down.0.start || down.0.end.next_multiple_of(128) != size {
            return Err("IQ3 expert stacks must form the tail of their weight set".into());
        }
        let dense = gu.0.start;
        let stack = |(range, stride): (Range<usize>, usize)| Stack {
            at: range.start - dense,
            stride,
            guard: range.start - dense + stride * NEXP..range.end - dense,
        };
        Ok(Self {
            dense,
            size: size - dense,
            stacks: [stack(gu), stack(down)],
        })
    }

    pub(super) fn dense_bytes(&self) -> usize {
        self.dense
    }
}

pub(super) struct Placement {
    pub(super) banks: [Option<Bank>; N_PHYS],
    pub(super) stage_bytes: usize,
}

impl Placement {
    pub(super) fn plan(model: &RuntimeModel, budget: usize) -> Result<Option<Self>> {
        let total: usize = model
            .weights
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != super::model::EMBED_SET)
            .map(|(_, w)| w.size())
            .sum();
        if total <= budget {
            return Ok(None);
        }

        let mut banks = Vec::with_capacity(N_PHYS);
        for (index, layer) in model.layers.iter().enumerate() {
            let RuntimeExperts::Iq3(ref experts) = layer.experts else {
                unreachable!("IQ3 placement requires IQ3 weights");
            };
            banks.push(Bank::bind(experts, model.weights[index].size())?);
        }
        let sizes: [usize; N_PHYS] = std::array::from_fn(|i| banks[i].size);
        let fixed = total - sizes.iter().sum::<usize>();
        let available = budget.saturating_sub(Spill::metadata_bytes());
        let (cold, stage_bytes) = select_banks(sizes, fixed, available).ok_or_else(|| format!(
            "IQ3 weights need {fixed} resident dense bytes plus {} bytes of bounded expert staging (weight budget {budget})",
            sizes.iter().copied().max().unwrap() + Spill::metadata_bytes()
        ))?;
        let mut banks = banks.into_iter();
        Ok(Some(Self {
            banks: std::array::from_fn(|i| {
                let bank = banks.next().unwrap();
                cold[i].then_some(bank)
            }),
            stage_bytes,
        }))
    }
}

fn select_banks<const N: usize>(
    sizes: [usize; N],
    fixed: usize,
    available: usize,
) -> Option<([bool; N], usize)> {
    let mut cold = [true; N];
    let largest = |cold: &[bool; N]| {
        sizes
            .iter()
            .zip(cold)
            .filter_map(|(&bytes, &cold)| cold.then_some(bytes))
            .max()
            .unwrap_or(0)
    };
    let mut stage = largest(&cold);
    let mut resident = fixed;
    if resident + stage > available {
        return None;
    }
    for i in (LOOP_START..LOOP_END)
        .filter(|&i| i < N)
        .chain((0..N).filter(|i| !(LOOP_START..LOOP_END).contains(i)))
    {
        cold[i] = false;
        let next_stage = largest(&cold);
        if resident + sizes[i] + next_stage <= available {
            resident += sizes[i];
            stage = next_stage;
        } else {
            cold[i] = true;
        }
    }
    Some((cold, stage))
}

#[derive(Default, Clone, Copy, Debug)]
pub(super) struct Traffic {
    pub calls: u64,
    pub hits: u64,
    pub misses: u64,
    pub bytes: u64,
}

pub(super) struct Spill {
    banks: [Option<Bank>; N_PHYS],
    mask: HipSlice<u32>,
    stage: HipSlice<u8>,
    table: HipSlice<ExpertAddress>,
    layer: Option<usize>,
    loaded: u128,
    pub(super) traffic: Traffic,
}

impl Spill {
    fn metadata_bytes() -> usize {
        (MASK_WORDS + 1) * size_of::<u32>() + NEXP * size_of::<ExpertAddress>()
    }

    pub(super) fn new(stream: &Arc<HipStream>, layout: Placement) -> Result<Self> {
        Ok(Self {
            banks: layout.banks,
            mask: stream.alloc_zeros(MASK_WORDS + 1)?,
            stage: unsafe { stream.alloc(layout.stage_bytes)? },
            table: unsafe { stream.alloc(NEXP)? },
            layer: None,
            loaded: 0,
            traffic: Traffic::default(),
        })
    }

    pub(super) fn cold(&self, layer: usize) -> bool {
        self.banks[layer].is_some()
    }
    pub(super) fn bytes(&self) -> usize {
        self.stage.len()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn stage<'a>(
        &'a mut self,
        stream: &Arc<HipStream>,
        gather: &HipFunction,
        model: &RuntimeModel,
        layer: usize,
        arena: &HipSlice<f32>,
        rows: ExpertRows,
        first: usize,
    ) -> Result<&'a HipSlice<ExpertAddress>> {
        let bank = self.banks[layer].as_ref().unwrap();
        let stride = rows.stride;
        let first = u32::try_from(first)?;
        let count = u32::try_from(rows.tokens)? - first;
        let routes = u32::try_from(rows.routes)?;
        stream.memset_zeros(&mut self.mask)?;
        unsafe {
            stream
                .launch_builder(gather)
                .arg(arena)
                .arg(&routes)
                .arg(&stride)
                .arg(&first)
                .arg(&count)
                .arg(&mut self.mask)
                .launch(LaunchConfig {
                    grid_dim: ((count * TOPK as u32).div_ceil(128), 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        // This blocking mask read follows the previous consumer and the current router
        // on their owning stream. It retires previous use before stage/table overwrite.
        let mut mask = [0u32; MASK_WORDS + 1];
        stream.memcpy_dtoh(&self.mask, &mut mask[..])?;
        if mask[MASK_WORDS] != 0 {
            return Err("invalid IQ3 route before expert staging".into());
        }
        let want = mask[..MASK_WORDS]
            .iter()
            .enumerate()
            .fold(0u128, |all, (i, &word)| {
                all | (u128::from(word) << (i * 32))
            });
        let previous = if self.layer == Some(layer) {
            self.loaded
        } else {
            0
        };
        let missing = want & !previous;
        let loaded = previous | want;
        if self.layer != Some(layer) || missing != 0 {
            // On an interrupted upload conservatively invalidate the whole stage.
            self.layer = None;
            self.loaded = 0;
            for stack in &bank.stacks {
                stream.memset_zeros(&mut self.stage.slice_mut(stack.guard.clone()))?;
                for experts in super::device::expert_runs(missing) {
                    let start = stack.at + experts.start * stack.stride;
                    let end = stack.at + experts.end * stack.stride;
                    let src =
                        model.weights[layer].packed_span(&model.g, bank.dense + start, end - start);
                    stream.memcpy_htod(src, &mut self.stage.slice_mut(start..end))?;
                    self.traffic.bytes += (end - start) as u64;
                }
            }
            let (base, _stage_borrow) = self.stage.device_ptr(stream);
            let table: [ExpertAddress; NEXP] = std::array::from_fn(|expert| {
                let addr = |stack: &Stack| {
                    if loaded & (1u128 << expert) == 0 {
                        0
                    } else {
                        base as u64 + (stack.at + expert * stack.stride) as u64
                    }
                };
                ExpertAddress {
                    gu: addr(&bank.stacks[0]),
                    down: addr(&bank.stacks[1]),
                }
            });
            stream.memcpy_htod(&table[..], &mut self.table)?;
            self.layer = Some(layer);
            self.loaded = loaded;
        }
        self.traffic.calls += 1;
        self.traffic.hits += (want & previous).count_ones() as u64;
        self.traffic.misses += missing.count_ones() as u64;
        Ok(&self.table)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_counts_shared_stage_and_prioritizes_loop_layers() {
        // One cold bank alone has no net capacity benefit.
        assert_eq!(select_banks([5], 100, 104), None);
        let (cold, stage) = select_banks([10, 15, 20, 25, 30, 35, 40, 45], 100, 240).unwrap();
        assert!(!cold[6] && !cold[7]);
        let sizes = [10, 15, 20, 25, 30, 35, 40, 45];
        assert_eq!(
            stage,
            sizes
                .into_iter()
                .zip(cold)
                .filter_map(|(x, c)| c.then_some(x))
                .max()
                .unwrap()
        );
        assert!(
            100 + stage
                + sizes
                    .into_iter()
                    .zip(cold)
                    .filter_map(|(x, c)| (!c).then_some(x))
                    .sum::<usize>()
                <= 240
        );
        assert_eq!(
            select_banks([10, 20, 30], 100, 130),
            Some(([true, true, true], 30))
        );
    }

    #[test]
    #[ignore = "requires INK_TEST_IQ3_MODEL; CPU-only"]
    fn physical_spill_layout_matches_gguf() -> Result<()> {
        let model = RuntimeModel::load_runtime(&std::env::var("INK_TEST_IQ3_MODEL")?)?;
        assert!(model.is_iq3());
        let full: usize = model
            .weights
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != super::super::model::EMBED_SET)
            .map(|(_, w)| w.size())
            .sum();
        assert!(Placement::plan(&model, full)?.is_none());
        for (layer, bound) in model.layers.iter().enumerate() {
            let RuntimeExperts::Iq3(ref weights) = bound.experts else {
                unreachable!()
            };
            let set = &model.weights[layer];
            let bank = Bank::bind(weights, set.size())?;
            for (suffix, stack) in ["gate_up", "down"].into_iter().zip(bank.stacks) {
                let name = format!("blk.{layer}.ffn_{suffix}_exps.weight");
                let tensor = model.g.opt(&name).unwrap();
                for expert in [0, 1, 127] {
                    let got = set.packed_span(
                        &model.g,
                        bank.dense + stack.at + expert * stack.stride,
                        stack.stride,
                    );
                    let source = tensor.file_off as usize + expert * stack.stride;
                    assert_eq!(got, model.g.span(source, stack.stride));
                }
                let mut guard = vec![0xff; stack.guard.len()];
                set.pack_range(&model.g, bank.dense + stack.guard.start, &mut guard);
                assert!(guard.iter().all(|&byte| byte == 0));
            }
        }
        // Budget deliberately constrains the CPU plan only, with no allocation.
        let budget = 8 * (1 << 30);
        let p = Placement::plan(&model, budget)?.unwrap();
        let cold: Vec<_> = p
            .banks
            .iter()
            .enumerate()
            .filter_map(|(i, b)| b.as_ref().map(|_| i))
            .collect();
        assert!(cold.len() >= 2 && cold.iter().all(|i| !(LOOP_START..LOOP_END).contains(i)));
        let resident = full - p.banks.iter().flatten().map(|b| b.size).sum::<usize>();
        assert!(resident + p.stage_bytes + Spill::metadata_bytes() <= budget);
        eprintln!(
            "IQ3 full {full}, resident {resident}, stage {}, cold {cold:?}",
            p.stage_bytes
        );
        Ok(())
    }
}
