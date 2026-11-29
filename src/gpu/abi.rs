#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct EmbedArgs {
    pub(super) emb_lo: u32,
    pub(super) emb_hi: u32,
    pub(super) row_bytes: u32,
    pub(super) norm_off: u32,
    pub(super) out0: u32,
    pub(super) out1: u32,
    pub(super) tok_index: u32,
    pub(super) eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct MixJob {
    pub(super) n_s: u32,
    pub(super) n_q: u32,
    pub(super) s_off: [u32; 6],
    pub(super) q_off: i32,
    pub(super) out_off: [u32; 4],
    pub(super) norm_off: [i32; 4],
    pub(super) eps: f32,
    pub(super) tstride: u32,
    pub(super) ncopy: [[i32; 3]; 4],
    pub(super) ntok: u32,
    pub(super) hcopy: [[i32; 3]; 4],
    pub(super) hout: [i32; 4],
    pub(super) hstride: u32,
    pub(super) nof32: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct Seg {
    pub(super) w_lo: u32,
    pub(super) w_hi: u32,
    pub(super) row_bytes: u32,
    pub(super) wtype: u32,
    pub(super) nrows: u32,
    pub(super) k: u32,
    pub(super) tg_start: u32,
    pub(super) in_off: u32,
    pub(super) in2_off: i32,
    pub(super) norm_off: i32,
    pub(super) ss_off: i32,
    pub(super) ss_n: i32,
    pub(super) out_off: u32,
    pub(super) epi: u32,
    pub(super) res_off: i32,
    pub(super) cs_off: u32,
    pub(super) convw_off: u32,
    pub(super) weight_src: u32,
    pub(super) pad: [u32; 2],
}
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct EmbedBatchArgs {
    pub(super) row_bytes: u32,
    pub(super) norm_off: u32,
    pub(super) out0: u32,
    pub(super) arena_stride: u32,
    pub(super) tokens: u32,
    pub(super) eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct AttnPostArgs {
    pub(super) out_off: u32,
    pub(super) res_off: i32,
    pub(super) cs_off: u32,
    pub(super) convw_off: u32,
    pub(super) arena_stride: u32,
    pub(super) tokens: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct AttnPostParArgs {
    pub(super) in_off: u32,
    pub(super) out_off: u32,
    pub(super) res_off: i32,
    pub(super) cs_off: u32,
    pub(super) convw_off: u32,
    pub(super) arena_stride: u32,
    pub(super) tokens: u32,
}
pub(super) const MV_WEIGHT_PB: u32 = 1;
const _: () = assert!(std::mem::offset_of!(Seg, weight_src) == 68);

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct MvArgs {
    pub(super) nseg: u32,
    pub(super) eps: f32,
    pub(super) post: u32,
    pub(super) ctr: u32,
    pub(super) bias_off: u32,
    pub(super) sel_off: u32,
    pub(super) wscale: f32,
    pub(super) tstride: u32,
    pub(super) seg: [Seg; 12],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct FfnRouterArgs {
    pub(super) router: Seg,
    pub(super) ss_off: u32,
    pub(super) norm_w: u32,
    pub(super) expert_x_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct MvQ8Args {
    pub(super) mv: MvArgs,
    pub(super) tokens: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct CtrlJob {
    pub(super) u_off: u32,
    pub(super) m_off: u32,
    pub(super) d_off: u32,
    pub(super) out_off: u32,
    pub(super) gain_off: u32,
    pub(super) forget_off: u32,
    pub(super) res_out: u32,
    pub(super) ss_off: u32,
    pub(super) norm_w: i32,
    pub(super) ctr: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct CtrlArgs {
    pub(super) n_c: u32,
    pub(super) tstride: u32,
    pub(super) pad: [u32; 2],
    pub(super) job: [CtrlJob; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct AttnArgs {
    pub(super) pos: u32,
    pub(super) nkeys: u32,
    pub(super) first_pos: u32,
    pub(super) ring: u32,
    pub(super) cap: u32,
    pub(super) k_base: u32,
    pub(super) v_base: u32,
    pub(super) cs_off: u32,
    pub(super) q_off: u32,
    pub(super) k_off: u32,
    pub(super) v_off: u32,
    pub(super) r_off: u32,
    pub(super) sink_off: u32,
    pub(super) kdyn_off: i32,
    pub(super) vdyn_off: i32,
    pub(super) part_off: u32,
    pub(super) kconv_w: u32,
    pub(super) vconv_w: u32,
    pub(super) qclip_w: u32,
    pub(super) relclip_w: u32,
    pub(super) relbias_w: u32,
    pub(super) tau: f32,
    pub(super) kps: u32,
    pub(super) nsplit: u32,
    pub(super) ctr: u32,
    pub(super) gate_off: u32,
    pub(super) out_off: u32,
    pub(super) pad: u32,
    pub(super) sp0: u32,
    pub(super) noown: u32,
    pub(super) gstr: u32,
    pub(super) istr: u32,
    pub(super) idx0: u32,
    pub(super) lastbias: f32,
}
#[cfg(all(feature = "serve", all(feature = "rocm", feature = "iq3")))]
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct SharedAttentionArgs {
    pub private_tail: AttnArgs,
    pub seam: u32,
    pub master_k_base: u32,
    pub master_v_base: u32,
    pub master_cap: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct CombineArgs {
    pub(super) part_off: u32,
    pub(super) nsplit: u32,
    pub(super) gate_off: u32,
    pub(super) out_off: u32,
}

// Grouped partitions store kps (a multiple of 32) and nsplit in one word.
pub(super) const PARTITION_SPLIT_MASK: u16 = 0xf;

pub(super) fn pack_partition(kps: u32, nsplit: u32) -> u16 {
    debug_assert!(kps <= u16::MAX as u32 && kps & PARTITION_SPLIT_MASK as u32 == 0);
    debug_assert!(nsplit <= PARTITION_SPLIT_MASK as u32);
    kps as u16 | nsplit as u16
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct FullAttentionArgs {
    pub(super) attn: AttnArgs,
    pub(super) arena_base: u32,
    pub(super) arena_stride: u32,
    pub(super) tokens: u32,
    pub(super) tau: [f32; super::prefill::ATTENTION_PREFILL_WIDTH],
    pub(super) partition: [u16; super::prefill::ATTENTION_PREFILL_WIDTH],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct SlidingAttentionArgs {
    pub(super) chunk: FullAttentionArgs,
    pub(super) kv_stage_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct CombineChunkArgs {
    pub(super) part_off: u32,
    pub(super) gate_off: u32,
    pub(super) out_off: u32,
    pub(super) arena_base: u32,
    pub(super) arena_stride: u32,
    pub(super) nsplit: [u32; super::prefill::ATTENTION_PREFILL_WIDTH],
}

const _: () = {
    assert!(std::mem::offset_of!(FullAttentionArgs, tau) == 148);
    assert!(std::mem::offset_of!(FullAttentionArgs, partition) == 660);
    assert!(std::mem::offset_of!(SlidingAttentionArgs, kv_stage_off) == 916);
    assert!(std::mem::offset_of!(CombineChunkArgs, nsplit) == 20);
    assert!(size_of::<SlidingAttentionArgs>() <= size_of::<ArgPack>());
    assert!(size_of::<CombineChunkArgs>() <= size_of::<ArgPack>());
};

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct MoeArgs {
    pub(super) logits_off: u32,
    pub(super) bias_off: u32,
    pub(super) sel_off: u32,
    pub(super) x_off: u32,
    pub(super) norm_off: i32,
    pub(super) ss_off: i32,
    pub(super) ss_n: i32,
    pub(super) eps: f32,
    pub(super) gu_lo: u32,
    pub(super) gu_hi: u32,
    pub(super) gu_expert_bytes: u32,
    pub(super) gu_row_bytes: u32,
    pub(super) act_off: u32,
    pub(super) wscale: f32,
    pub(super) beta: f32,
    pub(super) lbeta: f32,
    pub(super) dn_lo: u32,
    pub(super) dn_hi: u32,
    pub(super) dn_expert_bytes: u32,
    pub(super) dn_row_bytes: u32,
    pub(super) dn_type: u32,
    pub(super) out_off: u32,
    pub(super) res_off: i32,
    pub(super) cs_off: u32,
    pub(super) convw_off: u32,
    pub(super) pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct MoeBatchArgs {
    pub(super) moe: MoeArgs,
    // f32 offsets: chronological token t lives at arena_base - t * arena_stride.
    pub(super) arena_base: u32,
    pub(super) arena_stride: u32,
    pub(super) token_count: u32,
    pub(super) sum_off: u32,
}

// Matches the by-value 128-byte MoeBatchArgs in decode_common.h.
unsafe impl crate::gpu::driver::DeviceRepr for MoeBatchArgs {}
unsafe impl crate::gpu::driver::DeviceRepr for HotArgs<MoeBatchArgs> {}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct NormJob {
    pub(super) in_off: u32,
    pub(super) out_off: u32,
    pub(super) w_off: u32,
    pub(super) ss_off: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct NormArgs {
    pub(super) n: u32,
    pub(super) nparts: u32,
    pub(super) eps: f32,
    pub(super) tstride: u32,
    pub(super) job: [NormJob; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct ArgmaxArgs {
    pub(super) logits_off: u32,
    pub(super) n: u32,
    pub(super) part_off: u32,
    pub(super) nparts: u32,
    pub(super) out_index: u32,
    pub(super) pad: [u32; 3],
}

#[repr(C, align(16))]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct ArgPack([u8; 1024]);
// The ABI is an array of initialized bytes, aligned like the C++ ArgPack.
unsafe impl crate::gpu::driver::DeviceRepr for ArgPack {}
// ArgPack contains only bytes, so zero is a valid initialized value.
#[cfg(all(feature = "rocm", feature = "iq3"))]
unsafe impl rocmrc::ValidAsZeroBits for ArgPack {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct HotArgs<T> {
    pub(super) hot: [u32; 8],
    pub(super) moe: T,
}

/// # Safety
///
/// POD argument layouts contain no padding or pointers.
pub(super) unsafe trait Argument: Copy {}
macro_rules! arguments {
    ($($ty:ty : $size:literal),+ $(,)?) => {$ (
        const _: () = assert!(size_of::<$ty>() == $size && align_of::<$ty>() == 4);
        unsafe impl Argument for $ty {}
    )+};
}
arguments!(EmbedArgs:32, MixJob:200, MvArgs:992, MvQ8Args:996, FfnRouterArgs:92, CtrlArgs:176,
           AttnArgs:136, CombineArgs:16, MoeArgs:112, MoeBatchArgs:128, NormArgs:80, ArgmaxArgs:32);

arguments!(EmbedBatchArgs:24, AttnPostArgs:24, AttnPostParArgs:28, CombineChunkArgs:532,
           FullAttentionArgs:916, SlidingAttentionArgs:920,
           HotArgs<MoeArgs>:144, HotArgs<MoeBatchArgs>:160);

#[cfg(all(feature = "serve", all(feature = "rocm", feature = "iq3")))]
arguments!(SharedAttentionArgs:152);

impl ArgPack {
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(super) fn with_prefix<T: Argument>(arg: &T, prefix: [u32; 3]) -> Self {
        assert!(size_of::<T>() <= 1008);
        let mut pack = Self::new(std::slice::from_ref(arg));
        for (slot, word) in pack.0[1008..1020].chunks_exact_mut(4).zip(prefix) {
            slot.copy_from_slice(&word.to_ne_bytes());
        }
        pack
    }

    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(super) fn with_verify<T: Argument>(arg: &T, meta: [u32; 2], ring: bool, prefix: [u32; 3]) -> Self {
        assert!(size_of::<T>() <= 984);
        let mut pack = Self::with_prefix(arg, prefix);
        for (slot, word) in pack.0[984..996].chunks_exact_mut(4).zip(meta.into_iter().chain([u32::from(ring)])) {
            slot.copy_from_slice(&word.to_ne_bytes());
        }
        pack
    }

    pub(super) fn new<T: Argument>(values: &[T]) -> Self {
        let len = std::mem::size_of_val(values);
        let mut packed = Self([0; 1024]);
        assert!(len <= packed.0.len());
        // Argument's contract ensures every byte is initialized and pointer-free.
        let bytes = unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), len) };
        packed.0[..len].copy_from_slice(bytes);
        packed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_the_last_wide_swa_row_with_stage_offset_and_zero_tail() {
        const WIDTH: usize = super::super::prefill::ATTENTION_PREFILL_WIDTH;
        let mut tau = [0.; WIDTH];
        let mut partition = [0; WIDTH];
        tau[WIDTH - 1] = 0.125;
        partition[WIDTH - 1] = pack_partition(64, 7);
        let args = SlidingAttentionArgs {
            chunk: FullAttentionArgs {
                attn: AttnArgs::default(),
                arena_base: 127 * 1000,
                arena_stride: 1000,
                tokens: WIDTH as u32,
                tau,
                partition,
            },
            kv_stage_off: 0x1122_3344,
        };
        let packed = ArgPack::new(&[args]);
        assert_eq!(packed.0[656..660], 0.125f32.to_le_bytes());
        assert_eq!(packed.0[914..916], 71u16.to_le_bytes());
        assert_eq!(packed.0[916..920], 0x1122_3344u32.to_le_bytes());
        assert!(packed.0[920..].iter().all(|&b| b == 0));
    }

    #[test]
    fn packs_distinct_jobs_at_the_device_stride() {
        let first = MixJob {
            n_s: 1,
            ..Default::default()
        };
        let second = MixJob {
            n_s: 3,
            ..Default::default()
        };
        let packed = ArgPack::new(&[first, second]);
        let stride = size_of::<MixJob>();
        assert_eq!(&packed.0[..4], &1u32.to_le_bytes());
        assert_eq!(&packed.0[stride..stride + 4], &3u32.to_le_bytes());
        assert!(packed.0[2 * stride..].iter().all(|&b| b == 0));
    }
}
