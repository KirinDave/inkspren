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
    pub(super) from_pb: u32,
    pub(super) pad: [u32; 2],
}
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
    pub(super) pad: u32,
    pub(super) seg: [Seg; 12],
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
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct CombineArgs {
    pub(super) part_off: u32,
    pub(super) nsplit: u32,
    pub(super) gate_off: u32,
    pub(super) out_off: u32,
}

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
pub(super) struct ArgPack([u8; 1024]);
// The ABI is an array of initialized bytes, aligned like the C++ ArgPack.
unsafe impl rocmrc::DeviceRepr for ArgPack {}

// Safety: POD argument layouts contain no padding or pointers.
pub(super) unsafe trait Argument: Copy {}
macro_rules! arguments {
    ($($ty:ty : $size:literal),+ $(,)?) => {$ (
        const _: () = assert!(size_of::<$ty>() == $size && align_of::<$ty>() == 4);
        unsafe impl Argument for $ty {}
    )+};
}
arguments!(EmbedArgs:32, MixJob:200, MvArgs:992, CtrlArgs:176,
           AttnArgs:136, CombineArgs:16, MoeArgs:112, MoeBatchArgs:128, NormArgs:80, ArgmaxArgs:32);

impl ArgPack {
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
