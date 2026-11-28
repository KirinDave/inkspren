use super::super::model::E;
use super::*;

pub(in crate::gpu) struct AdapterKernels {
    pub(in crate::gpu) payload: Buffer<u8>,
    pub(in crate::gpu) embed: Function,
    pub(in crate::gpu) lora_a: Function,
    pub(in crate::gpu) lora_b: Function,
    pub(in crate::gpu) output: Function,
    pub(in crate::gpu) ctrl_gf: Function,
}

#[repr(C)]
pub(in crate::gpu) struct Embed {
    pub emb_lo: u32,
    pub emb_hi: u32,
    pub row_bytes: u32,
    pub norm_off: u32,
    pub out_off: u32,
    pub token: u32,
    pub channel: u32,
    pub ch_emb_off: u32,
    pub delta_off: u32,
    pub eps: f32,
}
#[repr(C)]
pub(in crate::gpu) struct Lora {
    pub a_off: u32,
    pub b_off: u32,
    pub x_off: u32,
    pub y_off: u32,
    pub rank: u32,
    pub in_dim: u32,
    pub out_dim: u32,
    pub tmp_off: u32,
    pub flags: u32,
    pub scale: f32,
}
#[repr(C)]
pub(in crate::gpu) struct Output {
    pub fin_off: u32,
    pub out_half_off: u32,
    pub channel: u32,
    pub output_slot: u32,
    pub out_ch_emb_off: u32,
    pub head_rank: u32,
    pub head_w1_off: u32,
    pub head_b1_off: u32,
    pub head_w2_off: u32,
}
#[repr(C)]
pub(in crate::gpu) struct CtrlGf {
    pub gain_w: u32,
    pub forget_w: u32,
    pub gh_off: u32,
    pub tmp_gain_off: u32,
    pub tmp_forget_off: u32,
    pub gain_b_off: u32,
    pub forget_b_off: u32,
    pub rank: u32,
    pub u_off: u32,
    pub m_off: u32,
    pub raw_off: u32,
}
// Only 32-bit POD fields, with matching layouts in multistream.hip.
unsafe impl crate::gpu::driver::DeviceRepr for Embed {}
unsafe impl crate::gpu::driver::DeviceRepr for Lora {}
unsafe impl crate::gpu::driver::DeviceRepr for Output {}
unsafe impl crate::gpu::driver::DeviceRepr for CtrlGf {}

const _: () = {
    assert!(size_of::<Embed>() == 40);
    assert!(size_of::<Lora>() == 40);
    assert!(size_of::<Output>() == 36);
    assert!(size_of::<CtrlGf>() == 44);
};

#[cfg(test)]
fn grid(x: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (x, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

impl AdapterKernels {
    pub(in crate::gpu) fn load(stream: &Arc<Stream>, payload: &[u8]) -> Result<Self> {
        let module = crate::gpu::driver::load_module(
            stream.context(),
            include_bytes!(concat!(env!("OUT_DIR"), "/multistream.module")),
        )?;
        let payload: &[u8] = if payload.is_empty() { &[0] } else { payload };
        Ok(Self {
            payload: stream.clone_htod(payload)?,
            embed: module.load_function("k_ms_embed")?,
            lora_a: module.load_function("k_ms_lora_a")?,
            lora_b: module.load_function("k_ms_lora_b")?,
            output: module.load_function("k_ms_out_prep")?,
            ctrl_gf: module.load_function("k_ms_ctrl_gf")?,
        })
    }
}

impl Device {
    pub(in crate::gpu) fn ms_hidden(&self, start: usize) -> Result<Vec<f32>> {
        let mut result = vec![0.0; E];
        self.stream
            .memcpy_dtoh(&self.act.slice(start..start + E), &mut result)?;
        self.stream.synchronize()?;
        Ok(result)
    }
}

#[cfg(test)]
impl Device {
    pub(in crate::gpu) fn ms_lora_witness(&mut self) -> Result<[f32; 3]> {
        // A=[1/2,1,2], B=[2,-1,1/4] across the three original pass slots.
        let half_bits = [0x3800u16, 0x3c00, 0x4000, 0x4000, 0xbc00, 0x3400];
        let payload: Vec<_> = half_bits.into_iter().flat_map(u16::to_le_bytes).collect();
        let ad = AdapterKernels::load(&self.stream, &payload)?;
        let mut got = [0.0; 3];
        for (pass, out) in got.iter_mut().enumerate() {
            self.stream
                .memcpy_htod(&[3.0f32, 4.0, 0.0], &mut self.act.slice_mut(..3))?;
            let args = Lora {
                a_off: (pass * 2) as u32,
                b_off: (6 + pass * 2) as u32,
                x_off: 0,
                y_off: 1,
                rank: 1,
                in_dim: 1,
                out_dim: 1,
                tmp_off: 2,
                flags: 3,
                scale: 0.5,
            };
            let mut dst = self.act.slice_mut(0..3);
            let mut call = self.stream.launch_builder(&ad.lora_a);
            call.arg(&mut dst).arg(&ad.payload).arg(&args);
            unsafe { call.launch(grid(args.rank))? };
            let mut call = self.stream.launch_builder(&ad.lora_b);
            call.arg(&mut dst).arg(&ad.payload).arg(&args);
            unsafe { call.launch(grid(args.out_dim.div_ceil(256)))? };
            self.stream
                .memcpy_dtoh(&self.act.slice(1..2), std::slice::from_mut(out))?;
        }
        self.stream.synchronize()?;
        Ok(got)
    }
}
