use crate::gpu::KernelId;
use super::{Device, SequenceBuffers};
use crate::gpu::abi::{ArgPack, SharedAttentionArgs};
use crate::gpu::driver::{Buffer, LaunchConfig, PushKernelArg};
use crate::gpu::model::NKV;
use crate::Result;
use std::ops::Range;

impl SequenceBuffers {
    pub(in crate::gpu) fn history_bank(&self, sliding: bool) -> &Buffer<u16> {
        if sliding {
            self.swa.buffer()
        } else {
            self.full.buffer()
        }
    }

    pub(in crate::gpu) fn history_tape(&self) -> &Buffer<i32> {
        &self.toks
    }

    #[cfg(test)]
    pub(in crate::gpu) fn history_conv(&self) -> &Buffer<f32> {
        &self.cs
    }

    pub(in crate::gpu) fn seed_history_branch(
        &mut self,
        device: &Device,
        master: &Self,
        seam: usize,
    ) -> Result<()> {
        device.stream.memcpy_dtod(&master.cs, &mut self.cs)?;
        device
            .stream
            .memcpy_dtod(&master.toks.slice(..seam), &mut self.toks.slice_mut(..seam))?;
        Ok(())
    }
}

impl Device {
    pub(in crate::gpu) fn dispatch_shared_attention(
        &mut self,
        master: &Buffer<u16>,
        args: &SharedAttentionArgs,
        act_range: Range<usize>,
    ) -> Result<()> {
        let acts = match &mut self.wide {
            Some(wide) => wide.act.buffer_mut(),
            None => &mut self.act,
        };
        let mut acts = acts.slice_mut(act_range);
        let kv = if args.private_tail.ring != 0 {
            self.swa.buffer_mut()
        } else {
            self.full.buffer_mut()
        };
        let pack = ArgPack::new(std::slice::from_ref(args));
        let mut call = self.stream.launch_builder(self.functions.require(KernelId::AttnShared));
        call.arg(master)
            .arg(&self.pb)
            .arg(&mut acts)
            .arg(kv)
            .arg(&mut self.cs)
            .arg(&mut self.toks)
            .arg(&pack);
        unsafe {
            call.launch(LaunchConfig {
                grid_dim: (args.private_tail.nsplit, NKV as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(())
    }
}
