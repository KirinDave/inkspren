use super::*;
use std::ops::Range;

impl MountedIkv {
    /// Decode only requested live terminal rows, as separate [SWA slot][head][row][lane] planes.
    pub fn decode_sliding_range(
        &self,
        rows: Range<usize>,
    ) -> Result<(Vec<u16>, Vec<u16>, u64), String> {
        let n = self.swa_tail_len();
        let tail_base = self.n_tokens() - n;
        if rows.start > rows.end || rows.start < tail_base || rows.end > self.n_tokens() {
            return Err("SWA selection is outside the stored IKV1 tail".into());
        }
        if rows.is_empty() {
            return Ok((Vec::new(), Vec::new(), 0));
        }
        let local = rows.start - tail_base..rows.end - tail_base;
        let fmt = self.header.kv_format;
        let fp16 = fmt == KV_FMT_FP16;
        let outer = if self.header.flags & IKV_FLAG_SWA_TIERED != 0 {
            n.saturating_sub(IKV_SWA_RECENT)
        } else {
            0
        };
        let offset = |row: usize| {
            if fp16 {
                row * 512
            } else {
                row.min(outer) * 68 + row.saturating_sub(outer) * 132
            }
        };
        let heads = IKV_N_SWA * NKV;
        let dc_bytes = if fp16 { 0 } else { heads * HD * 2 };
        let mut dc = vec![0; dc_bytes];
        if !fp16 {
            self.read_section(&mut dc, self.header.swa_tail_off)?;
        }
        let mut raw = vec![0; offset(local.end) - offset(local.start)];
        let mut keys = vec![0; heads * local.len() * HD];
        let mut values = vec![0; keys.len()];
        let lut = h2f_lut();
        for h in 0..heads {
            self.read_section(
                &mut raw,
                self.header.swa_tail_off + (dc_bytes + h * offset(n) + offset(local.start)) as u64,
            )?;
            let ks = rademacher_signs(true, h / NKV, 0, h % NKV);
            let vs = rademacher_signs(true, h / NKV, 1, h % NKV);
            for (i, row) in local.clone().enumerate() {
                let rel = offset(row) - offset(local.start);
                let o = (h * local.len() + i) * HD;
                if fp16 {
                    copy_words(&raw[rel..rel + 256], &mut keys[o..o + HD]);
                    copy_words(&raw[rel + 256..rel + 512], &mut values[o..o + HD]);
                } else {
                    let mut k = [0.; HD];
                    let mut v = [0.; HD];
                    if row < outer {
                        unpack_rot_lm2(&raw[rel..rel + 34], lut, &mut k);
                        unpack_rot_lm2(&raw[rel + 34..rel + 68], lut, &mut v);
                    } else {
                        unpack_rot_lm4(&raw[rel..rel + 66], lut, &mut k);
                        unpack_rot_lm4(&raw[rel + 66..rel + 132], lut, &mut v);
                    }
                    let k = rotate_inv(&k, &ks);
                    let v = rotate_inv(&v, &vs);
                    for c in 0..HD {
                        let idx = (h * HD + c) * 2;
                        let mh = u16::from_le_bytes([dc[idx], dc[idx + 1]]);
                        keys[o + c] = f32_to_f16(k[c] + lut[mh as usize]);
                        values[o + c] = f32_to_f16(v[c]);
                    }
                }
            }
        }
        Ok((keys, values, (dc_bytes + heads * raw.len()) as u64))
    }

    pub fn decode_convolution_tail(&self) -> Result<(Vec<f32>, u64), String> {
        if self.header.cs_tail_len == 0 {
            return Err("IKV1 cartridge has no terminal convolution state".into());
        }
        let mut raw = vec![0; self.header.cs_tail_len as usize];
        self.read_section(&mut raw, self.header.cs_tail_off)?;
        let lut = h2f_lut();
        let words = if self.header.flags & IKV_FLAG_CS_FP32 != 0 {
            raw.chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect()
        } else {
            raw.chunks_exact(2)
                .map(|b| lut[u16::from_le_bytes(b.try_into().unwrap()) as usize])
                .collect()
        };
        Ok((words, self.header.cs_tail_len))
    }

    fn read_section(&self, out: &mut [u8], off: u64) -> Result<(), String> {
        self.file
            .read_exact_at(out, off)
            .map_err(|e| format!("read IKV1 {} at {off}: {e}", self.path))
    }
}

fn copy_words(source: &[u8], destination: &mut [u16]) {
    for (bytes, word) in source.chunks_exact(2).zip(destination) {
        *word = u16::from_le_bytes(bytes.try_into().unwrap());
    }
}
