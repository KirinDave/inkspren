use super::{Device, Geometry, PrefixPlane, PrefixShape, PrefixState, Result};
use crate::gpu::cache::backing::PageBacking;
use crate::gpu::driver::{Buffer, Stream};
use std::{io, ops::Range, sync::Arc};

const CHUNK_WORDS: usize = 512 * 1024;

impl PrefixState {
    pub(in crate::gpu) fn write_parked(&self, out: &mut PageBacking) -> io::Result<()> {
        out.append(&self.swa)?;
        out.append(&self.full)?;
        out.append(words_of(&self.cs))?;
        out.append(words_of(&self.toks))?;
        Ok(())
    }
}

impl Device {
    /// `false` is a bad or unreadable checkpoint. The caller resets before cold
    /// prefill, even if some of these disposable buffers have been overwritten.
    /// GPU submission/synchronization errors are not downgraded to cache misses.
    pub(in crate::gpu) fn restore_parked_prefix(
        &mut self,
        cache: &Geometry,
        shape: &PrefixShape,
        backing: &PageBacking,
        cancelled: &impl Fn() -> bool,
    ) -> Result<bool> {
        if !self.prefix_shape_fits(cache, shape)
            || backing.len_bytes() < self.prefix_state_bytes_at(cache, *shape) as u64
        {
            return Ok(false);
        }
        let [swa, full] = cache.prefix_planes(shape.pos, shape.dense_rows);
        let mut input = Reader {
            backing,
            offset: 0,
            cancelled,
        };
        let mut scratch = vec![0u32; CHUNK_WORDS / 2];
        if !restore_plane(
            &mut input,
            &self.stream,
            self.swa.buffer_mut(),
            swa,
            &mut scratch,
        )? || !restore_plane(
            &mut input,
            &self.stream,
            self.full.buffer_mut(),
            full,
            &mut scratch,
        )? || !copy_range::<f32>(
            &mut input,
            &self.stream,
            &mut self.cs,
            0..shape.cs,
            &mut scratch,
        )? || !copy_range::<i32>(
            &mut input,
            &self.stream,
            &mut self.toks,
            0..shape.pos,
            &mut scratch,
        )? {
            return Ok(false);
        }
        assert_eq!(
            input.offset,
            self.prefix_state_bytes_at(cache, *shape) as u64
        );
        Ok(true)
    }
}

struct Reader<'a> {
    backing: &'a PageBacking,
    offset: u64,
    cancelled: &'a dyn Fn() -> bool,
}

impl Reader<'_> {
    fn read(&mut self, dst: &mut [u16]) -> bool {
        if (self.cancelled)() || self.backing.read(self.offset, dst).is_err() {
            return false;
        }
        self.offset += size_of_val(dst) as u64;
        true
    }
}

fn restore_plane(
    input: &mut Reader<'_>,
    stream: &Arc<Stream>,
    dst: &mut Buffer<u16>,
    plane: PrefixPlane,
    scratch: &mut [u32],
) -> Result<bool> {
    if plane.width == plane.pitch {
        return copy_range(input, stream, dst, 0..plane.words(), scratch);
    }
    for range in plane.ranges() {
        if !copy_range(input, stream, dst, range, scratch)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn copy_range<T: DiskBits + crate::gpu::driver::DeviceRepr>(
    input: &mut Reader<'_>,
    stream: &Arc<Stream>,
    dst: &mut Buffer<T>,
    range: Range<usize>,
    scratch: &mut [u32],
) -> Result<bool> {
    let scratch: &mut [T] = bit_slice_mut(scratch);
    for start in range.clone().step_by(scratch.len()) {
        let end = (start + scratch.len()).min(range.end);
        let vals = &mut scratch[..end - start];
        if !input.read(bit_slice_mut(vals)) {
            return Ok(false);
        }
        stream.memcpy_htod(vals, &mut dst.slice_mut(start..end))?;
        // The ordinary slice does not track the transfer; don't overwrite/free
        // the scratch until the device is done with it.
        stream.synchronize()?;
    }
    Ok(true)
}

// These private storage types have no padding, accept every bit pattern and
// their size and alignment fit a u32-backed scratch.
trait DiskBits {}
impl DiskBits for u16 {}
impl DiskBits for u32 {}
impl DiskBits for f32 {}
impl DiskBits for i32 {}

fn words_of<T: DiskBits>(src: &[T]) -> &[u16] {
    unsafe { std::slice::from_raw_parts(src.as_ptr().cast(), size_of_val(src) / size_of::<u16>()) }
}

fn bit_slice_mut<S: DiskBits, T: DiskBits>(src: &mut [S]) -> &mut [T] {
    assert!(align_of::<S>() >= align_of::<T>());
    assert!(size_of_val(src).is_multiple_of(size_of::<T>()));
    unsafe {
        std::slice::from_raw_parts_mut(src.as_mut_ptr().cast(), size_of_val(src) / size_of::<T>())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_fp_payload_and_token_bits_survive_write_and_read_as_words() {
        let s = [f32::from_bits(0x7fc01328), -0.0, f32::INFINITY];
        let toks = [0i32, 200_006, i32::MIN];
        let mut backing = PageBacking::temporary(&std::env::temp_dir(), 24).unwrap();
        backing.append(words_of(&s)).unwrap();
        backing.append(words_of(&toks)).unwrap();
        let mut reader = Reader {
            backing: &backing,
            offset: 0,
            cancelled: &|| false,
        };
        let mut buf = [0u32; 3];
        let cs: &mut [f32] = bit_slice_mut(&mut buf);
        assert!(reader.read(bit_slice_mut(cs)));
        assert_eq!(
            cs.iter().map(|&x| x.to_bits()).collect::<Vec<_>>(),
            s.map(f32::to_bits)
        );
        let ts: &mut [i32] = bit_slice_mut(&mut buf);
        assert!(reader.read(bit_slice_mut(ts)));
        assert_eq!(ts, toks);
        assert!(!reader.read(&mut [0]));
        assert_eq!(reader.offset, backing.len_bytes());
    }
}
