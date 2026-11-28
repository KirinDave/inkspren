use super::*;
use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::ops::Range;
use std::sync::atomic::AtomicU64;

pub type StateResult<T> = Result<T, Box<dyn std::error::Error>>;

/// Runtime storage boundary: separate chronological K and V in [slot][head][row][lane].
pub trait ReadState {
    fn full(&self, range: Range<usize>) -> StateResult<(Vec<u16>, Vec<u16>)>;
    fn sliding(&self, range: Range<usize>) -> StateResult<(Vec<u16>, Vec<u16>)>;
    fn conv(&self) -> StateResult<Vec<f32>>;
}

pub fn write_cartridge_checked(
    path: &Path,
    source: &str,
    content_hash: u64,
    vocab: u32,
    ids: &[u32],
    format: u32,
    conditioned: bool,
    state: &impl ReadState,
    before_publish: impl FnOnce() -> StateResult<()>,
) -> StateResult<IkvHeader> {
    if ids.is_empty() || ids.iter().any(|&id| id >= vocab) || format > KV_FMT_WHT_K3V2 {
        return Err("invalid IKV1 token sequence, vocabulary or codec".into());
    }
    let h = plan(source, content_hash, vocab, ids.len(), format, conditioned)?;
    let temp = PendingFile::new(path)?;
    let mut out = BufWriter::new(temp.file.try_clone()?);
    let lut = h2f_lut();
    let full_dc = full_means(&h, state)?;
    let quantized = h.kv_format != KV_FMT_FP16;
    out.write_all(&h.serialize_page())?;
    let mut pos = IKV_ALIGN;
    for id in ids {
        out.write_all(&id.to_le_bytes())?;
    }
    pos += h.tokens_len;
    pad(&mut out, &mut pos, h.dc_mean_off)?;
    write_u16(&mut out, &full_dc)?;
    pos += h.dc_mean_len;
    pad(&mut out, &mut pos, h.full_pages_off)?;
    let mut sketches = Vec::<[u8; IKV_PAGE_SKETCH_BYTES]>::new();
    sketches.try_reserve_exact(h.n_pages() * IKV_N_FULL * NKV)?;
    let mut page = vec![0; full_page_stride_bytes(format, IKV_N_FULL, NKV, IKV_PAGE_TOKS)];
    let size = full_pair_bytes(format);
    for range in pages(ids.len()) {
        let len = range.len();
        let (k, v) = state.full(range)?;
        check_plane(&k, &v, IKV_N_FULL * NKV, len)?;
        page.fill(0);
        for head in 0..IKV_N_FULL * NKV {
            let d = std::array::from_fn(|i| lut[full_dc[head * HD + i] as usize]);
            let (ks, vs) = signs(false, head);
            let kb = &k[head * len * HD..(head + 1) * len * HD];
            let vb = &v[head * len * HD..(head + 1) * len * HD];
            let head_base = head * IKV_PAGE_TOKS * size;
            for row in 0..len {
                let start = head_base + row * size;
                let wk = &kb[row * HD..(row + 1) * HD];
                let wv = &vb[row * HD..(row + 1) * HD];
                match format {
                    KV_FMT_FP16 => encode_raw_pair(wk, wv, &mut page[start..start + size]),
                    KV_FMT_WHT_KV4 => {
                        encode_pair(wk, wv, &d, &ks, &vs, &mut page[start..start + size], 66)
                    }
                    _ => encode_pair(wk, wv, &d, &ks, &vs, &mut page[start..start + size], 50),
                }
            }
            sketches.push(sketch(kb, vb, &d, &ks, &vs));
        }
        out.write_all(&page)?;
    }
    pos += h.full_pages_len;
    pad(&mut out, &mut pos, h.page_sketch_off)?;
    for sketch in sketches {
        out.write_all(&sketch)?;
    }
    pos += h.page_sketch_len;
    pad(&mut out, &mut pos, h.swa_tail_off)?;
    let tail = h.swa_tail_len as usize;
    let heads = IKV_N_SWA * NKV;
    let (k, v) = state.sliding(ids.len() - tail..ids.len())?;
    check_plane(&k, &v, heads, tail)?;
    let mut swa_dc = vec![0; heads * HD];
    if quantized {
        mean_accumulate(&k, tail, &mut vec![0.; heads * HD], Some(&mut swa_dc));
        write_u16(&mut out, &swa_dc)?;
    }
    let mut pair = [0; 512];
    for head in 0..heads {
        let d = std::array::from_fn(|i| lut[swa_dc[head * HD + i] as usize]);
        let (ks, vs) = signs(true, head);
        for row in 0..tail {
            let i = (head * tail + row) * HD;
            let wk = &k[i..i + HD];
            let wv = &v[i..i + HD];
            let size = if !quantized {
                512
            } else if format == KV_FMT_WHT_K3V2 && row < tail.saturating_sub(IKV_SWA_RECENT) {
                68
            } else {
                132
            };
            if !quantized {
                encode_raw_pair(wk, wv, &mut pair[..size]);
            } else {
                encode_pair(wk, wv, &d, &ks, &vs, &mut pair[..size], size / 2);
            }
            out.write_all(&pair[..size])?;
        }
    }
    pos += h.swa_tail_len_bytes;
    pad(&mut out, &mut pos, h.cs_tail_off)?;
    let conv = state.conv()?;
    if conv.len() != (IKV_N_FULL + IKV_N_SWA) * NCH * 3 {
        return Err("invalid state convolution extent".into());
    }
    for v in conv {
        if !v.is_finite() || (quantized && v.abs() > 65_504.0) {
            return Err("invalid convolution value for IKV1 codec".into());
        }
        if quantized {
            out.write_all(&f32_to_f16(v).to_le_bytes())?;
        } else {
            out.write_all(&v.to_le_bytes())?;
        }
    }
    out.flush()?;
    temp.file.sync_all()?;
    h.validate_sections(temp.file.metadata()?.len())?;
    before_publish()?;
    std::fs::rename(&temp.path, path)?;
    Ok(h)
}

fn plan(
    source: &str,
    hash: u64,
    vocab: u32,
    n: usize,
    codec: u32,
    conditioned: bool,
) -> StateResult<IkvHeader> {
    let limit = n
        .div_ceil(IKV_PAGE_TOKS)
        .checked_mul(IKV_N_FULL * NKV * IKV_PAGE_TOKS * 512)
        .ok_or("IKV1 extent overflow")?;
    // Leave room for the remaining fixed-size sections and alignment.
    limit
        .checked_mul(2)
        .and_then(|x| x.checked_add(1 << 29))
        .ok_or("IKV1 extent overflow")?;
    let mut name = source.len().min(MAX_SOURCE_NAME_BYTES);
    while !source.is_char_boundary(name) {
        name -= 1;
    }
    let mut flags = if conditioned {
        IKV_FLAG_PREFIX_CONDITIONED
    } else {
        0
    };
    if codec == KV_FMT_FP16 {
        flags |= IKV_FLAG_CS_FP32;
    }
    if codec == KV_FMT_WHT_K3V2 {
        flags |= IKV_FLAG_SWA_TIERED;
    }
    let tokens_off = IKV_ALIGN;
    let tokens_len = (n * 4) as u64;
    let dc_mean_off = align_up(tokens_off + tokens_len, IKV_ALIGN);
    let dc_mean_len = (IKV_N_FULL * NKV * HD * 2) as u64;
    let full_pages_off = align_up(dc_mean_off + dc_mean_len, IKV_ALIGN);
    let np = n.div_ceil(IKV_PAGE_TOKS);
    let full_pages_len =
        (np * full_page_stride_bytes(codec, IKV_N_FULL, NKV, IKV_PAGE_TOKS)) as u64;
    let page_sketch_off = align_up(full_pages_off + full_pages_len, IKV_ALIGN);
    let page_sketch_len = (np * IKV_N_FULL * NKV * IKV_PAGE_SKETCH_BYTES) as u64;
    let swa_tail_off = align_up(page_sketch_off + page_sketch_len, IKV_ALIGN);
    let tail = n.min(EXT);
    let recent = tail.min(IKV_SWA_RECENT);
    let per_swa = match codec {
        KV_FMT_FP16 => tail * 512,
        KV_FMT_WHT_KV4 => HD * 2 + tail * 132,
        _ => HD * 2 + (tail - recent) * 68 + recent * 132,
    };
    let swa_tail_len_bytes = (IKV_N_SWA * NKV * per_swa) as u64;
    let cs_tail_off = align_up(swa_tail_off + swa_tail_len_bytes, IKV_ALIGN);
    let cs_tail_len =
        ((IKV_N_FULL + IKV_N_SWA) * NCH * 3 * if codec == KV_FMT_FP16 { 4 } else { 2 }) as u64;
    Ok(IkvHeader {
        magic: IKV_MAGIC,
        version: IKV_VERSION,
        flags,
        kv_format: codec,
        n_tokens: n as u64,
        swa_tail_len: tail as u32,
        n_full_slots: IKV_N_FULL as u32,
        n_swa_slots: IKV_N_SWA as u32,
        nkv: NKV as u32,
        hd: HD as u32,
        page_toks: IKV_PAGE_TOKS as u32,
        content_hash: hash,
        model_vocab: vocab,
        source_name_len: name as u32,
        tokens_off,
        tokens_len,
        dc_mean_off,
        dc_mean_len,
        full_pages_off,
        full_pages_len,
        page_sketch_off,
        page_sketch_len,
        swa_tail_off,
        swa_tail_len_bytes,
        cs_tail_off,
        cs_tail_len,
        source_name: source[..name].to_owned(),
    })
}

fn pages(n: usize) -> impl Iterator<Item = Range<usize>> {
    (0..n)
        .step_by(IKV_PAGE_TOKS)
        .map(move |i| i..(i + IKV_PAGE_TOKS).min(n))
}
fn pad(out: &mut impl Write, pos: &mut u64, target: u64) -> std::io::Result<()> {
    let gap = (target - *pos) as usize;
    out.write_all(&[0; IKV_ALIGN as usize][..gap])?;
    *pos = target;
    Ok(())
}
fn write_u16(out: &mut impl Write, data: &[u16]) -> std::io::Result<()> {
    for w in data {
        out.write_all(&w.to_le_bytes())?;
    }
    Ok(())
}
fn check_plane(k: &[u16], v: &[u16], heads: usize, rows: usize) -> StateResult<()> {
    if k.len() != heads * rows * HD || v.len() != k.len() {
        return Err("invalid cartridge state plane extent".into());
    }
    if k.iter().chain(v).any(|&x| x & 0x7c00 == 0x7c00) {
        return Err("nonfinite cartridge state".into());
    }
    Ok(())
}
fn mean_accumulate(k: &[u16], rows: usize, acc: &mut [f64], out: Option<&mut [u16]>) {
    let lut = h2f_lut();
    for (w, mean) in k.chunks_exact(rows * HD).zip(acc.chunks_exact_mut(HD)) {
        for row in w.chunks_exact(HD) {
            for (v, h) in mean.iter_mut().zip(row) {
                *v += lut[*h as usize] as f64;
            }
        }
    }
    if let Some(out) = out {
        mean_finish(acc, rows, out);
    }
}
fn mean_finish(acc: &[f64], rows: usize, out: &mut [u16]) {
    let inv = 1. / rows as f64;
    for (o, s) in out.iter_mut().zip(acc) {
        *o = f32_to_f16((s * inv) as f32);
    }
}
fn full_means(header: &IkvHeader, state: &impl ReadState) -> StateResult<Vec<u16>> {
    let mut dc = vec![0; IKV_N_FULL * NKV * HD];
    if header.kv_format != KV_FMT_FP16 {
        let mut acc = vec![0.; dc.len()];
        for r in pages(header.n_tokens as usize) {
            let n = r.len();
            let (k, v) = state.full(r)?;
            check_plane(&k, &v, IKV_N_FULL * NKV, n)?;
            mean_accumulate(&k, n, &mut acc, None);
        }
        mean_finish(&acc, header.n_tokens as usize, &mut dc);
    }
    Ok(dc)
}
fn signs(swa: bool, head: usize) -> ([f32; HD], [f32; HD]) {
    let slot = head / NKV;
    let g = head % NKV;
    (
        rademacher_signs(swa, slot, 0, g),
        rademacher_signs(swa, slot, 1, g),
    )
}
fn encode_raw_pair(k: &[u16], v: &[u16], out: &mut [u8]) {
    for (bytes, w) in out.chunks_exact_mut(2).zip(k.iter().chain(v)) {
        bytes.copy_from_slice(&w.to_le_bytes());
    }
}
fn encode_pair(
    k: &[u16],
    v: &[u16],
    dc: &[f32; HD],
    ks: &[f32; HD],
    vs: &[f32; HD],
    out: &mut [u8],
    key_size: usize,
) {
    let (key, value) = out.split_at_mut(key_size);
    let lut = h2f_lut();
    let a = rotate_fwd(&std::array::from_fn(|i| lut[k[i] as usize] - dc[i]), ks);
    let b = rotate_fwd(&std::array::from_fn(|i| lut[v[i] as usize]), vs);
    for (vec, bytes) in [(a, key), (b, value)] {
        match bytes.len() {
            34 => pack_rot_lm2(&vec, bytes),
            50 => pack_rot_lm3(&vec, bytes),
            66 => pack_rot_lm4(&vec, bytes),
            _ => unreachable!(),
        }
    }
}
fn sketch(
    k: &[u16],
    v: &[u16],
    dc: &[f32; HD],
    ks: &[f32; HD],
    vs: &[f32; HD],
) -> [u8; IKV_PAGE_SKETCH_BYTES] {
    let lut = h2f_lut();
    let rows = k.len() / HD;
    let mut mean = [[0.; HD]; 4];
    for (t, (k, v)) in k.chunks_exact(HD).zip(v.chunks_exact(HD)).enumerate() {
        for i in 0..HD {
            let a = (lut[k[i] as usize] - dc[i]) as f64;
            mean[usize::from(t >= 32)][i] += a;
            mean[2][i] += a;
            mean[3][i] += lut[v[i] as usize] as f64;
        }
    }
    let bg: [f32; HD] = std::array::from_fn(|i| (mean[2][i] / rows as f64) as f32);
    let mut radius = 0.0f32;
    for k in k.chunks_exact(HD) {
        let mut sum = 0.;
        for i in 0..HD {
            let d = (lut[k[i] as usize] - dc[i]) - bg[i];
            sum += d * d;
        }
        radius = radius.max(sum);
    }
    let mut out = [0; IKV_PAGE_SKETCH_BYTES];
    for (j, n) in [rows.min(32), rows.saturating_sub(32), rows, rows]
        .into_iter()
        .enumerate()
    {
        if n > 0 {
            let a = std::array::from_fn(|i| (mean[j][i] / n as f64) as f32);
            pack_rot_lm2(
                &rotate_fwd(&a, if j == 3 { vs } else { ks }),
                &mut out[j * 34..(j + 1) * 34],
            );
        }
    }
    out[136..138].copy_from_slice(&f32_to_f16(radius.sqrt()).to_le_bytes());
    out[138..140].copy_from_slice(&(rows as u16).to_le_bytes());
    out
}
struct PendingFile {
    path: PathBuf,
    file: File,
}
impl PendingFile {
    fn new(dest: &Path) -> std::io::Result<Self> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let mut name = dest.as_os_str().to_os_string();
        name.push(format!(
            ".tmp.{}.{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let path = PathBuf::from(name);
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)?;
        Ok(Self { path, file })
    }
}
impl Drop for PendingFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}
