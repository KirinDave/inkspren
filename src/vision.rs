//! Inkling's vision projector: a compressed image in, projected latents out.
//!
//! The projector runs in-process through the pinned llama.cpp `mtmd` build
//! (see `src/vision/bridge.cpp`), on the CPU only. The target GGUF is loaded
//! vocabulary-only, so the engine's own weights stay untouched: `mtmd` needs the
//! target's tokenizer for the image marker tokens and its residual width to
//! size the rows, nothing else.
//!
//! `encode` returns the rows the engine feeds as image tokens, row-major F32
//! with [`LATENT_WIDTH`] values each. Input validation (media type, header
//! dimensions) happens here, before the decoder allocates any pixels.

use std::ffi::{c_char, c_int, CString};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Width of one projected row: the Inkling 2 Mini residual width.
pub const LATENT_WIDTH: usize = 2304;

/// Largest input accepted, in pixels. The projector downsamples anything larger
/// itself; this only bounds the decoder's allocation of the source image.
const MAX_PIXELS: u64 = 64 << 20;

/// Largest accepted edge, so a header cannot ask for an absurd single row.
const MAX_EDGE: u32 = 16_384;

const ERROR_CAPACITY: usize = 4096;

/// A projector that could not be loaded, or an image that could not be projected.
#[derive(Debug)]
pub struct Error(String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

fn fail<T>(message: impl AsRef<str>) -> Result<T> {
    Err(Box::new(Error(format!("vision: {}", message.as_ref()))))
}

#[repr(C)]
struct Raw {
    _private: [u8; 0],
}

extern "C" {
    fn ink_vision_open(
        target: *const c_char,
        projector: *const c_char,
        out_width: *mut usize,
        error: *mut c_char,
        error_capacity: usize,
    ) -> *mut Raw;
    fn ink_vision_close(vision: *mut Raw);
    fn ink_vision_encode(
        vision: *mut Raw,
        data: *const u8,
        len: usize,
        width: u32,
        height: u32,
        out: *mut *mut f32,
        out_rows: *mut usize,
        out_width: *mut usize,
        error: *mut c_char,
        error_capacity: usize,
    ) -> c_int;
    fn ink_vision_release(latents: *mut f32);
}

/// One loaded `mtmd` vision projector. Encoding is exclusive per instance, so
/// the handle is deliberately neither `Send` nor `Sync`.
pub struct Projector {
    raw: *mut Raw,
}

impl std::fmt::Debug for Projector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Projector")
            .field("width", &LATENT_WIDTH)
            .finish()
    }
}

impl Projector {
    /// Loads the projector beside the target model it feeds. The target is
    /// opened vocabulary-only: only its tokenizer and metadata are read.
    pub fn open(target: &Path, projector: &Path) -> Result<Self> {
        let target = c_path(target, "target")?;
        let projector = c_path(projector, "projector")?;
        let mut error = [0 as c_char; ERROR_CAPACITY];
        let mut width = 0usize;
        // The handle loads the GGUF headers and the F16 projector into CPU memory.
        let raw = unsafe {
            ink_vision_open(
                target.as_ptr(),
                projector.as_ptr(),
                &mut width,
                error.as_mut_ptr(),
                ERROR_CAPACITY,
            )
        };
        if raw.is_null() {
            return fail(format!("cannot load the projector: {}", message(&error)));
        }
        if width != LATENT_WIDTH {
            unsafe { ink_vision_close(raw) };
            return fail(format!(
                "projector writes {width}-wide rows, expected {LATENT_WIDTH}"
            ));
        }
        Ok(Self { raw })
    }

    /// Projects one compressed PNG or JPEG into row-major F32 latents.
    pub fn encode(&mut self, compressed: &[u8], media_type: &str) -> Result<Vec<f32>> {
        let image = Image::parse(compressed, media_type)?;
        let mut out = std::ptr::null_mut();
        let mut rows = 0usize;
        let mut width = 0usize;
        let mut error = [0 as c_char; ERROR_CAPACITY];
        let code = unsafe {
            ink_vision_encode(
                self.raw,
                compressed.as_ptr(),
                compressed.len(),
                image.width,
                image.height,
                &mut out,
                &mut rows,
                &mut width,
                error.as_mut_ptr(),
                ERROR_CAPACITY,
            )
        };
        if code != 0 {
            return fail(format!("cannot project the image: {}", message(&error)));
        }
        if out.is_null() || rows == 0 || width != LATENT_WIDTH {
            unsafe { ink_vision_release(out) };
            return fail(format!(
                "projector returned {rows} rows of width {width}, expected whole {LATENT_WIDTH}-wide rows"
            ));
        }
        let latents = unsafe { std::slice::from_raw_parts(out, rows * width) }.to_vec();
        unsafe { ink_vision_release(out) };
        Ok(latents)
    }
}

impl Drop for Projector {
    fn drop(&mut self) {
        unsafe { ink_vision_close(self.raw) }
    }
}

fn c_path(path: &Path, role: &str) -> Result<CString> {
    CString::new(path.as_os_str().as_bytes())
        .or_else(|_| fail(format!("{role} path {} contains a NUL", path.display())))
}

fn message(error: &[c_char]) -> String {
    let bytes: Vec<u8> = error
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// The header dimensions Rust accepted, already checked against the decode limits.
#[derive(Debug)]
struct Image {
    width: u32,
    height: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Format {
    Png,
    Jpeg,
}

impl Format {
    fn of(bytes: &[u8]) -> Option<Self> {
        if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
            Some(Self::Png)
        } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
            Some(Self::Jpeg)
        } else {
            None
        }
    }

    fn media_type(self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Jpeg => "image/jpeg",
        }
    }
}

impl Image {
    fn parse(compressed: &[u8], media_type: &str) -> Result<Self> {
        let essence = media_type
            .split(';')
            .next()
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        let declared = match essence.as_str() {
            "image/png" => Format::Png,
            "image/jpeg" => Format::Jpeg,
            other => {
                return fail(format!(
                    "media type {other:?} is not image/png or image/jpeg"
                ))
            }
        };
        let Some(actual) = Format::of(compressed) else {
            return fail("image bytes are neither PNG nor JPEG");
        };
        if actual != declared {
            return fail(format!(
                "declared {} but the bytes are {}",
                declared.media_type(),
                actual.media_type()
            ));
        }
        let (width, height) = match declared {
            Format::Png => png_size(compressed)?,
            Format::Jpeg => jpeg_size(compressed)?,
        };
        if width == 0 || height == 0 {
            return fail(format!("header dimensions {width}x{height} are empty"));
        }
        if width > MAX_EDGE || height > MAX_EDGE {
            return fail(format!(
                "header dimensions {width}x{height} exceed the {MAX_EDGE}-pixel edge limit"
            ));
        }
        if u64::from(width) * u64::from(height) > MAX_PIXELS {
            return fail(format!(
                "header dimensions {width}x{height} exceed the {MAX_PIXELS}-pixel limit"
            ));
        }
        Ok(Self { width, height })
    }
}

fn png_size(bytes: &[u8]) -> Result<(u32, u32)> {
    // IHDR is the first chunk of every PNG, right after the 8-byte signature.
    if bytes.len() < 24 || bytes[12..16] != *b"IHDR" {
        return fail("PNG is truncated or does not start with an IHDR chunk");
    }
    let width = u32::from_be_bytes(bytes[16..20].try_into().unwrap());
    let height = u32::from_be_bytes(bytes[20..24].try_into().unwrap());
    Ok((width, height))
}

fn jpeg_size(bytes: &[u8]) -> Result<(u32, u32)> {
    // Walk the marker segments up to the frame header; entropy data is never
    // reached because the frame header precedes the first scan.
    let mut at = 2usize;
    while at + 1 < bytes.len() {
        if bytes[at] != 0xFF {
            return fail("JPEG segment markers are malformed");
        }
        let mut marker_at = at + 1;
        while marker_at < bytes.len() && bytes[marker_at] == 0xFF {
            marker_at += 1;
        }
        let Some(&marker) = bytes.get(marker_at) else {
            break;
        };
        at = marker_at + 1;
        match marker {
            // standalone markers carry no payload
            0xD8 | 0x01 | 0xD0..=0xD7 => continue,
            0xD9 => break,
            _ => {}
        }
        let Some(length) = bytes.get(at..at + 2) else {
            break;
        };
        let length = usize::from(u16::from_be_bytes([length[0], length[1]]));
        if length < 2 {
            return fail("JPEG segment length is malformed");
        }
        // SOF0..SOF3, SOF5..SOF7, SOF9..SOF11 and SOF13..SOF15 carry the frame size.
        if matches!(marker, 0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF) {
            let Some(frame) = bytes.get(at..at + 7) else {
                return fail("JPEG frame header is truncated");
            };
            let height = u32::from(u16::from_be_bytes([frame[3], frame[4]]));
            let width = u32::from(u16::from_be_bytes([frame[5], frame[6]]));
            return Ok((width, height));
        }
        at += length;
    }
    fail("JPEG has no frame header before its first scan")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn png(width: u32, height: u32) -> Vec<u8> {
        let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
        bytes.extend_from_slice(&13u32.to_be_bytes());
        bytes.extend_from_slice(b"IHDR");
        bytes.extend_from_slice(&width.to_be_bytes());
        bytes.extend_from_slice(&height.to_be_bytes());
        bytes
    }

    fn jpeg(width: u16, height: u16) -> Vec<u8> {
        // SOI, one APP0 segment, then SOF0 with the frame size.
        let mut bytes = vec![0xFF, 0xD8];
        bytes.extend_from_slice(&[0xFF, 0xE0, 0x00, 0x04, 0x00, 0x00]);
        bytes.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x0B, 0x08]);
        bytes.extend_from_slice(&height.to_be_bytes());
        bytes.extend_from_slice(&width.to_be_bytes());
        bytes.extend_from_slice(&[0x03, 0x01, 0x11, 0x00]);
        bytes
    }

    #[test]
    fn reads_png_header_dimensions() {
        let image = Image::parse(&png(640, 488), "image/png").unwrap();
        assert_eq!((image.width, image.height), (640, 488));
    }

    #[test]
    fn reads_jpeg_frame_dimensions_after_other_segments() {
        let image = Image::parse(&jpeg(640, 488), "image/jpeg").unwrap();
        assert_eq!((image.width, image.height), (640, 488));
    }

    #[test]
    fn media_type_parameters_and_case_are_accepted() {
        assert!(Image::parse(&png(4, 4), "IMAGE/PNG; charset=binary").is_ok());
    }

    #[test]
    fn rejects_a_media_type_that_disagrees_with_the_bytes() {
        let error = Image::parse(&png(4, 4), "image/jpeg").unwrap_err();
        assert!(error.to_string().contains("bytes are image/png"), "{error}");
    }

    #[test]
    fn rejects_media_types_this_projector_cannot_decode() {
        let error = Image::parse(b"RIFF....WEBPVP8 ", "image/webp").unwrap_err();
        assert!(error.to_string().contains("is not image/png or image/jpeg"), "{error}");
    }

    #[test]
    fn rejects_bytes_that_are_neither_png_nor_jpeg() {
        let error = Image::parse(b"GIF89a\x01\x00\x01\x00", "image/png").unwrap_err();
        assert!(error.to_string().contains("neither PNG nor JPEG"), "{error}");
    }

    #[test]
    fn rejects_oversized_headers_before_any_decoding() {
        let area = Image::parse(&png(9000, 9000), "image/png").unwrap_err();
        assert!(area.to_string().contains("pixel limit"), "{area}");
        let edge = Image::parse(&png(MAX_EDGE + 1, 1), "image/png").unwrap_err();
        assert!(edge.to_string().contains("edge limit"), "{edge}");
    }

    #[test]
    fn rejects_empty_header_dimensions() {
        let error = Image::parse(&png(0, 512), "image/png").unwrap_err();
        assert!(error.to_string().contains("are empty"), "{error}");
    }

    #[test]
    fn rejects_truncated_headers() {
        let truncated_png = png(640, 488)[..20].to_vec();
        assert!(Image::parse(&truncated_png, "image/png").unwrap_err().to_string().contains("IHDR"));
        assert!(Image::parse(&[0xFF, 0xD8, 0xFF, 0xE0], "image/jpeg")
            .unwrap_err()
            .to_string()
            .contains("frame header"));
    }

    #[test]
    fn rejects_a_jpeg_whose_frame_header_is_cut_short() {
        let cut = jpeg(640, 488)[..14].to_vec();
        let error = Image::parse(&cut, "image/jpeg").unwrap_err();
        assert!(error.to_string().contains("frame header is truncated"), "{error}");
    }

    /// Real projector run against the pinned GGUFs; not part of the default suite.
    #[test]
    #[ignore = "requires INK_VISION_TARGET, INK_VISION_PROJECTOR and INK_VISION_IMAGE"]
    fn projects_the_fixture_image_into_finite_latents() {
        let target = std::env::var("INK_VISION_TARGET").expect("set INK_VISION_TARGET");
        let projector = std::env::var("INK_VISION_PROJECTOR").expect("set INK_VISION_PROJECTOR");
        let image = std::env::var("INK_VISION_IMAGE").expect("set INK_VISION_IMAGE");
        let media_type = if image.ends_with(".jpeg") || image.ends_with(".jpg") {
            "image/jpeg"
        } else {
            "image/png"
        };
        let compressed = std::fs::read(&image).unwrap();
        let mut projector =
            Projector::open(Path::new(&target), Path::new(&projector)).unwrap();
        let latents = projector.encode(&compressed, media_type).unwrap();
        let rows = latents.len() / LATENT_WIDTH;
        assert!(rows > 0, "no projected rows");
        assert_eq!(latents.len(), rows * LATENT_WIDTH);
        assert!(latents.iter().all(|value| value.is_finite()), "non-finite latents");
        for row in 0..rows {
            let norm: f32 = latents[row * LATENT_WIDTH..(row + 1) * LATENT_WIDTH]
                .iter()
                .map(|value| value * value)
                .sum();
            assert!(norm > 1e-6, "row {row} is all but zero");
        }
        let again = projector.encode(&compressed, media_type).unwrap();
        assert_eq!(latents, again, "the same image projected twice differs");
        let digest = latents.iter().fold(0xcbf2_9ce4_8422_2325u64, |digest, value| {
            value
                .to_bits()
                .to_le_bytes()
                .iter()
                .fold(digest, |digest, byte| (digest ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3))
        });
        let sum: f32 = latents.iter().sum();
        let min = latents.iter().copied().fold(f32::INFINITY, f32::min);
        let max = latents.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        println!(
            "projected {rows} rows of {LATENT_WIDTH}, mean {:.6}, min {min:.4}, max {max:.4}, digest {digest:016x}",
            sum / latents.len() as f32
        );
    }
}
