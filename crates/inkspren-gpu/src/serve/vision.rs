use super::{encode_text, prefix, Failure, Protocol, Request, Tokenizer};
use crate::ImageRows;

#[cfg(feature = "vision")]
use inkspren_serve::prefix::PrefixAccess;
#[cfg(feature = "vision")]
use std::{
    collections::VecDeque,
    sync::Arc,
    time::{Duration, Instant},
};

const MAX_ROWS: usize = 4096;

#[derive(Default)]
pub(super) struct Vision {
    #[cfg(feature = "vision")]
    projector: Option<inkspren_vision::Projector>,
    #[cfg(feature = "vision")]
    retained: ImageCache,
    #[cfg(feature = "vision")]
    trace: bool,
}

impl Vision {
    pub(super) fn with_trace(trace: bool) -> Self {
        #[cfg(feature = "vision")]
        {
            Self {
                trace,
                ..Self::default()
            }
        }
        #[cfg(not(feature = "vision"))]
        {
            let _ = trace;
            Self::default()
        }
    }
}

pub(super) struct Prompt {
    pub tokens: Vec<u32>,
    pub bounds: prefix::Boundaries,
    pub images: Vec<ImageRows>,
}

impl Vision {
    pub(super) fn prompt(
        &mut self,
        protocol: &Protocol,
        tk: &Tokenizer,
        request: &Request,
        effort: &str,
    ) -> Result<Prompt, Failure> {
        let mut images = Vec::new();
        let mut image_rows = 0;
        let mut identities = Vec::new();
        let (tokens, mut bounds) = protocol.render_prompt(
            request,
            effort,
            |text| encode_text(tk, text),
            |text, ids, end| super::token_prefix(text, ids, end, |id| tk.decode_bytes(id)),
            |tokens, image| {
                let kind = visual_token(tk, "<|content_image|>")?;
                let placeholder = visual_token(tk, "<|unused_200054|>")?;
                let digest = ring::digest::digest(&ring::digest::SHA256, &image.encoded);
                let digest = digest.as_ref().try_into().unwrap();
                let remaining = MAX_ROWS - image_rows;
                let values = self.project(image, &request.prefix_access, digest, remaining)?;
                let n = values.len() / crate::model::E;
                assert!(n > 0 && values.len().is_multiple_of(crate::model::E));
                image_rows += n;
                tokens.push(kind);
                identities.push(prefix::ImageIdentity {
                    start: tokens.len(),
                    digest,
                });
                images.push(ImageRows::new(tokens.len(), values));
                tokens.resize(tokens.len() + n, placeholder);
                Ok(())
            },
        )?;
        bounds.images = identities;
        Ok(Prompt {
            tokens,
            bounds,
            images,
        })
    }

    #[cfg(feature = "vision")]
    fn project(
        &mut self,
        image: &inkspren_serve::media::Image,
        access: &PrefixAccess,
        digest: [u8; 32],
        remaining: usize,
    ) -> Result<Arc<Vec<f32>>, Failure> {
        if let Some(values) = self.retained.read(access, digest) {
            inkspren_vision::validate_input(&image.encoded, &image.media_type)
                .map_err(|error| Failure::Invalid(error.to_string()))?;
            let rows = values.len() / crate::model::E;
            if rows > remaining {
                return Err(Failure::Invalid(
                    "request exceeds 4096 projected image positions".into(),
                ));
            }
            if self.trace {
                eprintln!("[inkspren] vision cache=hit rows={rows}");
            }
            return Ok(values);
        }
        let mut load = Duration::ZERO;
        if self.projector.is_none() {
            let started = Instant::now();
            let path = inkspren_core::assets::resolve_mmproj()
                .map_err(|error| Failure::Internal(error.to_string()))?;
            self.projector =
                Some(inkspren_vision::Projector::open(&path).map_err(super::quantum::internal)?);
            load = started.elapsed();
        }
        let projected = self
            .projector
            .as_ref()
            .unwrap()
            .project(&image.encoded, &image.media_type, remaining)
            .map_err(|error| Failure::Invalid(error.to_string()))?;
        if self.trace {
            eprintln!("[inkspren] vision cache=miss plan=cpu decoded_to={}x{} rows={} load_us={} preprocess_us={} encode_us={}",
                projected.width, projected.height, projected.values.len() / crate::model::E,
                load.as_micros(), projected.preprocess.as_micros(), projected.encode.as_micros());
        }
        let values = Arc::new(projected.values);
        self.retained.write(access, digest, values.clone());
        Ok(values)
    }

    #[cfg(not(feature = "vision"))]
    fn project(
        &mut self,
        _: &inkspren_serve::media::Image,
        _: &inkspren_serve::prefix::PrefixAccess,
        _: [u8; 32],
        _: usize,
    ) -> Result<std::sync::Arc<Vec<f32>>, Failure> {
        Err(Failure::Invalid(
            "image input is unavailable in this build".into(),
        ))
    }
}

#[cfg(feature = "vision")]
#[derive(Default)]
struct ImageCache {
    entries: VecDeque<ImageEntry>,
    floats: usize,
}

#[cfg(feature = "vision")]
struct ImageEntry {
    scope: inkspren_serve::prefix::PrefixScope,
    digest: [u8; 32],
    expires: Instant,
    values: Arc<Vec<f32>>,
}

#[cfg(feature = "vision")]
impl ImageCache {
    fn read(&mut self, access: &PrefixAccess, digest: [u8; 32]) -> Option<Arc<Vec<f32>>> {
        let PrefixAccess::Scoped(scope) = access else {
            return None;
        };
        let now = Instant::now();
        let index = self.entries.iter().position(|entry| {
            &entry.scope == scope && entry.digest == digest && entry.expires > now
        })?;
        let entry = self.entries.remove(index).unwrap();
        let values = entry.values.clone();
        self.entries.push_back(entry);
        Some(values)
    }

    fn write(&mut self, access: &PrefixAccess, digest: [u8; 32], values: Arc<Vec<f32>>) {
        let PrefixAccess::Scoped(scope) = access else {
            return;
        };
        let max_floats = MAX_ROWS * crate::model::E;
        while self.floats + values.len() > max_floats {
            self.floats -= self.entries.pop_front().unwrap().values.len();
        }
        self.floats += values.len();
        self.entries.push_back(ImageEntry {
            scope: scope.clone(),
            digest,
            expires: Instant::now() + Duration::from_secs(300),
            values,
        });
    }
}

fn visual_token(tk: &Tokenizer, token: &str) -> Result<u32, Failure> {
    match tk.encode(token, true).as_slice() {
        &[id] if tk.is_special(id) => Ok(id),
        _ => Err(Failure::Internal(format!(
            "Inkling tokenizer missing {token}"
        ))),
    }
}
