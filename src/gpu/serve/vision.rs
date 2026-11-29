use super::{encode_text, prefix, Failure, Protocol, Request, Tokenizer};
use crate::gpu::ImageRows;

#[derive(Default)]
pub(super) struct Vision {
    #[cfg(feature = "vision")]
    projector: Option<crate::vision::Projector>,
}

pub(super) struct Prompt {
    pub tokens: Vec<u32>,
    pub bounds: prefix::Boundaries,
    pub images: Vec<ImageRows>,
}

impl Vision {
    pub(super) fn prompt(
        &mut self,
        target: &str,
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
                let values = self.project(target, image)?;
                let n = values.len() / crate::gpu::model::E;
                assert!(n > 0 && values.len().is_multiple_of(crate::gpu::model::E));
                image_rows += n;
                if image_rows > 4096 {
                    return Err(Failure::Invalid("request exceeds 4096 projected image positions".into()));
                }
                tokens.push(kind);
                let digest = ring::digest::digest(&ring::digest::SHA256, &image.encoded);
                identities.push(prefix::ImageIdentity {
                    start: tokens.len(),
                    digest: digest.as_ref().try_into().unwrap(),
                });
                images.push(ImageRows { start: tokens.len(), values });
                tokens.resize(tokens.len() + n, placeholder);
                Ok(())
            },
        )?;
        bounds.images = identities;
        Ok(Prompt { tokens, bounds, images })
    }

    #[cfg(feature = "vision")]
    fn project(&mut self, target: &str, image: &crate::serve::media::Image) -> Result<Vec<f32>, Failure> {
        if self.projector.is_none() {
            let projector = crate::assets::resolve_mmproj()
                .map_err(|error| Failure::Internal(error.to_string()))?;
            self.projector = Some(crate::vision::Projector::open(std::path::Path::new(target), &projector)
                .map_err(super::quantum::internal)?);
        }
        self.projector.as_mut().unwrap().encode(&image.encoded, &image.media_type)
            .map_err(|error| Failure::Invalid(error.to_string()))
    }

    #[cfg(not(feature = "vision"))]
    fn project(&mut self, _: &str, _: &crate::serve::media::Image) -> Result<Vec<f32>, Failure> {
        Err(Failure::Invalid("image input is unavailable in this build".into()))
    }
}

fn visual_token(tk: &Tokenizer, token: &str) -> Result<u32, Failure> {
    match tk.encode(token, true).as_slice() {
        &[id] if tk.is_special(id) => Ok(id),
        _ => Err(Failure::Internal(format!("Inkling tokenizer missing {token}"))),
    }
}
