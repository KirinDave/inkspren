//! Base64-encoded PNG/JPEG images for Messages media turns.
//! Wire-level validation only: the media type is constrained to the formats
//! the backend decodes, and the backend validates the decoded pixels.

use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use base64::Engine as _;
use serde_json::{Map, Value};

use super::tools::string;
use super::{check_fields, object, ApiError};

/// An image decoded from a wire `image` block: the declared media type and the
/// compressed bytes carried by the request.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Image {
    pub media_type: String,
    pub encoded: Vec<u8>,
}

/// One ordered content part of a media turn.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Part {
    Text(String),
    Image(Image),
}

/// Decodes a wire `image` block with a canonical base64 PNG or JPEG source.
pub(super) fn decode_image(block: &Map<String, Value>, field: &str) -> Result<Image, ApiError> {
    let source = object(
        block
            .get("source")
            .ok_or_else(|| ApiError::invalid(format!("{field}.source is required")))?,
        &format!("{field}.source"),
    )?;
    let field = &format!("{field}.source");
    check_fields(source, &["type", "media_type", "data"], field)?;
    if string(source, "type", field)? != "base64" {
        return Err(ApiError::invalid(format!(
            "{field}.type: only base64 image sources are supported"
        )));
    }
    let media_type = string(source, "media_type", field)?;
    if media_type != "image/png" && media_type != "image/jpeg" {
        return Err(ApiError::invalid(format!(
            "{field}.media_type must be image/png or image/jpeg"
        )));
    }
    let data = string(source, "data", field)?;
    if data.is_empty() {
        return Err(ApiError::invalid(format!("{field}.data must not be empty")));
    }
    let encoded = BASE64_STANDARD
        .decode(data)
        .map_err(|_| ApiError::invalid(format!("{field}.data must be canonical base64")))?;
    Ok(Image {
        media_type: media_type.to_owned(),
        encoded,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn decode(block: Value) -> Result<Image, ApiError> {
        decode_image(block.as_object().unwrap(), "messages[0].content[0]")
    }

    #[test]
    fn decodes_canonical_base64_sources_of_both_media_types() {
        let png = decode(json!({"type": "image", "source": {
            "type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo=",
        }}))
        .unwrap();
        assert_eq!(png.media_type, "image/png");
        assert_eq!(png.encoded, b"\x89PNG\r\n\x1a\n");

        let jpeg = decode(json!({"type": "image", "source": {
            "type": "base64", "media_type": "image/jpeg", "data": "/9j/4AAQ",
        }}))
        .unwrap();
        assert_eq!(jpeg.media_type, "image/jpeg");
        assert_eq!(jpeg.encoded, b"\xff\xd8\xff\xe0\x00\x10");
    }

    #[test]
    fn rejects_sources_that_are_not_canonical_base64_png_or_jpeg() {
        for block in [
            json!({"type": "image"}),
            json!({"type": "image", "source": "base64"}),
            json!({"type": "image", "source": {"media_type": "image/png", "data": "aGk="}}),
            json!({"type": "image", "source": {"type": "url", "media_type": "image/png", "data": "aGk="}}),
            json!({"type": "image", "source": {"type": "base64", "data": "aGk="}}),
            json!({"type": "image", "source": {"type": "base64", "media_type": "image/webp", "data": "aGk="}}),
            json!({"type": "image", "source": {"type": "base64", "media_type": "image/gif", "data": "aGk="}}),
            json!({"type": "image", "source": {"type": "base64", "media_type": "IMAGE/PNG", "data": "aGk="}}),
            json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": 12}}),
            json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": ""}}),
            json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aGk"}}),
            json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "a-b="}}),
            json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "!!!!"}}),
            json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aGk=", "url": "x"}}),
        ] {
            assert!(decode(block).is_err());
        }
    }
}
