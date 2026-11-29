use super::{check_fields, object, ApiError};
use serde_json::{Map, Value};
use std::time::Duration;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum Ttl {
    FiveMinutes,
    OneHour,
}

impl Ttl {
    pub(crate) fn duration(self) -> Duration {
        match self {
            Self::FiveMinutes => Duration::from_secs(300),
            Self::OneHour => Duration::from_secs(3600),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Site {
    NoContent,
    Tool(usize),
    System,
    Text(usize),
    MediaPart(usize, usize),
    Call(usize, usize),
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Mark {
    pub site: Site,
    pub end: usize,
    pub ttl: Ttl,
}

#[derive(Default)]
pub(super) struct Builder {
    marks: Vec<Mark>,
    last: Option<(Site, usize, Option<Ttl>)>,
}

pub(super) fn ttl(block: &Map<String, Value>, field: &str) -> Result<Option<Ttl>, ApiError> {
    let Some(control) = block.get("cache_control") else {
        return Ok(None);
    };
    let field = format!("{field}.cache_control");
    let control = object(control, &field)?;
    check_fields(control, &["type", "ttl"], &field)?;
    if control.get("type").and_then(Value::as_str) != Some("ephemeral") {
        return Err(ApiError::invalid(format!("{field}.type must be ephemeral")));
    }
    match control.get("ttl") {
        None => Ok(Some(Ttl::FiveMinutes)),
        Some(value) => match value.as_str() {
            Some("5m") => Ok(Some(Ttl::FiveMinutes)),
            Some("1h") => Ok(Some(Ttl::OneHour)),
            _ => Err(ApiError::invalid(format!("{field}.ttl must be 5m or 1h"))),
        },
    }
}

impl Builder {
    pub(super) fn explicit_count(&self) -> usize {
        self.marks.len()
    }

    pub(super) fn block(
        &mut self,
        site: Site,
        end: usize,
        ttl: Option<Ttl>,
    ) -> Result<(), ApiError> {
        self.last = Some((site, end, ttl));
        if let Some(ttl) = ttl {
            if self.marks.len() == 4 {
                return Err(ApiError::invalid(
                    "at most four cache breakpoints are supported",
                ));
            }
            if self.marks.last().is_some_and(|mark| mark.ttl < ttl) {
                return Err(ApiError::invalid(
                    "1h cache breakpoints must precede 5m breakpoints",
                ));
            }
            self.marks.push(Mark { site, end, ttl });
        }
        Ok(())
    }

    pub(super) fn finish(mut self, automatic: Option<Ttl>) -> Result<Vec<Mark>, ApiError> {
        if let Some(auto) = automatic {
            let (site, end, explicit) = self.last.unwrap_or((Site::NoContent, 0, None));
            if let Some(explicit) = explicit {
                if explicit != auto {
                    return Err(ApiError::invalid(
                        "automatic cache TTL conflicts with last block",
                    ));
                }
            } else {
                self.block(site, end, Some(auto))?;
            }
        }
        Ok(self.marks)
    }
}
