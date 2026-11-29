use std::str::FromStr;

#[derive(Clone, Copy, Debug, PartialEq, Eq, facet::Facet)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum Guidance {
    Off,
    Hidden,
}

impl FromStr for Guidance {
    type Err = &'static str;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "off" => Ok(Self::Off),
            "hidden" => Ok(Self::Hidden),
            _ => Err("--loopcd expects hidden or off"),
        }
    }
}

pub fn select(
    request: Option<Guidance>,
    rocm: bool,
    command: &str,
) -> Result<Guidance, &'static str> {
    if rocm && matches!(command, "run" | "chat" | "serve") {
        Ok(request.unwrap_or(Guidance::Hidden))
    } else if request == Some(Guidance::Hidden) {
        Err("--loopcd hidden requires ROCm run, chat, or serve")
    } else {
        Ok(Guidance::Off)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_defaults_to_hidden_but_can_run_unguided() {
        for cmd in ["run", "chat", "serve"] {
            assert_eq!(select(None, true, cmd), Ok(Guidance::Hidden));
            for mode in [Guidance::Hidden, Guidance::Off] {
                assert_eq!(select(Some(mode), true, cmd), Ok(mode));
            }
        }
    }

    #[test]
    fn diagnostics_and_metal_stay_unguided() {
        for (rocm, cmd) in [(true, "check"), (true, "bench"), (false, "chat")] {
            assert_eq!(select(None, rocm, cmd), Ok(Guidance::Off));
            assert!(select(Some(Guidance::Hidden), rocm, cmd).is_err());
        }
    }
}
