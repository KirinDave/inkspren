use std::str::FromStr;

pub(crate) const CONTEXT: usize = 16_384;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Guidance {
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

pub(crate) fn select(
    request: Option<Guidance>,
    rocm: bool,
    command: &str,
    requested_ctx: usize,
    reuse_prefix: bool,
) -> Result<Guidance, &'static str> {
    let eligible =
        rocm && matches!(command, "run" | "chat") && requested_ctx == CONTEXT && !reuse_prefix;
    match (request, eligible) {
        (Some(Guidance::Hidden), false) => {
            Err("--loopcd hidden requires ROCm run/chat at context 16384 without prefix reuse")
        }
        (Some(mode), _) => Ok(mode),
        (None, true) => Ok(Guidance::Hidden),
        (None, false) => Ok(Guidance::Off),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_ordinary_exact_16k_rocm_chat_and_run_default_to_hidden() {
        for cmd in ["run", "chat"] {
            assert_eq!(
                select(None, true, cmd, CONTEXT, false),
                Ok(Guidance::Hidden)
            );
            assert_eq!(
                select(Some(Guidance::Hidden), true, cmd, CONTEXT, false),
                Ok(Guidance::Hidden)
            );
            assert_eq!(
                select(Some(Guidance::Off), true, cmd, CONTEXT, false),
                Ok(Guidance::Off)
            );
        }
        for (rocm, cmd, ctx, reuse) in [
            (false, "chat", CONTEXT, false),
            (true, "chat", CONTEXT, true),
            (true, "run", CONTEXT - 1, false),
            (true, "run", 65_536, false),
            (true, "serve", CONTEXT, false),
            (true, "check", CONTEXT, false),
            (true, "bench", CONTEXT, false),
        ] {
            assert_eq!(select(None, rocm, cmd, ctx, reuse), Ok(Guidance::Off));
            assert_eq!(
                select(Some(Guidance::Off), rocm, cmd, ctx, reuse),
                Ok(Guidance::Off)
            );
            assert!(select(Some(Guidance::Hidden), rocm, cmd, ctx, reuse).is_err());
        }
        assert!("0.3".parse::<Guidance>().is_err());
    }
}
