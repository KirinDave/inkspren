use std::str::FromStr;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Profile {
    Reference,
    Fast,
}

impl FromStr for Profile {
    type Err = &'static str;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "reference" => Ok(Self::Reference),
            "fast" => Ok(Self::Fast),
            _ => Err("--profile expects fast or reference"),
        }
    }
}

impl Profile {
    pub(crate) fn selectable(command: &str) -> bool {
        match command {
            "run" | "chat" | "bench" | "check" => true,
            #[cfg(feature = "serve")]
            "serve" => true,
            _ => false,
        }
    }

    pub(super) fn select(command: &str, requested: Option<Self>) -> Self {
        if Self::selectable(command) {
            requested.unwrap_or(Self::Fast)
        } else {
            Self::Reference
        }
    }

    pub(super) fn resolve(self, reference_wide: bool) -> PrefillPolicy {
        match self {
            Self::Fast => PrefillPolicy::Fast,
            Self::Reference if reference_wide => PrefillPolicy::ReferenceWide,
            Self::Reference => PrefillPolicy::Reference,
        }
    }
}

pub(super) const ATTENTION_PREFILL_WIDTH: usize = 128;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum PrefillPolicy {
    #[default]
    Reference,
    ReferenceWide,
    Fast,
}

impl PrefillPolicy {
    pub(super) fn width(self) -> usize {
        match self {
            Self::Reference => super::BASE_PREFILL_WIDTH,
            Self::ReferenceWide => 32,
            Self::Fast => 256,
        }
    }

    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Reference | Self::ReferenceWide => "reference",
        }
    }

    pub(super) fn is_fast(self) -> bool {
        self == Self::Fast
    }
    pub(super) fn batches_experts(self) -> bool {
        self != Self::Reference
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordinary_commands_default_to_fast_and_accept_explicit_reference() {
        for command in ["run", "chat", "bench", "check"] {
            assert_eq!(Profile::select(command, None), Profile::Fast);
            assert_eq!(
                Profile::select(command, Some(Profile::Reference)),
                Profile::Reference
            );
            assert_eq!(Profile::select(command, Some(Profile::Fast)), Profile::Fast);
        }
        #[cfg(feature = "serve")]
        {
            assert_eq!(Profile::select("serve", None), Profile::Fast);
            assert_eq!(
                Profile::select("serve", Some(Profile::Reference)),
                Profile::Reference
            );
        }
    }
}
