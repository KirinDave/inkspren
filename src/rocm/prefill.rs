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
            Self::Reference => 16,
            Self::ReferenceWide => 32,
            Self::Fast => 256,
        }
    }

    pub(super) fn is_fast(self) -> bool {
        self == Self::Fast
    }
    pub(super) fn batches_experts(self) -> bool {
        self != Self::Reference
    }
}
