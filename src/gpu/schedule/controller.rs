use super::PrefillPolicy;

#[derive(Clone, Copy)]
pub(super) enum Site {
    Attention,
    Ffn,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Norm {
    Split,
    LastArrival,
    Row(u32),
}

pub(super) fn select(profile: PrefillPolicy, generation: bool, rows: usize, site: Site) -> Norm {
    if !profile.is_fast() {
        return Norm::Split;
    }
    match (generation, rows, site) {
        (true, 1, Site::Attention) => Norm::LastArrival,
        (false, 2..=15, _) => Norm::LastArrival,
        (false, 16..=63, _) => Norm::Row(512),
        (false, 64..=256, _) => Norm::Row(256),
        _ => Norm::Split,
    }
}

pub(super) fn iq3_bundle(profile: PrefillPolicy, generation: bool, rows: usize, iq3: bool) -> bool {
    profile.is_fast() && generation && rows == 1 && iq3
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn controller_dispatch_preserves_reference_and_prefill_tails() {
        for site in [Site::Attention, Site::Ffn] {
            for profile in [PrefillPolicy::Reference, PrefillPolicy::ReferenceWide] {
                for (generation, rows) in [(true, 1), (false, 1), (false, 16), (false, 256)] {
                    assert_eq!(select(profile, generation, rows, site), Norm::Split);
                }
            }
            for (rows, expected) in [
                (1, Norm::Split),
                (2, Norm::LastArrival),
                (15, Norm::LastArrival),
                (16, Norm::Row(512)),
                (63, Norm::Row(512)),
                (64, Norm::Row(256)),
                (256, Norm::Row(256)),
            ] {
                assert_eq!(select(PrefillPolicy::Fast, false, rows, site), expected);
            }
        }
    }

    #[test]
    fn generation_uses_last_arrival_only_for_attention_and_bundle_only_for_iq3() {
        let fast = PrefillPolicy::Fast;
        assert_eq!(select(fast, true, 1, Site::Attention), Norm::LastArrival);
        assert_eq!(select(fast, true, 1, Site::Ffn), Norm::Split);
        assert!(iq3_bundle(fast, true, 1, true));
        assert!(!iq3_bundle(fast, true, 1, false));
        assert!(!iq3_bundle(fast, false, 1, true));
        assert!(!iq3_bundle(fast, true, 2, true));
        assert!(!iq3_bundle(PrefillPolicy::Reference, true, 1, true));
    }
}
