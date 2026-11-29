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

#[cfg(feature = "iq3")]
pub(super) fn iq3_switch(value: Option<&std::ffi::OsStr>, default: bool) -> bool {
    value.map_or(default, |value| value == "1")
}

pub(super) const ATTENTION_PREFILL_WIDTH: usize = 128;
pub(super) const FAST_PREFILL_WIDTH: usize = 256;
const MIN_WIDE: usize = 512;
const MAX_WIDE: usize = 4096;
pub(super) const MAX_IQ3_WIDE: usize = 3072;

pub(super) fn transient_widths(
    new_ids: usize,
    spare: usize,
    bytes: impl Fn(usize) -> usize,
) -> impl Iterator<Item = usize> {
    let unit = ATTENTION_PREFILL_WIDTH;
    let requested = new_ids.min(MAX_WIDE).div_ceil(unit);
    let preferred = (MIN_WIDE / unit..=requested)
        .rev()
        .find(|&units| bytes(units * unit) <= spare);
    preferred
        .into_iter()
        .flat_map(move |units| [units, units / 2])
        .map(move |units| units * unit)
        .filter(|&width| width >= MIN_WIDE)
}

#[test]
fn transient_width_respects_new_ids_and_live_spare() {
    let bytes = |width| width * 17 + 23;
    let choices = |ids, free| transient_widths(ids, free, bytes).collect::<Vec<_>>();
    assert_eq!(choices(7702, bytes(4096)), [4096, 2048]);
    assert_eq!(choices(7702, bytes(4096) - 1), [3968, 1920]);
    assert_eq!(choices(2611, bytes(2190)), [2176, 1024]);
    assert_eq!(choices(2611, bytes(4096)), [2688, 1280]);
    assert!(choices(384, usize::MAX).is_empty());
    assert!(choices(7702, bytes(512) - 1).is_empty());
}

pub(super) fn wide_prefill_eligible(policy: PrefillPolicy, new_ids: usize) -> bool {
    policy.is_fast() && new_ids > MIN_WIDE - ATTENTION_PREFILL_WIDTH
}

#[test]
fn transient_prefill_only_changes_long_fast_ranges() {
    use PrefillPolicy::{Fast, Reference};
    for (policy, ids, eligible) in [
        (Fast, 2611, true),
        (Fast, 384, false),
        (Reference, 7702, false),
    ] {
        assert_eq!(wide_prefill_eligible(policy, ids), eligible);
    }
}

#[derive(Debug)]
pub(super) struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("prefill cancelled")
    }
}

impl std::error::Error for Cancelled {}

pub(super) fn check_cancelled(cancel: Option<&dyn Fn() -> bool>) -> crate::Result<()> {
    if cancel.is_some_and(|cancel| cancel()) {
        return Err(Cancelled.into());
    }
    Ok(())
}

pub(super) fn checkpoint(
    stream: &crate::gpu::driver::Stream,
    cancel: Option<&dyn Fn() -> bool>,
) -> crate::Result<()> {
    checkpoint_after(|| stream.synchronize(), cancel)
}

fn checkpoint_after(
    fence: impl FnOnce() -> Result<(), super::driver::Error>,
    cancel: Option<&dyn Fn() -> bool>,
) -> crate::Result<()> {
    if cancel.is_some() {
        super::driver::guard_cleanup(fence())?;
    }
    check_cancelled(cancel)
}

#[cfg(all(test, feature = "serve"))]
#[test]
fn segment_fence_poison_precedes_cancellation() {
    use super::driver;
    use crate::serve::{run_worker, QueueLimits, Sampling};
    use std::{cell::Cell, process::Command};

    const CHILD: &str = "INK_TEST_SEGMENT_FENCE";
    if std::env::var_os(CHILD).is_some() {
        run_worker(
            0,
            QueueLimits::new(1, 4096).unwrap(),
            Sampling::default(),
            |_worker| {
                let _ = checkpoint_after(
                    || Err(driver::Error(driver::ILLEGAL_ADDRESS_STATUS)),
                    Some(&|| panic!("client cancellation hid a failed segment fence")),
                );
                panic!("worker survived context loss");
            },
        ).unwrap();
        return;
    }
    let fenced = Cell::new(false);
    let result = checkpoint_after(|| { fenced.set(true); Ok(()) }, Some(&|| {
        assert!(fenced.get());
        true
    }));
    assert!(result.unwrap_err().is::<Cancelled>());
    let path = module_path!().split_once("::").unwrap().1;
    let child = Command::new(std::env::current_exe().unwrap())
        .args(["--nocapture", "--exact", &format!("{path}::segment_fence_poison_precedes_cancellation")])
        .env(CHILD, "1")
        .output()
        .unwrap();
    assert_eq!(child.status.code(), Some(70), "{child:?}");
    assert!(String::from_utf8_lossy(&child.stderr).contains("fatal Messages worker failure"));
}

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
            Self::Fast => FAST_PREFILL_WIDTH,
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
