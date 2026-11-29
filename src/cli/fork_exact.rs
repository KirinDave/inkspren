#[cfg(all(target_os = "linux", feature = "serve", feature = "rocm", feature = "iq3"))]
use facet::Facet;
#[cfg(all(target_os = "linux", feature = "serve", feature = "rocm", feature = "iq3"))]
use figue as args;
#[cfg(all(target_os = "linux", feature = "serve", feature = "rocm", feature = "iq3"))]
use std::path::PathBuf;

/// `inkspren fork-exact`: two greedy local continuations from one branch plan, no service.
#[cfg(all(target_os = "linux", feature = "serve", feature = "rocm", feature = "iq3"))]
#[derive(Clone, Debug, Facet)]
pub(crate) struct ForkExactArgs {
    /// Path to a native ROCm IQ3 model (runs in Fast/Hidden FP16 mode).
    #[facet(args::named, args::short = 'm')]
    pub(crate) model: PathBuf,
    /// Path to the branch plan JSON file (up to 512 KiB; see README.md for the schema).
    #[facet(args::named)]
    pub(crate) plan: PathBuf,
}

#[cfg(all(target_os = "linux", feature = "serve", feature = "rocm", feature = "iq3"))]
impl From<ForkExactArgs> for inkspren_core::ForkExactConfig {
    fn from(a: ForkExactArgs) -> Self {
        Self {
            model: a.model,
            plan: a.plan,
        }
    }
}
