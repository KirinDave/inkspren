//! Structured domain errors for `inkspren-core`, powered by `facet` + `facet-error`.
//!
//! Every variant is a concrete, typed failure mode (no SmolStr-bag catch-alls),
//! `Send + Sync + 'static`, and preserves causal chains via `#[facet(error::source)]`
//! and `#[facet(error::from)]`.

use facet::Facet;
use facet_error as error;
use smol_str::{SmolStr, ToSmolStr};
use std::path::PathBuf;

/// Opaque wrapper around a concrete backend error (`inkspren-gpu` or `inkspren-metal`)
/// that implements `std::error::Error` directly while forwarding `source()`.
#[derive(Debug)]
pub struct BackendError(pub Box<dyn std::error::Error + Send + Sync + 'static>);

impl std::fmt::Display for BackendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&*self.0, f)
    }
}

impl std::error::Error for BackendError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.0.source()
    }
}

/// Compact boxed error type for portable core operations (`size_of == size_of::<usize>()`).
///
/// Follows the `serde_json::Error` pattern so `Result<T, CoreError>` carries only a single
/// pointer on the stack (with niche optimization: `size_of::<Result<()>>() == size_of::<usize>()`).
#[derive(Debug)]
pub struct CoreError {
    kind: Box<CoreErrorKind>,
}

const _: () = assert!(std::mem::size_of::<CoreError>() == std::mem::size_of::<usize>());
const _: () = assert!(std::mem::size_of::<Result<()>>() == std::mem::size_of::<usize>());

impl CoreError {
    #[cold]
    #[inline(never)]
    pub fn new(kind: CoreErrorKind) -> Self {
        Self {
            kind: Box::new(kind),
        }
    }

    pub fn kind(&self) -> &CoreErrorKind {
        &self.kind
    }

    pub fn into_kind(self) -> CoreErrorKind {
        *self.kind
    }

    #[cold]
    #[inline(never)]
    pub fn backend<E>(err: E) -> Self
    where
        E: std::error::Error + Send + Sync + 'static,
    {
        Self::new(CoreErrorKind::Backend(BackendError(Box::new(err))))
    }

    #[cold]
    #[inline(never)]
    pub fn io_context(
        context: &'static str,
        path: impl Into<PathBuf>,
        source: std::io::Error,
    ) -> Self {
        Self::new(CoreErrorKind::IoContext {
            context,
            path: path.into().display().to_smolstr(),
            source,
        })
    }
}

impl std::fmt::Display for CoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &*self.kind {
            CoreErrorKind::Io(e) => std::fmt::Display::fmt(e, f),
            CoreErrorKind::Json(e) => std::fmt::Display::fmt(e, f),
            CoreErrorKind::Utf8(e) => std::fmt::Display::fmt(e, f),
            CoreErrorKind::ParseInt(e) => std::fmt::Display::fmt(e, f),
            CoreErrorKind::ParseFloat(e) => std::fmt::Display::fmt(e, f),
            CoreErrorKind::TryReserve(e) => std::fmt::Display::fmt(e, f),
            CoreErrorKind::Config(e) => std::fmt::Display::fmt(e, f),
            CoreErrorKind::Ikv(e) => std::fmt::Display::fmt(e, f),
            CoreErrorKind::Policy(e) => std::fmt::Display::fmt(e, f),
            CoreErrorKind::KvFull(e) => std::fmt::Display::fmt(e, f),
            CoreErrorKind::Backend(e) => std::fmt::Display::fmt(e, f),
            other => std::fmt::Display::fmt(other, f),
        }
    }
}

impl std::error::Error for CoreError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match &*self.kind {
            CoreErrorKind::Io(e) => e.source(),
            CoreErrorKind::Json(e) => e.source(),
            CoreErrorKind::Utf8(e) => e.source(),
            CoreErrorKind::ParseInt(e) => e.source(),
            CoreErrorKind::ParseFloat(e) => e.source(),
            CoreErrorKind::TryReserve(e) => e.source(),
            CoreErrorKind::Config(e) => e.source(),
            CoreErrorKind::Ikv(e) => e.source(),
            CoreErrorKind::Policy(e) => e.source(),
            CoreErrorKind::KvFull(e) => e.source(),
            CoreErrorKind::Backend(e) => e.source(),
            other => other.source(),
        }
    }
}

macro_rules! impl_from_core_kind {
    ($($ty:ty),* $(,)?) => {
        $(
            impl From<$ty> for CoreError {
                #[cold]
                #[inline(never)]
                fn from(err: $ty) -> Self {
                    Self::new(CoreErrorKind::from(err))
                }
            }
        )*
    };
}

impl_from_core_kind!(
    CoreErrorKind,
    std::io::Error,
    serde_json::Error,
    std::str::Utf8Error,
    std::num::ParseIntError,
    std::num::ParseFloatError,
    std::collections::TryReserveError,
    ConfigError,
    IkvError,
    crate::policy::Error,
    crate::multistream::tick::KvFull,
);

/// Structured error categories for portable core operations.
#[derive(Debug, Facet)]
#[repr(u8)]
#[facet(derive(Error))]
#[non_exhaustive]
pub enum CoreErrorKind {
    /// {context} ({path})
    IoContext {
        context: &'static str,
        path: SmolStr,
        #[facet(opaque)]
        #[facet(error::source)]
        source: std::io::Error,
    },

    /// I/O failure
    Io(
        #[facet(opaque)]
        #[facet(error::from)]
        std::io::Error,
    ),

    /// JSON parse or serialization failure
    Json(
        #[facet(opaque)]
        #[facet(error::from)]
        serde_json::Error,
    ),

    /// invalid UTF-8 sequence
    Utf8(
        #[facet(opaque)]
        #[facet(error::from)]
        std::str::Utf8Error,
    ),

    /// invalid integer literal
    ParseInt(
        #[facet(opaque)]
        #[facet(error::from)]
        std::num::ParseIntError,
    ),

    /// invalid floating-point literal
    ParseFloat(
        #[facet(opaque)]
        #[facet(error::from)]
        std::num::ParseFloatError,
    ),

    /// host memory allocation failed
    TryReserve(
        #[facet(opaque)]
        #[facet(error::from)]
        std::collections::TryReserveError,
    ),

    /// configuration error
    Config(#[facet(error::from)] ConfigError),

    /// IKV1 cartridge error
    Ikv(#[facet(error::from)] IkvError),

    /// policy error
    Policy(
        #[facet(opaque)]
        #[facet(error::from)]
        crate::policy::Error,
    ),

    /// shared Multi-Stream KV cache is full
    KvFull(
        #[facet(opaque)]
        #[facet(error::from)]
        crate::multistream::tick::KvFull,
    ),

    /// inference backend error
    Backend(
        #[facet(opaque)]
        #[facet(error::source)]
        BackendError,
    ),

    /// invalid runtime patch plan: {detail}
    PatchPlan { detail: SmolStr },
}

/// Configuration and runtime limit validation errors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Facet)]
#[repr(u8)]
#[facet(derive(Error))]
#[non_exhaustive]
pub enum ConfigError {
    /// --parking-device-after must be no more than one year in seconds
    ParkingDeviceIdleTooLarge,

    /// --parking-ram-mib is too large
    ParkingRamOverflow,

    /// --parking-disk-after must be no more than one year in seconds
    ParkingDiskIdleTooLarge,

    /// --parking-disk-mib is too large
    ParkingDiskOverflow,

    /// Messages admitted request limit must be positive and fit the queue
    QueueAdmittedOutOfRange,

    /// Messages output buffer must be at least two bytes and fit the queue
    QueueOutputBufferOutOfRange,

    /// required environment variable `{name}` is not set
    MissingEnvVar { name: &'static str },

    /// INK_KV_PREALLOC requires an explicit --ctx
    PreallocRequiresExplicitCtx,

    /// explicit preallocation exceeds Metal KV limit
    PreallocExceedsMetalLimit,

    /// Metal release context overflows
    MetalContextOverflow,
}

/// IKV1 cartridge codec, section validation, and compilation errors.
#[derive(Clone, Debug, PartialEq, Eq, Facet)]
#[repr(u8)]
#[facet(derive(Error))]
#[non_exhaustive]
pub enum IkvError {
    /// invalid IKV1 token sequence, vocabulary, or codec
    InvalidInput,

    /// IKV1 extent overflow
    ExtentOverflow,

    /// invalid cartridge state plane extent
    InvalidPlaneExtent,

    /// nonfinite value in cartridge KV state
    NonFiniteState,

    /// invalid state convolution extent
    InvalidConvExtent,

    /// invalid convolution value for IKV1 codec
    InvalidConvValue,

    /// IKV1 header truncated ({bytes} bytes)
    TruncatedHeader { bytes: usize },

    /// invalid .ikv magic bytes
    InvalidMagic,

    /// unsupported .ikv version {version} (expected {expected})
    UnsupportedVersion { version: u32, expected: u32 },

    /// unsupported .ikv kv_format {format}
    UnsupportedCodec { format: u32 },

    /// .ikv source name exceeds wire limit
    SourceNameTooLong,

    /// .ikv source name extends past header page
    SourceNamePastHeader,

    /// .ikv source name is not valid UTF-8
    NonUtf8SourceName,

    /// invalid IKV1 token or page count
    InvalidTokenOrPageCount,

    /// cartridge file `{path}` is too small ({bytes} bytes)
    FileTooSmall { path: SmolStr, bytes: u64 },

    /// incompatible IKV1 geometry or flags
    IncompatibleGeometry,

    /// incompatible IKV1 SWA tail length
    IncompatibleSwaTail,

    /// incompatible IKV1 cache format flags
    IncompatibleFormatFlags,

    /// IKV1 section size overflow
    SectionSizeOverflow,

    /// IKV1 section offset overflow
    SectionOffsetOverflow,

    /// invalid IKV1 {section} section
    InvalidSection { section: &'static str },

    /// token range [{start}..{end}) out of bounds for `{path}` ({total} tokens)
    TokenRangeOutOfBounds {
        path: SmolStr,
        start: usize,
        end: usize,
        total: usize,
    },

    /// invalid IKV1 token ID {id} (vocab {vocab})
    TokenIdOutOfRange { id: u32, vocab: u32 },

    /// page {page} out of range ({total} pages)
    PageOutOfRange { page: usize, total: usize },

    /// page buffer length {got} does not match expected {expected}
    PageBufferLengthMismatch { got: usize, expected: usize },

    /// SWA selection is outside the stored IKV1 tail
    SwaSelectionOutOfRange,

    /// IKV1 cartridge has no terminal convolution state
    MissingConvolutionTail,

    /// source input path does not exist: `{path}`
    InputNotFound { path: SmolStr },

    /// input file appears binary: `{path}`
    BinaryInput { path: SmolStr },

    /// input file is not valid UTF-8: `{path}`
    NonUtf8Input { path: SmolStr },

    /// no readable UTF-8 text files found in `{path}`
    NoTextFilesFound { path: SmolStr },

    /// unsupported input path type: `{path}`
    UnsupportedInputPath { path: SmolStr },

    /// source changed while packing; cartridge not published
    SourceChanged,

    /// cartridge vocabulary ({cartridge}) does not match model ({model})
    VocabMismatch { cartridge: u32, model: usize },

    /// cartridge miss: framed source edition or canonical token tape changed; use --raw-source
    ProvenanceMismatch,
}

pub type Error = CoreError;
pub type Result<T> = std::result::Result<T, CoreError>;
