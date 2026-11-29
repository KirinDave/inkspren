//! Real-time Dual Token Telemetry for the `inkling-ikv` TUI harness.
//!
//! Tracks and compares:
//! 1. **Naive / Logical tokens (`naive_tok`)**: total BPE tokens represented by system prompt +
//!    mounted `.ikv` files + chat/tool text + generated output.
//! 2. **Real Computed / Prefilled tokens (`prefilled_tok`)**: tokens that actually ran GPU forward
//!    passes in this session (skipping all `.ikv`-mounted tokens!), plus `% skipped` savings.
//! 3. **Active Attention Slots Seen Per Step**:
//!    - 40 SWA layers: `min(naive_tok, 1024)` slots
//!    - 8 Global layers: `naive_tok` slots
//!    - 48-layer weighted average: `(40 * min(T, 1024) + 8 * T) / 48`
//!    - `Kv256k-Sparse` (`Top-K = 64` pages of 128 tok + per-page centroids):
//!      `min(T, 1024) + min(T.saturating_sub(1024), 64 * 128) + T.saturating_sub(1024).div_ceil(128)`
//!    - RAM footprint comparison: `~5.5 KiB/tok` `.ikv` (WHT-K3V2) vs `32 KiB/tok` raw FP16 FullKV.

use inkspren::engine::EXT;

pub const N_SWA_LAYERS: usize = 40;
pub const N_GLOBAL_LAYERS: usize = 8;
pub const N_TOTAL_LAYERS: usize = N_SWA_LAYERS + N_GLOBAL_LAYERS;
pub const SPARSE_TOPK_PAGES: usize = 64;
pub const SPARSE_PAGE_TOKS: usize = 128;
pub const FP16_FULL_KIB_PER_TOK: f64 = 32.0;
pub const IKV_KIB_PER_TOK: f64 = 5.5;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TokenTelemetry {
    /// System prompt tokens prefilled on GPU.
    pub sys_tok: usize,
    /// Tokens stitched directly from `.ikv` cartridges (ZERO GPU prefill!).
    pub mounted_ikv_tok: usize,
    /// Raw user/tool text tokens prefilled on GPU.
    pub raw_text_tok: usize,
    /// Assistant tokens decoded on GPU this session.
    pub generated_tok: usize,
    /// Total `.ikv` file bytes mounted in this session.
    pub mounted_ikv_bytes: u64,
    /// Total `.ikv` stitch latency in tenths of a millisecond.
    pub mounted_stitch_ms_tenths: u64,
    /// Maximum context length of the engine.
    pub max_ctx: usize,
}

impl TokenTelemetry {
    pub fn new(max_ctx: usize) -> Self {
        Self {
            max_ctx,
            ..Default::default()
        }
    }

    pub fn clear(&mut self) {
        let max_ctx = self.max_ctx;
        *self = Self::new(max_ctx);
    }

    /// 1. Naive / logical tokens: total BPE tokens the conversation + mounted files represent.
    #[inline]
    pub fn naive_tok(&self) -> usize {
        self.sys_tok + self.mounted_ikv_tok + self.raw_text_tok + self.generated_tok
    }

    /// 2. Real computed / prefilled tokens: tokens the GPU actually ran forward passes on
    ///    this session (`sys + raw_text + generated`, skipping all `mounted_ikv_tok`).
    #[inline]
    pub fn prefilled_tok(&self) -> usize {
        self.sys_tok + self.raw_text_tok + self.generated_tok
    }

    /// Tokens skipped from GPU prefill thanks to `.ikv` mounting.
    #[inline]
    pub fn skipped_tok(&self) -> usize {
        self.mounted_ikv_tok
    }

    /// Percentage of logical tokens skipped from GPU prefill (`0.0 ..= 100.0`).
    #[inline]
    pub fn skipped_pct(&self) -> f64 {
        let n = self.naive_tok();
        if n == 0 {
            0.0
        } else {
            (self.mounted_ikv_tok as f64 / n as f64) * 100.0
        }
    }

    /// 3a. Active attention slots seen per step by each of the 40 SWA layers: `min(T, 1024)`.
    #[inline]
    pub fn attn_swa_tok(&self) -> usize {
        self.naive_tok().min(EXT)
    }

    /// 3b. Active attention slots seen per step by each of the 8 Global layers: `T`.
    #[inline]
    pub fn attn_global_tok(&self) -> usize {
        self.naive_tok()
    }

    /// 3c. Weighted 48-layer average attention slots seen per step:
    /// `(40 * min(T, 1024) + 8 * T) / 48`.
    #[inline]
    pub fn attn_48l_avg(&self) -> f64 {
        let swa = self.attn_swa_tok() as f64;
        let glob = self.attn_global_tok() as f64;
        (N_SWA_LAYERS as f64 * swa + N_GLOBAL_LAYERS as f64 * glob) / N_TOTAL_LAYERS as f64
    }

    /// 3d. `Kv256k-Sparse` (`Top-K = 64` 128-tok pages + 1 centroid per far page) active slots
    /// that a Global layer would attend to at `T = naive_tok()`:
    /// `min(T, 1024) + min(T.saturating_sub(1024), 64*128) + T.saturating_sub(1024).div_ceil(128)`.
    #[inline]
    pub fn sparse_equiv_tok(&self) -> usize {
        let t = self.naive_tok();
        let far = t.saturating_sub(EXT);
        let centroids = if far == 0 {
            0
        } else {
            far.div_ceil(SPARSE_PAGE_TOKS)
        };
        t.min(EXT) + far.min(SPARSE_TOPK_PAGES * SPARSE_PAGE_TOKS) + centroids
    }

    /// Raw FP16 FullKV RAM footprint at `32 KiB / tok` (8 Full slots * 2 * 8 heads * 128 * 2B).
    #[inline]
    pub fn fp16_full_kv_kib(&self) -> f64 {
        self.naive_tok() as f64 * FP16_FULL_KIB_PER_TOK
    }

    /// Compressed `.ikv` WHT-K3V2 RAM/disk equivalent at `~5.5 KiB / tok`.
    #[inline]
    pub fn ikv_equiv_kib(&self) -> f64 {
        self.naive_tok() as f64 * IKV_KIB_PER_TOK
    }

    /// Crisp single-line status bar summary:
    /// `Tok: 35.2K naive | 0.8K computed (97.7% skipped) | SWA 1.0K / Glob 35.2K`
    pub fn format_status_bar(&self) -> String {
        let naive = fmt_tok_compact(self.naive_tok());
        let comp = fmt_tok_compact(self.prefilled_tok());
        let swa = fmt_tok_compact(self.attn_swa_tok());
        let glob = fmt_tok_compact(self.attn_global_tok());
        let avg = fmt_tok_compact(self.attn_48l_avg().round() as usize);
        let sparse = fmt_tok_compact(self.sparse_equiv_tok());
        format!(
            "Tok: {naive} naive | {comp} computed ({:.1}% skipped) | SWA {swa} / Glob {glob} (48L {avg}) | Sparse {sparse}",
            self.skipped_pct()
        )
    }

    /// Detailed multi-line breakdown for `/tokens` command.
    pub fn format_detailed_report(&self) -> Vec<String> {
        let t = self.naive_tok();
        let comp = self.prefilled_tok();
        let swa = self.attn_swa_tok();
        let glob = self.attn_global_tok();
        let avg = self.attn_48l_avg();
        let sparse = self.sparse_equiv_tok();
        let fp16_mib = self.fp16_full_kv_kib() / 1024.0;
        let ikv_mib = self.ikv_equiv_kib() / 1024.0;
        let stitch_ms = self.mounted_stitch_ms_tenths as f64 / 10.0;
        let mounted_mib = self.mounted_ikv_bytes as f64 / 1_048_576.0;

        vec![
            "Dual Token Telemetry:".to_string(),
            format!(
                "  1. Naive / Logical   : {} tok (sys {} + .ikv {} + chat/tool {} + gen {}) / {} ctx",
                t, self.sys_tok, self.mounted_ikv_tok, self.raw_text_tok, self.generated_tok, self.max_ctx
            ),
            format!(
                "  2. Real Computed GPU : {} tok forward-passed | {} tok skipped ({:.1}% .ikv savings)",
                comp,
                self.skipped_tok(),
                self.skipped_pct()
            ),
            format!(
                "  3. Active Attn Slots : 40 SWA = {} tok | 8 Global = {} tok | 48L avg = {:.1} tok",
                swa, glob, avg
            ),
            format!(
                "     Kv256k-Sparse eq. : {} tok/step (Top-K=64x128 + far centroids)",
                sparse
            ),
            format!(
                "  4. KV RAM Equivalent : ~{:.2} MiB .ikv (~5.5 KiB/tok) vs {:.2} MiB FP16 FullKV (32 KiB/tok)",
                ikv_mib, fp16_mib
            ),
            format!(
                "     Mounted .ikv I/O  : {:.2} MiB on disk | {:.1} ms total stitch time",
                mounted_mib, stitch_ms
            ),
        ]
    }
}

pub fn fmt_tok_compact(n: usize) -> String {
    if n >= 1_000_000 {
        format!("{:.2}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}K", n as f64 / 1_000.0)
    } else {
        format!("{n}")
    }
}

pub fn fmt_bytes_compact(b: u64) -> String {
    if b >= (1u64 << 30) {
        format!("{:.2} GiB", b as f64 / (1u64 << 30) as f64)
    } else if b >= (1u64 << 20) {
        format!("{:.1} MiB", b as f64 / (1u64 << 20) as f64)
    } else if b >= 1024 {
        format!("{:.1} KiB", b as f64 / 1024.0)
    } else {
        format!("{b} B")
    }
}
