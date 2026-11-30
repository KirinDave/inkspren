//! Cost-aware adaptive speculation width controller (`W ∈ 2..=8`).
//!
//! Ported from Lucebox's `AdaptiveSpecWidth` (`ReachedDepths` acceptance model
//! + rolling measured step-cost table with outlier clamping and periodic `+1`
//! exploration probes), extended with separate cost tables per context-length
//! bucket and dense vs. paged/sparse KV mode so the controller automatically
//! tracks both captured-graph dense decode and eager paged-sparse decode.

use crate::schedule::verify_graph::WIDTH as MAX_WIDTH;
use std::collections::VecDeque;

pub(crate) const MIN_WIDTH: usize = 2;
const MAX_DRAFTS: usize = MAX_WIDTH - 1; // 7 draft tokens (total verify width 8)
const DEPTH_WINDOW: usize = 128;
const PRIOR_WEIGHT: f64 = 8.0;
const PRIOR_ACCEPT: f64 = 0.72;
const PRIOR_CONF: f64 = 0.80;
const COST_WINDOW: usize = 16;
const COST_WARMUP: usize = 3;
const OUTLIER_HI: f64 = 1.25;
const OUTLIER_LO: f64 = 0.50;
const PROBE_INTERVAL: u64 = 17;
const CTX_BUCKETS: usize = 4;

fn ctx_bucket(pos: usize) -> usize {
    if pos < 4096 {
        0
    } else if pos < 16384 {
        1
    } else if pos < 65536 {
        2
    } else {
        3
    }
}

fn env_fixed_width() -> Option<usize> {
    let raw = std::env::var("INK_SPEC_WIDTH").ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        return None;
    }
    trimmed
        .parse::<usize>()
        .ok()
        .map(|w| w.clamp(MIN_WIDTH, MAX_WIDTH))
}

fn env_conf_gate() -> bool {
    match std::env::var("INK_CONF_GATE") {
        Ok(raw) => {
            let trimmed = raw.trim();
            !(trimmed == "0"
                || trimmed.eq_ignore_ascii_case("off")
                || trimmed.eq_ignore_ascii_case("false")
                || trimmed.eq_ignore_ascii_case("no"))
        }
        Err(_) => true,
    }
}

#[derive(Clone)]
struct DepthSample {
    drafts_verified: usize, // w - 1 in 1..=MAX_DRAFTS
    drafts_accepted: usize, // keep - 1 in 0..=drafts_verified
    conf: Option<[f32; MAX_DRAFTS]>,
}

#[derive(Clone)]
struct CostEntry {
    samples: VecDeque<f64>,
    sum: f64,
}

impl CostEntry {
    fn new() -> Self {
        Self {
            samples: VecDeque::with_capacity(COST_WINDOW),
            sum: 0.0,
        }
    }

    fn mean(&self) -> Option<f64> {
        (!self.samples.is_empty()).then(|| self.sum / self.samples.len() as f64)
    }

    fn record(&mut self, mut ms: f64) {
        if !ms.is_finite() || ms <= 0.0 {
            return;
        }
        if let Some(mean) = self.mean().filter(|_| self.samples.len() >= COST_WARMUP) {
            ms = ms.clamp(mean * OUTLIER_LO, mean * OUTLIER_HI);
        }
        if self.samples.len() == COST_WINDOW {
            if let Some(old) = self.samples.pop_front() {
                self.sum -= old;
            }
        }
        self.samples.push_back(ms);
        self.sum += ms;
    }
}

#[derive(Clone)]
struct CostTable {
    entries: [CostEntry; MAX_WIDTH + 1],
}

impl CostTable {
    fn new() -> Self {
        Self {
            entries: std::array::from_fn(|_| CostEntry::new()),
        }
    }

    fn record(&mut self, width: usize, ms: f64) {
        if (MIN_WIDTH..=MAX_WIDTH).contains(&width) {
            self.entries[width].record(ms);
        }
    }

    /// Estimate steady-state step cost (ms) for `width` using measured samples
    /// when available, linearly interpolating between measured neighbors, or
    /// scaling gently from an anchor when unmeasured.
    fn estimate(&self, width: usize, dense: bool) -> f64 {
        if let Some(m) = self.entries[width].mean() {
            return m;
        }
        // Find nearest measured width below and above.
        let lo = (MIN_WIDTH..width)
            .rev()
            .find_map(|w| self.entries[w].mean().map(|m| (w, m)));
        let hi = ((width + 1)..=MAX_WIDTH)
            .find_map(|w| self.entries[w].mean().map(|m| (w, m)));
        // Empirical slope on gfx1201 for 128-expert top-8 MoE: dense captured graphs
        // stay on the single-chunk RHS=4 fast path for W<=4 (~11%/tok), then pay a
        // second matvec/head chunk for W>4 (~17%/tok); paged is ~20%/tok throughout.
        let slope_per_tok = if !dense {
            0.20
        } else if width > 4 {
            0.17
        } else {
            0.11
        };
        match (lo, hi) {
            (Some((w0, c0)), Some((w1, c1))) => {
                let t = (width - w0) as f64 / (w1 - w0) as f64;
                c0 + t * (c1 - c0)
            }
            (Some((w0, c0)), None) => {
                c0 * (1.0 + slope_per_tok * (width - w0) as f64)
            }
            (None, Some((w1, c1))) => {
                c1 / (1.0 + slope_per_tok * (w1 - width) as f64)
            }
            (None, None) => 17.5 * (1.0 + slope_per_tok * (width - MIN_WIDTH) as f64),
        }
    }
}

pub(crate) struct AdaptiveSpecWidth {
    fixed: Option<usize>,
    conf_gate: bool,
    window: VecDeque<DepthSample>,
    reached: [u64; MAX_DRAFTS],
    accepted: [u64; MAX_DRAFTS],
    conf_accepted: [u64; MAX_DRAFTS],
    conf_sum: [f64; MAX_DRAFTS],
    // [dense_or_paged][ctx_bucket]: 0 = dense, 1 = paged/sparse
    costs: [[CostTable; CTX_BUCKETS]; 2],
    steps: u64,
    last_width: usize,
    last_keep: usize,
    pub(crate) width_hist: [u64; MAX_WIDTH + 1],
}

impl AdaptiveSpecWidth {
    pub(crate) fn new() -> Self {
        Self {
            fixed: env_fixed_width(),
            conf_gate: env_conf_gate(),
            window: VecDeque::with_capacity(DEPTH_WINDOW),
            reached: [0; MAX_DRAFTS],
            accepted: [0; MAX_DRAFTS],
            conf_accepted: [0; MAX_DRAFTS],
            conf_sum: [0.0; MAX_DRAFTS],
            costs: std::array::from_fn(|_| std::array::from_fn(|_| CostTable::new())),
            steps: 0,
            last_width: 4,
            last_keep: 0,
            width_hist: [0; MAX_WIDTH + 1],
        }
    }

    pub(crate) fn conf_gate_enabled(&self) -> bool {
        self.conf_gate && self.fixed.is_none()
    }

    pub(crate) fn reset_acceptance(&mut self) {
        self.window.clear();
        self.reached = [0; MAX_DRAFTS];
        self.accepted = [0; MAX_DRAFTS];
        self.conf_accepted = [0; MAX_DRAFTS];
        self.conf_sum = [0.0; MAX_DRAFTS];
        self.last_keep = 0;
    }

    pub(crate) fn label(&self) -> String {
        match self.fixed {
            Some(w) => format!("W{w}"),
            None => format!("W{MIN_WIDTH}..{MAX_WIDTH}"),
        }
    }

    /// Smoothed per-depth conditional acceptance probability P(accept depth d | reached depth d).
    fn depth_prob(&self, d: usize) -> f64 {
        let r = self.reached[d] as f64;
        let a = self.accepted[d] as f64;
        let p = (a + PRIOR_WEIGHT * PRIOR_ACCEPT) / (r + PRIOR_WEIGHT);
        p.clamp(0.02, 0.995)
    }

    /// Expected accepted tokens (including root token 0) for verifying `width` tokens.
    pub(crate) fn expected_keep(&self, width: usize) -> f64 {
        let mut expected = 1.0;
        let mut survival = 1.0;
        for d in 0..width.saturating_sub(1).min(MAX_DRAFTS) {
            survival *= self.depth_prob(d);
            expected += survival;
        }
        expected
    }

    /// Expected accepted tokens (including root token 0) for verifying `width` tokens,
    /// modulated by per-window drafter token confidences calibrated online per depth.
    pub(crate) fn expected_keep_with_conf(
        &self,
        width: usize,
        conf: &[f32; MAX_DRAFTS],
    ) -> f64 {
        let mut expected = 1.0;
        let mut survival = 1.0;
        for d in 0..width.saturating_sub(1).min(MAX_DRAFTS) {
            let c = f64::from(conf[d]);
            let p = if c.is_finite() && c > 0.0 && c <= 1.0001 {
                let alpha = (self.conf_accepted[d] as f64 + PRIOR_WEIGHT * PRIOR_ACCEPT)
                    / (self.conf_sum[d].max(0.0) + PRIOR_WEIGHT * PRIOR_CONF);
                (alpha * c.clamp(0.0, 1.0)).clamp(0.02, 0.99)
            } else {
                self.depth_prob(d)
            };
            survival *= p;
            expected += survival;
        }
        expected
    }

    pub(crate) fn choose_with_conf(
        &self,
        pos: usize,
        paged: bool,
        max_allowed: usize,
        conf: Option<[f32; MAX_DRAFTS]>,
    ) -> usize {
        if !self.conf_gate || self.fixed.is_some() {
            return self.choose(pos, paged, max_allowed);
        }
        let Some(conf) = conf else {
            return self.choose(pos, paged, max_allowed);
        };
        let cap = max_allowed.min(MAX_WIDTH);
        if cap <= MIN_WIDTH {
            return cap.max(1);
        }
        // Anchor W4 on the very first step so the cost table has an immediate real sample.
        if self.steps == 0 {
            return 4usize.min(cap);
        }
        let mode = usize::from(paged);
        let bucket = ctx_bucket(pos);
        let table = &self.costs[mode][bucket];
        let mut best_w = MIN_WIDTH;
        let mut best_tps = -1.0f64;
        for w in MIN_WIDTH..=cap {
            let cost = table.estimate(w, !paged).max(0.1);
            let tps = self.expected_keep_with_conf(w, &conf) / cost;
            let margin = if w > 4 && table.entries[w].mean().is_none() {
                1.02
            } else {
                1.0
            };
            if tps > best_tps * margin {
                best_tps = tps;
                best_w = w;
            }
        }
        best_w
    }

    pub(crate) fn choose(&self, pos: usize, paged: bool, max_allowed: usize) -> usize {
        let cap = max_allowed.min(MAX_WIDTH);
        if cap <= MIN_WIDTH {
            return cap.max(1);
        }
        if let Some(w) = self.fixed {
            return w.min(cap);
        }
        // Warm start on W4 for the first two steps so we anchor the cost model
        // on the sweet-spot width before exploring upward/downward.
        if self.steps < 2 {
            return 4usize.min(cap);
        }
        let mode = usize::from(paged);
        let bucket = ctx_bucket(pos);
        let table = &self.costs[mode][bucket];
        let mut best_w = MIN_WIDTH;
        let mut best_tps = -1.0f64;
        for w in MIN_WIDTH..=cap {
            let cost = table.estimate(w, !paged).max(0.1);
            let tps = self.expected_keep(w) / cost;
            if tps > best_tps {
                best_tps = tps;
                best_w = w;
            }
        }
        // Periodic +1 exploration probe (when high acceptance makes widening plausible)
        // or -1 calibration probe (if the width just below hasn't been measured yet).
        if best_w > MIN_WIDTH && table.entries[best_w - 1].mean().is_none() && self.steps == 3 {
            return best_w - 1;
        }
        if best_w < cap && self.steps > 0 {
            let next_w = best_w + 1;
            let unmeasured = table.entries[next_w].mean().is_none();
            let tail_d = (best_w - 2).min(MAX_DRAFTS - 1);
            let want_probe = if unmeasured {
                // Probe an unmeasured wider width once when tail acceptance is genuinely high.
                self.last_keep == self.last_width
                    && self.last_width == best_w
                    && self.steps >= 5
                    && self.depth_prob(tail_d) >= 0.68
            } else {
                // Only re-probe an already-measured wider width rarely, and never if its
                // measured throughput is clearly worse than best_w.
                let cand_tps = self.expected_keep(next_w) / table.estimate(next_w, !paged).max(0.1);
                self.steps.is_multiple_of(PROBE_INTERVAL * 3)
                    && self.depth_prob(tail_d) >= 0.65
                    && cand_tps >= best_tps * 0.92
            };
            if want_probe {
                return next_w;
            }
        }
        best_w
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn observe(
        &mut self,
        pos: usize,
        paged: bool,
        verified_width: usize,
        keep: usize,
        elapsed_ms: f64,
        graph_built: bool,
        conf: Option<[f32; MAX_DRAFTS]>,
    ) {
        if !(MIN_WIDTH..=MAX_WIDTH).contains(&verified_width) {
            return;
        }
        self.steps += 1;
        self.last_width = verified_width;
        self.last_keep = keep;
        self.width_hist[verified_width] += 1;

        let drafts_verified = verified_width - 1;
        let drafts_accepted = keep.saturating_sub(1).min(drafts_verified);
        if self.window.len() == DEPTH_WINDOW {
            if let Some(old) = self.window.pop_front() {
                for d in 0..old.drafts_accepted {
                    self.reached[d] -= 1;
                    self.accepted[d] -= 1;
                }
                if old.drafts_accepted < old.drafts_verified {
                    self.reached[old.drafts_accepted] -= 1;
                }
                if let Some(c) = old.conf {
                    for d in 0..old.drafts_accepted {
                        let v = f64::from(c[d]);
                        if v.is_finite() && v > 0.0 && v <= 1.0001 {
                            self.conf_accepted[d] -= 1;
                            self.conf_sum[d] = (self.conf_sum[d] - v.clamp(0.0, 1.0)).max(0.0);
                        }
                    }
                    if old.drafts_accepted < old.drafts_verified {
                        let v = f64::from(c[old.drafts_accepted]);
                        if v.is_finite() && v > 0.0 && v <= 1.0001 {
                            self.conf_sum[old.drafts_accepted] =
                                (self.conf_sum[old.drafts_accepted] - v.clamp(0.0, 1.0)).max(0.0);
                        }
                    }
                }
            }
        }
        for d in 0..drafts_accepted {
            self.reached[d] += 1;
            self.accepted[d] += 1;
        }
        if drafts_accepted < drafts_verified {
            self.reached[drafts_accepted] += 1;
        }
        if let Some(c) = conf {
            for d in 0..drafts_accepted {
                let v = f64::from(c[d]);
                if v.is_finite() && v > 0.0 && v <= 1.0001 {
                    self.conf_accepted[d] += 1;
                    self.conf_sum[d] += v.clamp(0.0, 1.0);
                }
            }
            if drafts_accepted < drafts_verified {
                let v = f64::from(c[drafts_accepted]);
                if v.is_finite() && v > 0.0 && v <= 1.0001 {
                    self.conf_sum[drafts_accepted] += v.clamp(0.0, 1.0);
                }
            }
        }
        self.window.push_back(DepthSample {
            drafts_verified,
            drafts_accepted,
            conf,
        });

        // Exclude one-off HIP graph capture steps from the steady-state cost model.
        if !graph_built {
            let mode = usize::from(paged);
            let bucket = ctx_bucket(pos);
            self.costs[mode][bucket].record(verified_width, elapsed_ms);
        }
    }

    pub(crate) fn format_hist(&self) -> String {
        let parts: Vec<String> = (MIN_WIDTH..=MAX_WIDTH)
            .filter(|&w| self.width_hist[w] > 0)
            .map(|w| format!("W{w}:{}", self.width_hist[w]))
            .collect();
        if parts.is_empty() {
            "none".to_string()
        } else {
            parts.join(",")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn high_acceptance_selects_wider_spec_width() {
        let mut ctrl = AdaptiveSpecWidth {
            fixed: None,
            ..AdaptiveSpecWidth::new()
        };
        // Simulate high acceptance (all 5 drafts accepted on W6, cost scales gently).
        for step in 0..20 {
            let w = if step < 4 { 4 } else { 6 };
            ctrl.observe(128, false, w, w, 22.0 + 1.2 * (w - 2) as f64, false, None);
        }
        let chosen = ctrl.choose(128, false, MAX_WIDTH);
        assert!(
            chosen >= 6,
            "high acceptance + low marginal cost should choose W>=6, got W{chosen}"
        );
    }

    #[test]
    fn low_acceptance_shrinks_spec_width() {
        let mut ctrl = AdaptiveSpecWidth {
            fixed: None,
            ..AdaptiveSpecWidth::new()
        };
        // Simulate low acceptance (only root accepted, 0 drafts accepted).
        for _ in 0..30 {
            ctrl.observe(128, false, 4, 1, 26.0, false, None);
            ctrl.observe(128, false, 2, 1, 20.0, false, None);
        }
        let chosen = ctrl.choose(128, false, MAX_WIDTH);
        assert_eq!(chosen, 2, "0% draft acceptance should shrink to W2");
    }

    #[test]
    fn graph_build_step_does_not_poison_cost_table() {
        let mut ctrl = AdaptiveSpecWidth {
            fixed: None,
            ..AdaptiveSpecWidth::new()
        };
        ctrl.observe(128, false, 6, 5, 25.0, false, None);
        ctrl.observe(128, false, 6, 5, 250.0, true, None); // build spike ignored
        let est = ctrl.costs[0][0].estimate(6, true);
        assert!((est - 25.0).abs() < 1e-6, "build spike leaked into cost: {est}");
    }

    #[test]
    fn confidence_gating_shrinks_uncertain_and_widens_confident_windows() {
        let mut ctrl = AdaptiveSpecWidth {
            fixed: None,
            conf_gate: true,
            ..AdaptiveSpecWidth::new()
        };
        // Seed realistic measured dense step costs W2..W6.
        for &(w, ms) in &[(2, 17.5), (3, 19.3), (4, 21.0), (5, 23.0), (6, 25.0)] {
            for _ in 0..4 {
                ctrl.observe(128, false, w, w.min(4), ms, false, Some([0.9; 7]));
            }
        }
        let low = ctrl.choose_with_conf(128, false, MAX_WIDTH, Some([0.25, 0.20, 0.15, 0.10, 0.10, 0.10, 0.10]));
        let high = ctrl.choose_with_conf(128, false, MAX_WIDTH, Some([0.99, 0.98, 0.97, 0.96, 0.95, 0.20, 0.10]));
        assert_eq!(low, 2, "low confidence should shrink to W2, got W{low}");
        assert!(high >= 5, "high confidence prefix should widen to W>=5, got W{high}");
    }
}
