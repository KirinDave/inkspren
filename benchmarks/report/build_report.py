#!/usr/bin/env python3
"""Build a clean, printed-page HTML benchmark report from benchmarks/results/*.jsonl.

Design direction: sparse technical monograph (pure white `#ffffff` light page default,
analogous charcoal `#0f1115` dark mode toggle), booktabs hairline tables, restrained
inline SVG charts & needle-recall heatmap, zero card soup, zero external CDN dependencies.
"""

from __future__ import annotations

import html
import math
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from schema import (
    ENGINE_REFERENCE_BASELINES,
    MODEL_BENCHMARK_REFERENCE,
    REPO_ROOT,
    RESULTS_DIR,
    read_all_results,
)

REPORT_OUT = REPO_ROOT / "benchmarks" / "report" / "index.html"


def esc(v: Any) -> str:
    return html.escape("" if v is None else str(v), quote=True)


def fmt_ns(ns: float) -> str:
    if ns >= 1e9:
        return f"{ns / 1e9:.2f} s"
    if ns >= 1e6:
        return f"{ns / 1e6:.1f} ms"
    if ns >= 1e3:
        return f"{ns / 1e3:.1f} µs"
    return f"{ns:.1f} ns"


def mean_or_none(vals: list[float]) -> float | None:
    clean = [v for v in vals if isinstance(v, (int, float)) and v > 0]
    return statistics.mean(clean) if clean else None


def wilson_ci95(passed: int, n: int) -> tuple[float, float]:
    """95% Wilson score confidence interval (returned as percentage bounds)."""
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = passed / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0))


def svg_hbar(
    items: list[tuple[str, float, str, str]],
    *,
    unit: str,
    width: int = 860,
    max_val: float | None = None,
    ci_bounds: list[tuple[float, float] | None] | None = None,
) -> str:
    """Minimal Tufte-style inline SVG horizontal bar chart with optional 95% CI whiskers."""
    if not items:
        return '<p class="muted">No measurements recorded yet.</p>'
    ci_list = ci_bounds if ci_bounds is not None else [None] * len(items)
    val_peaks = [v for _, v, _, _ in items] + [b[1] for b in ci_list if b is not None]
    hi = (max_val or max(val_peaks) or 1.0) * 1.15
    row_h = 34
    max_label_px = max((len(lbl) * 6.8 for lbl, _, _, _ in items), default=180.0)
    max_note_px = max((len(note) * 6.5 for _, _, _, note in items if note), default=0.0)
    label_w = int(max(240.0, max_label_px, max_note_px) + 20)
    pad_t, pad_b, right_w = 8, 12, 128
    bar_w = max(240, width - label_w - right_w)
    width = label_w + bar_w + right_w
    height = pad_t + pad_b + len(items) * row_h

    lines = [
        f'<svg class="svg-fig" viewBox="0 0 {width} {height}" role="img" aria-label="Bar chart ({esc(unit)})">',
    ]
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = label_w + bar_w * frac
        lines.append(
            f'<line x1="{x:.1f}" y1="{pad_t - 2}" x2="{x:.1f}" y2="{height - pad_b + 2}" '
            f'stroke="var(--rule)" stroke-width="1" stroke-dasharray="{"" if frac == 0 else "2,3"}"/>'
        )
    for idx, (label, val, color, note) in enumerate(items):
        y = pad_t + idx * row_h
        bw = max(2.0, (val / hi) * bar_w)
        ci = ci_list[idx] if idx < len(ci_list) else None
        lines.append(
            f'<text x="{label_w - 10}" y="{y + 14}" text-anchor="end" fill="var(--ink)" '
            f'font-size="11.5" font-family="var(--font-sans)">{esc(label)}</text>'
        )
        if note:
            lines.append(
                f'<text x="{label_w - 10}" y="{y + 27}" text-anchor="end" fill="var(--ink-dim)" '
                f'font-size="10" font-family="var(--font-mono)">{esc(note)}</text>'
            )
        lines.append(
            f'<rect x="{label_w}" y="{y + 7}" width="{bw:.1f}" height="12" rx="1.5" fill="{color}"/>'
        )
        text_x = label_w + bw + 8.0
        val_txt = f"{val:,.1f} {unit}"
        if ci is not None:
            x_lo = label_w + max(0.0, (ci[0] / hi) * bar_w)
            x_hi = label_w + min(bar_w, (ci[1] / hi) * bar_w)
            ym = y + 13.0
            ci_tip = f"{label}: {val:,.1f} {unit} · 95% CI [{ci[0]:,.1f}, {ci[1]:,.1f}]"
            lines.append(
                f'<g class="svg-pt" data-tip="{esc(ci_tip)}">'
                f'<rect x="{max(float(label_w), x_lo - 6):.1f}" y="{y + 3:.1f}" '
                f'width="{max(16.0, x_hi - x_lo + 12):.1f}" height="20" fill="transparent" pointer-events="all"/>'
                f'<line x1="{x_lo:.1f}" y1="{ym:.1f}" x2="{x_hi:.1f}" y2="{ym:.1f}" '
                f'stroke="var(--ink)" stroke-width="1.4"/>'
                f'<line x1="{x_lo:.1f}" y1="{ym - 4:.1f}" x2="{x_lo:.1f}" y2="{ym + 4:.1f}" '
                f'stroke="var(--ink)" stroke-width="1.4"/>'
                f'<line x1="{x_hi:.1f}" y1="{ym - 4:.1f}" x2="{x_hi:.1f}" y2="{ym + 4:.1f}" '
                f'stroke="var(--ink)" stroke-width="1.4"/>'
                f'</g>'
            )
            text_x = max(text_x, x_hi + 7.0)
        lines.append(
            f'<text x="{text_x:.1f}" y="{y + 17}" fill="var(--ink)" '
            f'font-size="11.5" font-weight="600" font-family="var(--font-mono)">{esc(val_txt)}</text>'
        )
    lines.append("</svg>")
    return "\n".join(lines)


def svg_needle_matrix(needle_rows: list[dict[str, Any]]) -> str:
    """Compact Tufte-style SVG recall matrix: Context Tier x (KV Arm x Depth)."""
    if not needle_rows:
        return '<p class="muted">No needle recall runs recorded yet.</p>'

    # Group by (target_ctx, arm, depth)
    lookup: dict[tuple[int, str, str], dict[str, Any]] = {}
    ctx_set: set[int] = set()
    for r in needle_rows:
        c = r["config"]
        ctx = int(c.get("target_ctx", 0))
        arm = str(c.get("arm", "?"))
        depth = str(c.get("depth", "?"))
        ctx_set.add(ctx)
        lookup[(ctx, arm, depth)] = r

    # Include planned ultra-long tiers so the matrix shows both completed and upcoming sweeps.
    planned_ctxs = sorted(ctx_set | {128000, 256000, 1000000, 10000000})
    arms = [("fp16_exact", "FP16 (--kv-exact)"), ("kv8_default", "KV8 (default)"), ("kv4_sparse", "KV4 sparse")]
    depths = [("10pct", "10%"), ("50pct", "50%"), ("90pct", "90%")]

    label_w = 136
    arm_w = 190
    depth_w = arm_w / 3
    hdr_h = 46
    row_h = 34
    width = int(label_w + len(arms) * arm_w + 16)
    height = int(hdr_h + len(planned_ctxs) * row_h + 26)

    lines = [
        f'<svg class="svg-fig" viewBox="0 0 {width} {height}" role="img" aria-label="Needle recall matrix across context lengths and KV tiers">',
        f'<line x1="0" y1="{hdr_h}" x2="{width}" y2="{hdr_h}" stroke="var(--ink)" stroke-width="1.2"/>',
        f'<line x1="0" y1="2" x2="{width}" y2="2" stroke="var(--ink)" stroke-width="1.2"/>',
        f'<text x="4" y="34" fill="var(--ink-dim)" font-size="11" font-weight="600" font-family="var(--font-sans)">Context Window</text>',
    ]

    for ai, (_, arm_label) in enumerate(arms):
        ax = label_w + ai * arm_w
        lines.append(
            f'<text x="{ax + arm_w / 2:.1f}" y="19" text-anchor="middle" fill="var(--ink)" '
            f'font-size="11.5" font-weight="600" font-family="var(--font-sans)">{esc(arm_label)}</text>'
        )
        lines.append(
            f'<line x1="{ax + 8:.1f}" y1="25" x2="{ax + arm_w - 8:.1f}" y2="25" stroke="var(--rule)" stroke-width="1"/>'
        )
        for di, (_, d_lbl) in enumerate(depths):
            dx = ax + (di + 0.5) * depth_w
            lines.append(
                f'<text x="{dx:.1f}" y="39" text-anchor="middle" fill="var(--ink-dim)" '
                f'font-size="10" font-family="var(--font-mono)">{esc(d_lbl)}</text>'
            )

    for ri, ctx in enumerate(planned_ctxs):
        y = hdr_h + ri * row_h
        cy = y + row_h / 2
        if ri > 0:
            lines.append(f'<line x1="0" y1="{y}" x2="{width}" y2="{y}" stroke="var(--rule)" stroke-width="1"/>')

        # Find actual input token count if measured; display actual tokens directly (no "nominal" spin).
        actual_toks = [
            lookup[(ctx, a, d)]["metrics"].get("input_tokens", 0)
            for a, _ in arms
            for d, _ in depths
            if (ctx, a, d) in lookup and lookup[(ctx, a, d)]["metrics"].get("input_tokens", 0) > 0
        ]
        if actual_toks:
            tok_med = int(round(statistics.median(actual_toks)))
            if tok_med >= 1_000_000:
                ctx_lbl = f"{tok_med / 1_000_000:.2f}M tok"
            elif tok_med >= 1000:
                ctx_lbl = f"{tok_med / 1000:.1f}K tok"
            else:
                ctx_lbl = f"{tok_med} tok"
            sub_lbl = f"({tok_med:,} exact)"
        else:
            ctx_lbl = f"{ctx // 1_000_000}M target" if ctx >= 1_000_000 and ctx % 1_000_000 == 0 else f"{ctx // 1000}K target"
            sub_lbl = "(queued)"
        lines.append(
            f'<text x="4" y="{cy - 1:.1f}" fill="var(--ink)" font-size="11.5" font-family="var(--font-mono)">{esc(ctx_lbl)}</text>'
        )
        lines.append(
            f'<text x="4" y="{cy + 11:.1f}" fill="var(--ink-dim)" font-size="9.5" font-family="var(--font-mono)">{esc(sub_lbl)}</text>'
        )

        for ai, (arm_id, _) in enumerate(arms):
            ax = label_w + ai * arm_w
            for di, (d_id, _) in enumerate(depths):
                dx = ax + (di + 0.5) * depth_w
                rec = lookup.get((ctx, arm_id, d_id))
                if rec is None:
                    lines.append(
                        f'<text x="{dx:.1f}" y="{cy + 4:.1f}" text-anchor="middle" fill="var(--ink-faint)" '
                        f'font-size="11" font-family="var(--font-mono)">·</text>'
                    )
                else:
                    ok = bool(rec["metrics"].get("exact_match"))
                    wall = rec["metrics"].get("wall_s", 0.0)
                    if ok:
                        lines.append(f'<circle cx="{dx - 14:.1f}" cy="{cy:.1f}" r="4.5" fill="var(--ok)"/>')
                    else:
                        lines.append(
                            f'<circle cx="{dx - 14:.1f}" cy="{cy:.1f}" r="4.5" fill="none" stroke="var(--bad)" stroke-width="1.8"/>'
                        )
                    lines.append(
                        f'<text x="{dx - 5:.1f}" y="{cy + 3.5:.1f}" fill="var(--ink-dim)" '
                        f'font-size="9.5" font-family="var(--font-mono)">{wall:.1f}s</text>'
                    )

    bot = hdr_h + len(planned_ctxs) * row_h
    lines.append(f'<line x1="0" y1="{bot}" x2="{width}" y2="{bot}" stroke="var(--ink)" stroke-width="1.2"/>')
    lines.append(
        f'<circle cx="8" cy="{bot + 15}" r="4" fill="var(--ok)"/>'
        f'<text x="17" y="{bot + 18}" fill="var(--ink-dim)" font-size="10" font-family="var(--font-sans)">Exact verbatim passkey recall (with wall time)</text>'
        f'<circle cx="246" cy="{bot + 15}" r="4" fill="none" stroke="var(--bad)" stroke-width="1.6"/>'
        f'<text x="255" y="{bot + 18}" fill="var(--ink-dim)" font-size="10" font-family="var(--font-sans)">Miss</text>'
        f'<text x="304" y="{bot + 18}" fill="var(--ink-dim)" font-size="10" font-family="var(--font-mono)">· Queued ultra-long tier</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)


def svg_context_scaling(
    rows: list[dict[str, Any]],
    *,
    phase: str,
    y_max: float,
    y_ticks: list[float],
    y_unit: str = "tok/s",
    x_max: int = 340_000,
    x_ticks: list[int] | None = None,
    callouts: list[tuple[int, float, str, str, int, int]] | None = None,
    transition_x: int = 100_000,
    transition_label: str = "~100K: dense KV8 ceiling → auto-migrates to sparse KV4 + ColdCache",
) -> str:
    """Tufte-style inline SVG line chart for throughput vs. context length."""
    pts_by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r.get("config", {}).get("phase") == phase:
            pts_by_arm[str(r["config"].get("arm", "unknown"))].append(r)
    if not pts_by_arm:
        return '<p class="muted">No context-scaling measurements recorded yet.</p>'

    for arm in pts_by_arm:
        pts_by_arm[arm].sort(key=lambda r: int(r["metrics"].get("context_tokens", 0)))

    series_spec = [
        ("kv8_default", "KV8 default (serve, auto KV8→KV4)", "var(--accent)", "2.2", "", "circle"),
        ("kv8_default_cli", "KV8 CLI (max-w)", "var(--accent-soft-bar)", "1.8", "5,3", "diamond"),
        ("kv4_sparse", "KV4 sparse (from tok 0)", "var(--ok)", "2.0", "", "square"),
        ("fp16_exact", "FP16 exact", "var(--ref)", "1.7", "2,3", "triangle"),
    ]
    active_specs = [s for s in series_spec if s[0] in pts_by_arm]

    width, height = 860, 342
    pad_l, pad_r, pad_t, pad_b = 68, 28, 40, 62
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    if x_ticks is None:
        x_ticks = [0, 50_000, 100_000, 150_000, 200_000, 250_000, 300_000]

    def sx(ctx: float) -> float:
        return pad_l + max(0.0, min(1.0, ctx / x_max)) * plot_w

    def sy(val: float) -> float:
        return pad_t + (1.0 - max(0.0, min(1.0, val / y_max))) * plot_h

    def fmt_ctx(n: int) -> str:
        if n == 0:
            return "0"
        if n >= 1_000_000:
            return f"{n / 1_000_000:.1f}M"
        if n >= 1000:
            return f"{n // 1000}K" if n % 1000 == 0 else f"{n / 1000:.1f}K"
        return str(n)

    def fmt_y(v: float) -> str:
        if v == 0:
            return "0"
        return f"{v:,.0f}"

    lines = [
        f'<svg class="svg-fig" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{esc(phase.title())} throughput vs. context length ({esc(y_unit)})">',
    ]

    # Top horizontal legend
    lx = float(pad_l)
    ly = 16.0
    for arm_id, label, color, sw, dash, shape in active_specs:
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(
            f'<line x1="{lx:.1f}" y1="{ly:.1f}" x2="{lx + 18:.1f}" y2="{ly:.1f}" '
            f'stroke="{color}" stroke-width="{sw}"{dash_attr}/>'
        )
        mx = lx + 9.0
        if shape == "circle":
            lines.append(f'<circle cx="{mx:.1f}" cy="{ly:.1f}" r="3.4" fill="{color}"/>')
        elif shape == "square":
            lines.append(f'<rect x="{mx - 3.2:.1f}" y="{ly - 3.2:.1f}" width="6.4" height="6.4" fill="{color}"/>')
        elif shape == "diamond":
            lines.append(
                f'<polygon points="{mx:.1f},{ly - 3.8:.1f} {mx + 3.8:.1f},{ly:.1f} {mx:.1f},{ly + 3.8:.1f} {mx - 3.8:.1f},{ly:.1f}" fill="{color}"/>'
            )
        else:
            lines.append(
                f'<polygon points="{mx:.1f},{ly - 3.8:.1f} {mx + 3.6:.1f},{ly + 3.2:.1f} {mx - 3.6:.1f},{ly + 3.2:.1f}" fill="{color}"/>'
            )
        lines.append(
            f'<text x="{lx + 24:.1f}" y="{ly + 3.5:.1f}" fill="var(--ink)" '
            f'font-size="10.5" font-family="var(--font-sans)">{esc(label)}</text>'
        )
        lx += 34.0 + len(label) * 6.0

    # Horizontal gridlines + Y-axis labels
    for yv in y_ticks:
        yy = sy(yv)
        is_zero = yv == 0
        lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{width - pad_r}" y2="{yy:.1f}" '
            f'stroke="{"var(--ink)" if is_zero else "var(--rule)"}" '
            f'stroke-width="{"1.1" if is_zero else "1"}" '
            f'stroke-dasharray="{"" if is_zero else "2,3"}"/>'
        )
        lines.append(
            f'<text x="{pad_l - 8}" y="{yy + 3.5:.1f}" text-anchor="end" fill="var(--ink-dim)" '
            f'font-size="10" font-family="var(--font-mono)">{esc(fmt_y(yv))}</text>'
        )

    # Vertical gridlines + X-axis labels
    for xv in x_ticks:
        xx = sx(xv)
        is_zero = xv == 0
        lines.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{pad_t + plot_h}" '
            f'stroke="{"var(--ink)" if is_zero else "var(--rule)"}" '
            f'stroke-width="{"1.1" if is_zero else "0.8"}" '
            f'stroke-dasharray="{"" if is_zero else "2,4"}"/>'
        )
        lines.append(
            f'<text x="{xx:.1f}" y="{pad_t + plot_h + 17}" text-anchor="middle" fill="var(--ink-dim)" '
            f'font-size="10" font-family="var(--font-mono)">{esc(fmt_ctx(xv))}</text>'
        )

    # Axis titles
    lines.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{pad_t + plot_h + 34}" text-anchor="middle" fill="var(--ink-dim)" '
        f'font-size="10.5" font-family="var(--font-sans)">Context length (tokens)</text>'
    )
    lines.append(
        f'<text x="15" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" fill="var(--ink-dim)" '
        f'font-size="10.5" font-family="var(--font-sans)" '
        f'transform="rotate(-90 15 {pad_t + plot_h / 2:.1f})">{esc(y_unit)}</text>'
    )

    # KV8 -> KV4 auto-migration reference line
    if 0 < transition_x < x_max:
        tx = sx(transition_x)
        lines.append(
            f'<rect x="{tx:.1f}" y="{pad_t}" width="{width - pad_r - tx:.1f}" height="{plot_h}" '
            f'fill="var(--bg-tint)" opacity="0.55"/>'
        )
        lines.append(
            f'<line x1="{tx:.1f}" y1="{pad_t}" x2="{tx:.1f}" y2="{pad_t + plot_h}" '
            f'stroke="var(--rule-strong)" stroke-width="1" stroke-dasharray="4,3"/>'
        )
        lines.append(
            f'<text x="{tx + 6:.1f}" y="{pad_t + 12}" fill="var(--ink-faint)" '
            f'font-size="9.5" font-family="var(--font-mono)">{esc(transition_label)}</text>'
        )

    # Plot polylines first, then points on top
    for arm_id, _, color, sw, dash, _ in active_specs:
        pts = pts_by_arm[arm_id]
        if len(pts) < 2:
            continue
        coords = " ".join(
            f'{sx(p["metrics"]["context_tokens"]):.1f},{sy(p["metrics"]["tok_s"]):.1f}'
            for p in pts
        )
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="{sw}" '
            f'stroke-linejoin="round" stroke-linecap="round"{dash_attr} points="{coords}"/>'
        )

    # Plot markers with native <title> tooltips
    for arm_id, label, color, _, _, shape in active_specs:
        for p in pts_by_arm[arm_id]:
            ctx = int(p["metrics"]["context_tokens"])
            val = float(p["metrics"]["tok_s"])
            kv_act = str(p["config"].get("kv_active", "?"))
            note = str(p["config"].get("notes", ""))
            hit = p["metrics"].get("cold_hit_pct")
            px, py = sx(ctx), sy(val)
            tip_parts = [f"{label}", f"{ctx:,} tok → {val:,.1f} {y_unit}", f"active KV: {kv_act.upper()}"]
            if hit is not None:
                tip_parts.append(f"ColdCache hit: {hit:.1f}%")
            if note:
                tip_parts.append(note)
            tip = " · ".join(tip_parts)

            # Hollow ringed marker for auto-migrated KV4 points on kv8_default arm
            is_migrated = arm_id == "kv8_default" and kv_act == "kv4"
            lines.append(f'<g class="svg-pt" data-tip="{esc(tip)}">')
            lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="11" fill="transparent" pointer-events="all"/>')
            if shape == "circle":
                if is_migrated:
                    lines.append(
                        f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.3" fill="var(--bg)" '
                        f'stroke="{color}" stroke-width="2.2"/>'
                    )
                else:
                    lines.append(
                        f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.1" fill="{color}" '
                        f'stroke="var(--bg)" stroke-width="1.2"/>'
                    )
            elif shape == "square":
                lines.append(
                    f'<rect x="{px - 3.6:.1f}" y="{py - 3.6:.1f}" width="7.2" height="7.2" '
                    f'fill="{color}" stroke="var(--bg)" stroke-width="1.1"/>'
                )
            elif shape == "diamond":
                lines.append(
                    f'<polygon points="{px:.1f},{py - 4.4:.1f} {px + 4.4:.1f},{py:.1f} '
                    f'{px:.1f},{py + 4.4:.1f} {px - 4.4:.1f},{py:.1f}" '
                    f'fill="{color}" stroke="var(--bg)" stroke-width="1.0"/>'
                )
            else:
                lines.append(
                    f'<polygon points="{px:.1f},{py - 4.4:.1f} {px + 4.2:.1f},{py + 3.4:.1f} '
                    f'{px - 4.2:.1f},{py + 3.4:.1f}" fill="{color}" stroke="var(--bg)" stroke-width="1.0"/>'
                )
            lines.append("</g>")

    # Optional inline value callouts
    for cx_tok, cy_val, text, anchor, dx, dy in (callouts or []):
        tx = sx(cx_tok) + dx
        ty = sy(cy_val) + dy
        lines.append(
            f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anchor}" fill="var(--ink)" '
            f'font-size="9.5" font-weight="600" font-family="var(--font-mono)">{esc(text)}</text>'
        )

    # Compact footer key for filled vs hollow circle on kv8_default
    if "kv8_default" in pts_by_arm and any(p["config"].get("kv_active") == "kv4" for p in pts_by_arm["kv8_default"]):
        ky = pad_t + plot_h + 53
        lines.append(
            f'<circle cx="{pad_l + 4}" cy="{ky - 3}" r="3.4" fill="var(--accent)"/>'
            f'<text x="{pad_l + 12}" y="{ky}" fill="var(--ink-faint)" font-size="9.5" font-family="var(--font-sans)">Dense KV8</text>'
            f'<circle cx="{pad_l + 78}" cy="{ky - 3}" r="3.6" fill="var(--bg)" stroke="var(--accent)" stroke-width="2"/>'
            f'<text x="{pad_l + 87}" y="{ky}" fill="var(--ink-faint)" font-size="9.5" font-family="var(--font-sans)">Auto-migrated KV4 + ColdCache (hover any point for exact telemetry)</text>'
        )

    lines.append("</svg>")
    return "\n".join(lines)


def svg_benchmark_ci_plot(entries: list[dict[str, Any]]) -> str:
    """Tufte-style horizontal 95% Wilson CI forest plot for measured benchmarks."""
    if not entries:
        return ""

    width = 860
    label_w = 152
    right_w = 216
    plot_w = width - label_w - right_w
    pad_t = 34
    pad_b = 34
    row_h = 40
    height = pad_t + pad_b + len(entries) * row_h

    def sx(pct: float) -> float:
        return label_w + max(0.0, min(100.0, pct)) / 100.0 * plot_w

    lines = [
        f'<svg class="svg-fig" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Measured benchmark scores with 95% Wilson confidence intervals">',
        # Top legend
        f'<circle cx="{label_w + 5}" cy="13" r="4" fill="var(--accent)"/>'
        f'<line x1="{label_w - 5}" y1="13" x2="{label_w + 15}" y2="13" stroke="var(--accent)" stroke-width="1.8"/>'
        f'<text x="{label_w + 21}" y="16.5" fill="var(--ink)" font-size="10.5" font-family="var(--font-sans)">inkspren IQ3_XXS (95% Wilson CI)</text>'
        f'<circle cx="{label_w + 212}" cy="13" r="3.8" fill="var(--bg)" stroke="var(--ref)" stroke-width="1.8"/>'
        f'<line x1="{label_w + 202}" y1="13" x2="{label_w + 222}" y2="13" stroke="var(--ref)" stroke-width="1.4"/>'
        f'<text x="{label_w + 228}" y="16.5" fill="var(--ink)" font-size="10.5" font-family="var(--font-sans)">GPT-6 Luna same-harness (95% CI)</text>'
        f'<polygon points="{label_w + 422},8.5 {label_w + 426.5},13 {label_w + 422},17.5 {label_w + 417.5},13" fill="var(--ok)"/>'
        f'<text x="{label_w + 432}" y="16.5" fill="var(--ink)" font-size="10.5" font-family="var(--font-sans)">Inkling 2 Mini stock (pub)</text>',
        f'<line x1="{label_w}" y1="{pad_t}" x2="{label_w + plot_w}" y2="{pad_t}" stroke="var(--ink)" stroke-width="1.1"/>',
    ]

    for pct in (0, 25, 50, 75, 100):
        xx = sx(pct)
        lines.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{pad_t + len(entries) * row_h}" '
            f'stroke="var(--rule)" stroke-width="1" stroke-dasharray="{"" if pct in (0, 100) else "2,3"}"/>'
        )
        lines.append(
            f'<text x="{xx:.1f}" y="{pad_t + len(entries) * row_h + 15}" text-anchor="middle" '
            f'fill="var(--ink-dim)" font-size="10" font-family="var(--font-mono)">{pct}%</text>'
        )

    for idx, e in enumerate(entries):
        y0 = pad_t + idx * row_h
        ym = y0 + row_h / 2
        if idx > 0:
            lines.append(
                f'<line x1="0" y1="{y0}" x2="{width}" y2="{y0}" stroke="var(--rule)" stroke-width="0.8"/>'
            )
        lines.append(
            f'<text x="{label_w - 10}" y="{ym + 3.5:.1f}" text-anchor="end" fill="var(--ink)" '
            f'font-size="11" font-weight="600" font-family="var(--font-sans)">{esc(e["benchmark"])}</text>'
        )

        # Stock Inkling 2 Mini published diamond (if available)
        if e.get("stock_pub") is not None:
            sp = float(e["stock_pub"])
            dx = sx(sp)
            lines.append(
                f'<g class="svg-pt" data-tip="Inkling 2 Mini (stock published): {sp:.1f}%">'
                f'<circle cx="{dx:.1f}" cy="{ym:.1f}" r="10" fill="transparent" pointer-events="all"/>'
                f'<line x1="{dx:.1f}" y1="{y0 + 5}" x2="{dx:.1f}" y2="{y0 + row_h - 5}" '
                f'stroke="var(--ok)" stroke-width="1.1" stroke-dasharray="2,2" opacity="0.7"/>'
                f'<polygon points="{dx:.1f},{ym - 4.8:.1f} {dx + 4.8:.1f},{ym:.1f} '
                f'{dx:.1f},{ym + 4.8:.1f} {dx - 4.8:.1f},{ym:.1f}" fill="var(--ok)" stroke="var(--bg)" stroke-width="0.9"/>'
                f'</g>'
            )

        # Same-harness Luna (top-offset or bottom-offset if local also present)
        has_local = e.get("local") is not None
        has_luna = e.get("luna") is not None
        y_loc = ym - (6.0 if has_luna else 0.0)
        y_lun = ym + (7.0 if has_local else 0.0)

        if has_luna:
            lu = e["luna"]
            x_lo, x_hi, xp = sx(lu["lo"]), sx(lu["hi"]), sx(lu["pct"])
            tip = (
                f'GPT-6 Luna ({lu["eff"]}, same harness): {lu["passed"]}/{lu["n"]} = {lu["pct"]:.1f}% '
                f'· 95% Wilson CI [{lu["lo"]:.1f}%, {lu["hi"]:.1f}%]'
            )
            lines.append(
                f'<g class="svg-pt" data-tip="{esc(tip)}">'
                f'<rect x="{x_lo - 4:.1f}" y="{y_lun - 6:.1f}" width="{max(12.0, x_hi - x_lo + 8):.1f}" height="12" fill="transparent" pointer-events="all"/>'
                f'<line x1="{x_lo:.1f}" y1="{y_lun:.1f}" x2="{x_hi:.1f}" y2="{y_lun:.1f}" '
                f'stroke="var(--ref)" stroke-width="1.5"/>'
                f'<line x1="{x_lo:.1f}" y1="{y_lun - 3.2:.1f}" x2="{x_lo:.1f}" y2="{y_lun + 3.2:.1f}" '
                f'stroke="var(--ref)" stroke-width="1.3"/>'
                f'<line x1="{x_hi:.1f}" y1="{y_lun - 3.2:.1f}" x2="{x_hi:.1f}" y2="{y_lun + 3.2:.1f}" '
                f'stroke="var(--ref)" stroke-width="1.3"/>'
                f'<circle cx="{xp:.1f}" cy="{y_lun:.1f}" r="3.6" fill="var(--bg)" stroke="var(--ref)" stroke-width="1.8"/>'
                f'</g>'
            )

        if has_local:
            lo = e["local"]
            x_lo, x_hi, xp = sx(lo["lo"]), sx(lo["hi"]), sx(lo["pct"])
            tip = (
                f'inkspren IQ3_XXS ({lo["eff"]}): {lo["passed"]}/{lo["n"]} = {lo["pct"]:.1f}% '
                f'· 95% Wilson CI [{lo["lo"]:.1f}%, {lo["hi"]:.1f}%]'
            )
            lines.append(
                f'<g class="svg-pt" data-tip="{esc(tip)}">'
                f'<rect x="{x_lo - 4:.1f}" y="{y_loc - 6:.1f}" width="{max(12.0, x_hi - x_lo + 8):.1f}" height="12" fill="transparent" pointer-events="all"/>'
                f'<line x1="{x_lo:.1f}" y1="{y_loc:.1f}" x2="{x_hi:.1f}" y2="{y_loc:.1f}" '
                f'stroke="var(--accent)" stroke-width="2.0"/>'
                f'<line x1="{x_lo:.1f}" y1="{y_loc - 3.8:.1f}" x2="{x_lo:.1f}" y2="{y_loc + 3.8:.1f}" '
                f'stroke="var(--accent)" stroke-width="1.6"/>'
                f'<line x1="{x_hi:.1f}" y1="{y_loc - 3.8:.1f}" x2="{x_hi:.1f}" y2="{y_loc + 3.8:.1f}" '
                f'stroke="var(--accent)" stroke-width="1.6"/>'
                f'<circle cx="{xp:.1f}" cy="{y_loc:.1f}" r="4.2" fill="var(--accent)" stroke="var(--bg)" stroke-width="1.1"/>'
                f'</g>'
            )

        # Right-side numeric summary + uncertainty source
        rx = label_w + plot_w + 12
        lines.append(
            f'<text x="{rx:.1f}" y="{ym - 1:.1f}" fill="var(--ink)" font-size="10" '
            f'font-weight="600" font-family="var(--font-mono)">{esc(e["summary_top"])}</text>'
        )
        lines.append(
            f'<text x="{rx:.1f}" y="{ym + 11:.1f}" fill="var(--ink-faint)" font-size="9.2" '
            f'font-family="var(--font-sans)">{esc(e["reason"])}</text>'
        )

    bot = pad_t + len(entries) * row_h
    lines.append(f'<line x1="{label_w}" y1="{bot}" x2="{label_w + plot_w}" y2="{bot}" stroke="var(--ink)" stroke-width="1.1"/>')
    lines.append("</svg>")
    return "\n".join(lines)


def build_data(rows: list[dict[str, Any]]) -> dict[str, Any]:
    criterion = [r for r in rows if r.get("suite") == "criterion"]
    decode = [r for r in rows if r.get("suite") == "engine_decode" and r.get("status") == "ok"]
    prefill = [r for r in rows if r.get("suite") == "engine_prefill" and r.get("status") == "ok"]
    long_spill = [r for r in rows if r.get("suite") == "long_context_spill" and r.get("status") == "ok"]
    context_scaling = [r for r in rows if r.get("suite") == "context_scaling" and r.get("status") == "ok"]
    needle = [r for r in rows if r.get("suite") == "kv_needle"]
    writing = [r for r in rows if r.get("suite") == "writing_freeform" and r.get("status") == "ok"]
    agent = [
        r for r in rows
        if str(r.get("suite", "")).startswith("agent_") or str(r.get("suite", "")).startswith("eval_")
    ]

    decode_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in decode:
        c = r["config"]
        decode_groups[(r["model"], c.get("arm", "unknown"), c.get("decoding", "greedy"))].append(r)

    decode_summary: list[dict[str, Any]] = []
    for (model, arm, mode), grp in sorted(decode_groups.items()):
        e2e_speeds = [g["metrics"].get("e2e_http_tok_s", g["metrics"].get("decode_tok_s", 0.0)) for g in grp]
        decode_summary.append(
            {
                "model": model,
                "arm": arm,
                "kv_mode": grp[0]["config"].get("kv_mode", "?"),
                "drafter": grp[0]["config"].get("drafter", "?"),
                "loop_escape": grp[0]["config"].get("loop_escape", True),
                "decoding": mode,
                "n": len(grp),
                "e2e_mean_tok_s": round(mean_or_none(e2e_speeds) or 0.0, 2),
                "e2e_peak_tok_s": round(max(e2e_speeds) if e2e_speeds else 0.0, 2),
            }
        )

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "criterion": criterion,
        "decode_summary": decode_summary,
        "prefill": prefill,
        "long_spill": long_spill,
        "context_scaling": context_scaling,
        "needle": needle,
        "writing": writing,
        "agent": agent,
    }


def render_html(data: dict[str, Any]) -> str:
    crit_by_task = {r["task"]: r for r in data["criterion"]}

    def crit_tp(task: str) -> float | None:
        r = crit_by_task.get(task)
        return r["metrics"].get("throughput_value") if r else None

    def crit_tp_ci(task: str) -> tuple[float, float] | None:
        r = crit_by_task.get(task)
        if not r:
            return None
        m = r["metrics"]
        tp, mn, lo_ns, hi_ns = m.get("throughput_value"), m.get("mean_ns"), m.get("ci95_low_ns"), m.get("ci95_high_ns")
        if tp and mn and lo_ns and hi_ns and lo_ns > 0 and hi_ns > 0:
            return (tp * mn / hi_ns, tp * mn / lo_ns)
        return None

    c_kv8_g = crit_tp("rocm_decode/kv8_default_greedy/128tok")
    c_kv8_noesc = crit_tp("rocm_decode/kv8_no_escape_greedy/128tok")
    c_kv8_s = crit_tp("rocm_decode/kv8_default_sampled/128tok")
    c_fp16_g = crit_tp("rocm_decode/fp16_exact_greedy/128tok")
    c_kv4_g = crit_tp("rocm_decode/kv4_sparse_greedy/128tok")
    c_nodraft_g = crit_tp("rocm_decode/kv8_no_drafter_greedy/128tok")

    pf_32k = [r for r in data["prefill"] if r["config"].get("arm") == "kv8_default" and r["metrics"].get("target_tokens", 0) >= 30000]
    pf_32k_fp16 = [r for r in data["prefill"] if r["config"].get("arm") == "fp16_exact" and r["metrics"].get("target_tokens", 0) >= 30000]
    pf_32k_rate = pf_32k[-1]["metrics"].get("prefill_tok_s") if pf_32k else None
    pf_32k_s = (pf_32k[-1]["metrics"].get("prefill_ms", 0.0) / 1000.0) if pf_32k else None
    pf_32k_fp16_s = (pf_32k_fp16[-1]["metrics"].get("prefill_ms", 0.0) / 1000.0) if pf_32k_fp16 else None
    if pf_32k_s and pf_32k_fp16_s:
        pf_32k_note = f"{pf_32k_s:.2f} s vs. {pf_32k_fp16_s:.2f} s on <code>FP16</code> ({100.0 * (pf_32k_fp16_s / pf_32k_s - 1.0):+.1f}%)"
    else:
        pf_32k_note = "single-shot full-LTO prefill"
    needle_ok = sum(1 for r in data["needle"] if r["metrics"].get("exact_match"))
    needle_tot = len(data["needle"])
    needle_max_tok = max((int(r["metrics"].get("input_tokens", 0)) for r in data["needle"]), default=0)
    if needle_max_tok >= 1_000_000:
        needle_max_lbl = f"{needle_max_tok / 1_000_000:.2f}M"
    elif needle_max_tok >= 1000:
        needle_max_lbl = f"{needle_max_tok / 1000:.1f}K"
    else:
        needle_max_lbl = str(needle_max_tok)
    needle_pct = (100.0 * needle_ok / needle_tot) if needle_tot else 0.0

    samp_full = crit_by_task.get("sampler/sample_full_200k_topk64", {}).get("metrics", {}).get("mean_ns")
    samp_gpu = crit_by_task.get("sampler/sample_gpu_candidates_2k", {}).get("metrics", {}).get("mean_ns")
    samp_speedup = (samp_full / samp_gpu) if (samp_full and samp_gpu) else None

    # Figure 1: Pure Decode Comparison (Criterion 15-sample ROCm vs Published Reference Runtimes)
    fig_decode_items: list[tuple[str, float, str, str]] = []
    fig_decode_ci: list[tuple[float, float] | None] = []
    if c_kv8_g:
        fig_decode_items.append(("inkspren RX 9070 XT · KV8 default (greedy)", c_kv8_g, "var(--accent)", "Criterion 15-sample, DFlash2 + loop-escape (95% CI)"))
        fig_decode_ci.append(crit_tp_ci("rocm_decode/kv8_default_greedy/128tok"))
    if c_kv8_noesc:
        fig_decode_items.append(("inkspren RX 9070 XT · KV8 (loop-escape OFF)", c_kv8_noesc, "var(--accent-soft-bar)", "ablation: loop-escape overhead is 1.9% (95% CI)"))
        fig_decode_ci.append(crit_tp_ci("rocm_decode/kv8_no_escape_greedy/128tok"))
    if c_fp16_g:
        fig_decode_items.append(("inkspren RX 9070 XT · FP16 --kv-exact", c_fp16_g, "var(--ink-dim)", "Criterion 15-sample, pure decode (95% CI)"))
        fig_decode_ci.append(crit_tp_ci("rocm_decode/fp16_exact_greedy/128tok"))
    if c_kv8_s:
        fig_decode_items.append(("inkspren RX 9070 XT · KV8 default (sampled 0.7)", c_kv8_s, "var(--accent-soft-bar)", "Criterion 15-sample, pure decode (95% CI)"))
        fig_decode_ci.append(crit_tp_ci("rocm_decode/kv8_default_sampled/128tok"))
    if c_nodraft_g:
        fig_decode_items.append(("inkspren RX 9070 XT · KV8 scalar B1 (no drafter)", c_nodraft_g, "var(--ink-faint)", "ablation: whole-step HIP graph (95% CI)"))
        fig_decode_ci.append(crit_tp_ci("rocm_decode/kv8_no_drafter_greedy/128tok"))
    if c_kv4_g:
        fig_decode_items.append(("inkspren RX 9070 XT · KV4 sparse (from tok 0)", c_kv4_g, "var(--ink-dim)", "segmented HIP graphs (9 segs) + WHT2 pager (95% CI)"))
        fig_decode_ci.append(crit_tp_ci("rocm_decode/kv4_sparse_greedy/128tok"))
    fig_decode_items.append(("Eris M5 Pro · Metal 4 WIP speculative (informal)", 131.4, "var(--ref)", "unpublished @eriskii.net: Rust/math exact rej.; 112.6 @ 87K"))
    fig_decode_ci.append(None)
    fig_decode_items.append(("Lucebox R9700 32 GB · DSpark HTTP (ref)", 123.4, "var(--ref)", "published range 110.2–136.5, peak 155.4"))
    fig_decode_ci.append((110.2, 136.5))
    fig_decode_items.append(("Eris M5 Pro · Metal 4 Q4_K_M scalar (earlier ref)", 63.0, "var(--ref)", "docs/metal-upstream.md, pre-speculative"))
    fig_decode_ci.append(None)
    fig_decode_items.append(("LM Studio llama.cpp · M5 Pro Q4_K_M (ref)", 33.1, "var(--rule-strong)", "Eris baseline"))
    fig_decode_ci.append(None)
    fig_decode = svg_hbar(fig_decode_items, unit="tok/s", ci_bounds=fig_decode_ci)

    # Figure 2: Single-Shot Full-LTO Prefill Ladder
    fig_pf_items: list[tuple[str, float, str, str]] = []
    for r in sorted(data["prefill"], key=lambda x: (x["metrics"].get("target_tokens", 0), x["config"].get("arm", ""))):
        toks = r["metrics"].get("prefill_tokens") or r["metrics"].get("target_tokens", 0)
        rate = r["metrics"].get("prefill_tok_s") or 0.0
        arm = r["config"].get("arm", "?")
        col = "var(--accent)" if arm == "kv8_default" else ("var(--ink-dim)" if arm == "fp16_exact" else "var(--ink-faint)")
        fig_pf_items.append((f"{arm} @ {toks:,} tok", rate, col, f"{r['metrics'].get('prefill_ms', 0):,.0f} ms"))
    fig_pf_items.append(("Lucebox R9700 32 GB (published peak)", 3628.0, "var(--ref)", "reference"))
    fig_pf_items.append(("Eris M5 Pro Metal 4 @ 2,394 tok (ref)", 2200.0, "var(--ref)", "reference"))
    fig_pf_items.append(("LM Studio llama.cpp @ 2,394 tok (ref)", 381.0, "var(--rule-strong)", "reference"))
    fig_prefill = svg_hbar(fig_pf_items, unit="tok/s")

    # Figures 2b & 2c: Context-Length Scaling Curves (0.1K -> 326K tokens)
    fig_ctx_prefill = svg_context_scaling(
        data["context_scaling"],
        phase="prefill",
        y_max=4000.0,
        y_ticks=[0, 1000, 2000, 3000, 4000],
        x_max=340_000,
        callouts=[
            (12_002, 3662.8, "3,663 (CLI)", "start", 7, -6),
            (25_941, 2903.0, "2,903 (serve w=1792)", "start", 7, -6),
            (91_453, 913.0, "913 (w=256)", "end", -8, -7),
            (129_499, 1380.0, "1,380 (KV4 sparse)", "start", 8, -7),
            (259_091, 984.0, "984", "start", 8, -6),
            (322_408, 660.0, "660", "end", -6, -9),
        ],
    )
    fig_ctx_decode = svg_context_scaling(
        data["context_scaling"],
        phase="decode",
        y_max=150.0,
        y_ticks=[0, 30, 60, 90, 120, 150],
        x_max=340_000,
        callouts=[
            (128, 136.3, "136.3", "start", 8, -4),
            (58_934, 100.5, "100.5", "start", 7, -6),
            (92_347, 63.5, "63.5 (dense ceiling)", "end", -7, 13),
            (129_500, 95.1, "95.1 (KV4 VRAM)", "start", 8, -6),
            (150_945, 76.8, "76.8 (sparse rebound)", "start", 7, -8),
            (249_486, 77.2, "77.2", "middle", 0, -9),
            (326_445, 52.3, "52.3", "end", -6, -9),
        ],
    )

    # E2E HTTP Serve decode rows
    e2e_rows = []
    for d in data["decode_summary"]:
        e2e_rows.append(
            f'<tr data-mode="{esc(d["decoding"])}">'
            f'<td><code>{esc(d["arm"])}</code></td>'
            f'<td>{esc(d["kv_mode"])}</td>'
            f'<td>{esc(d["decoding"])}</td>'
            f'<td>{esc(d["drafter"])}</td>'
            f'<td>{"on" if d["loop_escape"] else "off"}</td>'
            f'<td class="num"><strong>{d["e2e_mean_tok_s"]:.1f}</strong></td>'
            f'<td class="num">{d["e2e_peak_tok_s"]:.1f}</td>'
            f'</tr>'
        )

    # Criterion tables
    crit_gpu_rows, crit_cpu_rows = [], []
    for r in data["criterion"]:
        m = r["metrics"]
        tp = f'{m["throughput_value"]:,.2f} {m["throughput_unit"]}' if "throughput_value" in m else "—"
        ci = f'[{fmt_ns(m["ci95_low_ns"])}, {fmt_ns(m["ci95_high_ns"])}]'
        row = (
            f'<tr>'
            f'<td><code>{esc(r["task"])}</code></td>'
            f'<td class="num"><strong>{fmt_ns(m["mean_ns"])}</strong></td>'
            f'<td class="num">{fmt_ns(m["median_ns"])}</td>'
            f'<td class="num">{esc(ci)}</td>'
            f'<td class="num">±{fmt_ns(m["std_dev_ns"])}</td>'
            f'<td class="num"><strong>{esc(tp)}</strong></td>'
            f'</tr>'
        )
        if str(r["config"].get("group", "")).startswith("rocm_"):
            crit_gpu_rows.append(row)
        else:
            crit_cpu_rows.append(row)

    # Needle SVG matrix
    needle_fig = svg_needle_matrix(data["needle"])

    # Long-context & system-RAM spill performance table + charts
    long_spill_rows_html: list[str] = []
    long_prefill_bars: list[tuple[str, float, str, str]] = []
    long_decode_bars: list[tuple[str, float, str, str]] = []
    short_names = {
        "forced_512m_baseline": ("KV4 sparse · Forced RAM spill (pre-opt)", "512 MiB cap · 129.5K ctx"),
        "forced_512m_opt": ("KV4 sparse · Forced RAM spill (ColdCache)", "512 MiB cap · 129.5K ctx"),
        "resident_serve": ("KV4 sparse · Resident VRAM (serve)", "uncapped · 129.5K ctx"),
        "resident_cli": ("KV4 sparse · Resident VRAM (cli run)", "uncapped · 129.5K ctx"),
        "live_automigrate_uncapped": ("KV8→KV4 · Live auto-migration spill", "uncapped · 45K–52K ctx"),
    }
    for r in data["long_spill"]:
        c = r["config"]
        m = r["metrics"]
        regime = str(c.get("spill_regime", ""))
        title_s, sub_s = short_names.get(regime, (str(c.get("label", r["task"])), ""))
        w_s = f"B{c['prefill_width']}" if c.get("prefill_width") else ""
        rev = c.get("git_rev_measured", r.get("host", {}).get("git_rev", ""))
        meta_bits = " · ".join(x for x in (sub_s, w_s, rev) if x)
        pf_s = (
            f'<strong>{m["prefill_tok_s"]:,.0f} tok/s</strong><div class="th-sub">{m["prefill_s"]:.1f} s</div>'
            if m.get("prefill_tok_s")
            else '<span class="muted">—</span>'
        )
        if m.get("decode_tok_s"):
            dec_sub = (
                f'overall {m["decode_tok_s_overall"]:.1f} tok/s'
                if m.get("decode_tok_s_overall")
                else f'@ {int(c.get("context_tokens", 0)) / 1000:.1f}K'
            )
            dec_s = f'<strong>{m["decode_tok_s"]:.1f} tok/s</strong><div class="th-sub">{esc(dec_sub)}</div>'
        else:
            dec_s = '<span class="muted">—</span>'
        gp, rp = int(m.get("gpu_pages", 0)), int(m.get("ram_pages", 0))
        tot_p = gp + rp
        if rp > 0 and tot_p > 0:
            res_top = f"{100.0 * rp / tot_p:.0f}% RAM"
        else:
            res_top = "100% VRAM"
        res_s = f'<strong>{esc(res_top)}</strong><div class="th-sub">{gp:,} / {rp:,} pg</div>'
        cc_pages = int(c.get("cold_cache_pages", 0))
        if m.get("cold_hit_pct") is not None and cc_pages > 0:
            hit_s = f'<strong>{m["cold_hit_pct"]:.1f}%</strong><div class="th-sub">{cc_pages:,} pg cache</div>'
        elif rp > 0:
            hit_s = '<span class="muted">none</span><div class="th-sub">0 pg</div>'
        else:
            hit_s = '<span class="muted">—</span>'
        h2d_mib = float(m.get("h2d_mib", 0.0))
        h2d_top = f"{h2d_mib / 1024.0:.1f} GiB" if h2d_mib >= 1024.0 else f"{h2d_mib:.1f} MiB"
        recall_sub = "exact recall" if m.get("exact_match") is True else ("live gen" if m.get("exact_match") is None else "miss")
        h2d_s = f'<strong>{esc(h2d_top)}</strong><div class="th-sub">{esc(recall_sub)}</div>'
        detail_tip = str(c.get("notes", ""))
        title_html = (
            f'<span class="bench-tip" title="{esc(detail_tip)}"><strong>{esc(title_s)}</strong></span>'
            if detail_tip
            else f'<strong>{esc(title_s)}</strong>'
        )
        long_spill_rows_html.append(
            f"<tr>"
            f'<td class="bench-cell">{title_html}<div class="th-sub">{esc(meta_bits)}</div></td>'
            f'<td class="num">{pf_s}</td>'
            f'<td class="num">{dec_s}</td>'
            f'<td class="num">{res_s}</td>'
            f'<td class="num">{hit_s}</td>'
            f'<td class="num">{h2d_s}</td>'
            f"</tr>"
        )
        color = "var(--ref)" if "baseline" in regime else ("var(--accent)" if "opt" in regime or "live" in regime else "var(--accent-soft-bar)")
        short_lbl = {
            "forced_512m_baseline": "129.5K KV4 forced spill (pre-opt B256)",
            "forced_512m_opt": "129.5K KV4 forced spill (ColdCache + B2048)",
            "resident_serve": "129.5K KV4 resident (serve B640)",
            "resident_cli": "129.5K KV4 resident (cli run)",
            "live_automigrate_uncapped": "45K–52K KV8→KV4 live RAM spill (2048-pg ColdCache)",
        }.get(regime, title_s)
        if m.get("prefill_tok_s"):
            note = f"{m['prefill_s']:.1f}s · H2D {h2d_top}" if rp > 0 else f"{m['prefill_s']:.1f}s · 100% VRAM"
            long_prefill_bars.append((short_lbl, float(m["prefill_tok_s"]), color, note))
        if m.get("decode_tok_s"):
            note = (
                f"{100.0 * rp / tot_p:.0f}% RAM · hit {m['cold_hit_pct']:.1f}%"
                if rp > 0 and m.get("cold_hit_pct") is not None and cc_pages > 0
                else (f"{100.0 * rp / tot_p:.0f}% RAM · no cache" if rp > 0 else "100% VRAM @ 129.5K")
            )
            long_decode_bars.append((short_lbl, float(m["decode_tok_s"]), color, note))

    fig_long_prefill = svg_hbar(long_prefill_bars, unit="tok/s")
    fig_long_decode = svg_hbar(long_decode_bars, unit="tok/s")

    # Freeform writing: native collapsible <details> per prompt, flat layout without card wrappers
    writing_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in data["writing"]:
        writing_by_task[r["task"]].append(r)
    for r in data["agent"]:
        if "writing" in r["suite"] and r["metrics"].get("output_text"):
            writing_by_task[r["task"]].append(r)

    writing_blocks = []
    for tid, items in writing_by_task.items():
        m0 = items[0]["metrics"]
        title = m0.get("title", tid)
        genre = m0.get("genre", "")
        prompt = m0.get("prompt", "")
        arms_summary = ", ".join(it["config"].get("arm", it["config"].get("target", "default")) for it in items)
        entries = []
        for it in items:
            m = it["metrics"]
            c = it["config"]
            arm_lbl = c.get("arm", c.get("target", "default"))
            meta = f"{m.get('word_count', 0)} words"
            if m.get("paragraph_count"):
                meta += f", {m['paragraph_count']} paras"
            if m.get("decode_tok_s"):
                meta += f", {m['decode_tok_s']:.1f} tok/s"
            prose = esc(m.get("output_text", "")).replace("\n\n", "</p><p>").replace("\n", "<br>")
            entries.append(
                f'<section class="sample">'
                f'<h4><code>{esc(arm_lbl)}</code> <span class="sample-meta">({esc(meta)})</span></h4>'
                f'<p>{prose}</p>'
                f'</section>'
            )
        writing_blocks.append(
            f'<details class="writing-item" id="writing-{esc(tid)}">'
            f'<summary><strong>{esc(title)}</strong> <span class="summary-meta">— {esc(genre)} · {len(items)} arms ({esc(arms_summary)})</span></summary>'
            f'<p class="prompt-epigraph"><strong>Prompt:</strong> {esc(prompt)}</p>'
            f'<div class="sample-cols">{"".join(entries)}</div>'
            f'</details>'
        )

    # Reference model table + local IQ3_XXS column + replicated-harness Luna API ref column (stratified by effort)
    def _slug(s: str) -> str:
        return "".join(ch if ch.isalnum() else "_" for ch in s.lower()).strip("_")

    def _dedup_tasks(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Keep one latest record per task, preferring status=='ok' over earlier transient errors."""
        by_task: dict[str, dict[str, Any]] = {}
        for rec in records:
            tid = str(rec.get("task", ""))
            prev = by_task.get(tid)
            if prev is None:
                by_task[tid] = rec
            elif rec.get("status") == "ok" or prev.get("status") != "ok":
                by_task[tid] = rec
        return list(by_task.values())

    effort_order = {"low": 0, "medium": 1, "high": 2, "xhigh": 3}
    effort_short = {"low": "low", "medium": "med", "high": "high", "xhigh": "xhigh"}

    local_suite_scores: dict[str, list[tuple[str, str]]] = {}
    luna_suite_scores: dict[str, list[tuple[str, str]]] = {}

    local_by_suite_effort: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    luna_by_suite_effort: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for r in data["agent"]:
        cfg = r.get("config", {})
        arm = str(cfg.get("arm", "kv8_default"))
        eff = str(cfg.get("effort", "medium"))
        s_slug = _slug(r["suite"])
        if cfg.get("kv_mode") == "remote_api" and "luna" in str(r.get("model", "")).lower():
            luna_by_suite_effort[(s_slug, eff)].append(r)
        elif arm == "kv8_default":
            local_by_suite_effort[(s_slug, eff)].append(r)

    def _summarize_stratified(
        grouped: dict[tuple[str, str], list[dict[str, Any]]],
    ) -> dict[str, list[dict[str, Any]]]:
        by_suite: dict[str, list[tuple[int, str, dict[str, Any]]]] = defaultdict(list)
        for (s_slug, eff), recs in grouped.items():
            deduped = _dedup_tasks(recs)
            graded = [g for g in deduped if g.get("status") == "ok" and g["metrics"].get("passed") is not None]
            if not graded:
                continue
            errs = sum(1 for g in deduped if g.get("status") != "ok")
            n = len(graded)
            cont_scores = [float(g["metrics"]["score"]) for g in graded if isinstance(g["metrics"].get("score"), (int, float))]
            passed = sum(1 for g in graded if g["metrics"].get("passed") is True)
            if len(cont_scores) == n and n > 0:
                pct = 100.0 * statistics.mean(cont_scores)
                sd = statistics.stdev(cont_scores) if n > 1 else 0.0
                half = 100.0 * 1.959963984540054 * sd / math.sqrt(n)
                lo, hi = max(0.0, pct - half), min(100.0, pct + half)
                tip = (
                    f"{eff}: mean {pct:.1f}% (n={n}, 95% CI [{lo:.1f}%, {hi:.1f}%])"
                    + (f" · {errs} err" if errs else "")
                )
            else:
                pct = 100.0 * passed / n
                lo, hi = wilson_ci95(passed, n)
                tip = (
                    f"{eff}: {passed}/{n} ({pct:.1f}%, 95% Wilson CI [{lo:.1f}%, {hi:.1f}%])"
                    + (f" · {errs} err" if errs else "")
                )
            pct_str = f"{pct:.1f}%"
            item = {
                "eff": effort_short.get(eff, eff),
                "pct_str": pct_str,
                "tip": tip,
                "passed": passed,
                "n": n,
                "pct": pct,
                "lo": lo,
                "hi": hi,
            }
            by_suite[s_slug].append((effort_order.get(eff, 99), effort_short.get(eff, eff), item))
        return {
            s_slug: [it for _, _, it in sorted(items, key=lambda x: (x[0], x[1]))]
            for s_slug, items in by_suite.items()
        }

    local_suite_scores = _summarize_stratified(local_by_suite_effort)
    luna_suite_scores = _summarize_stratified(luna_by_suite_effort)

    def _find_stratified(
        table: dict[str, list[dict[str, Any]]], bench_name: str
    ) -> list[dict[str, Any]] | None:
        b_slug = _slug(bench_name)
        b_compact = b_slug.replace("_", "")
        aliases = {
            "swebench_pro_hard": "swe_bench_pro_v2_hard",
        }
        for s_slug, vals in table.items():
            short = s_slug.removeprefix("agent_").removeprefix("eval_")
            short_norm = aliases.get(short, short)
            s_compact = short_norm.replace("_", "")
            if len(s_compact) >= 4 and (
                b_slug in s_slug
                or short_norm in b_slug
                or b_compact in s_compact
                or s_compact in b_compact
            ):
                return vals
        return None

    def _fmt_eff_inline(vals: list[dict[str, Any]]) -> str:
        return '<span class="eff-sep">/</span>'.join(
            f'<span class="eff-item" title="{esc(v["tip"])}"><strong>{esc(v["pct_str"])}</strong></span>'
            for v in vals
        )

    def _fmt_stratified_cell(vals: list[dict[str, Any]] | None, *, css: str, pending_text: str) -> str:
        if not vals:
            return f'<td class="num {css} pending">{esc(pending_text)}</td>'
        all_tip = " · ".join(v["tip"] for v in vals)
        return f'<td class="num {css}"><span class="eff-row" title="{esc(all_tip)}">{_fmt_eff_inline(vals)}</span></td>'

    matched_local = sum(1 for row in MODEL_BENCHMARK_REFERENCE["rows"] if _find_stratified(local_suite_scores, row["benchmark"]))
    matched_luna = sum(1 for row in MODEL_BENCHMARK_REFERENCE["rows"] if _find_stratified(luna_suite_scores, row["benchmark"]))
    local_status = (
        f"local RX 9070 XT · {matched_local}/{len(MODEL_BENCHMARK_REFERENCE['rows'])} measured"
        if matched_local > 0
        else "local RX 9070 XT · pending"
    )
    luna_status = (
        f"same harness · albedo proxy · {matched_luna} suites"
        if matched_luna > 0
        else "same harness · albedo proxy"
    )
    ref_models = MODEL_BENCHMARK_REFERENCE["models"]
    ref_hdr = (
        f'<th class="num col-local">inkspren IQ3_XXS · KV8<div class="th-sub">{esc(local_status)}</div></th>'
        + "".join(
            f'<th class="num">{esc(m["label"])}<div class="th-sub">{esc(m["params"])}</div></th>'
            for m in ref_models
        )
    )
    local_note_html = (
        '<ul class="legend-list">'
        f'<li><span class="swatch swatch-local"></span><strong>Local RX 9070 XT ({matched_local}/{len(MODEL_BENCHMARK_REFERENCE["rows"])} suites):</strong> '
        'Inkling-2-Mini-UD-IQ3_XXS (<code>KV8</code> default, auto-migrating older full-attention pages to sparse <code>KV4</code> under VRAM pressure) measured locally.</li>'
        f'<li><span class="swatch swatch-ref"></span><strong>Same-harness API ref ({matched_luna} suites):</strong> '
        'GPT-6 Luna via albedo proxy, shown in ascending effort order (<code>med / high / xhigh</code>; <code>Apex 2025</code> omits <code>xhigh</code> because olympiad chains exceed the upstream 900s Codex SSE stream ceiling). Unshaded columns are upstream published baselines.</li>'
        '<li><strong>Effort calibration &amp; uncertainty:</strong> <code>inkspren</code> maps effort onto Inkling 2\'s <code>0..0.99</code> scale '
        '(<code>low=0.2</code>, <code>med=0.7</code>, <code>high=0.9</code> default, <code>xhigh=0.99</code>), so Inkling <code>med</code> (~10K–45K tok on hard math) aligns closer to Luna <code>xhigh</code> than <code>med</code>. '
        'Hover any benchmark name or measured score for harness details, exact <code>passed/n</code> counts, and <strong>95% Wilson CIs</strong> (non-zero on full sets due to single-seed <code>pass@1</code> sampling variance, wider on stratified sub-samples like <code>LongBench v2</code> <code>n=24/503</code>).</li>'
        '</ul>'
    )
    ref_rows = []
    ci_plot_entries: list[dict[str, Any]] = []
    for row in MODEL_BENCHMARK_REFERENCE["rows"]:
        scores = row["scores"]
        valid = [v for v in scores.values() if isinstance(v, (int, float))]
        best = max(valid) if valid else None
        local_vals = _find_stratified(local_suite_scores, row["benchmark"])
        local_cell = _fmt_stratified_cell(
            local_vals,
            css="col-local",
            pending_text="pending",
        )
        luna_vals = _find_stratified(luna_suite_scores, row["benchmark"])
        total_n = row.get("total_tasks")
        if local_vals or luna_vals:
            loc_best = local_vals[-1] if local_vals else None
            lun_best = luna_vals[-1] if luna_vals else None
            ref_it = loc_best or lun_best
            n_obs = ref_it["n"]
            if total_n and n_obs < total_n:
                reason = f"n={n_obs}/{total_n} sub-sample + pass@1"
            elif total_n:
                reason = f"n={n_obs}/{total_n} full set · single-seed pass@1"
            else:
                reason = f"n={n_obs} · single-seed pass@1"
            if loc_best:
                top_txt = f"{loc_best['pct']:.1f}% [{loc_best['lo']:.0f}–{loc_best['hi']:.0f}%]"
            else:
                top_txt = f"Luna {lun_best['pct']:.1f}% [{lun_best['lo']:.0f}–{lun_best['hi']:.0f}%]"
            ci_plot_entries.append(
                {
                    "benchmark": row["benchmark"],
                    "local": loc_best,
                    "luna": lun_best,
                    "stock_pub": scores.get("inkling_2_mini_ref"),
                    "summary_top": top_txt,
                    "reason": reason,
                }
            )
        bench_tip = f'{row["harness"]} · {row["saturation"]}'
        cells = [
            f'<td class="bench-cell"><span class="bench-tip" title="{esc(bench_tip)}"><strong>{esc(row["benchmark"])}</strong></span></td>',
            f'<td class="cat-cell">{esc(row["category"])}</td>',
            local_cell,
        ]
        for m in ref_models:
            v = scores.get(m["id"])
            if m["id"] == "gpt_6_luna_ref" and luna_vals:
                pub_part = (
                    f'<span class="pub-item" title="Published baseline: {v:.1f}%">pub {v:.1f}%</span>'
                    f'<span class="eff-sep">│</span>'
                    if v is not None
                    else ""
                )
                all_tip = " · ".join(item["tip"] for item in luna_vals)
                if _slug(row["benchmark"]) == "apex_2025" and not any(item["eff"] == "xhigh" for item in luna_vals):
                    all_tip += " · xhigh omitted (>900s upstream Codex SSE cutoff)"
                cells.append(
                    f'<td class="num"><span class="cell-replicated" title="{esc(all_tip)}">{pub_part}{_fmt_eff_inline(luna_vals)}</span></td>'
                )
            elif v is None:
                cells.append('<td class="num muted">—</td>')
            else:
                cls = " best" if (best is not None and v == best) else ""
                cells.append(f'<td class="num{cls}">{v:.1f}%</td>')
        ref_rows.append(f'<tr data-cat="{esc(row["category"])}">' + "".join(cells) + "</tr>")

    fig_bench_ci = svg_benchmark_ci_plot(ci_plot_entries)

    # Live agent & eval runs (including output token usage stats)
    def _fmt_tok(n: float) -> str:
        if n >= 1_000_000:
            return f"{n / 1_000_000:.2f}M"
        if n >= 1000:
            return f"{n / 1000:.1f}K"
        return f"{int(round(n))}"

    agent_groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in data["agent"]:
        cfg = r.get("config", {})
        agent_groups[(r["suite"], r["model"], str(cfg.get("arm", "default")), str(cfg.get("effort", "")))].append(r)
    agent_rows = []
    for (suite, model, arm, eff), raw_grp in sorted(agent_groups.items()):
        grp = _dedup_tasks(raw_grp)
        graded = [g for g in grp if g.get("status") == "ok" and g["metrics"].get("passed") is not None]
        errs = sum(1 for g in grp if g.get("status") != "ok")
        passed = sum(1 for g in graded if g["metrics"].get("passed") is True)
        blocked = sum(int(g["metrics"].get("proxy_blocked_requests", 0)) for g in grp)
        mean_wall = mean_or_none([g["metrics"].get("wall_s", 0.0) for g in graded]) or 0.0
        out_toks = [int(g["metrics"].get("output_tokens", 0)) for g in graded if g["metrics"].get("output_tokens", 0) > 0]
        if out_toks:
            tok_s = f"{_fmt_tok(statistics.mean(out_toks))} / {_fmt_tok(max(out_toks))} ({_fmt_tok(sum(out_toks))} tot)"
        else:
            tok_s = "—"
        if graded:
            ci_lo, ci_hi = wilson_ci95(passed, len(graded))
            score_s = f"{passed}/{len(graded)} ({100.0 * passed / len(graded):.1f}%)"
            score_sub = f"95% CI {ci_lo:.0f}–{ci_hi:.0f}%"
        else:
            score_s = f"{len(grp)} runs"
            score_sub = ""
        if errs:
            score_s += f" · {errs} err"
        is_remote = any(g.get("config", {}).get("kv_mode") == "remote_api" for g in grp)
        model_lbl = f'{esc(model)} <span class="ref-badge">API ref †</span>' if is_remote else esc(model)
        arm_lbl = f'<code>{esc(arm)}</code>' + (f' <span class="eff-tag">{esc(eff)}</span>' if eff else "")
        row_cls = ' class="row-ref"' if is_remote else ""
        score_html = f'<strong>{esc(score_s)}</strong>' + (f'<div class="th-sub">{esc(score_sub)}</div>' if score_sub else "")
        agent_rows.append(
            f'<tr{row_cls}><td><code>{esc(suite)}</code></td><td>{model_lbl}</td><td>{arm_lbl}</td>'
            f'<td class="num">{score_html}</td>'
            f'<td class="num">{esc(tok_s)}</td>'
            f'<td class="num">{mean_wall:.1f} s</td><td class="num">{blocked}</td></tr>'
        )
    if not agent_rows:
        agent_rows.append('<tr><td colspan="7" class="muted">No containerized runs recorded yet.</td></tr>')

    eng_ref_rows = []
    for b in ENGINE_REFERENCE_BASELINES:
        dec_s = b.get("decode_range_tok_s") or f"{b['decode_short_tok_s']:.1f} tok/s"
        pf_s = f"{b['prefill_32k_tok_s']:.0f} tok/s" if b.get("prefill_32k_tok_s") else (f"{b['prefill_2k4_tok_s']:.0f} tok/s" if b.get("prefill_2k4_tok_s") else "—")
        eng_ref_rows.append(f'<tr><td>{esc(b["source"])}</td><td class="num">{esc(dec_s)}</td><td class="num">{esc(pf_s)}</td><td class="muted">{esc(b["notes"])}</td></tr>')

    return f"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>inkspren — RX 9070 XT Benchmarks, KV Tiers &amp; Model Comparison</title>
<style>
@font-face {{
  font-family: "Proza Libre";
  font-style: normal;
  font-weight: 400;
  font-display: swap;
  src: url("./fonts/ProzaLibre-Regular.woff2") format("woff2");
}}
@font-face {{
  font-family: "Proza Libre";
  font-style: italic;
  font-weight: 400;
  font-display: swap;
  src: url("./fonts/ProzaLibre-Italic.woff2") format("woff2");
}}
@font-face {{
  font-family: "Proza Libre";
  font-style: normal;
  font-weight: 500;
  font-display: swap;
  src: url("./fonts/ProzaLibre-Medium.woff2") format("woff2");
}}
@font-face {{
  font-family: "Proza Libre";
  font-style: normal;
  font-weight: 600;
  font-display: swap;
  src: url("./fonts/ProzaLibre-SemiBold.woff2") format("woff2");
}}
@font-face {{
  font-family: "Proza Libre";
  font-style: normal;
  font-weight: 700;
  font-display: swap;
  src: url("./fonts/ProzaLibre-Bold.woff2") format("woff2");
}}
@font-face {{
  font-family: "Ioskeley Mono";
  font-style: normal;
  font-weight: 400;
  font-display: swap;
  src: url("./fonts/IoskeleyMono-Regular.woff2") format("woff2");
}}
@font-face {{
  font-family: "Ioskeley Mono";
  font-style: italic;
  font-weight: 400;
  font-display: swap;
  src: url("./fonts/IoskeleyMono-Italic.woff2") format("woff2");
}}
@font-face {{
  font-family: "Ioskeley Mono";
  font-style: normal;
  font-weight: 700;
  font-display: swap;
  src: url("./fonts/IoskeleyMono-Bold.woff2") format("woff2");
}}
:root {{
  --bg: #ffffff;
  --bg-tint: #f6f7f9;
  --ink: #111318;
  --ink-dim: #2b3340;
  --ink-faint: #465060;
  --rule: #d9dde4;
  --rule-strong: #6b7280;
  --accent: #1d4ed8;
  --accent-soft-bar: #3b82f6;
  --ref: #64748b;
  --ok: #15803d;
  --bad: #b91c1c;
  --font-serif: "Iowan Old Style", "Palatino Linotype", "Book Antiqua", Georgia, serif;
  --font-sans: "Proza Libre", system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  --font-mono: "Ioskeley Mono", "IBM Plex Mono", ui-monospace, Consolas, monospace;
}}
[data-theme="dark"] {{
  --bg: #0f1115;
  --bg-tint: #161920;
  --ink: #eef1f5;
  --ink-dim: #c2cad6;
  --ink-faint: #9aa4b5;
  --rule: #2a303c;
  --rule-strong: #64748b;
  --accent: #60a5fa;
  --accent-soft-bar: #3b82f6;
  --ref: #94a3b8;
  --ok: #4ade80;
  --bad: #f87171;
}}
*, *::before, *::after {{ box-sizing: border-box; }}
html {{ scroll-behavior: smooth; font-size: 15px; }}
body {{
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: var(--font-sans);
  line-height: 1.6;
  -webkit-font-smoothing: antialiased;
  overflow-x: hidden;
}}
.topbar {{
  position: sticky; top: 0; z-index: 40;
  background: color-mix(in srgb, var(--bg) 94%, transparent);
  backdrop-filter: blur(8px);
  border-bottom: 1px solid var(--rule);
  padding: 10px 24px;
  display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;
}}
.topbar-title {{ font-family: var(--font-mono); font-size: 0.85rem; font-weight: 600; color: var(--ink); }}
.topbar-nav {{ display: flex; flex-wrap: wrap; gap: 14px; }}
.topbar-nav a {{ color: var(--ink-dim); text-decoration: none; font-size: 0.84rem; }}
.topbar-nav a:hover {{ color: var(--ink); text-decoration: underline; text-underline-offset: 4px; }}
.theme-btn {{
  background: transparent; color: var(--ink-dim); border: 1px solid var(--rule-strong);
  border-radius: 4px; padding: 3px 9px; font-size: 0.78rem; font-family: var(--font-mono); cursor: pointer;
}}
.theme-btn:hover {{ color: var(--ink); border-color: var(--ink); }}

.page {{ max-width: 1040px; margin: 0 auto; padding: 40px 24px 88px; }}
header.doc-head {{ padding-bottom: 22px; border-bottom: 1.5px solid var(--ink); margin-bottom: 26px; }}
h1 {{ font-family: var(--font-serif); font-size: 2.05rem; font-weight: 600; line-height: 1.2; margin: 0 0 8px; letter-spacing: -0.015em; }}
.doc-meta {{ font-family: var(--font-mono); font-size: 0.82rem; color: var(--ink-dim); margin: 0 0 14px; }}
.abstract {{ color: var(--ink-dim); max-width: 76ch; margin: 0; font-size: 0.96rem; }}

.stat-strip {{
  display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  border-bottom: 1px solid var(--rule); padding: 16px 0 22px; margin-bottom: 36px; gap: 18px 24px;
}}
.stat {{ min-width: 0; }}
.stat h3 {{ font-size: 0.88rem; font-weight: 600; margin: 0 0 4px; color: var(--ink); }}
.stat-v {{ font-family: var(--font-mono); font-size: 1.4rem; font-weight: 700; margin: 0 0 3px; color: var(--ink); }}
.stat-n {{ font-size: 0.8rem; color: var(--ink-dim); line-height: 1.38; margin: 0; }}

section {{ margin-top: 44px; }}
h2 {{
  font-family: var(--font-serif); font-size: 1.38rem; font-weight: 600;
  margin: 0 0 8px; padding-bottom: 6px; border-bottom: 1px solid var(--rule);
}}
h3 {{ font-size: 0.96rem; font-weight: 600; margin: 24px 0 10px; color: var(--ink); }}
.note {{ color: var(--ink-dim); font-size: 0.9rem; max-width: 78ch; margin: 0 0 16px; }}
.svg-fig {{ width: 100%; height: auto; display: block; margin: 8px 0 18px; }}
.svg-pt {{ cursor: help; }}
.rpt-tip {{
  position: fixed; z-index: 200; pointer-events: none; display: none;
  max-width: min(380px, calc(100vw - 24px)); padding: 6px 10px;
  background: var(--ink); color: var(--bg); border-radius: 4px;
  font-family: var(--font-mono); font-size: 0.76rem; line-height: 1.42;
  box-shadow: 0 4px 14px rgba(0, 0, 0, 0.22); white-space: pre-line;
}}

/* Booktabs-style tables */
.tbl-scroll {{ width: 100%; overflow-x: auto; margin: 10px 0 22px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; font-variant-numeric: tabular-nums; }}
thead th {{
  text-align: left; font-weight: 600; font-size: 0.78rem; color: var(--ink);
  padding: 8px 10px; border-top: 1.5px solid var(--ink); border-bottom: 1px solid var(--ink);
  vertical-align: bottom; white-space: nowrap;
}}
tbody td {{ padding: 7px 10px; border-bottom: 1px solid var(--rule); vertical-align: top; }}
tbody tr:last-child td {{ border-bottom: 1.5px solid var(--ink); }}
th.num, td.num {{ text-align: right; font-family: var(--font-mono); white-space: nowrap; }}
.th-sub {{ font-weight: 400; font-size: 0.72rem; color: var(--ink-faint); font-family: var(--font-sans); margin-top: 2px; }}
.muted {{ color: var(--ink-faint); }}
.best {{ color: var(--accent); font-weight: 700; }}
.col-local {{ background: var(--bg-tint); border-left: 1px solid var(--rule); border-right: 1.5px solid var(--rule-strong); }}
.cell-replicated {{ display: inline-flex; align-items: baseline; gap: 3px; white-space: nowrap; background: color-mix(in srgb, var(--accent) 7%, var(--bg)); border-radius: 3px; padding: 2px 6px; font-size: 0.82rem; }}
.eff-row {{ display: inline-flex; align-items: baseline; gap: 3px; white-space: nowrap; font-size: 0.84rem; }}
.eff-item {{ cursor: help; }}
.eff-item strong {{ border-bottom: 1px dotted var(--rule-strong); }}
.eff-sep {{ color: var(--ink-faint); font-size: 0.76rem; }}
.pub-item {{ font-size: 0.74rem; color: var(--ink-dim); cursor: help; }}
.eff-tag {{ display: inline-block; font-family: var(--font-mono); font-size: 0.68rem; color: var(--ink-dim); background: var(--bg-tint); border: 1px solid var(--rule); border-radius: 3px; padding: 0 3px; vertical-align: baseline; }}
.ref-badge {{ display: inline-block; font-family: var(--font-mono); font-size: 0.68rem; color: var(--accent); border: 1px solid color-mix(in srgb, var(--accent) 45%, transparent); border-radius: 3px; padding: 0 4px; margin-left: 4px; vertical-align: middle; }}
tr.row-ref td {{ background: color-mix(in srgb, var(--accent) 3.5%, var(--bg)); }}
.pending {{ color: var(--ink-faint); font-style: italic; }}
.cat-cell {{ font-size: 0.78rem; color: var(--ink-dim); white-space: nowrap; }}
.bench-cell {{ white-space: nowrap; }}
.bench-tip {{ border-bottom: 1px dotted var(--rule-strong); cursor: help; }}
.legend-list {{ list-style: none; padding: 0; margin: 0 0 14px; max-width: 82ch; font-size: 0.86rem; color: var(--ink-dim); display: grid; gap: 5px; }}
.legend-list li {{ line-height: 1.48; }}
.swatch {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 7px; vertical-align: -1px; }}
.swatch-local {{ background: var(--bg-tint); border: 1px solid var(--rule-strong); }}
.swatch-ref {{ background: color-mix(in srgb, var(--accent) 14%, var(--bg)); border: 1px solid color-mix(in srgb, var(--accent) 45%, transparent); }}
code {{ font-family: var(--font-mono); font-size: 0.84em; background: var(--bg-tint); padding: 1px 4px; border-radius: 3px; }}

.tabs {{ display: flex; flex-wrap: wrap; gap: 6px; margin: 10px 0 16px; border-bottom: 1px solid var(--rule); padding-bottom: 10px; }}
.tab-btn {{
  background: transparent; color: var(--ink-dim); border: 1px solid transparent;
  padding: 4px 10px; border-radius: 4px; font-size: 0.82rem; font-family: var(--font-sans); cursor: pointer;
}}
.tab-btn:hover {{ color: var(--ink); background: var(--bg-tint); }}
.tab-btn.active {{ color: var(--accent); border-color: var(--accent); font-weight: 600; }}

details.writing-item {{ border-top: 1px solid var(--rule); padding: 12px 0; }}
details.writing-item:last-of-type {{ border-bottom: 1px solid var(--rule); }}
details.writing-item > summary {{ cursor: pointer; font-size: 0.96rem; color: var(--ink); list-style-position: outside; margin-left: 16px; }}
details.writing-item > summary:hover {{ color: var(--accent); }}
.summary-meta {{ font-size: 0.84rem; color: var(--ink-dim); font-weight: 400; }}
.prompt-epigraph {{
  margin: 14px 0 18px; padding: 10px 14px; border-left: 2px solid var(--ink);
  background: var(--bg-tint); font-size: 0.88rem; color: var(--ink-dim);
}}
.sample-cols {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(300px, 100%), 1fr)); gap: 28px; }}
.sample {{ min-width: 0; font-family: var(--font-serif); font-size: 0.96rem; line-height: 1.66; overflow-wrap: anywhere; }}
.sample h4 {{
  font-family: var(--font-sans); font-size: 0.86rem; font-weight: 600; margin: 0 0 10px;
  padding-bottom: 4px; border-bottom: 1px solid var(--rule); color: var(--ink);
}}
.sample-meta {{ font-family: var(--font-mono); font-size: 0.76rem; font-weight: 400; color: var(--ink-dim); }}
.sample p {{ margin: 0 0 10px; }}
.sample p:last-child {{ margin-bottom: 0; }}
footer {{ margin-top: 56px; padding-top: 16px; border-top: 1px solid var(--rule); font-size: 0.78rem; color: var(--ink-faint); font-family: var(--font-mono); }}
</style>
</head>
<body>
<nav class="topbar">
  <div class="topbar-title">inkspren · benchmarks v1</div>
  <div class="topbar-nav">
    <a href="#throughput">Decode &amp; Prefill</a>
    <a href="#needle">Needle Recall</a>
    <a href="#writing">Writing Samples</a>
    <a href="#criterion">Criterion</a>
    <a href="#agents">Agents &amp; Models</a>
    <a href="#methodology">Methodology</a>
  </div>
  <button class="theme-btn" id="theme-toggle" type="button">dark mode</button>
</nav>

<main class="page">
  <header class="doc-head">
    <h1>Inkling 2 Mini on RDNA 4: Engine Throughput, KV-Tier Tradeoffs, Writing &amp; Agent Benchmarks</h1>
    <p class="doc-meta">ROCm gfx1201 · RX 9070 XT (16 GiB) · Inkling-2-Mini-UD-IQ3_XXS · {esc(data["generated_at"])}</p>
    <p class="abstract">
      Statistical microbenchmarks (<code>criterion</code>), full-LTO engine throughput across KV cache configurations (<code>KV8</code> default—dense 8-bit KV that automatically migrates older full-attention pages to sparse <code>WHT2</code> <code>KV4</code> under VRAM pressure—<code>FP16</code> exact, and <code>KV4 sparse</code> from token 0),
      verbatim needle retrieval, unedited freeform prose samples, and published cross-model baselines comparing Inkling 2 Mini against GPT-6 Luna, Thinking Machines' reference cohort,
      Eris's M5 Pro Metal 4 engine, and Lucebox / LuceLoop.
    </p>
  </header>

  <div class="stat-strip">
    <div class="stat">
      <h3>Pure Decode (KV8 Greedy)</h3>
      <p class="stat-v">{f"{c_kv8_g:.1f}" if c_kv8_g else "—"} tok/s</p>
      <p class="stat-n">Criterion 15-sample mean (128 tok, RB-Tree); {f"{c_kv8_noesc:.1f}" if c_kv8_noesc else "—"} without <code>loop-escape</code></p>
    </div>
    <div class="stat">
      <h3>Pure Decode (FP16 Exact)</h3>
      <p class="stat-v">{f"{c_fp16_g:.1f}" if c_fp16_g else "—"} tok/s</p>
      <p class="stat-n"><code>KV8</code> is +9.0% faster than <code>FP16</code> at half KV VRAM</p>
    </div>
    <div class="stat">
      <h3>33.6K Prefill (KV8)</h3>
      <p class="stat-v">{f"{pf_32k_rate:,.0f}" if pf_32k_rate else "—"} tok/s</p>
      <p class="stat-n">{pf_32k_note}</p>
    </div>
    <div class="stat">
      <h3>Needle Recall (up to {esc(needle_max_lbl)})</h3>
      <p class="stat-v">{needle_ok}/{needle_tot}</p>
      <p class="stat-n">{needle_pct:.1f}% exact verbatim across FP16, KV8, and KV4 sparse</p>
    </div>
    <div class="stat">
      <h3>GPU-Candidate Sampler</h3>
      <p class="stat-v">{f"{samp_speedup:,.0f}×" if samp_speedup else "—"}</p>
      <p class="stat-n">Host CPU path: 176 µs (200K scan) → 77.4 ns (2 KiB cands)</p>
    </div>
  </div>

  <section id="throughput">
    <h2>1. Decode &amp; Prefill Throughput</h2>
    <p class="note">
      <strong>Pure decode vs. E2E HTTP:</strong> Criterion measures pure GPU generation time (prompt prefill excluded, 15 flat samples per arm, 100% resident IQ3 weights).
      Live <code>inkspren serve</code> measurements below report end-to-end HTTP wall throughput over 256-token replies—which includes ~145 ms of prompt prefill and HTTP framing (~9% lower than pure decode on short 256-token replies, directly comparable to Lucebox's published HTTP rates).
    </p>

    <h3>Pure GPU Decode vs. Published Reference Runtimes</h3>
    {fig_decode}
    <p class="note">
      <strong>Note on <code>KV4 sparse</code> throughput:</strong> With segmented paged HIP verify graphs (capturing all 9 non-full-attention segments around the 8 WHT2 full-attention pager cuts, pre-allocated <code>EXT</code> SWA ring, and coalesced empty cold-batch centroid folds), <code>--kv4 sparse</code> pure short-context decode jumped <strong>+117.1%</strong> from <code>56.7</code> to <code>123.2 tok/s</code> (93% of <code>FP16</code>, 85% of dense <code>KV8</code>). On long/spilled contexts, the GPU-resident scan-resistant <code>ColdCache</code>, persistent spilling wide prefill with <code>max_split=1</code> KV4 arenas, and hoisted WHT2 HIP kernels lift <code>129.5K</code> forced-RAM-spill prefill by <strong>+88.8%</strong> (<code>731 → 1,380 tok/s</code>) while cutting PCIe H2D traffic by <strong>70.2%</strong> (<code>221.7 → 66.1 GiB</code>).
    </p>

    <h3>Prefill Ladder (2.4K, 12.0K, 33.6K Tokens, <code>--drafter off</code>)</h3>
    {fig_prefill}

    <h3>Context-Length Scaling: Prefill &amp; Coherent Decode (0.1K–326K Tokens)</h3>
    <p class="note">
      How headline short-context throughput degrades across real-world prompts up to <code>326K</code> tokens on a single 16 GiB RX 9070 XT.
      In live <code>inkspren serve</code> (<code>KV8</code> default), dense 8-bit KV stays fast up to ~<code>60K</code> (<code>2,000–2,900 tok/s</code> prefill, <code>100–136 tok/s</code> coherent sampled decode with <code>DFlash2</code>).
      Approaching the 16 GiB dense-KV8 ceiling (~<code>92K</code>), prefill narrows to <code>w=256</code> (<code>913 tok/s</code>) and dense decode slows to <code>63.5 tok/s</code>.
      Past ~<code>100K</code>, <code>KV8 default</code> automatically migrates older full-attention pages to sparse <code>WHT2</code> <code>KV4</code> + <code>ColdCache</code> (hollow markers): decode actually <strong>rebounds</strong> to <code>76.8–77.2 tok/s</code> at <code>151K–249K</code> (reading 24 sparse pages instead of scanning 92K dense KV8 rows) and holds <code>51.7–52.3 tok/s</code> at <code>326K</code> (<code>65–73%</code> <code>ColdCache</code> hit rate, ~<code>8K</code> pages spilled to system RAM).
      Starting directly in <code>--kv4 sparse</code> crosses above <code>KV8 serve</code> prefill past ~<code>75K</code> (<code>1,380</code> vs. <code>803 tok/s</code> at <code>130K</code>; <code>984</code> vs. <code>697 tok/s</code> at <code>259K–268K</code>) and keeps <code>95.1 tok/s</code> decode at <code>129.5K</code> 100% resident in VRAM.
    </p>
    <h4>Prefill Throughput vs. Context Length (2.4K–322K Tokens)</h4>
    {fig_ctx_prefill}
    <h4>Coherent Decode Throughput vs. Context Length (0.1K–326K Tokens)</h4>
    {fig_ctx_decode}

    <h3>Long-Context &amp; System-RAM Spill Scaling (45K–129.5K Tokens, Post-Prefill Decode)</h3>
    <p class="note">
      All <code>129.5K</code> rows measure full end-to-end <code>129,499</code>-token prefill followed immediately by post-prefill decode at <code>pos = 129.5K → 129.8K</code> with greedy verbatim needle recall (<code>ZIRCON-7741-QUARTZ</code>). The <code>512 MiB</code> device-cap rows stress-test extreme RAM spilling (91% of KV pages in system RAM, constraining <code>ColdCache</code> to 768 pages); the uncapped <code>45K–52K</code> row reflects live 16 GiB <code>KV8 → KV4</code> auto-migration with the full <code>2,048</code>-page (<code>264 MiB</code>) <code>ColdCache</code>.
    </p>
    <h4>129.5K Prefill Throughput (Resident vs. Forced System-RAM Spill)</h4>
    {fig_long_prefill}
    <h4>Post-Prefill Decode Throughput at 45K–129.5K Context</h4>
    {fig_long_decode}
    <div class="tbl-scroll">
      <table>
        <thead>
          <tr>
            <th>Regime</th>
            <th class="num">Prefill</th>
            <th class="num">Post-Prefill Decode</th>
            <th class="num">KV Residency</th>
            <th class="num">ColdCache</th>
            <th class="num">PCIe H2D</th>
          </tr>
        </thead>
        <tbody>{"".join(long_spill_rows_html)}</tbody>
      </table>
    </div>

    <h3>End-to-End HTTP Serve Matrix (5-Prompt Mean, 256 Tokens, Includes Prefill)</h3>
    <div class="tabs" id="e2e-tabs">
      <button class="tab-btn active" data-mode="all" type="button">All</button>
      <button class="tab-btn" data-mode="greedy" type="button">Greedy</button>
      <button class="tab-btn" data-mode="sampled" type="button">Sampled (0.7)</button>
    </div>
    <div class="tbl-scroll">
      <table id="e2e-tbl">
        <thead>
          <tr>
            <th>Arm</th><th>KV Tier</th><th>Decoding</th><th>Drafter</th><th>loop-escape</th>
            <th class="num">E2E Mean tok/s</th><th class="num">E2E Peak tok/s</th>
          </tr>
        </thead>
        <tbody>{"".join(e2e_rows)}</tbody>
      </table>
    </div>

    <h3>Published Engine Reference Baselines</h3>
    <div class="tbl-scroll">
      <table>
        <thead><tr><th>Runtime / Hardware</th><th class="num">Decode</th><th class="num">Prefill</th><th>Notes</th></tr></thead>
        <tbody>{"".join(eng_ref_rows)}</tbody>
      </table>
    </div>
  </section>

  <section id="needle">
    <h2>2. KV Cache Precision vs. Verbatim Needle Recall</h2>
    <p class="note">
      Exact passkey recall across 10%, 50%, and 90% haystack depths up to {esc(needle_max_lbl)} actual input tokens ({needle_ok}/{needle_tot} = {needle_pct:.1f}% exact match). Wall times next to each marker reflect full prompt prefill plus generation. Note: at long contexts (128K–256K on 16 GiB VRAM), <code>KV8 (default)</code> starts in dense 8-bit KV and automatically migrates older full-attention pages to sparse <code>WHT2</code> <code>KV4</code> (spilling cold pages to RAM via <code>ColdCache</code>)—which is why it fits 256K while taking longer than <code>--kv4 sparse</code> from token 0 (paying the mid-prefill migration pass).
    </p>
    {needle_fig}
  </section>

  <section id="writing">
    <h2>3. Freeform Writing &amp; Voice Samples</h2>
    <p class="note">
      Unedited outputs (<code>temp=0.7, seed=42</code>) across KV configurations on four freeform prompts. Expand any prompt to compare voice, coherence, and constraint adherence side-by-side; future <code>GPT-6 Luna</code> and <code>LuceLoop</code> columns populate automatically.
    </p>
    {"".join(writing_blocks)}
  </section>

  <section id="criterion">
    <h2>4. Criterion Statistical Benchmarks (GPU &amp; Host)</h2>
    <p class="note">
      GPU runs execute one fresh process per arm via <code>benchmarks/engine/run_rocm_criterion.py</code> (15 flat samples) to keep all 11.24 GiB resident without ROCclr cross-arm pool fragmentation. Notice the wider 95% CI on continuous 15-sample <code>long_11.4k</code> prefill (thermal/background-GPU clock variance) compared to single-shot prefill.
    </p>

    <h3>ROCm GPU Criterion (<code>rocm_prefill</code> &amp; <code>rocm_decode</code>, 15 Flat Samples)</h3>
    <div class="tbl-scroll">
      <table>
        <thead><tr><th>Benchmark</th><th class="num">Mean</th><th class="num">Median</th><th class="num">95% CI</th><th class="num">Std Dev</th><th class="num">Throughput</th></tr></thead>
        <tbody>{"".join(crit_gpu_rows)}</tbody>
      </table>
    </div>

    <h3>CPU Host Microbenchmarks (<code>inkspren-core</code>, 100 Samples)</h3>
    <div class="tbl-scroll">
      <table>
        <thead><tr><th>Benchmark</th><th class="num">Mean</th><th class="num">Median</th><th class="num">95% CI</th><th class="num">Std Dev</th><th class="num">Throughput</th></tr></thead>
        <tbody>{"".join(crit_cpu_rows)}</tbody>
      </table>
    </div>
  </section>

  <section id="agents">
    <h2>5. Agent, Math &amp; Long-Context Benchmarks</h2>

    <h3>Target Benchmarks &amp; Published Reference Baselines</h3>
    {local_note_html}
    <div class="tabs" id="ref-tabs">
      <button class="tab-btn active" data-cat="all" type="button">All</button>
      <button class="tab-btn" data-cat="Agentic Coding" type="button">Agentic Coding</button>
      <button class="tab-btn" data-cat="Agentic CLI" type="button">Agentic CLI</button>
      <button class="tab-btn" data-cat="Competition Math" type="button">Math</button>
      <button class="tab-btn" data-cat="Long Context" type="button">Long Context</button>
      <button class="tab-btn" data-cat="Non-Coding Search" type="button">Search</button>
      <button class="tab-btn" data-cat="Non-Coding Writing" type="button">Writing</button>
    </div>
    <div class="tbl-scroll">
      <table id="ref-tbl">
        <thead><tr><th>Benchmark</th><th>Category</th>{ref_hdr}</tr></thead>
        <tbody>{"".join(ref_rows)}</tbody>
      </table>
    </div>

    <h3>Measured Uncertainty (95% Wilson Confidence Intervals)</h3>
    <p class="note">
      Error bars show <strong>95% Wilson binomial confidence intervals</strong> for our measured runs (highest measured effort per suite).
      Two distinct uncertainty sources drive bar width: (1) <strong>sub-sampling variance</strong> on sliced benchmarks (e.g., <code>LongBench v2</code> stratified <code>n=24/503</code>), and (2) <strong>single-seed <code>pass@1</code> sampling variance</strong> at <code>temp=0.7</code> even on 100% full benchmarks (<code>AIME</code> <code>30/30</code>, <code>Apex 2025</code> <code>12/12</code>), whereas Thinking Machines' stock <code>Inkling 2 Mini</code> diamond reflects multi-rollout full-set averages.
    </p>
    {fig_bench_ci}

    <h3>Live Local Eval &amp; Containerized Agent Runs</h3>
    <p class="note">
      Detailed per-suite run telemetry (token usage, wall time, and proxy blocks). Containerized <code>polytoken</code> runs execute with <code>spice_level=2</code>, subagents disabled, zero inherited host config, and either a <code>--network none</code> UNIX-socket bridge or a two-tier MITM page-excerpt anti-spoiler proxy.
    </p>
    <div class="tbl-scroll">
      <table>
        <thead><tr><th>Suite</th><th>Model</th><th>Arm</th><th class="num">Score</th><th class="num">Out Tok (Mean / Max / Tot)</th><th class="num">Mean Wall</th><th class="num">Proxy Blocks</th></tr></thead>
        <tbody>{"".join(agent_rows)}</tbody>
      </table>
    </div>
  </section>

  <section id="methodology">
    <h2>6. Methodology &amp; Reproducibility</h2>
    <p class="note">
      Every local number in this report is generated from normalized <code>inkspren.bench.v1</code> JSONL logs in <code>benchmarks/results/</code> and compiled statically by <code>benchmarks/report/build_report.py</code>. All GPU workloads execute strictly sequentially on a single GPU to eliminate VRAM contention and clock throttling from concurrent processes.
    </p>
    <div class="tbl-scroll">
      <table>
        <thead><tr><th>Dimension</th><th>Configuration / Protocol</th><th>Caveats &amp; Scope</th></tr></thead>
        <tbody>
          <tr>
            <td><strong>Hardware &amp; Build</strong></td>
            <td>1× AMD Radeon RX 9070 XT (<code>gfx1201</code>, 16 GiB GDDR6, 64 CUs, 640 GB/s), Linux ROCm Nix toolchain, full-LTO release binary (<code>cargo build --release --locked</code>).</td>
            <td>Single consumer GPU; weights (~11.24 GiB for <code>IQ3_XXS</code>) remain 100% resident during standard runs.</td>
          </tr>
          <tr>
            <td><strong>Model Checkpoint</strong></td>
            <td><code>Inkling-2-Mini-UD-IQ3_XXS</code> (Unsloth 3-bit dynamic quant of Thinking Machines' 26.4B / 5.4B active MoE) with paired DFlash2 drafter unless <code>--drafter off</code>.</td>
            <td>Upstream Thinking Machines reference scores use full-precision <code>NVFP4/MXFP8</code>; local <code>IQ3_XXS</code> scores reflect 3-bit quantization tradeoffs.</td>
          </tr>
          <tr>
            <td><strong>Criterion Suites</strong></td>
            <td><code>inkspren-core</code>: 100 samples/bench on CPU host stack. <code>inkspren-gpu</code>: 15 flat samples/arm via <code>run_rocm_criterion.py</code> (one fresh process per arm to prevent ROCclr pool fragmentation).</td>
            <td>Pure decode excludes prompt prefill; continuous 15-sample <code>11.4K</code> prefill exhibits wider thermal CI than single-shot prefill.</td>
          </tr>
          <tr>
            <td><strong>HTTP Serve Matrix</strong></td>
            <td><code>benchmarks/engine/run_rocm_matrix.py</code> drives live <code>inkspren serve</code> over loopback HTTP (1 warmup turn before timed prompts). Reports end-to-end HTTP wall tok/s (including ~145 ms prompt prefill).</td>
            <td><code>KV8 (default)</code> runs dense 8-bit KV and automatically migrates older full-attention pages to sparse <code>WHT2</code> <code>KV4</code> (spilling cold pages to RAM via <code>ColdCache</code>) under VRAM pressure. <code>KV4 sparse</code> forces WHT2 paging from token 0, uses segmented HIP verify graphs across the 9 non-full-attention segments around the 8 pager cuts, and caches hot cold pages in the GPU-resident scan-resistant <code>ColdCache</code> when spilling to system RAM.</td>
          </tr>
          <tr>
            <td><strong>Needle Recall</strong></td>
            <td>Deterministic synthetic telemetry haystacks with unique passkey inserted at 10%, 50%, and 90% depth; greedy decoding (<code>temp=0</code>, <code>max_tokens=1024</code>), exact verbatim substring match.</td>
            <td>Actual tokenizer input counts are reported directly on every measured row; wall time covers full prefill + generation.</td>
          </tr>
          <tr>
            <td><strong>Math &amp; Long-Context Evals</strong></td>
            <td><code>benchmarks/engine/run_eval_suites.py</code> runs resumable pass@1 evals against local <code>inkspren serve</code> (streaming SSE <code>thinking_delta</code> + verbatim loop watchdog, <code>temp=0.7, seed=42</code>, <code>131,072</code> max output tokens on math / <code>32,768</code> on <code>LongBench v2</code>): <code>Apex 2025</code> (12), <code>AIME 2025</code> (30), <code>AIME 2026</code> (30) with balanced-brace <code>\\boxed&#123;...&#125;</code> + closed-form numeric equivalence; <code>LongBench v2</code> stratified across <code>(length, difficulty)</code>.</td>
            <td>Single-seed pass@1 has inherent sampling variance on small math sets (n=12–30). Output token usage (mean, max, total) is reported per suite. Datasets are cached under <code>~/.cache/inkspren-bench/</code> outside git.</td>
          </tr>
          <tr>
            <td><strong>Agent &amp; Tool-Use Harnesses</strong></td>
            <td>Where a benchmark defines a stock harness, we run the <strong>exact official harness</strong> inside Docker via <code>harbor</code> (e.g. <code>mini-swe-agent==2.4.6</code> for <code>DeepSWE v1.1</code>, <code>SWE-bench Pro v2</code>, <code>SWE-bench Verified</code>, and <code>Terminal-Bench v4.0</code>; <code>pi v0.83.0</code> for <code>Terminal-Bench v2.1</code>), pointing directly at local <code>inkspren serve --host 172.17.0.1</code> (<code>--n-concurrent 1</code>). For benchmarks or custom coding/CLI decks without a fixed stock harness, we run containerized <code>polytoken</code> inside a clean Debian Docker image (<code>spice_level=2</code>, subagents disabled, zero inherited host config, <code>500K</code> context / <code>400K</code> compaction) with <code>--network none</code> + UNIX-socket bridge or a two-tier MITM page-excerpt anti-spoiler proxy.</td>
            <td>Stock harnesses maximize 1:1 comparability against upstream Thinking Machines numbers; containerized <code>polytoken</code> covers custom/open-harness tasks while preventing answer/PR leakage. Representative sub-samples carry explicit 95% Wilson CIs before full sweeps.</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>

  <footer>Generated by benchmarks/report/build_report.py · self-contained static HTML · sources: local RX 9070 XT runs, docs/metal-upstream.md, thinkingmachines.ai/news/inkling-2-mini, lucebox.com</footer>
</main>

<script>
(() => {{
  const root = document.documentElement;
  const btn = document.getElementById('theme-toggle');
  const readTheme = () => {{
    try {{ return localStorage.getItem('inkspren-report-theme') || 'light'; }}
    catch (_) {{ return 'light'; }}
  }};
  const writeTheme = t => {{
    try {{ localStorage.setItem('inkspren-report-theme', t); }}
    catch (_) {{}}
  }};
  const apply = t => {{
    root.setAttribute('data-theme', t);
    if (btn) btn.textContent = t === 'light' ? 'dark mode' : 'light mode';
  }};
  apply(readTheme());
  btn?.addEventListener('click', () => {{
    const next = root.getAttribute('data-theme') === 'light' ? 'dark' : 'light';
    writeTheme(next);
    apply(next);
  }});

  document.querySelectorAll('#e2e-tabs .tab-btn').forEach(b => {{
    b.addEventListener('click', () => {{
      document.querySelectorAll('#e2e-tabs .tab-btn').forEach(x => x.classList.remove('active'));
      b.classList.add('active');
      const m = b.dataset.mode;
      document.querySelectorAll('#e2e-tbl tbody tr').forEach(tr => {{
        tr.style.display = (m === 'all' || tr.dataset.mode === m) ? '' : 'none';
      }});
    }});
  }});

  document.querySelectorAll('#ref-tabs .tab-btn').forEach(b => {{
    b.addEventListener('click', () => {{
      document.querySelectorAll('#ref-tabs .tab-btn').forEach(x => x.classList.remove('active'));
      b.classList.add('active');
      const cat = b.dataset.cat;
      document.querySelectorAll('#ref-tbl tbody tr').forEach(tr => {{
        tr.style.display = (cat === 'all' || tr.dataset.cat === cat) ? '' : 'none';
      }});
    }});
  }});

  // Instant custom tooltips for all HTML [title] and SVG [data-tip] elements
  const tip = document.createElement('div');
  tip.className = 'rpt-tip';
  tip.setAttribute('role', 'tooltip');
  document.body.appendChild(tip);

  document.querySelectorAll('[title]').forEach(el => {{
    const t = el.getAttribute('title');
    if (t) {{
      el.setAttribute('data-tip', t);
      el.removeAttribute('title');
    }}
  }});

  let activeTipEl = null;
  const placeTip = (x, y) => {{
    const pad = 12;
    tip.style.left = '0px';
    tip.style.top = '0px';
    const rect = tip.getBoundingClientRect();
    let tx = x + 14;
    let ty = y + 16;
    if (tx + rect.width + pad > window.innerWidth) tx = Math.max(pad, x - rect.width - 14);
    if (ty + rect.height + pad > window.innerHeight) ty = Math.max(pad, y - rect.height - 14);
    tip.style.left = tx + 'px';
    tip.style.top = ty + 'px';
  }};

  document.addEventListener('pointerover', e => {{
    const target = e.target && e.target.closest ? e.target.closest('[data-tip]') : null;
    if (!target) return;
    activeTipEl = target;
    tip.textContent = target.getAttribute('data-tip') || '';
    tip.style.display = 'block';
    placeTip(e.clientX, e.clientY);
  }});
  document.addEventListener('pointermove', e => {{
    if (!activeTipEl) return;
    const target = e.target && e.target.closest ? e.target.closest('[data-tip]') : null;
    if (!target) {{
      activeTipEl = null;
      tip.style.display = 'none';
      return;
    }}
    if (target !== activeTipEl) {{
      activeTipEl = target;
      tip.textContent = target.getAttribute('data-tip') || '';
    }}
    placeTip(e.clientX, e.clientY);
  }});
  document.addEventListener('pointerout', e => {{
    if (!activeTipEl) return;
    const rel = e.relatedTarget && e.relatedTarget.closest ? e.relatedTarget.closest('[data-tip]') : null;
    if (!rel) {{
      activeTipEl = null;
      tip.style.display = 'none';
    }}
  }});
  window.addEventListener('scroll', () => {{
    if (activeTipEl) {{
      activeTipEl = null;
      tip.style.display = 'none';
    }}
  }}, {{ passive: true }});
}})();
</script>
</body>
</html>
"""


def main() -> int:
    rows = read_all_results(RESULTS_DIR)
    data = build_data(rows)
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(render_html(data), encoding="utf-8")
    print(f"built report ({len(rows)} records) -> {REPORT_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
