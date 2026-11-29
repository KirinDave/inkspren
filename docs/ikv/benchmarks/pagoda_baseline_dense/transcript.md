# Session Transcript — `pagoda_baseline_dense`

> **Notice:** This baseline run occurred **before automatic TUI transcript persistence** was added to Inkling. No machine-recorded `.jsonl` / `.md` transcript file exists for this session.

## Observed Session Timeline

Reconstructed from the live session observations and `.shadow-ikv/manifest.tsv` modification timestamps (`2026-11-27`, UTC):

1. **Engine & Tooling Setup:** Started in `Dense FP16 Engine (ctx 32K)` mode after switching to **Native Inkling 2 Tool Calls** with `.shadow-ikv (WHT-K3V2)` enabled in `/Users/eris/Documents/Programming/temp`.
2. **Instant Shadow-IKV Mount:** Three pre-compiled `.shadow-ikv` files (`pagoda.js`, `main.js`, `style.css`) were instant-mounted across turns (totaling `5,418` fresh tokens across ~`103.0 MB` of `.ikv` state, plus `307` tokens for the prior `index.html`).
3. **File Generation & Completion Timeline (from `manifest.tsv` mtimes):**
   - `09:00:52Z` — `pagoda.js` completed (`3,947 B`, `84` lines; compiled to `395e87c108235f08.ikv`, `1,695` tokens, `fresh`).
   - `09:02:03Z` — `main.js` completed (`8,318 B`, `210` lines; compiled to `cf85336940ea498c.ikv`, `3,436` tokens, `fresh`).
   - `09:02:11Z` — `style.css` completed (`661 B`, `13` lines; compiled to `cecc49bf0236f89e.ikv`, `287` tokens, `fresh`).
   - `09:03:54Z` — Local `vendor/` setup completed (`vendor/three.module.js` `1,272,972 B` + `vendor/OrbitControls.js` `29,868 B`, `queued` in manifest).
   - `09:04:02Z` — `index.html` updated (`639 B`, `26` lines) to wire the local `./vendor/` importmap (`status = stale` relative to prior `9ae1d7ff4c43aaad.ikv`).

---

## Optional Terminal Scrollback (Paste Below)

<!-- If you saved terminal scrollback from this baseline run, paste it below this line. -->
