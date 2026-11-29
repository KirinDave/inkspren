# Floating Pagoda Benchmark — Baseline Run (`Dense FP16`)

Benchmark archive of Inkling 2 Mini's baseline Three.js floating pagoda generation for future comparison against `Kv256k-Sparse` runs.

## Run Metadata

| Field | Value |
|---|---|
| **Benchmark ID** | `pagoda_baseline_dense` |
| **Model / Engine Mode** | `Dense FP16 Engine (ctx 32K) + Native Inkling 2 Tool Calls + .shadow-ikv (WHT-K3V2)` |
| **Source Workspace** | `/Users/eris/Documents/Programming/temp` |
| **Run Date & Window (UTC)** | `2026-11-27`, `09:00:52Z` – `09:04:02Z` (from `.shadow-ikv/manifest.tsv` mtimes) |
| **Archived At (UTC)** | `2026-11-27T09:06:23Z` |
| **Static Syntax Verification** | `node --check` (`Node.js v26.13.1`) — **PASS** (`pagoda.js`, `main.js`) |
| **Transcript Persistence** | Unavailable (run preceded automatic TUI transcript persistence; see [`transcript.md`](./transcript.md)) |

---

## File Inventory

### Archived Source Files (`benchmarks/pagoda_baseline_dense/src/`)

| File | Bytes | Lines | Role |
|---|---:|---:|---|
| `index.html` | 639 | 26 | HTML shell, importmap pointing to `./vendor/`, UI overlay, module entrypoint |
| `style.css` | 661 | 13 | Full-viewport canvas layout, `#ui` typography overlay, `#vignette` radial gradient |
| `pagoda.js` | 3,947 | 84 | Procedural Three.js pagoda & floating island builder (`export function buildPagoda()`) |
| `main.js` | 8,318 | 210 | WebGLRenderer, lighting, sky shader, stars, clouds, particles, `OrbitControls`, day/night loop |
| `shadow_manifest.tsv` | 487 | 6 | Verbatim copy of `.shadow-ikv/manifest.tsv` |
| **Source Total (excl. manifest)** | **13,565** | **333** | 4 application files |

### Excluded `vendor/` Inventory (Not Copied)

Recorded from `/Users/eris/Documents/Programming/temp/vendor/` (excluded from archive to avoid storing ~1.3 MB of vendored library code):

| File | Bytes | Lines | Notes |
|---|---:|---:|---|
| `vendor/three.module.js` | 1,272,972 | 53,044 | Three.js `r160` ES module (`const REVISION = '160'`) |
| `vendor/OrbitControls.js` | 29,868 | 1,417 | Three.js `r160` `OrbitControls`; imports bare specifier `'three'` |
| **Vendor Total** | **1,302,840** | **54,461** | ~1.24 MiB |

### `.shadow-ikv/` Manifest Summary (`.ikv` Blobs Not Copied)

Verbatim telemetry from `src/shadow_manifest.tsv` (4 `.ikv` binary blobs totaling ~113.23 MiB were intentionally excluded from this archive):

| `rel_path` | File Size (B) | `mtime` (UTC) | `ikv_filename` | `tokens` | `disk_bytes` | `status` |
|---|---:|---|---|---:|---:|---|
| `index.html` | 639 | `2026-11-27T09:04:02Z` | `9ae1d7ff4c43aaad.ikv` | 307 | 15,716,352 | `stale` |
| `main.js` | 8,318 | `2026-11-27T09:02:03Z` | `cf85336940ea498c.ikv` | 3,436 | 48,640,000 | `fresh` |
| `pagoda.js` | 3,947 | `2026-11-27T09:00:52Z` | `395e87c108235f08.ikv` | 1,695 | 39,092,224 | `fresh` |
| `style.css` | 661 | `2026-11-27T09:02:11Z` | `cecc49bf0236f89e.ikv` | 287 | 15,282,176 | `fresh` |
| `vendor/OrbitControls.js` | 29,868 | `2026-11-27T09:03:54Z` | *(none)* | 0 | 0 | `queued` |
| **Totals** | **43,433** | — | **4 `.ikv` files** | **5,725** | **118,730,752** (~113.23 MiB) | 3 fresh, 1 stale, 1 queued |

> Note: `index.html` is marked `stale` (`fnv1a_hash` `0x3e8690d72612d79a` vs cached `9ae1d7ff4c43aaad.ikv`) because it was updated at `09:04:02Z`—8 seconds after `vendor/OrbitControls.js` was written—to wire up the local `./vendor/` importmap.

---

## Objective Technical Audit

### 1. Static Syntax & Module Verification
- `node --check src/pagoda.js` → **PASS** (exit code `0`, Node `v26.13.1`).
- `node --check src/main.js` → **PASS** (exit code `0`, Node `v26.13.1`).
- All imports resolve cleanly against the importmap and local files (`three`, `three/addons/controls/OrbitControls.js`, `./pagoda.js`).

### 2. HTML/CSS Wiring (`index.html`, `style.css`)
- **Pass — Clean wiring:** `index.html` links `style.css`, defines `<script type="importmap">` *before* `<script type="module" src="main.js">`, and maps both `"three"` → `./vendor/three.module.js` and `"three/addons/controls/OrbitControls.js"` → `./vendor/OrbitControls.js`.
- **Pass — Vendored dependency compatibility:** `vendor/OrbitControls.js` imports symbols from `'three'`, which resolves cleanly via the same importmap without CDN access (must be served over HTTP rather than `file://` due to browser ESM CORS rules).
- **Pass — Overlay interaction:** `#ui` (`z-index: 2`) and `#vignette` (`z-index: 1`) both set `pointer-events: none`, allowing drag/scroll input to reach `#scene` (`<canvas>`).

### 3. Procedural Pagoda Geometry (`pagoda.js`)
- **What is implemented:**
  - Single clean named export `buildPagoda()` returning `{ group, matWindow, lanternMat }`.
  - Floating island: flat-shaded inverted 7-sided cone rock (`r = 3.2, h = 4.5`), octagonal stone collar (`r = 2.7..3.0`), circular grass cap (`r = 2.75`).
  - 4 tapering octagonal tiers (`scale = 1 - i * 0.18`), 16 emissive windows (4 per tier), 4 octagonal roof cones, 4 circular gold `TorusGeometry` trim rings, gold conical spire + spherical finial orb, 6 red-orange emissive lantern spheroids around the perimeter, and 3 simple cone-on-cylinder trees on the grass cap.
- **Architectural & geometric defects spotted:**
  1. **Tiers stack on top of roof cone apexes (floating gap between tiers):** Each tier's roof (`ConeGeometry`, height `0.85`, centered at `y + bodyH + 0.42`) terminates in a pinpoint apex at `y + bodyH + 0.845`, and the loop increments `y += bodyH + 0.85`. Consequently, tiers 1–3 rest their flat octagonal bases `0.005` units *above* the sharp tip of the lower roof cone instead of embedding into the roof body.
  2. **No curved / upturned pagoda eaves:** Roofs are simple straight-sided 8-segment cones rather than swept/concave curved pagoda roofs (`LatheGeometry` or displaced vertices), and lack corner ridges or eaves brackets.
  3. **Detached floating lanterns:** The 6 lanterns sit at radius `2.9, y = 0.9`—outside the grass cap (`r = 2.75`) and far below the tier-0 roof (`r = 2.15, y = 2.27`)—with no poles, eaves hooks, or cords supporting them.
  4. **Window placement sits on octagon corners and does not scale per tier:** `CylinderGeometry(..., 8)` places vertices at multiples of `π/4` and flat faces at `π/8 + k·π/4`. Windows are placed at `π/4 + w·π/2` (directly on the 4 diagonal corners rather than centered on flat faces), and `BoxGeometry(0.34, 0.55, 0.08)` is unscaled across tiers, making upper-tier windows disproportionately wide.
  5. **Circular trim ring vs. octagonal roof mismatch:** `TorusGeometry(1.95 * scale, 0.06, 8, 24)` has an outer radius (`2.01 * scale`) slightly exceeding the 8-sided roof's flat-edge apothem (`2.15 * cos(π/8) ≈ 1.986 * scale`), causing the circular ring to clip outside flat roof edges while receding inside roof corners.
  6. **Minor shadow/dead-code items:** `roof` sets `castShadow = true` without `receiveShadow = true`; `trim`, `orb`, `trunk`, and `lantern` omit shadow flags; `const tierData = []` (lines 25, 50) is populated and never used.

### 4. Scene, Lighting, Controls & Day/Night Cycle (`main.js`)
- **What is implemented:**
  - **Renderer:** `WebGLRenderer` with `antialias: true`, DPR capped at `2`, `PCFSoftShadowMap`, `ACESFilmicToneMapping` (`exposure = 1.1`), resize handler.
  - **Lighting:** Shadow-casting directional `sun` (`2048×2048` shadow map), `HemisphereLight`, directional `moon`, and `AmbientLight`.
  - **Atmosphere & animation:** Custom GLSL gradient sky dome (`r = 120`), 900-star `Points` hemisphere (`r = 110`), `sunDisc` / `moonDisc` meshes, 7 procedural icosahedron cloud groups drifting around the island, 120 rising/swaying firefly particles, sinusoidal floating bob + gentle yaw on the pagoda, and a continuous 60-second day/night cycle modulating lights, 3-stop sky gradient (day/dusk/night), fog color, star/cloud opacity, and window/lantern emissives.
  - **Controls:** Damped `OrbitControls` targeting `(0, 3, 0)` with distance `[5, 30]` and `maxPolarAngle = 0.55π`. **No WASD/fly freecam** or time-of-day HUD controls are implemented.
- **Visual & runtime defects spotted:**
  1. **Fog completely washes out stars, sun disc, and moon disc (major visual bug):** `scene.fog = new THREE.Fog(..., 30, 90)` applies by default (`fog: true`) to `PointsMaterial` and `MeshBasicMaterial`. However, `starGeo` sits at `r = 110` and `sunDisc`/`moonDisc` sit at `r ≈ 113.85`—all beyond `fog.far = 90` from the camera (`r ≈ 14`, max zoom `30`). As a result, Three.js blends the stars, sun disc, and moon disc **100% into `scene.fog.color`**, rendering the stars nearly invisible against the night sky and turning the sun/moon into flat fog-colored discs. Setting `fog: false` on `starMat`, `sunDisc.material`, and `moonDisc.material` would fix this immediately.
  2. **No real lantern/window illumination or bloom:** Window and lantern materials animate `emissiveIntensity` above `2.0` at night, but there are no `PointLight`s to cast warm local bounce light onto the pagoda walls/trees and no bloom post-processing pass, so nighttime glow is confined strictly to the emissive surfaces themselves.
  3. **Shadow frustum tightly clips the pagoda top & omits bias/moon shadows:** Pagoda reaches `y ≈ 12.2` during bobbing while `sun.target` stays at `(0, 0, 0)` with `sun.shadow.camera.top = 12` and default `bias = 0`; low-angle shadows can clip near the spire and show mild acne on flat-shaded rock. `moon` does not cast shadows (`castShadow` unset).
  4. **Day/night phase comment vs. initial time mismatch:** Line 141 documents `phase = 0` as noon and `0.5` as midnight, whereas `Math.sin(phase * 2π)` starts at sunrise (`0`), peaks at noon (`0.25`), reaches sunset (`0.5`), and midnight (`0.75`).
  5. **Minor runtime polish:**
     - `clock.getDelta()` is unclamped, causing a noticeable jump in cloud/particle positions after tab-switching.
     - `cloudMat.opacity = 0.35 + 0.5 * dayness;` is reassigned redundantly inside the 7-cloud `for` loop (line 189).
     - `function lerpColor(a, b, t, out)` (line 131) is unused dead code.

---

## Baseline Scorecard Summary (for Sparse Comparison)

| Dimension | Baseline Assessment |
|---|---|
| **Runs out-of-the-box (ESM + local vendor)** | Yes (over HTTP); `node --check` passes cleanly |
| **Architectural fidelity (`pagoda.js`)** | Low–Medium — recognizable silhouette & floating rock, but straight cones (no curved eaves), tiers stacked on cone tips, floating lanterns, corner-mounted unscaled windows |
| **Lighting & atmosphere (`main.js`)** | Medium — solid ACES/shadow/sky-shader/day-night scaffold, undermined by `fog: true` washing out stars/sun/moon and lack of local lantern lights |
| **Controls** | Orbit-only (`OrbitControls`); no freecam / keyboard flight or cycle controls |
| **Code footprint** | 333 lines / 13.6 KB across 4 files; 5,725 `.shadow-ikv` tokens compiled |
