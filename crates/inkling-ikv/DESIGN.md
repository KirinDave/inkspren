# Shadow `.ikv` Preprocessor & Opaque Harness Serving System

**Target:** Local Apple Silicon coding/agentic inference (`inkling-engine`, Inkling 2 Mini `inkling2_loop`)  
**Goal:** Harvest agentic downtime (compiles, test runs, tool waits, user think time) to pre-pack dirty workspace files into `.ikv` KV cartridges and **opaquely** mount them behind standard LLM APIs—turning multi-second file reads into sub-50 ms KV mounts with zero duplicate model RAM and zero stale-context risk.

---

## 0. Grounded Performance Baseline (Apple M5 Pro, 48 GiB Unified RAM)

Every budget and latency claim in this design is anchored to measured `inkling-engine` benchmarks on **Apple M5 Pro 48 GiB** (`~290 GB/s` unified DRAM, `~7.5–9 GB/s` `F_NOCACHE` NVMe) running **Inkling 2 Mini** (`inkling2_loop`: 26.4B total / 3.4B active MoE, `16.3 GiB` `Q4_K_M`, **Zero RoPE**, 24 physical → 48 looped layer executions: **40 SWA-1024 + 8 Full-attention slots**, 48 width-4 causal conv states):

| Subsystem / Probe | Measured Metric | System Implication |
|---|---:|---|
| Model weights (`Q4_K_M` GGUF) | `16.3 GiB` (`mmap`) | Shared **1×** across serving, background packing, and agent swarms |
| Baseline prefill (M5 neural accel.) | `~2,000–2,200 tok/s` | `~2.0 s` / 4K file; `~120–130 s` / 256K repo (the bottleneck we eliminate) |
| Prefill activation scratch | `~0.4 MiB/tok` | `256`-tok background chunk needs only `~102 MiB` scratch (`~115–130 ms`) |
| Full KV (`WHT-K3V2`, 8 Full slots) | `~5.3 KiB/tok` (`6.1×` vs FP16) | `~21 MiB` / 4K file; `~1.34 GiB` / 256K repo (`mean KL 0.032`) |
| Active Sparse Tier (`WHT-2bit` sketch + top-5% `WHT-3b`) | `112 MiB` @ 256K | `mean KL 0.038`, `22/24` argmax; cold pages stream via `F_NOCACHE` NVMe |
| SWA outer-ring (`WHT-K2V2`, 40 slots, `EXT=1024`) | `~36 MiB` total (`KL 0.008`) | Needed **only** for the trailing `<= 1,024` tokens of the final file |
| Causal conv seam (`48 × 6656 × 3` FP16) | `1.83 MiB` | Cheap per-file end state & per-chunk incremental checkpoint |
| `kv-share-probe` `0%` diff (pure Master reuse) | `mean KL 0.0081`, `95/96` argmax | Tested across 5 diverging agent prefixes (up to 588-tok shift); Zero RoPE = zero re-rotation |
| `kv-share-probe` `2%–5%` `blk.5` diff + Hybrid KVCOMM | `mean KL 0.0049–0.0061`, `96/96` argmax | `~5.9×` selective-recompute speedup; `1.19–1.28×` faster fused GPU attention (`k_attn_master_diff_b`) |

> **Why Zero-RoPE + 5:1 SWA/Full makes Inkling uniquely suited for Shadow `.ikv`:**
> 1. **Zero RoPE** (`r·B[d]` relative bias applied dynamically at attention time for `d < 1024`, zero for `d >= 1024`): stored `(K, V)` pages are **position-invariant**. Any file or line slice mounts at arbitrary prompt offsets without RoPE de-/re-rotation.
> 2. **Multi-file SWA collapse**: In a 50-file read `[f1..f50]`, only the final `<= 1,024` tokens enter the 40 SWA rings. Files `f1..f49` mount **only their 8 Full-attention slots (`~5.3 KiB/tok`)**—zero SWA I/O or RAM.
> 3. **Natural early check layer**: Layers `0..4` are strictly SWA-1024; `blk.5` (slot 5) is the first Full-attention layer, making it an exact early filter for prefix-induced KV divergence (`6/48 = 12.5%` layers + `5% × 42/48 = 4.4%` selective recompute → `1 / 0.169 ≈ 5.9×` speedup).

### End-to-End Read Latency Budget

| Read Scenario | Cold Prefill | Shadow `.ikv` Fast-Mount (`0%` diff) | Shadow `.ikv` Verified-Mount (`2–5%` `blk.5` diff) |
|---|---:|---:|---:|
| Single 4K-token file | `~1,850–2,000 ms` | **`~35–55 ms`** (`3 ms` NVMe + `35 ms` 16-tok seam) | `~340 ms` (`~5.9×` vs cold) |
| 16K-token module (4 files) | `~7.5–8.0 s` | **`~55–85 ms`** (Full-only `f1..f3` + SWA tail `f4`) | `~1.3 s` |
| 256K-token repo (50 files) | `~120–130 s` | **`~100–260 ms`** (`112 MiB` sparse active + seam) | `~20 s` (or selective on focal files only: `< 1 s`) |

---

## 1. Architecture Overview ("Shadow KV-LSP")

The system behaves like a **Language Server (LSP) for KV state**, hosted **inside the same process** as the local `inkling` inference server so foreground turns, background packing, and multi-agent reads share **one `16.3 GiB` mmapped model** and one `MemGuard` allocator.

```mermaid
flowchart LR
    subgraph ClientSide["Coding / Agentic Harness (Unmodified or Hooked)"]
        H1["Tier A: Closed Harness (OpenAI API)"]
        H2["Tier B: Hooked Harness (+ Hints / Idle Signals)"]
        FS["Workspace Files (git repo)"]
    end

    subgraph Server["Single inkling serve-ikv Process (1x 16.3 GiB Weights)"]
        subgraph Serving["3. Opaque Serving Layer"]
            PX["OpenAI /v1/chat/completions Proxy"]
            RM["Tier A Rabin Matcher + Normalizer (sub-1 ms)"]
            API["Tier B /v1/ikv/idle_hint + Hash Handles"]
        end

        subgraph Scheduler["1. Watcher & Idle Scheduler"]
            FSE["macOS FSEvents + Debounce (500 ms)"]
            PQ["Dirty / Hot Priority Queue"]
            PK["Micro-Batch Packer (256-tok, max 130 ms Yield)"]
        end

        subgraph Store["2. Shadow Store (.ikv-shadow, F_NOCACHE)"]
            IDX["In-RAM Content-Hash + Anchor Index"]
            DISK["LRU .ikv Cartridges (20 GiB Cap)"]
        end

        GPU["Shared Inkling Metal Engine + Paged Master Pool + MemGuard"]
    end

    FS -->|"file edits"| FSE
    H1 -->|"raw text JSON"| PX
    H2 -->|"hints + idle_hint"| API
    API --> PX
    API -->|"compile/test window"| PQ
    FSE --> PQ
    PQ --> PK
    PK -->|"yields on FOREGROUND_PENDING"| GPU
    PK -->|"atomic write (F_NOCACHE)"| DISK
    PK --> IDX
    PX --> RM
    RM <-->|"hash / anchor lookup"| IDX
    PX -->|"mount spans + seam"| GPU
    DISK <-->|"F_NOCACHE zero-copy pread"| GPU
```

### Component 1: Workspace Watcher & Idle Scheduler

- **Dual Signal Ingestion:**
  - **Filesystem (`FSEvents`)**: Watches the workspace root via macOS CoreServices FFI (respecting `.gitignore`, skipping binaries, `target/`, `node_modules/`, files `< 256` tokens or `> 2 MiB`). Detects `.git/index.lock` to batch branch switches/rebases instead of packing mid-checkout.
  - **Harness & HTTP Idle Signals**:
    - Explicit `POST /v1/ikv/idle_hint` when a harness starts a blocking tool (`cargo build`, `pytest`, `npm test`, `git diff`) or enters user wait.
    - Implicit idle detector: automatically wakes `400 ms` after any `/v1/chat/completions` stream finishes if no new request arrives.
- **Debounce & Priority Heap:**
  - Normal editor saves debounce `500 ms` trailing. Explicit `tool_start` signals flush debounce immediately for files modified in the last turn.
  - Packing priority order:
    1. **Agent-mutated / recently read files** (highest hit probability after compile/test completes).
    2. **1-hop import/include neighbors** of hot files (lightweight regex scan of `use` / `import` / `#include`).
    3. **Recently edited workspace files** (`mtime` recency, `512–32K` token sweet spot).
    4. **Cold repo backfill** (strictly throttled on battery / elevated `NSProcessInfo.thermalState`).
- **Deterministic `< 150 ms` GPU Preemption:**
  - Metal cannot reliably preempt an in-flight 4K-token prefill command buffer (`~2 s`). Instead, background packing executes in **`256`-token micro-batches** (scaling to `512` tokens only when idle `> 5 s` with an explicit `expected_ms > 3000` compile hint).
  - At `~2,000–2,200 tok/s`, one `256`-token micro-batch completes in **`115–130 ms`** and requires only `~102 MiB` of activation scratch.
  - The HTTP accept/parse thread sets an atomic `FOREGROUND_PENDING` flag the instant any foreground request hits `/v1/chat/completions`.
  - At the current micro-batch boundary (`<= 130 ms` worst case, `~60 ms` median), the packer pauses, retains its `~38 MiB` in-progress state (`1.83 MiB` conv + `<= 36 MiB` SWA ring) in a dedicated suspended slot, yields the Metal queue to the foreground request, and resumes from the exact token offset once foreground decode finishes.

### Component 2: Content-Addressed Shadow Store (`.ikv-shadow`)

- **Out-of-Tree Storage:** Lives outside the git repo (default `~/Library/Caches/inkling/ikv-shadow/`), preventing `git status` noise and recursive `FSEvents` loops.
- **Composite Content Key:**
  ```text
  ikv_key = BLAKE3(model_gguf_id || adapter_id || content_hash || framing_version || kv_codec_ver)
  ```
  - `model_gguf_id`: BLAKE3 of GGUF header + tensor metadata (`< 1 ms` at boot).
  - `adapter_id`: all-zeros for base model, or BLAKE3 of `.ilora`/`.imsa` weights + blend/strength config.
  - `content_hash`: BLAKE3-256 of the exact UTF-8 byte sequence being cached.
  - `framing_version`: canonical wrapper profile (e.g., `raw-utf8:v1`, `lineno-colon:v1`, `lineno-arrow:v1`).
  - `kv_codec_ver`: `wht-k3v2-blk32-swa-k2v2-v1`.
- **On-Disk `.ikv` Cartridge Layout (4 KiB aligned for `F_NOCACHE` `pread`):**

| Region | Granularity | Size Formula | Purpose |
|---|---|---:|---|
| **Header + Maps** | Fixed `4 KiB` + line map | `~4–16 KiB` | Magic `IKV1`, composite key, token count `N`, **line→`KV_BLK` offset map**, Rabin anchor hashes, chunk table |
| **WHT-2bit Sketches** | Per `32`-tok `KV_BLK` (`8` Full slots) | `~0.35 KiB/tok` | Loaded sequentially into `112 MiB` active RAM tier for sparse top-5% retrieval |
| **Full KV Pages** | `WHT-K3V2`, `32`-tok `KV_BLK` (`8` slots) | `~5.3 KiB/tok` | Cold-backed on NVMe (`F_NOCACHE`); streamed on demand or mounted wholesale |
| **SWA Tail Ring** | `WHT-K2V2`, `40` slots, `min(N, 1024)` | `<= 36 MiB` | Mounted **only** if this file sits within the final `1,024` tokens of the prompt |
| **Conv Seam State** | `48 × 6656 × 3` FP16 | `1.83 MiB` | Exact causal short-conv state at file end |

- **Chunk-Level Incremental Re-Packing for Large Files:**
  - Files `>= 4,096` tokens are packed in **`2,048`-token (64-page) causal chunks** with a `1.83 MiB` conv checkpoint every `4,096` tokens (`< 0.45 KiB/tok` disk overhead).
  - Because causal attention is strictly left-to-right, editing line `8,500` of a `10,000`-line (`~80K`-token) file leaves chunks `0..31` (`tokens 0..65,536`) **bit-identical**.
  - **Two resume modes:**
    1. *Actively edited large files*: keep an ephemeral `WHT-K2V2` SWA checkpoint (`36 MiB`) at the last dirty super-chunk boundary in the shadow cache (auto-evicted after 5 min idle) → zero-warmup resume, re-packing only the trailing `~12K` tokens (`~5.5 s` vs `~38 s` full = **`~7×` faster**).
    2. *Cold large files*: zero SWA checkpoint stored on disk; mount chunks `0..k-1` Full KV, seed the `1.83 MiB` conv checkpoint at `chunk_start - 1024`, run a `1,024`-token SWA warmup (`~0.48 s`), and re-pack only the dirty suffix.
- **LRU Budget & Zero-Cache I/O:**
  - Default cap `--shadow-disk-gb 20` stores **`~3.8 million` tokens** of `WHT-K3V2` files (~15 full 256K repos or ~950 4K-token files).
  - Atomic writes (`write temp → fdatasync optional → rename`) ensure readers never observe torn cartridges.
  - Every `.ikv` descriptor enables `fcntl(fd, F_NOCACHE, 1)` so macOS unified page cache cannot silently balloon RAM.

### Component 3: Opaque Serving Layer (Adapting ANY Harness)

#### Tier A — Zero-Modification Proxy (100% Opaque to Closed / Existing Harnesses)
Any harness supporting OpenAI `/v1/chat/completions` (Aider, Cline, OpenCode, Continue, Cursor custom endpoint, custom scripts) points `OPENAI_BASE_URL=http://127.0.0.1:8765/v1` with **zero client code changes**:

1. **Sub-Millisecond Rabin / Gear Content-Defined Chunking (`< 1 ms` CPU):**
   - Each packed `.ikv` registers 4 deterministic `256`-byte content-defined anchor hashes (Gear rolling hash) in an in-RAM table (`~64 B` per anchor → `< 4 MiB` for 15K files).
   - On an incoming request, the proxy scans `role: "tool"` and `role: "user"` strings `>= 1 KiB` at `~3 GB/s` CPU (`< 0.05 ms` for a 64 KiB file; `< 0.5 ms` for a 1 MiB multi-file prompt).
2. **Wrapper & Line-Number Normalization:**
   - OpenAI JSON decoding already removes JSON escaping (`\n`, `\"`) before matching.
   - A streaming normalizer strips common tool wrappers (`<file ...>`, markdown fences) and detects deterministic line-number prefixes (`^\s*\d+[:|\t→] ?`) during anchor scanning—both to match exact slices and to **auto-learn the harness's `framing_version`** (Section 2).
3. **Exact Byte Verification & Silent Substitution:**
   - Candidate anchor hits are verified byte-for-byte via BLAKE3 against the indexed content (or exact line-slice hashes) before substitution.
   - The prompt is segmented into `[RawText, IkvMount(key, page_range), RawText, ...]`. Raw segments prefill normally; `.ikv` segments mount straight into the paged Metal KV pool + `16`-token seam refresh. The client receives normal SSE deltas and simply sees `~40–55 ms` TTFT.

#### Tier B — Lightweight Harness Adapter Hook (~10-Line Plugin)
For open or custom harnesses, a 10-line tool wrapper unlocks **zero-scan mounts** and **compile-time GPU harvesting**:

```http
POST /v1/ikv/idle_hint HTTP/1.1
Content-Type: application/json

{
  "event": "tool_start",
  "tool": "run_command",
  "cmd": "cargo test --release",
  "expected_ms": 9000,
  "hot_files": ["src/engine.rs", "src/kv_share.rs"]
}
```

And on subsequent chat turns, the tool wrapper either attaches an HTTP hint header (`X-Inkling-Ikv-Hints: blake3=<hex>;path=src/engine.rs;lines=1-900;fmt=lineno-colon`) alongside normal text, or emits a compact handle (`ikv://blake3/<hex>?lines=1-900&fmt=raw-utf8`) to skip serializing megabytes of raw file text over HTTP altogether.

---

## 2. Exact Serving Pipeline & Correctness Guarantees

```mermaid
sequenceDiagram
    participant H as Agent Harness
    participant P as Opaque Proxy
    participant W as Idle Packer
    participant S as Shadow Store
    participant E as Inkling Metal Engine

    H->>P: POST /v1/ikv/idle_hint (cargo test, hot=src/engine.rs)
    P->>W: Flush debounce and prioritize src/engine.rs
    loop 256-tok micro-batches (~120 ms each)
        W->>E: Pack chunk (WHT-K3V2 + WHT-2bit + SWA tail)
        W->>S: Atomic write .ikv (F_NOCACHE)
    end
    H->>P: POST /v1/chat/completions (read_file src/engine.rs)
    P->>W: Set FOREGROUND_PENDING (yield max 130 ms)
    P->>S: Rabin / BLAKE3 lookup (model, adapter, hash, framing)
    alt Exact Cache Hit
        S-->>E: F_NOCACHE pread Full pages/sketches + SWA tail if last
        P->>E: Prefill framing + 16-tok seam + user query (~35 ms)
        opt Verified-Mount or Divergent Prefix
            E->>E: blk.5 check-layer diff (2-5%) + KVCOMM offset
        end
    else Cache Miss or Hash Mismatch
        P->>E: Standard neural-accel prefill (~2,200 tok/s)
        E-->>S: Async Tee-to-Shadow quantize and write .ikv
    end
    E-->>H: Stream SSE tokens (TTFT ~40-55 ms on hit)
```

### Step-by-Step Lifecycle of `read_file("src/engine.rs")`

1. **Exact Cache Hit (`blake3` + `(model_id, adapter_id, framing_version)` match):**
   - Raise `FOREGROUND_PENDING`; await packer micro-batch yield (`0–130 ms`).
   - Mount `WHT-K3V2` Full pages (or `WHT-2bit` sketches into `112 MiB` active RAM pool backed by `F_NOCACHE` cold `.ikv` pages).
   - **Multi-file SWA rule:** If `src/engine.rs` is followed by `>= 1,024` tokens of other files/messages, **skip its SWA tail and conv state entirely**; mount SWA (`<= 36 MiB`) + conv (`1.83 MiB`) **only** for the trailing `<= 1,024` tokens of the final mounted span.
   - Prefill opening/closing framing + `16`-token overlap seam + user query (`~25–45 ms`).
   - Apply optional `blk.5` TokenDance selective diff (`2%–5%` tokens) + KVCOMM anchor-pool offsets when in Verified-Mount mode.
2. **Cache Miss (Unpacked / Newly Generated File):**
   - Fall back silently to standard M5 neural-accelerator prefill (`~2,000–2,200 tok/s`).
   - **Tee-to-Shadow:** While exact FP16 K/V already resides in GPU scratch during prefill, run a lightweight fused `WHT-K3V2` + `WHT-2bit` quantize pass (`< 5%` overhead) and stream it asynchronously to `.ikv-shadow`. The next turn—or any peer subagent reading the same file—gets an immediate hit with zero redundant compute.
3. **Partial Line Slice (`read_file("src/engine.rs", start=400, end=750)`):**
   - Lookup lines `400..750` in the `.ikv` header's **line→`KV_BLK` table** (`[p_start .. p_end]`).
   - If slice `< 256` tokens, skip mount and prefill directly (`< 120 ms`, avoids mount overhead).
   - Otherwise, mount interior pages `[p_start+1 .. p_end-1]` directly (valid without recompute thanks to **Zero RoPE**!), and prefill only the partial leading/trailing boundary pages (`<= 31` tokens each) plus framing.
4. **Edited-While-Reading Staleness Guarantee (Zero Stale KV Ever):**
   - **Invariant:** The serving layer **never** keys a mount by `(filepath, mtime)`.
   - In **Tier A**, the lookup hash is computed over the **exact bytes inside the HTTP request payload**. If the file changed on disk 5 ms after the harness read it, the request payload still matches the pre-edit snapshot (if cached) or misses and prefills the exact bytes the harness sent. Stale KV is **impossible by construction**.
   - In **Tier B** (`ikv://blake3/<hex>` handles omitting raw text), the harness hashes the bytes it actually read; if the shadow store lacks `<hex>`, the server returns `409 IKV_MISS` (triggering a transparent raw-text retry), never substituting a different file version.

### Solving the Framing Problem (Tool Envelopes & Line Numbers)

Naive KV pre-compilation breaks when harnesses wrap raw files in XML/JSON envelopes or prepend per-line numbers (`123: fn foo()`), because line prefixes alter BPE tokenization across every line. We enforce **strict token-equivalence** via two rules:

1. **Auto-Learned `framing_version` (Never Silently Alter Visible Tokens):**
   - Outer JSON transport escaping is stripped automatically when parsing `/v1/chat/completions`, leaving the true model-visible `message.content`.
   - On the first 1–2 `read_file` turns from a harness, Tier A detects whether `message.content` contains raw text (`raw-utf8:v1`) or deterministic line-number prefixes (`lineno-colon:v1` `"123: "`, `lineno-pipe:v1` `"123|"`, `lineno-arrow:v1` `"  123→"`).
   - That detected `framing_version` is registered as the active workspace packing profile so the Shadow Daemon pre-packs `.ikv` cartridges in the **exact tokenization** the harness sends. A `raw-utf8:v1` `.ikv` is **never** substituted for a `lineno-colon:v1` prompt (preserving 100% exact line-number citations!).
2. **Envelope Seam Isolation:**
   - Dynamic outer wrappers (`<tool_result id="call_9f2" path="src/engine.rs">\n` ... `\n</tool_result>`) are **excluded** from the cached `.ikv` body and prefilled live before/after the mount.
   - A `16`-token seam refresh bridges the width-4 causal convolutions and local `EXT=1024` SWA window; across the 8 Full slots, Zero-RoPE + `blk.5` TokenDance + KVCOMM absorbs arbitrary prefix shifts (`588+` tokens verified at `KL 0.0049–0.0061`, `96/96` argmax) without per-envelope recompilation.

### Multi-Agent Swarms (64+ Agents, Zero Duplicate Repo RAM)

Multiple concurrent agents (distinct system prompts, tool histories, personas, and prompt offsets) mount the **same immutable `.ikv` Master Blocks** via `kv_share.rs` Master-Mirror + KVCOMM:

- **1× Shared Read-Only Master Pool:** `16.3 GiB` weights + `112 MiB` active sparse repo tier (`WHT-2bit` sketches + top-5% `WHT-3b`, or `1.34 GiB` full `WHT-K3V2` resident) shared across all 64 agents with ref-counted pages.
- **Tiny Per-Agent Private State:** Each agent allocates only its private conversation KV + `36 MiB` SWA + `1.83 MiB` conv + a **`2%–5%` TokenDance Diff Buffer** (`~105–265 B/tok` across 8 Full slots—`20–50×` smaller than duplicating `WHT-K3V2`) + a 4-bucket KVCOMM offset table (`[0..16), [16..128), [128..1024), [1024..inf)`).
- **Fused Shared Decode (`k_attn_master_diff_b`):** All 64 agents read the same Master pages in L2/SLC (`1.19–1.28×` faster attention than unshared scans).
- **Total 64-Agent × 256K-Context Unified RAM Footprint:** `16.3 GiB` weights + `0.11–1.34 GiB` shared Master + `64 × ~75 MiB` (`~4.8 GiB`) private state = **`~21.2–22.5 GiB` total** out of `48 GiB` (vs `> 512 GiB` naive unshared FP16).

### LoRA / Persona Adapters (`.ilora` / `.imsa`)

Inkling supports Option B LoRA adapters (`persona.rs`: linear + 128-expert MoE + sconv/attn_res) and `.imsa` multi-stream adapters:

- **Default (Exact Parity):** Shadow keys include `adapter_id = BLAKE3(adapter_weights || blend_ratio || strength)`. Exact match for single-adapter workflows.
- **Multi-Persona Fast Switch (Base `.ikv` + Adapter Diff):** When a swarm runs several personas over the same repo, mount the **base-model `.ikv` Master** and run the `blk.5` TokenDance divergence check under the active LoRA. Low-divergence positions reuse base Master KV (+ KVCOMM offset); divergent positions populate the per-adapter diff buffer. If `blk.5` flags `> 25%` tokens (heavy style LoRA at high strength), automatically promote that `(model_id, adapter_id)` pair to dedicated shadow packing.

---

## 3. Failure Modes, Real Trade-offs & Mitigations

| Failure Mode | Root Cause | Concrete Mitigation |
|---|---|---|
| **Rapid-save / formatter / `git checkout` thrashing** | Autosave every `200 ms`, `rustfmt`, or switching branches touches hundreds of files, burning GPU & battery. | `500 ms` trailing debounce per file; pause watcher while `.git/index.lock` exists then reconcile `git diff` in batch; flush dirty queue on `tool_start` compile boundaries; cap background GPU duty cycle (`<= 40%` on battery, pause on `NSProcessInfo.thermalState >= Serious`). |
| **Cross-file reasoning degradation** | Rare subtle dependencies (macros, types in earlier file `A` shifting semantics in file `B`) where `0%`-diff mount (`KL 0.0081`, `95/96`) risks a `1/96` argmax flip. | **3-Tier Adaptive Precision:** (1) *Fast-Mount (`0%` diff)* for triage/search and non-focal background files; (2) *Verified-Mount (`blk.5` check + `2–5%` TokenDance + KVCOMM, `KL 0.0049–0.0061`, `96/96` argmax, `~5.9×` speedup)* triggered automatically when a 64-tok `blk.5` sentinel probe exceeds divergence threshold `τ`, on patch/edit turns, or via `X-Inkling-Precision: verified`; (3) *Full-Prefill Escape Hatch* if `> 25%` tokens flag at `blk.5`. |
| **Disk exhaustion & SSD wear** | Unbounded cache growth or repacking rapidly edited scratch files on every keystroke. | Hard LRU disk cap (`--shadow-disk-gb 20` holds **`~3.8M` tokens** of `WHT-K3V2` ≈ 15 full 256K repos; evict to 85% watermark); skip files `< 256` tok and generated dirs; stage ultra-hot files (`> 3` edits/min) in a `512 MiB–2 GiB` **RAM-only staging ring** and flush to NVMe only after `30 s` quiet. Steady-state wear (`500` 4K files/day ≈ `11 GiB/day` ≈ `4 TB/yr`) is `< 0.5%/yr` of Apple NVMe endurance. |
| **Unified RAM OOM / macOS page-cache bloat** | Cached file I/O silently doubles RAM behind wired `16.3 GiB` weights, triggering macOS swap thrashing or jetsam. | Single-process shared `16.3 GiB` model; mandatory `fcntl(fd, F_NOCACHE, 1)` on **every** `.ikv` open (verified via `proc_pid_rusage(RUSAGE_INFO_V4)`); hard `MemGuard` cap (`--max-mem 10` GiB working pool → `~26.3 GiB` total ceiling, leaving `> 21 GiB` for IDE/compilers); `256`-tok background scratch capped at `~102 MiB`; auto-pause packer at `85%` `MemGuard` utilization. |
| **Framing drift across tools** | Same workspace used by two harnesses with different line-number formats. | `framing_version` is part of the composite key—both coexist cleanly under the same LRU cap without cache poisoning or silent token corruption. |

---

## 4. Minimal Implementation Roadmap

Evolves cleanly inside `inkling-engine` with zero heavy external dependencies (preserving `Cargo.toml`'s lean `objc2`/`libc` footprint):

### Phase 1 — Offline `.ikv` Cartridge CLI (`src/ikv.rs`, ~700 LOC)
- **Build on:** `src/kv256k.rs` (`WHT-K3V2`, `WHT-2bit` sketches, `F_NOCACHE`, `MemGuard`) + `src/engine.rs` prefill.
- **Deliverables:**
  - Binary `IKV1` format (4 KiB aligned header, line→`KV_BLK` map, Gear anchors, `WHT-K3V2` Full pages, `WHT-2bit` sketches, `<= 1024`-tok `WHT-K2V2` SWA tail, `1.83 MiB` conv seam, optional 4K-tok chunk checkpoints).
  - CLI commands: `inkling ikv pack <path> -o <out.ikv>`, `inkling ikv inspect <file.ikv>`, `inkling ikv run --mount a.ikv,b.ikv -p "..."`.
- **Gate:** Multi-file 4K–64K mount `mean KL <= 0.035` vs exact FP16; `< 55 ms` 4K mount+seam TTFT; zero page-cache growth via `proc_rusage_summary()`.

### Phase 2 — Shadow Daemon & Opaque OpenAI Proxy (`src/shadow.rs`, `src/openai_proxy.rs`, ~1,200 LOC)
- **Deliverables:**
  - `inkling serve-ikv --workspace <dir> --port 8765 --shadow-disk-gb 20 --max-mem 10`.
  - macOS `FSEvents` watcher (direct CoreServices FFI), `500 ms` debounce, `.git/index.lock` guard, `256`-tok cooperatively preemptible packer (`FOREGROUND_PENDING` yield `<= 130 ms`).
  - OpenAI `/v1/chat/completions` streaming server with Tier A Gear/Rabin matcher (`< 1 ms`), framing auto-detector, Tee-to-Shadow on miss, and Tier B `POST /v1/ikv/idle_hint` + `X-Inkling-Ikv-Hints` / `ikv://blake3/...` handles.
- **Gate:** Unmodified external coding harness achieves `>= 85%` hit rate on active repo reads, `p99 <= 150 ms` preemption latency under continuous background packing, and **0** stale-KV serves under rapid-edit fuzzing.

### Phase 3 — Multi-Agent TokenDance + KVCOMM Swarm Serving (`src/kv_share.rs`, `src/batch.rs`, `src/persona.rs`)
- **Deliverables:**
  - Zero-copy promotion of `.ikv` Full pages into ref-counted `kv_share.rs` Master Blocks.
  - Adaptive `blk.5` sentinel probe → `k_kv_diff_extract` (`2%–5%` selective recompute) + `k_kvcomm_apply_offset` + fused `k_attn_master_diff_b` across concurrent OpenAI sessions.
  - Option B `.ilora` base-Master + adapter-diff fast switching with `> 25%` divergence auto-promotion.
- **Gate:** `96/96` argmax (`mean KL <= 0.0065`) across 5+ diverging agent prefixes; `>= 1.2×` fused decode attention speedup at 16–64 concurrent agents; total unified RAM hard-capped `< 28 GiB` at 64 agents × 256K shared repo context.
