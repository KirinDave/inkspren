# Model Implants and Loop Escape: From Steering Dead Ends to Closed-Loop Attention Gating

`inkspren` enables a small runtime implant called `loop-escape` by default on compatible Inkling 2 Mini checkpoints[^compat] (`run`, `chat`, and `serve`; opt out with `--no-patch` or `--patch off`). It watches 64 routed-MoE channels at Pass 3 of Layer 17, feeds excess activation into an exponential moving average on a device-resident signal bus, and zeroes 16 loop-induction attention heads whenever that signal crosses `1.0`—leaving every head bit-exact (`0.000e0` max logit diff) during normal generation.

Getting to that 64-channel sensor and 16-head actuator took a long series of experiments. Most of the earlier ideas—contrastive decoding, repetition penalties, linear residual steering, sparse FFN weight patching, embedding-reader calculators, and compiled rule circuits—either failed held-out evaluation, traded rescues for regressions, or broke on tokenization and lexical brittleness. This document traces that experimental arc, records the numbers and dead ends, and explains how the resulting unified implant stack runs inside captured HIP graphs and speculative verification.

For the surrounding ROCm engine and kernel-level performance work, see [docs/rocm-architecture.md](rocm-architecture.md) and [docs/rocm-optimization-notes.md](rocm-optimization-notes.md).

## The Problem, the Inspiration, and the Evaluation Rules

The broader implant line drew inspiration from Dimitris Papailiopoulos's [*Weight-Space Micromachines*](https://dimitrisp.substack.com/p/weight-space-micromachines-brain) and RikiyaT's *Weight-Space Programming* (sparse-writer discovery on math repetition): rather than fine-tuning a whole model to fix one behavioral defect or add one narrow skill, can small targeted sensors, circuits, or weight edits attached directly to a frozen forward pass do the job?

On Inkling 2 Mini (`inkling2_loop`: 24 physical layers executed across 48 slots via a 3-pass recurrent core on layers `6..18`, 24 attention heads / 8 KV heads, 128-expert top-8 MoE, `embed_dim = 2304`, `ff_dim = 1152`), one failure mode dominated hard greedy reasoning: **degenerative repetition loops**. On AIME 2024 and novel combinatorial/scheduling problems, the model almost never emitted a wrong answer at EOS. Instead, it got trapped repeating fragments—`"start?"`, `"t=-?"`, `"n2=?"`, `"D start?"`, `"(??)"`, `"But is 20 the total? No, it is the remaining time."`—until it hit the 16k context limit with zero visible output. Meanwhile, legitimate verbatim copying (such as repeating `"741741741"` and `70707070` across a 3-row JSON fixture, `copy-repeated`) and multi-step arithmetic (`38*20=760`) had to remain intact.

Three evaluation rules kept the search honest:

1. **Strict Discovery vs. Reserved split:** All channel selection, head scans, thresholds, and screening used Discovery items (`Blocks 01–05`, four authored loop-vs-productive pairs, and `copy-repeated`). The 19 Reserved holdout items (`Blocks 06–10`: 14 AIME 2024 + 5 novel combinatorial/scheduling problems, greedy `T = 0`, `LoopCD-Hidden`) stayed sealed until candidate arms were frozen.
2. **Matched-norm orthogonal controls ($v \perp u$):** Greedy trajectories over 10,000+ thinking tokens are chaotic; almost *any* tiny perturbation rescues a brittle item like `aime-ii-07`. Comparing targeted axes against equal-norm orthogonal vectors separated real mechanistic effects from trajectory jitter.
3. **Zero-harm dormancy:** An intervention that rescues one loop while regressing two solved problems or corrupting `copy-repeated` does not ship.

```mermaid
flowchart TD
    P["Problem: Degenerative greedy CoT loops exhaust 16k context"] --> A1["Stage 1: LoopCD, effort, repeat & tandem penalties"]
    A1 -->|"Logits -29% tok/s; penalties shift period-4 to period-60"| A2["Stage 2: Linear loop axis & sparse L16/L17 FFN steering"]
    A2 -->|"Linear axis hits JSON copy; sparse FFN 26/30 AIME, noisy"| A4["Stage 4: Dormant-selective FFN WSP (lambda=4.0)"]
    P -.->|"Parallel micromachine track"| A3["Stage 3: Compiled calculators, IFEval circuits, policy heads"]
    A3 -->|"BPE split breaks digits; IFEval grammar brittle"| POL["Shipped sidecar: inkspren policy (typed PreOutputHead circuit)"]
    A4 -->|"Sensor accurate (62.8x SNR), FFN actuator loses 14/19 -> 13/19"| A5["Stage 5: 576-head causal scan -> TOP16 coda heads"]
    A5 -->|"Unconditional 0.25x drops 14/19 -> 12/19"| A6["Closed-loop loop-escape: L17 sensor -> SignalBus -> 0.0x TOP16"]
    A6 --> A7["Stage 6: Unified PatchPlan, whole HIP graphs, W2..W8 trials"]
```

## Stage 1: Contrastive Guidance, Latent Feedback, and Decoding Penalties

Before touching internal circuits, we tested whether inference-time guidance or decoding heuristics could keep Inkling out of loops.

- **`LoopCD-Hidden` and `LoopCD-Logits`:** Porting Liu et al.'s LoopCD (arXiv:2610.02185v1) to Inkling's 3-pass recurrence extrapolated pass-3 hidden states against pass-1 at pre-coda taps (`alpha = 0.30`). On fixed-16k greedy runs, `LoopCD-Hidden` had negligible runtime overhead (`38.51` vs `38.75` fwd/s at the time) and scored slightly below stock: **26/30 vs 27/30** on AIME 2024 and **2/10 vs 4/10** on novel scheduling/counting items (0 wrong EOS answers in either arm; every miss exhausted 16k context). Its one bright spot appeared at 32k on `aime-ii-15`, where Hidden solved `315` in `22,573` tokens while stock capped at `32,643`. `LoopCD-Logits`—running a second weak pass-1 coda+head for contrastive mixing—dropped decode throughput by **25–29%** (`38.66 → 30.74/30.08` fwd/s; still `4.6–4.8 ms/fwd` slower after moving mixing onto GPU) and performed worse on a 6-item AIME pilot (**4/6** vs **5/6**).
- **Effort vs. guidance:** Simply dropping Inkling's native thinking effort from `0.9` to `0.2` (a single prompt-token change) solved **8/8** runs of hard `aime-ii-07` while saving `5,167–6,388` hidden tokens; high-effort Adaptive `LoopCD-Logits` capped `2/2` at 16k.
- **Splicing cannot dislodge an entrenched loop:** A bitwise audit across 1.6M FP32 words ruled out implementation bugs in `LoopCD-Hidden`. Replaying forced `aime-ii-09` histories showed that early near-ties flipped easily, but once inside a recurring phrase (`"all white"`), turning guidance off or restoring stock coda KV failed to dislodge the loop token (which won by `+3.23` to `+20.70` logits).
- **Continuous latent feedback:** Feeding the pre-head RMSNorm vector directly back as the next input during `<|content_thinking|>` instead of a discrete token embedding collapsed immediately: where the control finished in **77 hidden tokens (`5.83 s`)**, continuous feedback never exited thinking across **512 steps** (`397` identical argmax tokens).
- **Repetition penalties, sampling, and tandem-cycle suppression:**
  - On greedy `aime-i-11`, a flat `1.10 / 64` repeat penalty halved repeated 4-grams (`14,243 → 7,534`), yet `1,024/1,024` terminal 32-token windows still repeated until 16k context ran out.
  - Native sampling (`T = 1.0, p = 0.95, k = 64`) eliminated exact terminal 32-token repeats (`0/1,024`), yet `LoopCD-Hidden` *still* exhausted 16k context on `4/4` trials. Exact token repeats were a symptom, not the only stall mode.
  - A bounded tandem-cycle penalty broke the initial period-4 cycle on `aime-i-11` at token `2,162` (16-logit shift), only for generation to lock onto an exact **period-60 cycle** (`6,979` interventions capped at 2 logits because a 256-token window fits only four copies, so every penalized token still won).

## Stage 2: Linear Loop Directions and Sparse FFN Steering

Since output penalties only chased cycles around the vocabulary, we looked inside the routed FFN layers for a mechanistic loop signal.

- **Dense linear loop axis failed specificity:** Projecting `(4th loop copy - healthy)` routed FFN writes on `aime-ii-09` gave positive projections on **35/36** visits and transferred to held-out `aime-ii-07` (`9/12`, `11/12`, `11/12` positive across passes 1–3). Then we ran the specificity test: on a productive exact JSON copy, `second - first` copy lit up across all three passes (`11/12`, `12/12`, `7/12`; medians `+2.65`, `+2.81`, `+0.39`). The dense axis tracked *repetition itself*, not pathological looping. Worse, subtracting it for one step at slot 47 on `aime-ii-07` reduced the loop token's margin by `-0.170` logits—**less than the matched-norm orthogonal control (`-0.328`)**.
- **Porting sparse-writer discovery:** Following RikiyaT's sparse-writer method, we ranked all $128 \times 1{,}152$ `(expert, channel)` columns at physical layers 16 and 17 across four authored discovery pairs and six transfer pairs. Top-64 masks overlapped **49/64** (L16) and **51/64** (L17) between discovery and transfer, and on natural replay the sparse projection jumped **+7.60 / +5.23** at the 4th loop copy versus **+0.15 / +0.41** on required JSON copying.
- **Live sparse subtraction was too noisy to ship:**
  - Dose `1.0` subtraction failed to rescue `aime-i-11` (off, targeted, and orthogonal all hit `16,250` tokens).
  - Across the full 40-question 16k benchmark (30 AIME + 10 novel): `Off = 28/40` (`26` AIME, `2` novel), `Targeted = 30/40` (`26` AIME, `4` novel — `+4` rescues, `-2` losses), `Orthogonal = 28/40` (`25` AIME, `3` novel, `1` wrong EOS). Zero net gain on AIME.
  - Reversing the sign (addition) fell to `11/19` on the reserved subset; boosting complement channels fell to `10/19`, and whole-write gain fell to `11/19`. Tellingly, *every single perturbation*—subtract, add, orthogonal, complement boost, and whole-write gain—rescued `aime-ii-07`, proving that item was simply chaotic under any nudge. A 20-question mechanistic audit (tied `15/20` across all three arms) confirmed that no single static activation axis gave a reliable repair target.

## Stage 3: Compiled Latent Writers, Veto Circuits, and Deterministic Policies

In parallel, we tested the direct *Weight-Space Micromachines* hypothesis: compiling deterministic tensor circuits that read token embeddings or hidden states and write exact arithmetic or formatting directives back into the residual stream (motivated by an upstream Qwen3-0.6B-Base result jumping `0% → 95.7%` on `(a × b) + c` via layer-12 latent writes).

### Arithmetic Readers, BPE Segmentation, and Unqualifiable Vetoes

- **Linear embedding readers leak grammar:** A 22-output CPU ridge reader over weighted-RMS-normalized `Q4_K` embeddings computed **10,000/10,000** exact `DD+DD` sums even with 20/100 pairs withheld, but accepted malformed `12 +34` and fired **23–26 false triggers** across `198,270` held-out vocabulary rows (for example reading `9` as `99`).
- **Writing single digits broke BPE self-trust:** Injecting post-RMSNorm digit directions won **9/9** greedy digit decisions by `+691` to `+1,000` logits—yet dropped live end-to-end exact answers from **3/4 baseline to 0/4**. Teacher-forcing the exact same prefixes with the writer off (bit-exact across all `200,058` logits) isolated the cause: writing separate single-digit tokens (`8`, `3`) where Inkling's BPE tokenizer expected the merged token (`83`) caused the model to mistrust its own transcript (`83? Wait, let me re...`) and spiral to the cap. Switching to whole-number token writes recovered **5/7 exact (`7/7` numeric EOS)**, matching baseline, while split-digit writes collapsed to **1/7 exact (`3/7` EOS)**. Adding a system hint telling the model it had a calculator *hurt* both baseline and writers (`1/7` EOS, `6/7` capped).
- **Zero veto opportunities and capture cost:** Porting an upstream arithmetic circuit (`calc_s3`) required fitting an end-of-number (`OE`) veto to suppress spurious trailing digits after a written answer. Across `144` fit/verify residuals and `16` GSM8K discovery heads, Inkling naturally chose space or newline **100% of the time** (`0/144`, `0/16` digit-leading winners), leaving the fitted veto identically zero. Meanwhile, qualifying host-specific layer-12 latent-product writes passed device parity on synthetic cases, but scaling its 3,000-prompt fit capture required **663.5 MB** of mapped activations and **~37.6 minutes** just to collect states for one fixed layout—confirming that there is no universal latent vector across host, layer, layout, and prefix.

### Compiled 14-Rule IFEval Circuits

We ported a compiled 14-rule IFEval state machine (`414 → 416` registers, `~4.6k–7.2k` `STEP` ReLUs, `~1.5k–2.1k` `WRITE` ReLUs) into native GPU kernels, verified bit-exact parity across CPU Qwen vocab, retargeted Inkling vocab, and the shared GPU output head, and observed that reasoning models always emit `<|message_model|><|content_thinking|>` before `<|content_text|>`, breaking synthetic answer-start assumptions.

Two findings stopped this line from shipping:
1. **Almost nothing to fix:** Inkling already passed **27/28** strict IFEval fit-panel checks natively (`28/28` natural EOS). The three histories where the circuit emitted directives were all prompts Inkling already passed.
2. **Brittle lexical triggers:** On the lone native miss (`fit-20`: *"Suggest three paragraphs... Separate with `***`"*), the circuit emitted **zero** directives. Replaying the same prompt on stock Qwen reproduced the exact miss: the compiled lexical grammar (`INSTV`) lacked the verb `"Suggest"`, so it discarded the paragraph counter at the sentence period.

### What Shipped from Stage 3: Deterministic Policy Heads

One branch of the compiled-circuit line shipped because it stopped trying to parse free-form prose or patch intermediate reasoning: compiling finite-state designer rule tables (a 21-rule shopkeeper, an elevator/lift controller) into 4-matrix packed ReLU tensors evaluated on typed structured observations and injected at `PreOutputHead` (`16×` RMS) to read out discrete fields through the unmasked 200,058-way vocabulary head, while the stock LM narrates separately.

- **Verification:** `0` mismatches across `31,968` reachable shopkeeper transitions; `44/44` native GPU decisions (`308/308` fields, logit margins `1,138–1,724`, untouched controls `0/6`); `49/49` fields exact and `7/7` grounded replies in dialogue-vs-receipt conflict tests; `13/13` closed-loop transitions (`91/91` fields) in a branching multi-turn game episode (which also showed that artificial 256-token output caps left `5/11` speaking turns blank whereas uncapped runs reached `11/11` EOS with *fewer* total tokens, `2,442` vs `2,553`); and byte-identical CLI acceptance on `8/8` shopkeeper + `6/6` lift cases (shipped as `inkspren policy`).
- **Scope boundary:** `policy` is a deterministic game/workflow controller running on the same GPU stack, not a repair for the model's internal reasoning loops.

## Stage 4: Dormant-Selective FFN Weight-Space Patching

Returning to the loop problem, we first asked whether Stage 2's sparse FFN writers failed because the channel ranking was not selective enough—or because FFN subtraction itself was the wrong actuator.

### Improving the Sensor ($\lambda = 4.0$ Dormant Selectivity)

A 48-visit offline audit established that physical layers **16 and 17** are the recurrent loop engine: Coda layers `18–23` actually fired **2.4× stronger** on productive `copy-repeated` than on loops. Re-ranking `(expert, channel)` columns strictly on the 4 authored discovery pairs with a dormant-selectivity objective—

$$\text{score}(e, c) = \mathbb{E}_{\text{rep}}[a_{e,c} c_{e,c}] - \lambda\,\mathbb{E}_{\text{prod}}[|a_{e,c} c_{e,c}|], \qquad \lambda = 4.0$$

—lifted held-out transfer 95th-percentile SNR from **26.4× → 62.8×** on Layer 16 and **5.5× → 10.9×** on Layer 17. The frozen tables (`crates/inkspren-core/src/implant/tables.rs`) select just **64 coordinates per layer** (128 total columns = `0.0025%` of weights), concentrated in **10 unique experts in L16** (`[6, 29, 38, 49, 64, 72, 98, 109, 123, 124]`, heavily in experts 29 and 98) and **14 unique experts in L17** (`[8, 14, 18, 23, 41, 57, 63, 84, 96, 99, 117, 122, 124, 127]`, heavily in expert 99), implementing the rank-1 down-projection edit:

$$W' = W - \alpha \cdot \operatorname{outer}\!\big(u,\; \text{mask}_{64} \cdot (u^\top W)\big)$$

### Held-Out Results and the Static GGUF Dead End

In Stage 1 Discovery screening (8 hard problems, stock `3/8`), both `static:6.0` (all visits, unrectified) and `rect_p3:6.0` (Pass-3 slots `46, 47`, rectified above discovery productive 98th-pct thresholds) reached **4/8** while passing `copy-repeated`; `rect_all:6.0` dropped to **2/8** and was discarded. Opening the 19 Reserved holdout problems (`Blocks 06–10`, 16k context, `IQ3_XXS`) gave a clear negative verdict on FFN subtraction:

| Arm (Reserved 19, 16k `IQ3_XXS`) | Solved (19) | AIME (14) | Novel (5) | Context / Wrong | Total Tokens | 12 Shared Solves Δ vs `off` | L17 Trigger Rate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `off` (unchanged) | **14/19** | 12/14 | **2/5** | 5 / 0 | 166,679 | — | 0.0% |
| `static:6.0` | 13/19 | 12/14 | 1/5 | 5 / 1 | **159,513** | **-12,584** | 95.6% |
| `rect_p3:6.0` | 13/19 | 12/14 | 1/5 | 6 / 0 | 166,277 | -7,174 | **21.0%** |
| `orth_static:6.0` ($v \perp u$) | 13/19 | **13/14** | 0/5 | 5 / 1 | 164,770 | -2,753 | 94.9% |

Every FFN arm rescued `aime-i-13` (`16,260t → 4,857t–7,349t`), and directional token savings on shared solves were genuine (`-12,584t` vs `-2,753t` orthogonal control). Yet every arm also **traded away two baseline solves** (`static:6.0` lost `count-01` and `aime-ii-02` and turned `schedule-01` wrong; `rect_p3:6.0` lost `aime-ii-02` and `count-03`).

We also tested baking `static:6.0` permanently into the quantized GGUF weights, modifying only those 128 `(expert, channel)` columns in `NVFP4` 36-byte blocks with two-pass projection-calibrated requantization while leaving unedited 16-column sub-blocks bit-identical. Despite achieving **0.27%** (L16) and **0.34%** (L17) realized projection error, the patched GGUF (`wsp="off"`) regressed `count-02` and `count-04` to 16k context because shared-scale 16-column `NVFP4` requantization noise perturbed sensitive greedy combinatorial paths.

**The key diagnostic finding:** Telemetry showed the $\lambda = 4.0$ sparse sensor fired intensely during actual loops (`mean |amp| = 29.4` on L16) while staying quiet on healthy tokens. **The sensor worked; the FFN actuator did not.** Once dozens of verbatim repeats already sat in the KV cache, subtracting a rank-1 direction from L16/L17 FFN writes could not overpower attention heads copying directly from the KV prefix (`schedule-02`, `schedule-04`, `schedule-05`).

## Stage 5: Causal Attention-Head Ablation and Closed-Loop Gating

If KV-copying attention heads sustain the loop, which heads are they—and are they distinct from the heads that perform legitimate copying and math?

### The 576-Head Exact Causal Scan

We zero-ablated `ar.attn_g` (the pre-`wo` attention output) one `(layer, head)` at a time across all `24 × 24 = 576` physical heads on six Discovery checkpoints (`331 s` total on an L4 GPU): four active loops, legitimate verbatim copying (`copy-repeated`), and productive math (`38*20=760`).

The scan separated loop induction from healthy copying and arithmetic:

- **Top-16 loop-induction heads (`TOP16`):**
  `23.12, 23.4, 23.9, 20.4, 23.13, 23.19, 16.6, 22.23, 16.8, 23.1, 21.1, 22.16, 17.17, 22.8, 16.15, 15.20`
  Heavily concentrated in the late coda (`6` heads in L23, `3` in L22, `1` in L21, `1` in L20) plus the end of the recurrent core (`3` in L16, `1` in L17, `1` in L15)—`26` head-visits per 48-slot decode step (`15` loop-core visits across 3 passes + `11` coda visits). Head `23.12` alone cut loop continuation margin by **47.0%** with **0.0%** harm on `copy-repeated` and productive math; `23.4` cut margin by **15.0%–26.2%** across all four loop checkpoints.
- **Disjoint healthy circuits:** Verbatim JSON copying (`741741741`) depended on early/mid-layer heads (`6.15, 7.15, 4.5, 7.2, 11.9, 5.14`); productive arithmetic depended on `19.8, 16.16, 21.3, 20.21, 17.1`.

### Why Unconditional Damping Failed—and Closed-Loop Gating Won

In Discovery screening, static zeroing (`TOP12`), unconditional `0.25×` damping (`TOP16`), and detector-gated zeroing (`TOP16`) all passed `copy-repeated`, preserved `count-02`, rescued `count-04`, and snapped `schedule-02` out of its verbatim `"start?"` loop. Opening Reserved `Blocks 06–10` split the two designs sharply:

1. **Wave A — Unconditional `0.25×` damping (`heads_decode:0.25:TOP16`) failed on Reserved 19 (`<= 16k`):** It dropped from **14/19 → 12/19** (`+1` rescue `aime-i-13`, `-3` context regressions `aime-ii-02`, `count-03`, `aime-ii-08`), despite cutting tokens by `-14.7%` on shared solves. Two failure modes emerged: `0.25×` left enough induction gain to sustain tight 2-token loops (`(??)`, `A_E?`, `y=?`), while running unconditionally degraded long non-looping reasoning chains.
2. **Wave B — Closed-loop `heads_trig:0.0:0.90:1.0:TOP16` (the stock `loop-escape` default):** Combine the accurate **Pass-3 Layer-17 sparse MoE sensor** from Stage 4 with **hard `0.0×` zeroing** of `TOP16` *only while the sensor's EMA exceeds `1.0`*.

At `PostMoeExperts` on `layer = 17, slot = 47`, `k_implant_sparse_sensor` evaluates the 64 frozen `(expert, channel, coeff)` entries against the token's `top_k = 8` active routes:

$$\text{score}_t = \sum_{j=0}^{63} \mathbb{1}[\text{exp}_j \in \text{top}_8] \cdot c_j \cdot \text{act}_{k,\text{ch}_j} \cdot w_k$$

$$\text{exc}_t = \max(0,\; \text{score}_t - \tau), \qquad \text{ema}_t = \text{decay} \cdot \text{ema}_{t-1} + (1 - \text{decay}) \cdot \text{exc}_t$$

with $\tau = 15.274164$ and $\text{decay} = 0.90$. Whenever `ema > 1.0`, `k_implant_attn_scale` multiplies `ar.attn_g` by `0.0` for `TOP16` before `wo`. There is no separate discrete latch or fixed cooldown timer: the geometric `0.90×/step` EMA decay naturally holds the heads zeroed for roughly $\lceil \ln(1 / \text{ema}_{\text{peak}}) / \ln(0.90) \rceil$ steps after loop excitation subsides, then disarms back to bit-exact `1.0×`.

```mermaid
xychart-beta
    title "Reserved Selected-9 Hard/Fragile Benchmark (5 Off-Failures + 4 Fragile Canaries)"
    x-axis ["off (16k)", "FFN static:6", "FFN rect_p3", "Attn 0.25x", "loop-escape 16k", "loop-escape 32k", "loop-escape kv4"]
    y-axis "Solved (out of 9)" 0 --> 9
    bar [4, 2, 2, 2, 6, 7, 8]
```

Evaluated on the **9 hard/fragile Reserved items** (all 5 `off`-failures plus all 4 fragile canaries that had regressed under *any* earlier FFN or attention arm):

| Reserved Item | Category | `off` (16k) | FFN `static:6.0` | Attn `0.25×` | `loop-escape` (`heads_trig`) | Damped Tokens |
| :--- | :--- | :--- | :--- | :--- | :--- | ---: |
| `aime-ii-02` | Fragile canary | PASS (`5,184t`) | FAIL (16k) | FAIL (16k) | **PASS (`4,148t`, `-1,036t`)** | 3.1% |
| `aime-ii-08` | Fragile canary | PASS (`15,826t`) | PASS (`8,623t`) | FAIL (16k) | **PASS (`10,814t`, `-5,012t`)** | 1.3% |
| `count-01` | Fragile canary | PASS (`7,294t`) | FAIL (16k) | PASS (`3,949t`) | **PASS (`11,791t`)** | 8.9% |
| `count-03` | Fragile canary | PASS (`10,554t`) | PASS | FAIL (16k) | **PASS (`15,504t`)** | 6.0% |
| `aime-i-13` | `off` failure (`t=-?`) | FAIL (16k) | PASS (`4,857t`) | PASS (`5,307t`) | **PASS (`6,598t`, `<16k`)** | 5.5% |
| `schedule-05` | `off` failure (`n2=?`) | FAIL (16k) | FAIL | FAIL | **PASS (`14,586t`, `<16k`)** | 2.8% |
| `schedule-01` | `off` failure | FAIL (16k) | WRONG | FAIL | **PASS (`17,399t`, `<32k Kv8`)** | 4.5% |
| `aime-ii-15` | `off` failure (coherent) | FAIL (16k) | FAIL | FAIL | **PASS (`30,493t`, `kv4_sparse`)** | 1.4% |
| `schedule-04` | `off` failure (`D start?`) | FAIL (16k) | FAIL | FAIL | FAIL (32k, verbatim loop broken) | 9.6% |

- **Zero canary regressions (`4/4` pass `< 16k`)**, and only **1.3%–8.9%** of generated tokens were damped across passing runs.
- Neither `schedule-05` nor `schedule-01` had previously been solved even by the `Q4_K_M` checkpoint in the earlier 40-question benchmark.
- **Evaluation caveat:** Wave B tested these 9 selected hard/fragile items on local ROCm `gfx1201` rather than re-running the 10 stable AIME items that had never regressed under any prior arm; the `<= 32k Kv8` (`schedule-01`) and `kv4_sparse` (`aime-ii-15`) rescues also used larger context windows than the `16k` baseline.

## Stage 6: Shipping Stateful Implants Inside Whole HIP Graphs and `W2..W8` Speculation

Getting a closed-loop implant to work in eager Python or single-token debug execution is one thing; running it at 138 tok/s inside captured whole-step HIP graphs and multi-token `DFlash2` speculative verification without host stalls or state corruption required a transactional runtime layer.

### Unified `PatchPlan`, `HookSite`, and Zero-Sync `SignalBus`

All five runtime modification families (`loopcd`, `loop-escape`/WSP, `policy`, `imsa`, `persona` `.ilora`) share one backend-neutral `PatchPlan` (`crates/inkspren-core/src/implant/`) running on `GpuPatchStack` (ROCm/CUDA) and `MetalPatchStack` (Metal):

- **9-bit `HookMask`:** `Embed`, `PreVisit`, `PostAttnProj`, `PreAttnOutProj`, `PostAttnOutProj`, `PostMoeExperts`, `PostVisit`, `PreOutputHead`, `Unembed`. Unhooked sites pay zero dispatch overhead.
- **64-slot VRAM `SignalBus` (`signal_bus.rs`):** Holds `values: f32[64]`, `sensor_triggers: u32[64]`, and `actuator_fires: u32[64]` in GPU memory so sensors and gated actuators communicate with zero CPU round-trips. Under `inkspren serve`, each admitted sequence owns a 768-byte `SignalState` swapped into the active stack without reallocation.
- **Cache safety and live controls:** `PatchPlan::cache_key()` hashes active bundles and parameters (FNV-1a) to prevent prefix-cache reuse across incompatible implants; `set_param()` live-updates `alpha`, `tau`, `decay`, `scale`, `gt`, or persona `mix`/`strength`/`parts` without reloading the GGUF.
- **Host-overhead check:** Three counterbalanced before/after pairs on native `IQ3` `Fast/Hidden` measured zero repeatable throughput penalty from the unified host stack (`42.99 → 42.95` tok/s greedy, `42.84 → 42.69` tok/s sampled at the time, byte-identical outputs across 24 turns).

### Whole-Step B1 HIP Graph Replay

We verified the real stock `loop-escape` detector inside captured whole-step B1 HIP graphs against partial-graph execution on a repeated-sentence loop fixture (80-token root + repeated 15-token unit `"But is 20 the total? No, it is the remaining time."`, 20 forced tokens `pos 80..99`, then 128 free greedy tokens):

- The whole-step graph built once on the first forced token, was already warm when the detector crossed threshold, triggered **zero signal-driven recaptures**, and had **zero counter double-fires**.
- At Pass-3 Layer 17 (`slot 47`), EMA climbed `0.0` (`pos 80..96`) → `0.019` (`pos 97`) → `0.950` (`pos 98`) → **`1.750` (`pos 99`, crosses `> 1.0`)** → peaked at **`4.935` (`pos 104`)** → decayed to `1.084` (`pos 119`) → **`0.975` (`pos 120`, disarms)**.
- Head-visit counts matched the 48-slot traversal exactly: on crossing step `99`, the 15 loop-core visits preceded slot 47 (`0` fires) and the `11` coda visits fired after slot 47; steps `100..119` fired all `26` head-visits/step; step `120` fired the `15` pre-slot-47 visits before slot 47 decayed EMA below `1.0` (`11 + 20×26 + 15 = 546` total head-visits across 22 active steps).
- Whole-graph and partial-graph execution were **bit-identical** across FP32 logits, KV/ShortConv/tape states, detector counters, and all 128 free tokens.

### Keeping `DFlash2` `W2..W8` Speculative Verification Exact (`speculation.rs`, `writer_trial.rs`)

Multi-token speculative verification introduces a subtle hazard for closed-loop implants: if token row 1 of a 4-token verify batch pushes `ema > 1.0`, then rows 2 and 3 inside the same batched verify graph were computed *without* `TOP16` zeroed; conversely, if row 1 is rejected by the sampler, its sensor excitation must not leak into live `SignalBus` state.

```mermaid
flowchart LR
    CHK["Pre-draft check: SignalBus > gt?"] -->|"Yes (loop active)"| SC["Run scalar B1 whole graph (k_implant_attn_scale fires natively)"]
    CHK -->|"No (dormant)"| V["Run W2..W8 verify graph (gated actuators omitted)"]
    V --> ST["k_implant_sparse_excitation stages per-row exc[0..W-1]"]
    ST --> FLD["k_implant_fold_trial replays visit-order Program -> snapshot[0..W-1] + cutoff"]
    FLD --> RCP["receipt[DETECTOR] = cutoff (piggybacked in same D2H readback)"]
    RCP --> PUB["k_implant_publish_trial(keep) copies snapshot[keep-1] to live SignalBus"]
    PUB -->|"Accepted prefix hits cutoff"| CROSS["Detector::Scalar hands exact crossing token to scalar B1"]
    PUB -->|"No crossing"| CHK
```

The transaction layer (`crates/inkspren-gpu/src/implant/speculation.rs` and `writer_trial.rs`) solves this with zero extra host syncs and zero graph recaptures:

1. **Pre-draft live gate (`draft/mod.rs`):** Before proposing a speculative batch, if `Detector::CheckLive` sees any pre-write signal already above `gt`, the turn drops directly to scalar `B1` decode until EMA decays back below `1.0`.
2. **Staged excitations inside the `W2..W8` graph:** Ungated head scales run uncounted (`k_implant_attn_scale_trial`); gated actuators are omitted; at each sensor slot, `k_implant_sparse_excitation` writes per-row rectified excitations into a scratch staging buffer without touching live `SignalBus`.
3. **In-graph chronological fold (`k_implant_fold_trial`):** At the end of the verify graph, a tiny single-thread kernel executes a compiled `Program` of `SENSOR` / `GATE` / `FIRE` ops in exact `execution_slots()` order across rows `0..W`. It writes per-row snapshot planes (`192 u32/row` covering `[ema, triggers, fires]`) and records the first row where any gate flips (`!(ema <= gt)`) into `receipt[DETECTOR]`—read back by the host inside the same 60-byte D2H transfer as argmax tokens and DFlash2 `conf[0..6]`.
4. **Exact commit and crossing handoff:** `valid = offered.min(cutoff)`. After the sampler accepts `keep` tokens, `k_implant_publish_trial(keep)` copies snapshot row `keep - 1` onto live `SignalBus` (`keep == 0` writes nothing). If the walk stops right at the crossing boundary (`keep == cutoff`), `crossing_offer` sets `Detector::Scalar` so that exact crossing token executes on scalar `B1`, matching single-token decode bit-for-bit.
5. **Slot-keyed writer sidecar (`writer_trial.rs`):** `SparseMoeWriter` uses the same pattern—staging amplitudes in a `(slot, writer, row)` buffer (`STAGE_WIDTH = 8`) with no per-trial counters, folding only rows `< cutoff`, and publishing row `keep - 1` onto `WriterDiag` on commit—so optional FFN writers replay deterministically inside captured HIP graphs.

## Stage 7: Catching Below-Threshold & Long-Period Verbatim Loops (`CycleEscape`)

Running uncapped `IQ3_XXS` evaluations on `AIME 2025` and `AIME 2026` (`--effort medium`, `temp = 0.7`, `seed = 42`, `KV8 → KV4`) exposed a residual gap in the neural-only L17 sensor:

- On `aime_2025_15`, generation locked into a tight 4-token loop (`k=l=? k=l=? ...`) at token ~15,600 and ran for 267K tokens with **`0` L17 sensor triggers and `0` actuator fires** (even on scalar `B1`, ruling out a `DFlash2` staging bug).
- Probing the frozen L17 sensor directly on the `k=l=?` loop snippet showed why: `score_t` hovered at **`~6–8`**, well below `LOOP_ESCAPE_TAU17 = 15.274`. Yet forcing `TOP16 = 0.0×` broke `k=l=?` back into coherent math on the **very first token** (`Actually k=l=1 gives m=1 yes...`).
- On `aime_2026_15`, a separate failure mode locked into a **~55-token periodic bullet-list loop** (`(4,4,2) done. (2,2,6) done. ...`) around token `91.7K`.

### Dual-Rate Neural Sensor vs. Host-Side Exact-Cycle Fallback

We A/B tested two candidate fixes against dormancy (`copy-repeated` 3-row JSON + healthy math) and escape:

1. **Dual-rate neural L17 (`fast 15.274 / 0.90` + `slow 5.0 / 0.96, gt = 1.0`):** Stayed dormant on `copy-repeated` and 512-token `AIME 2025 #1`, and escaped `aime_2025_15` cleanly (`94/40,000 = 0.23%` damped tokens), but lowering a neural threshold still carries regression risk on long non-looping trajectories.
2. **Exact-token-cycle fallback (`CycleEscape` in `crates/inkspren-gpu/src/implant/signal_bus.rs`, default on with `loop-escape`; `INKSPREN_CYCLE_ESCAPE=0` to disable):** Keeps the calibrated `tau = 15.274` L17 neural sensor untouched for soft/semantic loops, and maintains a per-sequence **512-token ring buffer** (`2 KiB`/seq, swapped inside `SignalState` under `serve`) watching committed decode token IDs on the CPU (<150 ns/tok, zero GPU syncs, `0.000e0` logit diff while dormant):
   - Periods `p = 1..=8`: requires `≥ 6` consecutive repeats and `≥ 18` tokens (leaves 3-row `copy-repeated` JSON untouched).
   - Periods `p = 9..=32`: requires `≥ 4` consecutive repeats and `≥ 36` tokens.
   - Periods `p = 33..=128`: requires `≥ 3` consecutive repeats and `≥ 99` tokens (catching period-55/60 bullet-list loops).
   - On detection, `CycleEscape` sets a 20-token cooldown and performs a single 4-byte H2D pulse (`5.0`) onto the existing `SignalBus("loop.l17_ema")` slot after `publish_verify_trial`, setting `Detector::CheckLive` so the very next step drops cleanly to scalar `B1` and zeroes `TOP16` for ~16 naturally decaying steps (`0.90^k`).
   - **Tiered `--loop-break` strength (`0`..`3`, default `2`):**
     - `0`: disables default `loop-escape` completely.
     - `1`: Pass-3 L17 sparse MoE sensor → `TOP16=0.0×` only (`CycleEscape-512` dormant; also reachable via `INKSPREN_CYCLE_ESCAPE=0`).
     - `2` (**default**): L17 sensor + `CycleEscape` (`p <= 128`) → `TOP16=0.0×` (conservative, `25/26` bit-exact dormancy on `AIME 2026`).
     - `3` (**opt-in**): Widens `CycleEscape` to `p <= 512` (2048-token ring; `≥ 2` consecutive verbatim repeats for `129..=512`, i.e., `258..1024` identical tokens) plus a 2-step host-sampler ban of the exact predicted cycle-continuation token (`ring[head - p]`) **only** if the exact same verbatim period `p` re-triggers a second consecutive time within `max(4p, 64)` tokens (i.e. when `TOP16=0.0×` alone failed to break a degenerate SWA attractor).

### Held-Out 30-Problem `AIME 2026` A/B Results (`IQ3_XXS`, `--effort medium`, `temp=0.7`, `seed=42`)

- **`copy-repeated` JSON dormancy:** `0` triggers, `0` fires, exact 3/3 verbatim rows.
- **`aime_2025_15` (`k=l=?` trap):** `3` `cycle-escape` ticks, `48 / 45,975` (`0.10%`) tokens damped, reached natural EOS (`116.1 tok/s` average) instead of looping past `267K` tokens.
- **Full 30-problem `AIME 2026` regression & rescue A/B:**

| Metric (`AIME 2026`, 30 problems) | Stock `loop-escape` | `loop-escape` + `CycleEscape-512` | Delta |
| :--- | ---: | ---: | ---: |
| **Solved (exact integer)** | `26/30` (`86.7%`) | **`29/30` (`96.7%`)** | **`+3` rescues, `0` regressions** |
| **Natural `end_turn` (non-capped)** | `26/30` (4 hit 65K cap) | **`30/30` (`100%`)** | **0 caps, 0 loop aborts** |
| **Total output tokens (all 30)** | `449,074` | **`344,246`** | **`-104,828` tok (`-23.3%`)** |
| **Total wall time (all 30)** | `3,189.1 s` (53.2 min) | **`2,814.4 s`** (46.9 min) | **`-374.6 s` (`-11.7%`)** |
| **Bit-exact shared solves (`0` tok diff)** | — | **`25 / 26`** (incl. `37.3K`-tok `#11`) | **strict dormancy preserved** |

Per-item rescues on the 4 previously-capped problems: `aime_2026_07` (`65,536t / 382s FAIL → 1,835t / 12.4s PASS`, `31×` faster), `aime_2026_29` (`65,536t / 431s FAIL → 32,018t / 226.9s PASS`), `aime_2026_15` (`65,536t FAIL → 95,522t / 950.4s PASS`, rescued past the 91.7K period-55 loop at `100.5 tok/s` avg with `KV8→KV4` spill), and `aime_2026_30` (`65,536t / 427.5s cap → 24,896t / 184.1s` natural `end_turn`, wrong answer `435` vs `393`). Across the 26 baseline solves, `25/26` matched to the single token (`+0` tok diff) and `#17` shifted `7,505 → 10,550` tok while still passing (`243`).

## Built-In Presets and Sibling Implants

All presets share the same CLI surface (`--patch <spec>`, repeatable, or configured in JSONC) and `HookSite` architecture (`crates/inkspren-core/src/implant/{presets.rs,manifest.rs}`):

| Preset / Spec | Hook Sites | Purpose |
| :--- | :--- | :--- |
| `loop-escape` *(default on)* | `PostMoeExperts` (L17 slot 47) + host `CycleEscape` (`p=1..=128`) → `SignalBus` → `PreAttnOutProj` (`TOP16`) | Closed-loop repetition escape (`tau = 15.274164`, `decay = 0.90`, `gt = 1.0`, `scale = 0.0`, plus exact-cycle fallback toggleable via `INKSPREN_CYCLE_ESCAPE=0`). |
| `loop-escape:static` | `PreAttnOutProj` (`TOP16`) | Wave A unconditional `0.25×` head damping (kept for ablations). |
| `loopcd[:alpha]` | `PreVisit`, `PostVisit` | Built-in `LoopCD-Hidden` pass-boundary residual guidance (default `alpha = 0.30`). |
| `policy:<path>` | `PreOutputHead` | Compiled 4-matrix ReLU finite-state policy (`inkspren policy`, up to 26 single-token ASCII codes, `16×` RMS injection). |
| `persona:<eris>,<ziz>[:mix=...]` | `PostAttnProj`, `PostAttnOutProj`, `PostMoeExperts` | Live-blendable dual `.ilora` (`ILOR0001`) adapter (`mix ∈ [0,1]`, `strength ∈ [0,3]`, `parts = all\|mlp\|attn`), merging structural + router/controller deltas into `pb_live`. |
| `imsa:<path>` | `Embed`, `PostAttnProj`, `PostAttnOutProj`, `Unembed` | Multistream channel adapter (`.imsa`, see [docs/multistream.md](multistream.md)). |
| `manifest:<path.json>` | Any | Custom `"inkling.patch.v1"` bundle combining sensors, writers, and head actuators with architecture compatibility guards. |

[^compat]: `loop-escape` attaches with `OnIncompatible::Skip` guarded by `inkling2_loop_compat()` (`arch_prefix = "inkling"`, `n_phys = 24`, `n_slot = 48`, `embed_dim = 2304`, `n_head = 24`, `head_dim = 128`, `n_experts = 128`, `top_k = 8`, `ff_dim = 1152`), so it is quantization-agnostic across `IQ3_XXS`, `IQ2`, and `Q4_K_M` Inkling 2 Mini checkpoints while silently skipping unrelated architectures.
