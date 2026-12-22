# `inkspren-yesno-choice-v1`

A lightweight (**4.55 MiB**, FP32) calibrated **Yes/No & K-way Choice** decision head for frozen `Inkling-2-Mini` (`iq3`) running on [`inkspren`](https://github.com/orual/inkspren).

Instead of autoregressively decoding tokens and parsing text, `inkspren-yesno-choice-v1` reads internal hidden states (`fout`, `loop2`, `loop3`) in a single ephemeral KV-rolled-back suffix pass (`POST /v1/streams/{id}/probe`) and outputs calibrated probabilities over `K = 2..8` arbitrary options (including calibrated `Yes` / `No` queries and `[0.50, 0.50]` uncertainty detection).

## Architecture (`inkspren-head.v1`)

| Property | Value |
|---|---|
| Schema | `inkspren-head.v1` (self-contained `.safetensors` `__metadata__`) |
| Backbone | `inkling-2-mini-iq3` (`d_model = 2304`, frozen) |
| Hidden Taps | `fout`, `loop2`, `loop3` (per-tap RMSNorm + learned softmax `weighted_sum`) |
| Learned Tap Weights | `fout = 0.282` · `loop2 = 0.581` · `loop3 = 0.137` |
| Trunk | `linear` (`d_in = 2304`, `d_trunk = 2304`, RMSNorm) |
| Head | `dynamic_choice` query-option bilinear scorer (`proj_dim = 256`, `scale = 0.0625`, unary option bias, post-hoc temperature `T = 2.084`) |
| File Size | `4.55 MiB` (`4,768,448` bytes · 11 FP32 tensors) |
| Config SHA-256 | `010918f639fbca7539d0d43f06328117f847352bf179ca802d1a41243bcabadf` |

> **Why multi-tap (`fout,loop2,loop3`)?** Empirically, `Inkling-2-Mini`'s intermediate looped representation (`loop2`) carries **58.1%** of the learned decision signal. Combining `fout`, `loop2`, and `loop3` via per-tap RMSNorm + learned softmax weighting outperforms single-tap `fout` while keeping the entire head under 5 MiB.

## Quickstart with `inkspren serve`

Load the self-contained head alongside your `iq3` weights (no sidecar config required; pass `--model /path/to/Inkling-2-Mini-UD-IQ3_XXS.gguf` for a local file, default server port `8899`):

```bash
./target/release/inkspren serve \
  --model iq3 \
  --decision-head yesno=examples/decision-heads/yesno-choice-v1/head.safetensors
```

Create a stream, append context, and evaluate a zero-mutation `Yes/No` or `K`-way choice probe (the temporary probe suffix is rolled back bit-exactly via `ProbeGuard`):

```bash
# 1. Create an incremental KV stream with multi-tap capture
curl -s http://127.0.0.1:8899/v1/streams \
  -H 'content-type: application/json' \
  -d '{"stream_id":"demo","taps":["fout","loop2","loop3"],"default_head":"yesno"}'

# 2. Append context into the stream
curl -s http://127.0.0.1:8899/v1/streams/demo/append \
  -H 'content-type: application/json' \
  -d '{"text":"Status log: backup job completed with 0 errors and checksum verified.\n"}'

# 3. Evaluate a calibrated Yes/No probe (KV state is rolled back after scoring)
curl -s http://127.0.0.1:8899/v1/streams/demo/probe \
  -H 'content-type: application/json' \
  -d '{
    "head": "yesno",
    "choice": {
      "question": "Did the backup job succeed without errors?",
      "options": ["Yes", "No"]
    }
  }'
```

For `K`-way routing (`K = 2..8`), pass up to 8 option strings in `"choice.options"`:

```bash
curl -s http://127.0.0.1:8899/v1/streams/demo/probe \
  -H 'content-type: application/json' \
  -d '{
    "head": "yesno",
    "choice": {
      "question": "Which queue should handle this request?",
      "options": ["billing", "technical_support", "account_security", "general"]
    }
  }'
```

## Held-Out Evaluation (`eval_report.json`)

Trained strictly on synthetic, domain-agnostic `Yes/No` and `K`-way choice trajectories (`2,244` training probes, `327` validation/calibration probes) and evaluated on `338` held-out test probes (`235` binary `Yes/No`, `71` non-tie `K = 3..8` routing, `60` uncertainty/tie calibration traps):

### Overall Metrics

| Metric | Value |
|---|---|
| Binary `Yes/No` Accuracy (`n = 235`) | **86.8%** |
| All Non-Tie Accuracy `K = 2..8` (`n = 306`) | **85.6%** |
| Multi-Option Routing `K = 3..8` Accuracy (`n = 71`) | **81.7%** |
| ECE-15 (Equal-Width) · Adaptive ECE-15 | **0.0640** · **0.0539** |
| Brier Score · Cross-Entropy | `0.1613` · `0.4089` |
| Uncertainty Traps (`n = 60`) MAE · Brier · Mean Max Prob | **0.0878** · **0.0303** · **0.512** |

### Per-Stratum Breakdown

| Stratum | `n` (Non-Tie) | Accuracy | Brier | ECE-15 |
|---|---:|---:|---:|---:|
| `boolean_logic` | 78 (78) | **94.9%** | 0.0964 | 0.0622 |
| `vocab_lexical` | 50 (50) | **94.0%** | 0.0966 | 0.0729 |
| `format_constraint` | 50 (50) | **92.0%** | 0.1015 | 0.0800 |
| `multi_option_routing` (`K = 3..8`) | 50 (50) | **78.0%** | 0.3075 | 0.1520 |
| `numeric_temporal` | 50 (50) | **76.0%** | 0.3980 | 0.1922 |
| `uncertainty_calibration` | 60 (28) | 64.3% | **0.0303** | 0.2141 |

### Architecture Sweep (`val_cal` Selection)

Winner selected strictly on validation cross-entropy before evaluating on the held-out test set:

| Variant | Size | `val_cal` CE | `val_cal` Yes/No | `val_cal` All | `val_cal` ECE-15 |
|---|---:|---:|---:|---:|---:|
| **`linear_weighted_sum` (selected)** | **4.55 MiB** | **0.3524** | **85.3%** | **86.9%** | **0.0550** |
| `linear_concat_512` | 14.56 MiB | 0.3954 | 79.5% | 80.8% | 0.0550 |
| `swiglu_res_1_concat_512` | 17.57 MiB | 0.4048 | 82.1% | 83.8% | 0.0607 |
| `swiglu_res_1_weighted_sum_512` | 8.55 MiB | 0.4293 | 79.9% | 80.8% | 0.0607 |

## Train Your Own Custom Head

`inkspren`'s `inkspren-head.v1` format is 100% data-driven and supports arbitrary named `categorical`, `multilabel`, `binned_score`, and `dynamic_choice` heads:

1. **Prototype directly over HTTP** using `return_hidden: true` on `/v1/streams/{id}/tap`, `/append`, or `/probe` to inspect live `fout`/`loop2`/`loop3` vectors in Python before exporting weights.
2. **Extract batch training shards** with `inkspren dump-hidden --taps fout,loop2,loop3` over your own JSONL corpus.
3. **Train and calibrate** a compact FP32 head in PyTorch/NumPy, export it with `__metadata__.schema_version = "inkspren-head.v1"` and `__metadata__.heads_spec`, and mount it with `inkspren serve --decision-head my_head=head.safetensors`.

## Limitations

- Trained on synthetic domain-agnostic choice templates over `inkling-2-mini-iq3`; performance is highest on concise factual, boolean, lexical, and formatting queries and lower on multi-step arithmetic (`numeric_temporal: 76.0%`).
- Tied to the `inkling-2-mini-iq3` hidden-state geometry (`d_model = 2304`, `fout,loop2,loop3`); weights are not transferable across different base models.
- Probes are capped at `max_probe_tokens = 512` and `K = 2..8` options per call.
