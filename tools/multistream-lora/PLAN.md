# CPU autograd for a pass-specific Inkling `wo` adapter

This note describes the initial CPU autograd smoke test for training a pass-specific LoRA adapter on Inkling's attention output projection (`wo`).

## Scope and frozen inputs

Use the canonical native `IQ3` GGUF and the frozen marked-schedule readout-only IMSA. Keep that schedule fixed before any calibration or evaluation runs so model selection never leaks into held-out evaluation.

Train a rank-2 LoRA (`A`/`B`) on physical `layers.17.wo` for the third loop pass only (zero-based pass `2`, slot `47`); pass planes `0` and `1` stay frozen at zero. For this first bounded measurement, use the complete released `mini-route` training episode, which has user input and independent per-lane supervision masks. Treat this as a first-step smoke test, not coverage of tool or peer inputs. Held-out free-running comparisons and later quality evaluations stay strictly separate.

## Forward capture and CPU backward pass

The native GPU probe captures the exact frozen prefix through attention combine at slot `47`, including raw `wo`, residual and depth states, the previous-pass MLP message, and the original first-pass Hidden reference. None of the trainable parameters affect this prefix on a teacher-forced tape.

The CPU PyTorch graph differentiates everything after that cut: slot `47`'s post-attention convolution, the controller and FFN, the Hidden transition, coda visits `18`–`23`, the final normalized depth mix, and real `Q5_K` full-vocabulary cross entropy. Unroll every tick of the episode so earlier compact K/V entries stay in the graph and channel-local convolutions gather the last three active rows. Sibling channels can't affect a same-tick output; teacher feedback from the current tick takes effect on the next tick.

Frozen weights are decoded one matrix or expert at a time and reread during backward rather than materialized as a full 26B FP32 model. Adapter FP16 casts use a standard straight-through estimator, and discrete top-k routing differentiates only through the selected branch. Because GGUF dequantization plus FP32 BLAS uses a different reduction order from HIP, don't claim bitwise fidelity just because the equations match.

## Parity gates and optimizer steps

Before running any optimizer update, compare zero-LoRA CPU coda states and candidate logits against actual ROCm output:

- At most `1%` relative RMS error on each visit.
- At most `0.15` maximum absolute error on candidate raw logits.

If a gate fails, keep the failure record and fix the underlying mismatch rather than loosening tolerances after seeing results.

Once zero-LoRA parity passes, run two measured AdamW steps (`seed=1592026`, `lr=0.001`, weight decay `0`, `alpha=rank`, `B` initialized to zero). Verify that `B` gets a gradient and update on step 1, both `A` and `B` update on step 2, the loss stays finite, and the exported adapter is nonzero.

Measure host memory via `/proc/self/clear_refs` mode `5` and `VmHWM` per phase. Because CPU PyTorch allocates no VRAM, report host RSS separately from native GPU trace/load/reload memory instead of calling it GPU training memory. Native replay of the learned adapter must pass its effect and path checks before running any free-running comparisons.

## Boundaries

Don't download the full official checkpoint, materialize unquantized weights, or extrapolate claims about trained routing from a smoke step or arithmetic check.
