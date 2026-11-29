# Packed trainer memory residency

This note explains how the packed GPU weight store manages VRAM, host offloading, and out-of-memory retries during LoRA training.

## Device budget and packed cache

Pass `--device-budget-mib N` (packed GPU store only) to set a soft target for live PyTorch allocator bytes, while `--cache-gib` continues to cap packed weight residency. The store caches recently used packed operands and reads misses from the memory-mapped GGUF through its two fenced upload slots—it never caches decoded FP32 matrices.

Treat `--device-budget-mib` as a target, not a hard per-process or device-wide ceiling: required tensors, allocator reservations, driver workspaces, and other GPU occupancy can still exceed it. Required allocations (projection outputs, contiguous inputs, decoded and packed scratch, reloaded saved tensors, and AdamW state) can evict cached packed weights and will still be attempted. For optional state, a head loss can call `store.residency.try_retain(bytes)`, which allocates immediately on the same device, attaches the lease to the autograd graph, and rematerializes the tensor cleanly on a miss. Actual allocator headroom—not a separate sum of lease sizes—decides what fits.

## Host offloading for saved tensors

Pass `--saved-host-mib M` to cap how many bytes of saved autograd tensors can be copied to pageable host RAM when the GPU is under memory pressure. Detached-prefix, forward, gradient, and optimizer semantics don't change. This works like PyTorch's `save_on_cpu` exact-value copies, except it enforces a byte cap and picks which tensors to offload (and it isn't activation checkpointing, which recomputes forward regions and owns its own nested hooks). The cap excludes the GGUF `mmap` page cache and the bounded pinned upload slots. If host offload capacity fills up, the graph keeps the tensor on the GPU and logs the refused bytes. Under memory pressure, there are no timing guarantees.

## Out-of-memory retries

Only `torch.OutOfMemoryError` thrown during an uncommitted forward or backward pass can trigger a retry. When that happens, the planner drops partial gradients, evicts cached packed weights, frees inactive scratch, sets optional retention to zero, restores host and device RNG state, and retries once.

The optimizer step sits outside that retry boundary: a failed optimizer step is terminal and never replayed, and earlier committed updates or exported files are never overwritten. Output records log which phase ran and whether it finished. Backends must return detached results out of the retry closure and keep reporting and weight updates outside it. There is no model-wide CPU fallback.

## Why projections stay on the GPU

`check_cpu_projection.py` benchmarks fresh packed GPU uploads, cached packed GPU operands, and CPU BLAS on the same GGUF slices (including `mmap`/decode reloads and activation or gradient transfers between host and device, with FP64 accumulation in CPU expert BLAS to preserve accuracy on high-cancellation weights). None of the tested forward or backward pairs beat even a cold GPU upload, so the trainer never routes projections to the CPU.
