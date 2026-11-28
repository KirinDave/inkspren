"""An opt-in exact-format, CPU BLAS projection for cold bounded operands."""

import time
from math import prod

import torch
from torch.nn import functional as F

# Candidate sets are constrained to the geometries benchmarked by check_cpu_projection.
MAX_WEIGHT_ELEMENTS = 2304 * 2304
CONTROLLER = frozenset({"gain", "forget"})


class CpuProjection:
    def __init__(self, reader, group):
        self.reader, self.group = reader, group
        self.calls = self.d2h = self.h2d = 0
        self.reload_seconds = self.compute_seconds = self.transfer_seconds = 0.0

    def wants(self, x, name, index):
        suffix = name.rsplit(".", 2)[-2]
        if self.group == "controller":
            selected = (
                index is None
                and suffix.startswith("loop_ffn_ctrl_")
                and suffix.removeprefix("loop_ffn_ctrl_") in CONTROLLER
                and x.numel() <= 4 * 64
                and x.shape[-1] == 64
            )
        else:
            selected = (
                index is not None
                and suffix in {"ffn_gate_up_exps", "ffn_down_exps"}
                and x.numel() == x.shape[-1]
            )
        if not selected:
            return False
        typ, _, shape = self.reader.packed_tensor(name, index)
        return (typ, shape) in {(0, (2304, 64)), (18, (2304, 2304)), (40, (2304, 1152))}

    def project(self, store, x, name, index, adjoint=False):
        if x.device != store.device or x.dtype != torch.float32:
            raise ValueError(
                "CPU projection expects FP32 activation on the Store device"
            )
        # Inspect the packed geometry before dequantizing. The mmap slice need
        # not be copied, and only a single bounded decoded operand is used.
        _, raw, shape = self.reader.packed_tensor(name, index)
        del raw
        if len(shape) != 2 or prod(shape) > MAX_WEIGHT_ELEMENTS:
            raise ValueError(
                f"CPU projection exceeds measured geometry: {name} {shape}"
            )
        t0 = time.monotonic()
        # Weights handles exact GGML block decoding, including the pinned IQ bridge.
        weight = torch.from_numpy(self.reader.tensor(name, index).copy())
        t1 = time.monotonic()
        source = x.to("cpu")
        t2 = time.monotonic()
        if self.group == "expert":
            # FP32 BLAS can lose cancellation accuracy on real IQ3 experts.
            weight, source = weight.double(), source.double()
        out = (source @ weight if adjoint else F.linear(source, weight)).float()
        t3 = time.monotonic()
        size = out.numel() * out.element_size()
        store.prepare_required(size)
        result = out.to(x.device)
        t4 = time.monotonic()
        self.reload_seconds += t1 - t0
        self.compute_seconds += t3 - t2
        self.transfer_seconds += t2 - t1 + t4 - t3
        self.calls += 1
        self.d2h += x.numel() * x.element_size()
        self.h2d += size
        return result

    def counters(self):
        return {
            "cpu_projection_calls": self.calls,
            "cpu_projection_d2h_bytes": self.d2h,
            "cpu_projection_h2d_bytes": self.h2d,
            "cpu_projection_reload_seconds": self.reload_seconds,
            "cpu_projection_compute_seconds": self.compute_seconds,
            "cpu_projection_transfer_seconds": self.transfer_seconds,
        }


class CpuFrozenLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, store, name, index):
        ctx.store, ctx.name, ctx.index = store, name, index
        return store.cpu_projection.project(store, x, name, index)

    @staticmethod
    def backward(ctx, grad):
        # The chosen path stays with the operation through backward even if
        # later forwards have caused unrelated residency changes.
        store = ctx.store
        dx = store.cpu_projection.project(
            store, grad, ctx.name, ctx.index, adjoint=True
        )
        return dx, None, None, None
