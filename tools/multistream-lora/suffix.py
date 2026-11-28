"""Differentiable layer-17/47 WO suffix for canonical frozen Inkling weights.

Uses the Work151 equation and tick topology. Dequantized FP32 matrix operations are
not bitwise HIP emulation; zero-adapter native parity is a required gate.
"""

import math
import time
from collections import OrderedDict

import torch
from precision import round_half
from routed_training import ordered_sum, routed_projections
from rows import SILENCE, conv4
from torch import nn
from torch.nn import functional as F


class FrozenLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, read, name, index):
        ctx.read, ctx.name, ctx.index = read, name, index
        return read.project(x, read.matrix(name, index))

    @staticmethod
    def backward(ctx, grad):
        return (
            ctx.read.input_grad(grad, ctx.read.matrix(ctx.name, ctx.index)),
            None,
            None,
            None,
        )


def rms(x, weight=None, eps=1e-6):
    normed = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)
    return normed if weight is None else normed * weight


def depth(states, query):
    stack = rms(torch.stack(states, dim=1))
    q = query.reshape(-1, stack.shape[-1])
    prob = ((stack @ q.T) / math.sqrt(stack.shape[-1])).softmax(dim=1)
    return (prob.transpose(1, 2) @ stack).unbind(dim=1)


def ctrl(u, m, store, layer):
    prefix = f"blk.{layer}.loop_ffn_ctrl"
    gh = store.linear(torch.cat((rms(u), rms(m)), dim=-1), f"{prefix}_down.weight")
    gh = round_half(gh)
    gain = store.linear(gh, f"{prefix}_gain.weight").tanh()
    forget = store.linear(gh, f"{prefix}_forget.weight").tanh()
    return u - forget * u + gain * m


def post(raw, residual, weights, rows):
    return residual + (raw + conv4(raw, weights, rows.prev)) * (1 / math.sqrt(5))


def routed_ffn(
    store, layer, x, scale=8.0, beta=4.0, linear_beta=25.0, *, observe_mixture=None
):
    p = f"blk.{layer}.ffn"
    scores = store.linear(x, f"{p}_gate_inp.weight").sigmoid()
    order = (scores + store(f"blk.{layer}.exp_probs_b.bias")).argsort(
        dim=-1, descending=True, stable=True
    )[:, :8]
    selected = scores.gather(1, order)
    total = selected[:, 0]
    for ordinal in range(1, 8):
        total = total + selected[:, ordinal]
    coeff = scale * selected / (total[:, None] + 1e-20)
    # An expert selection is discrete; gradients flow through the selected sigmoid
    # scores and all chosen projection/activation operations, not the indices.
    scaled = layer < 20
    gu_scale = store(f"{p}_gate_up_exps.scale") if scaled else None
    down_scale = store(f"{p}_down_exps.scale") if scaled else None

    def activate(gu):
        g, u = gu.chunk(2, dim=-1)
        return (
            beta
            * (g / beta).tanh()
            * g.sigmoid()
            * (linear_beta * (u / linear_beta).tanh())
        )

    prefer = getattr(store, "prefer_grouped", None)
    if getattr(store, "project_expert_tiles", None) is not None and (
        prefer is None or prefer(p, order.numel())
    ):
        return routed_projections(
            store,
            p,
            x,
            order,
            coeff,
            scores.shape[-1],
            gu_scale,
            down_scale,
            activate,
            observe_mixture,
        )
    slots = torch.zeros((*order.shape, x.shape[-1]), dtype=x.dtype, device=x.device)
    operands = torch.empty_like(slots) if observe_mixture is not None else None
    for expert in order.detach().unique(sorted=True).tolist():
        indices, route_slot = (order == expert).nonzero(as_tuple=True)
        gu = store.linear(x[indices], f"{p}_gate_up_exps.weight", expert)
        if gu_scale is not None:
            gu = gu * gu_scale[expert]
        v = store.linear(activate(gu), f"{p}_down_exps.weight", expert)
        if down_scale is not None:
            v = v * down_scale[expert]
        slots[indices, route_slot] = v * coeff[indices, route_slot, None]
        if operands is not None:
            operands[indices, route_slot] = v.detach()
    if observe_mixture is not None:
        observe_mixture(order, coeff, operands)
    return ordered_sum(slots)


class Store:
    """Frozen operand rematerialization: backward rereads packed rows/expert slices."""

    def __init__(self, reader, device="cpu", cache_bytes=0):
        self.reader = reader
        self.device = torch.device(device)
        self.cache = OrderedDict()
        self.limit = cache_bytes
        self.bytes = 0
        self.decode_s = self.transfer_s = 0.0
        self.transferred = self.hits = self.misses = 0

    def _load(self, key, read):
        if key in self.cache:
            self.cache.move_to_end(key)
            self.hits += 1
            return self.cache[key]
        self.misses += 1
        t0 = time.monotonic()
        value = torch.from_numpy(read().copy())
        self.decode_s += time.monotonic() - t0
        if self.device.type == "cuda":
            size = value.numel() * value.element_size()
            while size <= self.limit and self.bytes + size > self.limit:
                _, evicted = self.cache.popitem(last=False)
                self.bytes -= evicted.numel() * evicted.element_size()
                del evicted
            t0 = time.monotonic()
            value = value.to(self.device)
            self.transfer_s += time.monotonic() - t0
            self.transferred += size
            if size <= self.limit:
                self.bytes += size
                self.cache[key] = value
        return value

    def __call__(self, name, index=None):
        return self._load((name, index), lambda: self.reader.tensor(name, index))

    def head_rows(self, ids):
        if isinstance(ids, range):
            return self._load(
                ("output.weight", ids), lambda: self.reader.rows("output.weight", ids)
            )
        return torch.from_numpy(self.reader.rows("output.weight", ids).copy()).to(
            self.device
        )

    def counters(self):
        return {
            "cached_weight_bytes": self.bytes,
            "decode_cpu_seconds": self.decode_s,
            "weight_transfer_seconds": self.transfer_s,
            "weight_transfer_bytes": self.transferred,
            "weight_cache_hits": self.hits,
            "weight_cache_misses": self.misses,
        }

    matrix = __call__
    head_matrix = head_rows

    @staticmethod
    def project(x, weight):
        return F.linear(x, weight)

    @staticmethod
    def input_grad(dy, weight):
        return dy @ weight

    def linear(self, x, name, index=None):
        return FrozenLinear.apply(x, self, name, index)


class LateWo(nn.Module):
    def __init__(self, rank, alpha, generator):
        super().__init__()
        self.alpha = alpha
        self.rank = rank
        self.a = nn.Parameter(
            torch.empty(rank, 3072).uniform_(
                -1 / math.sqrt(3072), 1 / math.sqrt(3072), generator=generator
            )
        )
        self.b = nn.Parameter(torch.zeros(2304, rank))

    def forward(self, x):
        # Exported weights and LoRA input are F16. Torch casts use a
        # straight-through gradient; exact rounding has no useful derivative.
        return F.linear(
            F.linear(round_half(x), round_half(self.a)) * (self.alpha / self.rank),
            round_half(self.b),
        )


def step_ffn(store, layer, bank, mid, rows, message=None):
    p = f"blk.{layer}."
    (u,) = depth((*bank, mid), store(p + "ffn_res_query.weight"))
    if message is not None:
        u = ctrl(u, message, store, layer)
    x = rms(u, store(p + "ffn_norm.weight"))
    raw = routed_ffn(store, layer, x)
    return post(raw, mid, store(p + "ffn_post_conv.weight"), rows)


def suffix(store, rows, cut, lora, attention, observe=None):
    """All downstream active rows/ticks; no detach between coda visits or ticks."""
    layer = 17
    bank = list(cut["bank"].unbind(dim=1))
    raw = cut["raw_wo"] + lora(cut["input_wo"])
    mid = post(
        raw, cut["attention_residual"], store("blk.17.attn_post_conv.weight"), rows
    )
    current = step_ffn(store, layer, bank, mid, rows, cut["mlp_message"])
    if observe is not None:
        observe(47, current)
    bank[-1] = bank[-1] + 0.30 * (bank[-1] - cut["loopcd_mid_reference"])
    current = current + 0.30 * (current - cut["loopcd_end_reference"])
    for layer in range(18, 24):
        p = f"blk.{layer}."
        mixed = depth((*bank, current), store(p + "attn_res_query.weight"))
        if len(mixed) == 1:
            (q,) = mixed
            normed = (rms(q, store(p + "attn_norm.weight")),) * 3
        else:
            normed = tuple(
                rms(q, store(p + f"attn_{name}_inp_norm.weight"))
                for name, q in zip("qkv", mixed, strict=True)
            )
        raw = attention(store, layer, normed, rows)
        residual = current
        if layer == 18:
            bank.append(current)
            residual = 0
        mid = post(raw, residual, store(p + "attn_post_conv.weight"), rows)
        current = step_ffn(store, layer, bank, mid, rows)
        if observe is not None:
            observe(layer, current)
    (hidden,) = depth((*bank, current), store("output_res_query.weight"))
    return rms(hidden, store("output_norm.weight"))


def project(hidden, row_channels, head, head_ids, readout, *, matmul=F.linear):
    selected = hidden + readout[0][row_channels]
    logits = matmul(round_half(selected), head)
    sid = head_ids == SILENCE
    logits = logits + (selected @ readout[1] + readout[2])[:, None] * sid
    return logits
