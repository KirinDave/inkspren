"""Differentiable coda attention matching the native multi-stream equations."""

import math

import torch

from precision import round_half
from rows import conv4

NH = 24
NKV = 8
HD = 128
NREL = 16
EXT = 1024
QK_CLIP = 22.627416610717773
REL_CLIP = 8.0
LOG_FLOOR = 8192.0
LOG_ALPHA = 0.10000000149011612


def _tau(past, swa):
    if swa:
        return torch.ones_like(past, dtype=torch.float32)
    count = past.to(torch.float32) + 1.0
    return 1.0 + LOG_ALPHA * torch.log(torch.clamp(count / LOG_FLOOR, min=1.0))


def _dynamic_conv(x, coefficients, prev):
    """Dynamic tap order is current, recent, old, oldest in the native kernel."""
    padded = torch.cat((x, torch.zeros_like(x[:1])))
    oldest, old, recent = padded[prev].unbind(dim=1)
    current, c_recent, c_old, c_oldest = coefficients.unbind(dim=-1)
    return (
        current[..., None] * x
        + c_recent[..., None] * recent
        + c_old[..., None] * old
        + c_oldest[..., None] * oldest
    )


def _short_conv(x, static, dynamic, prev):
    flat = x.flatten(1)
    result = conv4(flat, static, prev).view_as(x)
    if dynamic is None:
        return (x + result) * (1.0 / math.sqrt(5.0))
    return (x + result + _dynamic_conv(x, dynamic, prev)) * (1.0 / 3.0)


def _clip_l2(x, limit):
    factor = torch.clamp(
        limit / (x.square().sum(dim=-1, keepdim=True).sqrt() + 1e-6), max=1.0
    )
    return x * factor


def _normalise_kv(k, v):
    k = _clip_l2(k, QK_CLIP)
    v = v * torch.rsqrt(v.square().mean(dim=-1, keepdim=True) + 1e-6)
    return k, v


def _row_attention(q, rel, sink, self_k, self_v, past_k, past_v, distances, rel_bias):
    """One row, retaining at most its compact native K/V prefix."""
    q = q.view(NKV, 3, HD)
    rel = rel.view(NKV, 3, NREL)
    sink = sink.view(NKV, 3)
    n_past = len(past_k)

    if n_past:
        pk = past_k.transpose(0, 1)
        scores = torch.einsum("ghd,gkd->ghk", q, pk)
        near = distances < EXT
        bias = rel_bias[distances.clamp(max=EXT - 1)]
        scores = scores + torch.einsum("ghi,ki->ghk", rel, bias) * near
    else:
        scores = q.new_empty((NKV, 3, 0))

    self_score = (q * self_k[:, None, :]).sum(dim=-1)
    self_score = self_score + torch.einsum("ghi,i->gh", rel, rel_bias[0])
    scores = torch.cat((scores, self_score[..., None]), dim=-1) - sink[..., None]

    # The native kernel shifts real scores by -sink and adds one zero-valued,
    # zero-score sink entry to the denominator.
    virtual_sink = scores.new_zeros((*scores.shape[:-1], 1))
    probability = torch.cat((scores, virtual_sink), dim=-1).softmax(dim=-1)[..., :-1]

    output = probability[..., -1, None] * self_v[:, None, :]
    if n_past:
        output = output + torch.einsum(
            "ghk,gkd->ghd", probability[..., :-1], past_v.transpose(0, 1)
        )
    return output.reshape(NH, HD)


def attention(
    weights, layer: int, inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor], rows
) -> torch.Tensor:
    """Return the raw WO result for physical coda ``layer`` (18 through 23).

    ``inputs`` are the already depth-mixed and RMS-normalised Q/K/V operands.
    Frozen dense projections go through ``weights.linear`` so backward can
    rematerialise their GGUF rows rather than retaining full matrices.
    """
    if not 18 <= layer < 24:
        raise ValueError(f"coda attention requires layer 18..23, got {layer}")

    prefix = f"blk.{layer}.attn_"
    swa = layer < 23
    q_input, k_input, v_input = inputs
    if swa:
        k_input = v_input = q_input

    q = round_half(weights.linear(q_input, prefix + "q.weight")).view(-1, NH, HD)
    gate = round_half(weights.linear(q_input, prefix + "gate.weight")).view(-1, NH, HD)
    rel = weights.linear(q_input, prefix + "rel.weight").view(-1, NH, NREL)
    sink = weights.linear(q_input, prefix + "sink_proj.weight").view(-1, NH)
    k = weights.linear(k_input, prefix + "k.weight").view(-1, NKV, HD)
    v = weights.linear(v_input, prefix + "v.weight").view(-1, NKV, HD)

    if swa:
        k_dynamic = v_dynamic = None
    else:
        k_dynamic = weights.linear(k_input, prefix + "k_conv_proj.weight").view(
            -1, NKV, 4
        )
        v_dynamic = weights.linear(v_input, prefix + "v_conv_proj.weight").view(
            -1, NKV, 4
        )
    k = _short_conv(k, weights(prefix + "k_conv.weight"), k_dynamic, rows.prev)
    v = _short_conv(v, weights(prefix + "v_conv.weight"), v_dynamic, rows.prev)
    k, v = _normalise_kv(k, v)

    tau = _tau(rows.past, swa).to(q.device)
    q = q * weights(prefix + "q_clip.weight")
    q = _clip_l2(q, QK_CLIP) * (tau[:, None, None] / math.sqrt(HD))
    rel = rel * weights(prefix + "rel_clip.weight")
    rel = _clip_l2(rel, REL_CLIP) * tau[:, None, None]
    rel_bias = weights(prefix + "rel_bias.weight")

    # Past compact entries use native cache precision. Each active row's own K/V
    # stays FP32 and is never made visible to another row in the same tick.
    cache_k = round_half(k[rows.keys])
    cache_v = round_half(v[rows.keys])
    key_ticks = rows.ticks[rows.keys]
    attended = []
    for row in range(len(q)):
        stop = int(rows.past[row])
        past_k = cache_k[:stop]
        past_v = cache_v[:stop]
        distances = rows.ticks[row] - key_ticks[:stop]
        if swa:
            visible = distances < EXT
            past_k = past_k[visible]
            past_v = past_v[visible]
            distances = distances[visible]
        attended.append(
            _row_attention(
                q[row],
                rel[row],
                sink[row],
                k[row],
                v[row],
                past_k,
                past_v,
                distances,
                rel_bias,
            )
        )

    gated = torch.stack(attended).flatten(1) * gate.flatten(1).sigmoid()
    return weights.linear(gated, prefix + "output.weight")
