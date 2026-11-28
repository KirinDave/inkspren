"""Independent output cross-entropy over the real frozen 200058-way Q5_K head."""

import torch

from rows import SILENCE, VOCAB


class QuantHeadLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, silence_delta, silence_bias, target, store, chunk, cap):
        half = x.half().float()
        pred_silence = x @ silence_delta + silence_bias
        lse = x.new_full((len(x),), -torch.inf)
        target_logits = x.new_empty((len(x),))
        for first in range(0, VOCAB, chunk):
            end = min(VOCAB, first + chunk)
            weight = store.head_rows(range(first, end))
            raw = store.project(half, weight)
            if first <= SILENCE < end:
                raw[:, SILENCE - first] += pred_silence
            logits = cap * (raw / cap).tanh()
            lse = torch.logaddexp(lse, logits.logsumexp(dim=1))
            rows = ((first <= target) & (target < end)).nonzero().flatten()
            target_logits[rows] = logits[rows, target[rows] - first]
        ctx.save_for_backward(half, pred_silence, silence_delta, target, lse)
        ctx.store, ctx.chunk, ctx.cap = store, chunk, cap
        return (lse - target_logits).mean()

    @staticmethod
    def backward(ctx, grad):
        half, pred_silence, silence_delta, target, lse = ctx.saved_tensors
        dx = torch.zeros_like(half)
        for first in range(0, VOCAB, ctx.chunk):
            end = min(VOCAB, first + ctx.chunk)
            weight = ctx.store.head_rows(range(first, end))
            raw = ctx.store.project(half, weight)
            has_silence = first <= SILENCE < end
            if has_silence:
                raw[:, SILENCE - first] += pred_silence
            capped = (raw / ctx.cap).tanh()
            dl = (ctx.cap * capped - lse[:, None]).exp()
            labelled = ((first <= target) & (target < end)).nonzero().flatten()
            dl[labelled, target[labelled] - first] -= 1
            dl = dl * (1 - capped.square())
            dx += ctx.store.input_grad(dl, weight)
            if has_silence:
                dx += dl[:, SILENCE - first, None] * silence_delta
        # The native readout rounds the operand to F16. Differentiate its
        # real-valued tangent with a straight-through cast, not a rounding bin.
        return dx * (grad / len(dx)), None, None, None, None, None, None


def loss(features, rows, store, readout, *, chunk=2048, cap=30.0):
    x = features[rows.supervised] + readout[0][rows.channels[rows.supervised]]
    return QuantHeadLoss.apply(
        x, readout[1], readout[2], rows.targets, store, chunk, cap
    )
