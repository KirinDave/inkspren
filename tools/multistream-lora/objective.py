"""Full-vocabulary softcapped cross-entropy over the frozen Q5_K output head."""

import torch
from rows import SILENCE, VOCAB


def _head_tape(x, store):
    residency = getattr(store, "residency", None)
    if residency is None:
        return None, None
    words = len(x) * VOCAB
    lease = residency.try_retain(words * x.element_size())
    if lease is None:
        return None, None
    try:
        return x.new_empty(words), lease
    except torch.OutOfMemoryError:
        lease.close()
        return None, None


def _chunk(tape, rows, first, end):
    # Chunk-major layout keeps the ragged last chunk contiguous without padding.
    return tape[rows * first : rows * end].view(rows, end - first)


def _local_targets(target, first, end):
    local = target[:, None] - first
    return local.clamp(0, end - first - 1), (0 <= local) & (local < end - first)


def _project(store, half, weight, pred_silence, first, end, cap):
    raw = store.project(half, weight)
    if first <= SILENCE < end:
        raw[:, SILENCE - first] += pred_silence
    return raw.div_(cap).tanh_()


class QuantHeadLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, silence_delta, silence_bias, target, store, chunk, cap, retain):
        half = x.half().float()
        pred_silence = x @ silence_delta + silence_bias
        tape, lease = _head_tape(x, store) if retain else (None, None)
        ctx.tape, ctx.lease = tape, lease
        lse = x.new_full((len(x),), -torch.inf)
        target_logits = x.new_zeros((len(x), 1))
        for first in range(0, VOCAB, chunk):
            end = min(VOCAB, first + chunk)
            weight = store.head_matrix(range(first, end))
            capped = _project(store, half, weight, pred_silence, first, end, cap)
            if tape is not None:
                _chunk(tape, len(x), first, end).copy_(capped)
            logits = cap * capped
            lse = torch.logaddexp(lse, logits.logsumexp(dim=1))
            indices, valid = _local_targets(target, first, end)
            target_logits = torch.where(valid, logits.gather(1, indices), target_logits)
        ctx.save_for_backward(
            half,
            pred_silence,
            silence_delta,
            target,
            lse,
            x if ctx.needs_input_grad[1] else None,
        )
        ctx.store, ctx.chunk, ctx.cap = store, chunk, cap
        ctx.bias_shape = silence_bias.shape
        return (lse - target_logits[:, 0]).mean()

    @staticmethod
    def backward(ctx, grad):
        half, pred_silence, silence_delta, target, lse, x = ctx.saved_tensors
        tape = ctx.tape
        dx = torch.zeros_like(half)
        for first in range(0, VOCAB, ctx.chunk):
            end = min(VOCAB, first + ctx.chunk)
            weight = ctx.store.head_matrix(range(first, end))
            if tape is None:
                capped = _project(
                    ctx.store, half, weight, pred_silence, first, end, ctx.cap
                )
            else:
                capped = _chunk(tape, len(half), first, end)
            dl = (ctx.cap * capped - lse[:, None]).exp()
            indices, valid = _local_targets(target, first, end)
            dl.scatter_(1, indices, dl.gather(1, indices) - valid.to(dl.dtype))
            dl = dl * (1 - capped.square())
            dx += ctx.store.input_grad(dl, weight)
            if first <= SILENCE < end:
                ds = dl[:, SILENCE - first]
                dx += ds[:, None] * silence_delta
        scale = grad / len(dx)
        delta_grad = (ds @ x) * scale if x is not None else None
        bias_grad = (
            (ds.sum() * scale).reshape(ctx.bias_shape)
            if ctx.needs_input_grad[2]
            else None
        )
        # The frozen projection uses a straight-through F16 cast; the silence
        # delta path above uses the original FP32 operand.
        return dx * scale, delta_grad, bias_grad, None, None, None, None, None


def loss(features, rows, store, readout, *, chunk=2048, cap=30.0):
    x = features[rows.supervised] + readout[0][rows.channels[rows.supervised]]
    retain = torch.is_grad_enabled() and any(v.requires_grad for v in (x, *readout[1:]))
    return QuantHeadLoss.apply(
        x, readout[1], readout[2], rows.targets, store, chunk, cap, retain
    )
