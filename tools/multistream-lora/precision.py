"""Native FP16 rounding in the primal, straight-through derivative."""

import torch


class _RoundHalf(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values):
        return values.to(torch.float16).float()

    @staticmethod
    def backward(ctx, grad):
        return grad


def round_half(values):
    return _RoundHalf.apply(values)
