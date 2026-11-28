"""Chronological active rows from the native seven-channel teacher schedule."""

from dataclasses import dataclass

import torch

SILENCE = 200007
VOCAB = 200058


@dataclass(frozen=True)
class Rows:
    ticks: torch.Tensor
    keys: torch.Tensor
    prev: torch.Tensor
    past: torch.Tensor
    channels: torch.Tensor
    tokens: torch.Tensor
    supervised: torch.Tensor
    targets: torch.Tensor

    def to(self, device):
        return Rows(
            *(getattr(self, name).to(device) for name in self.__dataclass_fields__)
        )

    @classmethod
    def teacher(cls, ticks, *, max_kv=1024, device="cpu"):
        if not 1 <= len(ticks) <= 128:
            raise ValueError("expected 1–128 complete teacher-forced ticks")
        feedback = (SILENCE,) * 4
        conv = [[] for _ in range(7)]
        tape, tokens, keys, past, channels, prev, labelled, targets = (
            [] for _ in range(8)
        )
        for tick, row in enumerate(ticks):
            inputs, teacher, mask = (
                row[k] for k in ("inputs", "teacher", "supervised")
            )
            if len(inputs) != 3 or len(teacher) != 4 or len(mask) != 4:
                raise ValueError("bad seven-channel teacher shape")
            if not all(type(flag) is bool for flag in mask):
                raise TypeError("supervised flags must be booleans")
            n_past = len(keys)
            for channel, token in enumerate((*inputs, *feedback)):
                if channel < 3 and (token is None or token == SILENCE):
                    continue
                if type(token) is not int or not 0 <= token < VOCAB:
                    raise ValueError("bad canonical input/feedback ID")
                index = len(tokens)
                channels.append(channel)
                tokens.append(token)
                tape.append(tick)
                past.append(n_past)
                before = conv[channel][-3:]
                prev.append([-1] * (3 - len(before)) + before)
                conv[channel].append(index)
                if token != SILENCE:
                    keys.append(index)
                if channel >= 3 and mask[channel - 3]:
                    labelled.append(index)
                    targets.append(teacher[channel - 3])
            if len(keys) > max_kv:
                raise ValueError("native compact KV cap exceeded")
            if not all(type(token) is int and 0 <= token < VOCAB for token in teacher):
                raise ValueError("bad canonical teacher ID")
            feedback = teacher
        if not labelled:
            raise ValueError("no supervised output rows")
        prev = [[len(tokens) if i == -1 else i for i in lag] for lag in prev]
        return cls(
            *(
                torch.tensor(x, dtype=torch.long, device=device)
                for x in (tape, keys, prev, past, channels, tokens, labelled, targets)
            )
        )


def conv4(x, weights, prev):
    """Per-channel lag gather; inactive rows contribute no state update."""
    padded = torch.cat((x, torch.zeros_like(x[:1])))
    older, old, recent = padded[prev].unbind(dim=1)
    return (
        weights[:, 0] * older
        + weights[:, 1] * old
        + weights[:, 2] * recent
        + weights[:, 3] * x
    )
