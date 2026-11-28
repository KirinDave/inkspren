"""Opt-in batched expert dispatch on the packed Store's device stream."""

from itertools import pairwise

import torch
from packed_store import _POINTER, _UINT, PackedStore
from routed_training import TILE
from weights import _TYPES

_EXPERT_TYPES = frozenset({12, 16, 17, 18, 20, 22, 40})
_BANK_MAX_BYTES = 512 << 20
_BANK_UPLOAD_CHUNK = 16 << 20


class GroupedPackedStore(PackedStore):
    def __init__(self, *args, automatic=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.automatic = automatic
        # Keys are the frozen model's bounded set of physical expert tensors.
        self._seen_forward = set()
        self._reusable = set()
        self.grouped_bank_hits = self.grouped_bank_misses = (
            self.grouped_bank_evictions
        ) = 0
        self.grouped_forward = self.grouped_adjoint = self.grouped_fallback = 0
        self.serial_ffns = 0
        self.grouped_bank_upload_bytes = self.grouped_bank_upload_waits = 0

    def counters(self):
        return dict(
            super().counters(),
            grouped_bank_hits=self.grouped_bank_hits,
            grouped_bank_misses=self.grouped_bank_misses,
            grouped_bank_evictions=self.grouped_bank_evictions,
            grouped_forward_dispatches=self.grouped_forward,
            grouped_adjoint_dispatches=self.grouped_adjoint,
            grouped_bank_fallbacks=self.grouped_fallback,
            routed_serial_ffns=self.serial_ffns,
            grouped_bank_upload_bytes=self.grouped_bank_upload_bytes,
            grouped_bank_upload_waits=self.grouped_bank_upload_waits,
        )

    def _on_evict(self, key):
        name, expert = key
        if expert is None and name in self._seen_forward:
            self._seen_forward.discard(name)
            self._reusable.discard(name)
            self.grouped_bank_evictions += 1

    def prefer_grouped(self, prefix, jobs):
        names = [f"{prefix}_{bank}_exps.weight" for bank in ("gate_up", "down")]
        if not self.automatic:
            return True
        possible = False
        for name in names:
            if name in self._seen_forward:
                self._reusable.add(name)
            self._seen_forward.add(name)
            key = (name, None)
            if key in self.cache:
                possible = True
            elif name in self._reusable and not possible:
                _, raw, (_, outputs, inputs) = self.reader.packed_tensor(name)
                workspace = jobs * (inputs + outputs) * 4
                possible = (
                    len(raw) <= _BANK_MAX_BYTES
                    and self.cache_bytes + len(raw) <= self.limit
                    and (
                        self.residency is None
                        or self.residency.keep_packed(
                            len(raw) + workspace, allow_trim=False
                        )
                    )
                )
        self.serial_ffns += not possible
        return possible

    def _try_bank(self, name, raw, count, *, adjoint):
        key = (name, None)
        cached = key in self.cache
        if cached:
            self.grouped_bank_hits += 1
        else:
            self.grouped_bank_misses += 1
        if not adjoint and not self.automatic:
            self._seen_forward.add(name)
        if self.automatic and not cached and (adjoint or name not in self._reusable):
            return None
        bank = self._encode(
            key,
            raw,
            resident_only=True,
            allow_trim=not self.automatic,
            upload_chunk=_BANK_UPLOAD_CHUNK,
        )
        if bank is not None and not cached:
            for i in range(count):
                if (name, i) in self.cache:
                    self._evict((name, i))
        return bank

    def _project_slices(self, x, name, bounds, out, *, adjoint):
        op = self.input_grad if adjoint else self.project
        # Only placement fallback reads route metadata back. Within each expert,
        # jobs are still contiguous and results retain their original slot map.
        for expert, (first, end) in enumerate(pairwise(bounds.tolist())):
            if first < end:
                weight = self.matrix(name, expert)
                out[first:end].copy_(op(x[first:end], weight))

    def project_expert_tiles(self, x, name, routes, *, adjoint):
        self.ops.check_stream()
        typ, raw, shape = self.reader.packed_tensor(name)
        count, outputs, inputs = shape
        if typ not in _EXPERT_TYPES:
            raise ValueError(f"unsupported grouped packed expert type {typ}: {name}")
        _, block_bytes, block_values = _TYPES[typ]
        if count != routes.expert_count or inputs % block_values:
            raise ValueError(f"grouped bank dimensions disagree with routes: {name}")
        expert_bytes = outputs * (inputs // block_values) * block_bytes
        if not (
            0 < inputs * outputs <= 0xFFFFFFFF
            and 0 < len(raw) <= _BANK_MAX_BYTES
            and len(raw) == count * expert_bytes
        ):
            raise ValueError(f"invalid grouped packed bank size: {name}")
        depth, width = (outputs, inputs) if adjoint else (inputs, outputs)
        jobs = routes.assignment.numel()
        if (
            x.shape != (jobs, depth)
            or x.dtype != torch.float32
            or x.device != self.device
        ):
            raise ValueError(
                "grouped projection expects contiguous FP32 jobs on the Store device"
            )
        self.prepare_required(
            ((0 if x.is_contiguous() else x.numel()) + jobs * width) * 4
        )
        x = x.contiguous()
        out = x.new_empty((jobs, width))
        tile_count = routes.tiles.shape[0]
        if tile_count > 65535:
            raise ValueError("grouped projection exceeds the portable grid-y limit")
        if tile_count:
            before, waits = self.uploaded, self.waits
            bank = self._try_bank(name, raw, count, adjoint=adjoint)
            if bank is None:
                self.grouped_fallback += 1
                self._project_slices(x, name, routes.bounds, out, adjoint=adjoint)
                return out
            self.grouped_bank_upload_bytes += self.uploaded - before
            self.grouped_bank_upload_waits += self.waits - waits
            op = "input_grad" if adjoint else "forward"
            self.ops.submit(
                f"ink_expert_{op}_{typ}",
                ((width + TILE - 1) // TILE, tile_count, 1),
                (TILE, TILE, 1),
                _POINTER(x.data_ptr()),
                _POINTER(bank.data_ptr()),
                _POINTER(out.data_ptr()),
                _POINTER(routes.tiles.data_ptr()),
                _UINT(inputs),
                _UINT(outputs),
                _UINT(expert_bytes),
            )
            if adjoint:
                self.grouped_adjoint += 1
            else:
                self.grouped_forward += 1
        return out
