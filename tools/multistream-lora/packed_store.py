"""Frozen packed-weight projection on the trainer's existing GPU stream."""

import ctypes as ct
import time
from collections import OrderedDict
from dataclasses import dataclass
from math import prod
from pathlib import Path

import torch
from suffix import FrozenLinear
from weights import _TYPES

_POINTER = ct.c_void_p
_UINT = ct.c_uint32
_PARAMS = ct.POINTER(_POINTER)
MAX_ELEMENTS = 16 * 1024 * 1024
MAX_PACKED_BYTES = MAX_ELEMENTS * 4
FUSED_TYPES = frozenset({8, 12, 13, 14, 16, 17, 18, 20, 22, 40})
TYPES = FUSED_TYPES | {0, 1, 30}


@dataclass(frozen=True)
class PackedMatrix:
    encoded: torch.Tensor
    typ: int
    shape: tuple[int, int]


def _check(status, operation):
    if status:
        raise RuntimeError(f"packed GPU {operation} failed (driver status {status})")


class Module:
    def __init__(self, path, device):
        self.device = torch.device(device)
        self.stream = torch.cuda.current_stream(self.device)
        # Link HIP symbols from the wheel already owning these tensor allocations.
        # Loading a host HIP module could instead initialise a second ROCm runtime.
        if torch.version.hip:
            library, prefix = ct.CDLL(torch._C.__file__), "hip"
        else:
            library, prefix = ct.CDLL("libcuda.so.1"), "cu"
        self.library = library
        load = getattr(library, prefix + "ModuleLoad")
        load.argtypes = (ct.POINTER(_POINTER), ct.c_char_p)
        self.lookup = getattr(library, prefix + "ModuleGetFunction")
        self.lookup.argtypes = (ct.POINTER(_POINTER), _POINTER, ct.c_char_p)
        self.launch = getattr(
            library,
            prefix + ("ModuleLaunchKernel" if prefix == "hip" else "LaunchKernel"),
        )
        self.launch.argtypes = (_POINTER, *([_UINT] * 7), _POINTER, _PARAMS, _PARAMS)
        self.unload = getattr(library, prefix + "ModuleUnload")
        self.unload.argtypes = (_POINTER,)
        self.module = _POINTER()
        self.functions = {}
        with torch.cuda.device(self.device):
            _check(
                load(ct.byref(self.module), bytes(Path(path).resolve())), "load module"
            )

    def check_stream(self):
        if torch.cuda.current_stream(self.device) != self.stream:
            raise RuntimeError("packed Store must stay on its original training stream")

    def submit(self, name, grid, block, *args):
        self.check_stream()
        if name not in self.functions:
            function = _POINTER()
            _check(
                self.lookup(ct.byref(function), self.module, name.encode()),
                f"resolve {name}",
            )
            self.functions[name] = function
        pointers = (_POINTER * len(args))(*(ct.addressof(a) for a in args))
        _check(
            self.launch(
                self.functions[name],
                *grid,
                *block,
                0,
                self.stream.cuda_stream,
                pointers,
                None,
            ),
            name,
        )

    def decode(self, typ, packed, result):
        n = result.numel()
        if n:
            self.submit(
                f"ink_decode_{typ}",
                ((n + 255) // 256, 1, 1),
                (256, 1, 1),
                _POINTER(packed.data_ptr()),
                _POINTER(result.data_ptr()),
                _UINT(n),
            )

    def project(self, x, weight, adjoint=False):
        outputs, inputs = weight.shape
        k, n = (outputs, inputs) if adjoint else (inputs, outputs)
        if x.dtype != torch.float32 or x.shape[-1] != k or x.device != self.device:
            raise ValueError(
                "packed projection expects FP32 activation on the Store device with matching width"
            )
        x = x.contiguous()
        rows = x.numel() // k
        out = x.new_empty((*x.shape[:-1], n))
        if rows:
            entry = "ink_packed_input_grad" if adjoint else "ink_packed_forward"
            if isinstance(weight, PackedMatrix):
                entry += f"_{weight.typ}"
                weight = weight.encoded
            self.submit(
                entry,
                ((n + 15) // 16, (rows + 15) // 16, 1),
                (16, 16, 1),
                _POINTER(x.data_ptr()),
                _POINTER(weight.data_ptr()),
                _POINTER(out.data_ptr()),
                _UINT(rows),
                _UINT(inputs),
                _UINT(outputs),
            )
        return out

    def close(self):
        with torch.cuda.device(self.device):
            self.stream.synchronize()
            _check(self.unload(self.module), "unload module")


class PackedStore:
    def __init__(
        self, reader, device, cache_bytes, module, *, fused=False, residency=None
    ):
        self.reader, self.device = reader, torch.device(device)
        self.ops = Module(module, self.device)
        self.fused = fused
        self.residency = residency
        self.limit = cache_bytes
        self.cache = OrderedDict()
        self.cache_bytes = 0
        self.host = [None, None]
        self.retire = [None, None]
        self.host_index = 0
        self.encoded = None
        self.decoded = None
        self.uploaded = self.decodes = self.hits = self.misses = self.waits = 0
        self.fused_forward = self.fused_adjoint = self.staged_forward = (
            self.staged_adjoint
        ) = 0
        self.decoded_bytes = self.staged_operand_bytes = self.fused_operand_bytes = 0
        self.evicted = self.evicted_bytes = 0
        self.upload_submit_seconds = 0.0
        if residency is not None:
            residency.bind_store(self._trim, self._recycle, lambda: self.cache_bytes)

    def _on_evict(self, key):
        pass

    def _evict(self, key):
        size = self.cache.pop(key).numel()
        self.cache_bytes -= size
        self.evicted += 1
        self.evicted_bytes += size
        self._on_evict(key)
        return size

    def _trim(self, remove):
        while remove > 0 and self.cache:
            remove -= self._evict(next(iter(self.cache)))

    def _recycle(self):
        self._trim(self.cache_bytes)
        self.encoded = self.decoded = None

    def prepare_required(self, size):
        if self.residency is not None:
            self.residency.prepare_required(size)

    @staticmethod
    def _capacity(size, maximum):
        if not 0 <= size <= maximum:
            raise ValueError(
                f"packed Store operand exceeds bounded scratch: {size} > {maximum}"
            )
        return 1 << (max(1, size) - 1).bit_length()

    def _upload(self, raw, dest):
        started = time.monotonic()
        i = self.host_index
        self.host_index = 1 - i
        if self.retire[i] is not None and not self.retire[i].query():
            self.retire[i].synchronize()
            self.waits += 1
        count = len(raw)
        if self.host[i] is None or self.host[i].numel() < count:
            self.host[i] = torch.empty(
                self._capacity(count, MAX_PACKED_BYTES),
                dtype=torch.uint8,
                pin_memory=True,
            )
        stage = self.host[i][:count]
        memoryview(stage.numpy()).cast("B")[:] = raw
        dest.copy_(stage, non_blocking=True)
        event = self.retire[i] = self.retire[i] or torch.cuda.Event()
        event.record(self.ops.stream)
        self.uploaded += count
        self.upload_submit_seconds += time.monotonic() - started

    def _encode(
        self,
        key,
        raw,
        *,
        resident_only=False,
        allow_trim=True,
        upload_chunk=MAX_PACKED_BYTES,
    ):
        if key in self.cache:
            self.cache.move_to_end(key)
            self.hits += 1
            return self.cache[key]
        self.misses += 1
        size = len(raw)
        cache_fits = (
            size <= self.limit if allow_trim else self.cache_bytes + size <= self.limit
        )
        keep = cache_fits and (
            self.residency is None
            or self.residency.keep_packed(size, allow_trim=allow_trim)
        )
        if keep:
            self._trim(self.cache_bytes + size - self.limit)
            try:
                encoded = torch.empty(size, dtype=torch.uint8, device=self.device)
            except torch.OutOfMemoryError:
                if not resident_only:
                    raise
                return None
        elif resident_only:
            return None
        else:
            if self.encoded is None or self.encoded.numel() < size:
                self.encoded = None
                capacity = self._capacity(size, MAX_PACKED_BYTES)
                self.prepare_required(capacity)
                self.encoded = torch.empty(
                    capacity, dtype=torch.uint8, device=self.device
                )
            encoded = self.encoded[:size]
        for first in range(0, size, upload_chunk):
            end = min(first + upload_chunk, size)
            self._upload(raw[first:end], encoded[first:end])
        if keep:
            self.cache[key] = encoded
            self.cache_bytes += size
        return encoded

    def _load(self, key, read, *, scratch, project=False):
        self.ops.check_stream()
        # Only raw device weights are cached. A mutable decoded matrix never escapes
        # into the autograd graph; direct small operands have independent ownership.
        typ, raw, shape = read()
        elements = prod(shape)
        label, block_bytes, block_values = _TYPES[typ]
        if typ not in TYPES:
            raise ValueError(f"packed GPU Store has no native {label} decoder")
        if (
            elements % block_values
            or len(raw) != elements // block_values * block_bytes
        ):
            raise ValueError(f"malformed packed {label} operand {key}")
        capacity = self._capacity(elements, MAX_ELEMENTS)
        if not elements:
            return torch.empty(shape, dtype=torch.float32, device=self.device)
        encoded = self._encode(key, raw)
        if (
            project
            and self.fused
            and typ in FUSED_TYPES
            and len(shape) == 2
            and shape[1] % block_values == 0
        ):
            return PackedMatrix(encoded, typ, shape)
        if scratch:
            if self.decoded is None or self.decoded.numel() < elements:
                self.decoded = None
                self.prepare_required(capacity * 4)
                self.decoded = torch.empty(
                    capacity, dtype=torch.float32, device=self.device
                )
            out = self.decoded[:elements].view(shape)
        else:
            self.prepare_required(elements * 4)
            out = torch.empty(shape, dtype=torch.float32, device=self.device)
        self.ops.decode(typ, encoded, out)
        self.decodes += 1
        self.decoded_bytes += elements * 4
        return out

    def __call__(self, name, index=None):
        return self._load(
            (name, index), lambda: self.reader.packed_tensor(name, index), scratch=False
        )

    def matrix(self, name, index):
        return self._load(
            (name, index),
            lambda: self.reader.packed_tensor(name, index),
            scratch=True,
            project=True,
        )

    def _head(self, ids, *, project):
        key = ids if isinstance(ids, range) else tuple(ids)
        return self._load(
            ("output.weight", key),
            lambda: self.reader.packed_rows("output.weight", ids),
            scratch=True,
            project=project,
        )

    def head_rows(self, ids):
        return self._head(ids, project=False)

    def head_matrix(self, ids):
        return self._head(ids, project=True)

    def _project(self, x, weight, *, adjoint):
        n, k = weight.shape
        if adjoint:
            n, k = k, n
        extra = (0 if x.is_contiguous() else x.numel()) + x.numel() // k * n
        self.prepare_required(extra * 4)
        out = self.ops.project(x, weight, adjoint=adjoint)
        if out.numel():
            if isinstance(weight, PackedMatrix):
                self.fused_forward += not adjoint
                self.fused_adjoint += adjoint
                self.fused_operand_bytes += weight.encoded.numel()
            else:
                self.staged_forward += not adjoint
                self.staged_adjoint += adjoint
                self.staged_operand_bytes += weight.numel() * weight.element_size()
        return out

    def project(self, x, weight):
        return self._project(x, weight, adjoint=False)

    def input_grad(self, dy, weight):
        return self._project(dy, weight, adjoint=True)

    def linear(self, x, name, index=None):
        return FrozenLinear.apply(x, self, name, index)

    def counters(self):
        return {
            "cached_weight_bytes": self.cache_bytes,
            "packed_scratch_bytes": 0 if self.encoded is None else self.encoded.numel(),
            "decoded_scratch_bytes": 0
            if self.decoded is None
            else self.decoded.numel() * 4,
            "pinned_staging_bytes": sum(x.numel() for x in self.host if x is not None),
            "decode_cpu_seconds": 0.0,
            "weight_transfer_bytes": self.uploaded,
            "packed_upload_submit_seconds": self.upload_submit_seconds,
            "weight_cache_hits": self.hits,
            "weight_cache_misses": self.misses,
            "packed_decode_dispatches": self.decodes,
            "packed_staging_waits": self.waits,
            "fused_forward_dispatches": self.fused_forward,
            "fused_adjoint_dispatches": self.fused_adjoint,
            "staged_forward_dispatches": self.staged_forward,
            "staged_adjoint_dispatches": self.staged_adjoint,
            "decoded_bytes_written": self.decoded_bytes,
            "staged_operand_bytes": self.staged_operand_bytes,
            "fused_operand_bytes": self.fused_operand_bytes,
            "packed_evictions": self.evicted,
            "packed_evicted_bytes": self.evicted_bytes,
            **(self.residency.counters() if self.residency else {}),
        }

    def close(self):
        try:
            self.ops.close()
        finally:
            if self.residency is not None:
                self.residency.unbind_store()
