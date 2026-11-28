"""Frozen packed-weight projection on the trainer's existing GPU stream."""

import ctypes as ct
from collections import OrderedDict
from math import prod
from pathlib import Path

import torch
from cpu_projection import CpuFrozenLinear
from suffix import FrozenLinear
from weights import _TYPES

_POINTER = ct.c_void_p
_UINT = ct.c_uint32
_PARAMS = ct.POINTER(_POINTER)
MAX_ELEMENTS = 16 * 1024 * 1024
MAX_PACKED_BYTES = MAX_ELEMENTS * 4
TYPES = frozenset({0, 1, 8, 12, 13, 14, 16, 17, 18, 20, 22, 30, 40})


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

    def submit(self, name, grid, block, *args):
        if torch.cuda.current_stream(self.device) != self.stream:
            raise RuntimeError("packed Store must stay on its original training stream")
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
        self,
        reader,
        device,
        cache_bytes,
        module,
        *,
        residency=None,
        cpu_projection=None,
    ):
        self.reader, self.device = reader, torch.device(device)
        self.ops = Module(module, self.device)
        self.residency = residency
        self.cpu_projection = cpu_projection
        if residency is not None:
            residency.bind_store(self._trim, self._recycle, lambda: self.cache_bytes)
        self.limit = cache_bytes
        self.cache = OrderedDict()
        self.cache_bytes = 0
        self.host = [None, None]
        self.retire = [None, None]
        self.host_index = 0
        self.encoded = None
        self.decoded = None
        self.uploaded = self.decodes = self.hits = self.misses = self.waits = 0
        self.evicted = self.evicted_bytes = 0

    def _trim(self, remove):
        while remove > 0 and self.cache:
            _, old = self.cache.popitem(last=False)
            size = old.numel()
            self.cache_bytes -= size
            self.evicted += 1
            self.evicted_bytes += size
            remove -= size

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

    def _load(self, key, read, *, scratch):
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
        if key in self.cache:
            encoded = self.cache[key]
            self.cache.move_to_end(key)
            self.hits += 1
        else:
            self.misses += 1
            size = len(raw)
            keep = size <= self.limit and (
                self.residency is None or self.residency.keep_packed(size)
            )
            if keep:
                self._trim(self.cache_bytes + size - self.limit)
                encoded = torch.empty(size, dtype=torch.uint8, device=self.device)
            else:
                if self.encoded is None or self.encoded.numel() < size:
                    self.encoded = None
                    packed_capacity = self._capacity(size, MAX_PACKED_BYTES)
                    self.prepare_required(packed_capacity)
                    self.encoded = torch.empty(
                        packed_capacity, dtype=torch.uint8, device=self.device
                    )
                encoded = self.encoded[:size]
            self._upload(raw, encoded)
            if keep:
                self.cache[key] = encoded
                self.cache_bytes += size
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
        return out

    def __call__(self, name, index=None):
        return self._load(
            (name, index), lambda: self.reader.packed_tensor(name, index), scratch=False
        )

    def matrix(self, name, index):
        return self._load(
            (name, index), lambda: self.reader.packed_tensor(name, index), scratch=True
        )

    def head_rows(self, ids):
        key = ids if isinstance(ids, range) else tuple(ids)
        return self._load(
            ("output.weight", key),
            lambda: self.reader.packed_rows("output.weight", ids),
            scratch=True,
        )

    def _projection(self, x, weight, adjoint):
        n, k = weight.shape
        if adjoint:
            n, k = k, n
        extra = (0 if x.is_contiguous() else x.numel()) + x.numel() // k * n
        self.prepare_required(extra * 4)
        return self.ops.project(x, weight, adjoint=adjoint)

    def project(self, x, weight):
        return self._projection(x, weight, False)

    def input_grad(self, dy, weight):
        return self._projection(dy, weight, True)

    def linear(self, x, name, index=None):
        cpu = self.cpu_projection
        operation = (
            CpuFrozenLinear
            if cpu and (name, index) not in self.cache and cpu.wants(x, name, index)
            else FrozenLinear
        )
        return operation.apply(x, self, name, index)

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
            "weight_cache_hits": self.hits,
            "weight_cache_misses": self.misses,
            "packed_decode_dispatches": self.decodes,
            "packed_staging_waits": self.waits,
            "packed_evictions": self.evicted,
            "packed_evicted_bytes": self.evicted_bytes,
            **(self.residency.counters() if self.residency else {}),
            **(self.cpu_projection.counters() if self.cpu_projection else {}),
        }

    def close(self):
        try:
            self.ops.close()
        finally:
            if self.residency is not None:
                self.residency.unbind_store()
