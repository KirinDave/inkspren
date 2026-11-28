"""Read the small, frozen slice of an Inkling GGUF needed by LoRA training.

The GGUF payload stays an ``mmap``.  Calls allocate only their requested tensor
(or requested Q5_K rows), return detached float32 arrays, and make those arrays
read-only.  This deliberately is not a general GGUF loader: training may only
inspect blocks 17--23, plus the three readout tensors below.
"""

from __future__ import annotations

import ctypes
import hashlib
import mmap
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

# ggml_type: (display name, bytes/block, values/block).  The IQ formats are
# parsed and range-checked but require a pinned GGML bridge; their codebooks are
# intentionally not approximated here.
_TYPES = {
    0: ("F32", 4, 1),
    1: ("F16", 2, 1),
    8: ("Q8_0", 34, 32),
    12: ("Q4_K", 144, 256),
    13: ("Q5_K", 176, 256),
    14: ("Q6_K", 210, 256),
    16: ("IQ2_XXS", 66, 256),
    17: ("IQ2_XS", 74, 256),
    18: ("IQ3_XXS", 98, 256),
    20: ("IQ4_NL", 18, 32),
    21: ("IQ3_S", 110, 256),
    22: ("IQ2_S", 82, 256),
    30: ("BF16", 2, 1),
    40: ("NVFP4", 36, 64),
}
_BRIDGE_TYPES = {12, 16, 17, 18, 21, 22}
_ALLOWED_DIRECT = {"output_norm.weight", "output_res_query.weight"}
_LAYER = re.compile(r"^blk\.(\d+)\.")
MAX_ROWS = 4096


@dataclass(frozen=True)
class _Tensor:
    name: str
    dims: tuple[int, ...]  # GGUF order: dim 0 is physically contiguous
    typ: int
    offset: int
    nbytes: int


class Weights:
    """A read-only, demand-paged GGUF view limited to LoRA's training window."""

    def __init__(
        self,
        path: str | Path,
        *,
        ggml_library: str | Path | None = None,
        ggml_sha256: str | None = None,
    ):
        self.path = Path(path)
        self._ggml = self._open_ggml(ggml_library, ggml_sha256)
        self._file = self.path.open("rb")
        try:
            self._map = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
            self._tensors = self._parse()
        except BaseException:
            self._file.close()
            raise

    @staticmethod
    def _open_ggml(path: str | Path | None, digest: str | None):
        """Open an explicitly supplied, digest-pinned GGML reference decoder.

        This is deliberately opt-in: normal F32/BF16/Q5_K/Q6_K/Q8_0 reads have
        no shared-library dependency, and IQ decoding never silently selects a
        system GGML build.
        """
        if path is None:
            if digest is not None:
                raise ValueError("ggml_sha256 requires an explicit ggml_library")
            return None
        library = Path(path)
        if not library.is_absolute() or digest is None:
            raise ValueError("IQ decode requires an absolute ggml_library and its SHA-256 digest")
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("ggml_sha256 must be 64 lowercase hexadecimal characters")
        with library.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != digest:
            raise ValueError(f"GGML digest mismatch for {library}: expected {digest}, got {actual}")
        return ctypes.CDLL(str(library))

    def close(self) -> None:
        mapping = getattr(self, "_map", None)
        if mapping is not None:
            mapping.close()
            self._map = None
        file = getattr(self, "_file", None)
        if file is not None:
            file.close()
            self._file = None

    def __enter__(self) -> "Weights":
        return self

    def __exit__(self, *_unused: object) -> None:
        self.close()

    def _need(self, pos: int, size: int) -> None:
        if pos < 0 or size < 0 or pos > len(self._map) - size:
            raise ValueError(f"{self.path}: truncated GGUF")

    def _u32(self, pos: int) -> tuple[int, int]:
        self._need(pos, 4)
        return struct.unpack_from("<I", self._map, pos)[0], pos + 4

    def _u64(self, pos: int) -> tuple[int, int]:
        self._need(pos, 8)
        return struct.unpack_from("<Q", self._map, pos)[0], pos + 8

    def _string(self, pos: int) -> tuple[str, int]:
        size, pos = self._u64(pos)
        self._need(pos, size)
        try:
            return bytes(self._map[pos : pos + size]).decode("utf-8"), pos + size
        except UnicodeDecodeError as exc:
            raise ValueError(f"{self.path}: invalid UTF-8 GGUF string") from exc

    def _skip_value(self, pos: int, typ: int) -> int:
        scalar = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if typ in scalar:
            self._need(pos, scalar[typ])
            return pos + scalar[typ]
        if typ == 8:
            size, pos = self._u64(pos)
            self._need(pos, size)
            return pos + size
        if typ == 9:
            element, pos = self._u32(pos)
            count, pos = self._u64(pos)
            for _ in range(count):
                pos = self._skip_value(pos, element)
            return pos
        raise ValueError(f"{self.path}: unsupported GGUF metadata type {typ}")

    def _parse(self) -> dict[str, _Tensor]:
        self._need(0, 24)
        magic, version, tensor_count, kv_count = struct.unpack_from("<4sIQQ", self._map, 0)
        if magic != b"GGUF":
            raise ValueError(f"{self.path}: not a GGUF file")
        if version not in (2, 3):
            raise ValueError(f"{self.path}: unsupported GGUF version {version}")
        pos, alignment = 24, 32
        for _ in range(kv_count):
            key, pos = self._string(pos)
            typ, pos = self._u32(pos)
            if key == "general.alignment" and typ in (0, 2, 4, 10):
                widths = {0: 1, 2: 2, 4: 4, 10: 8}
                self._need(pos, widths[typ])
                alignment = int.from_bytes(self._map[pos : pos + widths[typ]], "little")
            pos = self._skip_value(pos, typ)
        if alignment <= 0 or alignment & (alignment - 1):
            raise ValueError(f"{self.path}: invalid general.alignment {alignment}")
        records: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(tensor_count):
            name, pos = self._string(pos)
            ndims, pos = self._u32(pos)
            if not 1 <= ndims <= 4:
                raise ValueError(f"{self.path}: tensor {name!r} has {ndims} dimensions")
            dims = []
            for _ in range(ndims):
                dim, pos = self._u64(pos)
                if dim == 0:
                    raise ValueError(f"{self.path}: tensor {name!r} has a zero dimension")
                dims.append(dim)
            typ, pos = self._u32(pos)
            offset, pos = self._u64(pos)
            if typ not in _TYPES:
                raise ValueError(f"{self.path}: tensor {name!r} uses unsupported GGML type {typ}")
            records.append((name, tuple(dims), typ, offset))
        data_start = (pos + alignment - 1) // alignment * alignment
        tensors: dict[str, _Tensor] = {}
        for name, dims, typ, offset in records:
            _, block_bytes, block_values = _TYPES[typ]
            elements = int(np.prod(dims, dtype=np.int64))
            if elements % block_values:
                raise ValueError(f"{self.path}: tensor {name!r} is not block-aligned for {_TYPES[typ][0]}")
            nbytes = elements // block_values * block_bytes
            absolute = data_start + offset
            self._need(absolute, nbytes)
            if name in tensors:
                raise ValueError(f"{self.path}: duplicate tensor {name!r}")
            tensors[name] = _Tensor(name, dims, typ, absolute, nbytes)
        return tensors

    @staticmethod
    def _allowed(name: str) -> bool:
        if name in _ALLOWED_DIRECT or name == "output.weight":
            return True
        match = _LAYER.match(name)
        return match is not None and 17 <= int(match.group(1)) <= 23

    def _lookup(self, name: str) -> _Tensor:
        if not isinstance(name, str) or not self._allowed(name):
            raise ValueError("weights are limited to blocks 17 through 23 and the output readout")
        try:
            return self._tensors[name]
        except KeyError:
            raise KeyError(f"{self.path}: no tensor {name!r}") from None

    def _bytes(self, tensor: _Tensor, start: int = 0, size: int | None = None) -> memoryview:
        size = tensor.nbytes - start if size is None else size
        if start < 0 or size < 0 or start > tensor.nbytes - size:
            raise ValueError(f"{tensor.name}: invalid tensor byte range")
        return memoryview(self._map)[tensor.offset + start : tensor.offset + start + size]

    @staticmethod
    def _readonly(array: np.ndarray) -> np.ndarray:
        result = np.asarray(array, dtype=np.float32)
        result.setflags(write=False)
        return result

    def _decode(self, tensor: _Tensor, raw: memoryview, elements: int) -> np.ndarray:
        label, block_bytes, block_values = _TYPES[tensor.typ]
        if elements % block_values or len(raw) != elements // block_values * block_bytes:
            raise ValueError(f"{tensor.name}: malformed {label} tensor extent")
        if tensor.typ == 0:
            return np.frombuffer(raw, dtype="<f4", count=elements).copy()
        if tensor.typ == 1:
            return np.frombuffer(raw, dtype="<f2", count=elements).astype(np.float32)
        if tensor.typ == 30:
            bits = np.frombuffer(raw, dtype="<u2", count=elements).astype(np.uint32)
            return (bits << np.uint32(16)).view(np.float32)
        if tensor.typ == 8:
            blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
            scale = blocks[:, :2].copy().view("<f2").astype(np.float32).reshape(-1)
            codes = blocks[:, 2:].view(np.int8).astype(np.float32)
            return (scale[:, None] * codes).reshape(-1)
        if tensor.typ == 13:
            return self._q5_k(raw)
        if tensor.typ == 14:
            return self._q6_k(raw)
        if tensor.typ == 20:
            return self._iq4_nl(raw)
        if tensor.typ == 40:
            return self._nvfp4(raw)
        if tensor.typ in _BRIDGE_TYPES:
            return self._ggml_decode(tensor, raw, elements)
        raise NotImplementedError(f"{tensor.name}: exact {label} decode is unavailable")

    def _ggml_decode(self, tensor: _Tensor, raw: memoryview, elements: int) -> np.ndarray:
        if self._ggml is None:
            raise NotImplementedError(
                f"{tensor.name}: exact {_TYPES[tensor.typ][0]} decode requires an explicitly supplied, "
                "digest-pinned GGML reference library; no approximation was used"
            )
        symbol = {
            12: "dequantize_row_q4_K",
            16: "dequantize_row_iq2_xxs", 17: "dequantize_row_iq2_xs",
            18: "dequantize_row_iq3_xxs", 21: "dequantize_row_iq3_s",
            22: "dequantize_row_iq2_s",
        }[tensor.typ]
        try:
            function = getattr(self._ggml, symbol)
        except AttributeError:
            raise NotImplementedError(f"{tensor.name}: pinned GGML lacks {symbol}") from None
        function.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64)
        function.restype = None
        source = np.frombuffer(raw, dtype=np.uint8)
        result = np.empty(elements, dtype=np.float32)
        function(ctypes.c_void_p(source.ctypes.data), result.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), elements)
        return result

    @staticmethod
    def _q5_k(raw: memoryview) -> np.ndarray:
        blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 176)
        dm = blocks[:, :4].copy().view("<f2").astype(np.float32)
        d, dmin = dm[:, 0], dm[:, 1]
        a, b, c = blocks[:, 4:8], blocks[:, 8:12], blocks[:, 12:16]
        scale = np.concatenate((a & 63, (c & 15) | ((a >> 6) << 4)), axis=1)
        minimum = np.concatenate((b & 63, (c >> 4) | ((b >> 6) << 4)), axis=1)
        low = blocks[:, 48:].reshape(-1, 4, 32)
        codes = np.empty((len(blocks), 8, 32), dtype=np.uint8)
        codes[:, 0::2] = low & 15
        codes[:, 1::2] = low >> 4
        high = blocks[:, 16:48]
        for group in range(8):
            codes[:, group] |= ((high >> group) & 1) << 4
        values = d[:, None, None] * scale[:, :, None] * codes
        values -= dmin[:, None, None] * minimum[:, :, None]
        return values.astype(np.float32, copy=False).reshape(-1)

    @staticmethod
    def _q6_k(raw: memoryview) -> np.ndarray:
        blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 210)
        ql, qh = blocks[:, :128], blocks[:, 128:192]
        scales = blocks[:, 192:208].view(np.int8).astype(np.float32)
        d = blocks[:, 208:].copy().view("<f2").astype(np.float32)[:, 0]
        out = np.empty((len(blocks), 256), dtype=np.float32)
        lane = np.arange(32)
        for half in range(2):
            base_q, base_h, base_s, base_o = 64 * half, 32 * half, 8 * half, 128 * half
            high = qh[:, base_h : base_h + 32]
            a = ((ql[:, base_q : base_q + 32] & 15) | ((high & 3) << 4)).astype(np.int16) - 32
            b = ((ql[:, base_q + 32 : base_q + 64] & 15) | (((high >> 2) & 3) << 4)).astype(np.int16) - 32
            c = ((ql[:, base_q : base_q + 32] >> 4) | (((high >> 4) & 3) << 4)).astype(np.int16) - 32
            e = ((ql[:, base_q + 32 : base_q + 64] >> 4) | (((high >> 6) & 3) << 4)).astype(np.int16) - 32
            scale = scales[:, base_s : base_s + 8]
            for part, code in enumerate((a, b, c, e)):
                factors = scale[:, (lane // 16) + 2 * part]
                out[:, base_o + 32 * part : base_o + 32 * (part + 1)] = d[:, None] * factors * code
        return out.reshape(-1)

    @staticmethod
    def _iq4_nl(raw: memoryview) -> np.ndarray:
        blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
        d = blocks[:, :2].copy().view("<f2").astype(np.float32)[:, 0]
        values = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)
        qs = blocks[:, 2:]
        out = np.empty((len(blocks), 32), dtype=np.float32)
        out[:, :16] = values[qs & 15] * d[:, None]
        out[:, 16:] = values[qs >> 4] * d[:, None]
        return out.reshape(-1)

    @staticmethod
    def _nvfp4(raw: memoryview) -> np.ndarray:
        blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 36)
        scales = Weights._ue4m3(blocks[:, :4]).astype(np.float32)
        values = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float32)
        out = np.empty((len(blocks), 64), dtype=np.float32)
        for sub in range(4):
            qs = blocks[:, 4 + sub * 8 : 12 + sub * 8]
            out[:, sub * 16 : sub * 16 + 8] = values[qs & 15] * scales[:, sub, None]
            out[:, sub * 16 + 8 : sub * 16 + 16] = values[qs >> 4] * scales[:, sub, None]
        return out.reshape(-1)

    @staticmethod
    def _ue4m3(bits: np.ndarray) -> np.ndarray:
        """GGML's unsigned E4M3 scale conversion."""
        bits = np.asarray(bits, dtype=np.uint8)
        exp, mantissa = bits >> 3, bits & 7
        # GGML returns half the UE4M3 value because its FP4 codebook is doubled.
        out = np.where(exp == 0, mantissa.astype(np.float32) * 2.0**-10,
                       (8 + mantissa).astype(np.float32) * np.exp2(exp.astype(np.int16) - 11))
        out = np.where((bits == 0) | (bits == 0x7F), 0.0, out)
        return out.astype(np.float32)

    def _tensor_slice(self, name, index):
        tensor = self._lookup(name)
        dims = tensor.dims
        start, size = 0, tensor.nbytes
        if index is not None:
            if not isinstance(index, (int, np.integer)) or isinstance(index, bool):
                raise TypeError("expert index must be an integer")
            if len(dims) < 2:
                raise ValueError(f"{name}: has no expert dimension")
            if not 0 <= int(index) < dims[-1]:
                raise IndexError(f"{name}: expert index {index} outside 0..{dims[-1] - 1}")
            dims = dims[:-1]
            elements = int(np.prod(dims, dtype=np.int64))
            label, block_bytes, block_values = _TYPES[tensor.typ]
            if elements % block_values:
                raise ValueError(f"{name}: expert slice is not {label} block-aligned")
            size = elements // block_values * block_bytes
            start = int(index) * size
        return tensor, self._bytes(tensor, start, size), tuple(reversed(dims))

    def packed_tensor(self, name, index=None):
        """Borrow only the mmap span addressed by this tensor or expert."""
        tensor, raw, shape = self._tensor_slice(name, index)
        return tensor.typ, raw, shape

    def tensor(self, name: str, index: int | None = None) -> np.ndarray:
        """Return one permitted tensor/expert as a read-only float32 NumPy array."""
        tensor, raw, shape = self._tensor_slice(name, index)
        result = self._decode(tensor, raw, int(np.prod(shape, dtype=np.int64)))
        return self._readonly(result.reshape(shape))

    def packed_rows(self, name, ids):
        """Borrow contiguous Q5_K rows, or assemble small ordered probes without decoding."""
        tensor = self._lookup(name)
        if name != "output.weight" or tensor.typ != 13 or len(tensor.dims) != 2:
            raise ValueError(f"{name}: rows() only supports the rank-2 Q5_K output head")
        width, count = tensor.dims
        if width % 256:
            raise ValueError(f"{name}: Q5_K row width is not block-aligned")
        ids = np.asarray(ids)
        if ids.ndim != 1 or (len(ids) and not np.issubdtype(ids.dtype, np.integer)):
            raise TypeError("row ids must be a one-dimensional integer sequence")
        if len(ids) > MAX_ROWS:
            raise ValueError(f"row request exceeds bounded limit of {MAX_ROWS}")
        if np.any(ids < 0) or np.any(ids >= count):
            raise IndexError(f"{name}: row id outside 0..{count - 1}")
        row_bytes = width // 256 * 176
        if not len(ids):
            raw = self._bytes(tensor, 0, 0)
        elif np.array_equal(ids, np.arange(ids[0], ids[0] + len(ids), dtype=ids.dtype)):
            raw = self._bytes(tensor, int(ids[0]) * row_bytes, len(ids) * row_bytes)
        else:
            packed = np.empty((len(ids), row_bytes), dtype=np.uint8)
            for dst, row in enumerate(ids.tolist()):
                packed[dst] = np.frombuffer(self._bytes(tensor, int(row) * row_bytes, row_bytes), dtype=np.uint8)
            raw = memoryview(packed).cast("B")
        return tensor.typ, raw, (len(ids), width)

    def rows(self, name: str, ids: Sequence[int] | np.ndarray) -> np.ndarray:
        """Decode selected Q5_K matrix rows, never the whole vocabulary head."""
        _, raw, shape = self.packed_rows(name, ids)
        return self._readonly(self._q5_k(raw).reshape(shape))
