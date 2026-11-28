#!/usr/bin/env python3
"""Regression tests for the mmap-bounded LoRA GGUF reader."""

from __future__ import annotations

import hashlib
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from weights import Weights


MODEL = Path(
    "/home/orual/.cache/huggingface/hub/models--unsloth--Inkling-2-Mini-GGUF/"
    "snapshots/8078d149286eec7193795413b9e0643da6d11fa1/"
    "Inkling-2-Mini-UD-IQ3_XXS.gguf"
)
GGML = Path("/nix/store/0danz4kb385a4bhyzj1ml77ayib9szpr-llama-cpp-0.7.0/lib/libggml-base.so")
GGML_DIGEST = "c043ccb6e949589035306633b899750b191e3994b677896710a17dba472300c5"


def _string(value: str) -> bytes:
    encoded = value.encode()
    return struct.pack("<Q", len(encoded)) + encoded


def _q5(codes: np.ndarray) -> bytes:
    codes = np.asarray(codes, dtype=np.uint8).reshape(8, 32)
    out = np.zeros(176, dtype=np.uint8)
    out[:4] = np.array([1.0, 0.0], dtype="<f2").view(np.uint8)
    out[4:8] = 1
    high = np.zeros(32, dtype=np.uint8)
    for group in range(8):
        high |= ((codes[group] >> 4) & 1) << group
    out[16:48] = high
    out[48:] = ((codes[0::2] & 15) | ((codes[1::2] & 15) << 4)).reshape(-1)
    return out.tobytes()


def _gguf(path: Path, tensors: list[tuple[str, tuple[int, ...], int, bytes]]) -> None:
    records = b"".join(
        _string(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims)
        + struct.pack("<IQ", typ, offset)
        for offset, (name, dims, typ, _) in _offsets(tensors)
    )
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), 0) + records
    data_start = (len(header) + 31) // 32 * 32
    data = b"".join(payload for _, _, _, payload in tensors)
    path.write_bytes(header + b"\0" * (data_start - len(header)) + data)


def _offsets(tensors):
    offset = 0
    for tensor in tensors:
        yield offset, tensor
        offset += len(tensor[3])


class SyntheticWeightsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "small.gguf"
        q5_rows = [_q5(np.full((8, 32), value, dtype=np.uint8)) for value in range(4)]
        q8 = np.empty(34, dtype=np.uint8)
        q8[:2] = np.array([0.5], dtype="<f2").view(np.uint8)
        q8[2:] = np.arange(-16, 16, dtype=np.int8).view(np.uint8)
        q6 = np.zeros(210, dtype=np.uint8)
        q6[192:208] = 2
        q6[208:] = np.array([0.5], dtype="<f2").view(np.uint8)
        iq4 = np.zeros(18, dtype=np.uint8)
        iq4[:2] = np.array([2.0], dtype="<f2").view(np.uint8)
        iq4[2:] = 0xF8  # low index 8, high index 15
        nvfp4 = np.zeros(36, dtype=np.uint8)
        nvfp4[:4] = 0x38  # UE4M3 1.0 becomes GGML's 0.5 scale
        nvfp4[4:] = 0xE1  # low +1, high -8
        self.expected = {
            "output_norm.weight": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
            "output_res_query.weight": np.array([5.0, 6.0], dtype=np.float32),
        }
        _gguf(
            self.path,
            [
                ("output.weight", (256, 4), 13, b"".join(q5_rows)),
                ("output_norm.weight", (4,), 0, self.expected["output_norm.weight"].tobytes()),
                ("output_res_query.weight", (2,), 0, self.expected["output_res_query.weight"].tobytes()),
                ("blk.17.attn_k.weight", (32, 2), 8, q8.tobytes() * 2),
                ("blk.17.attn_q.weight", (256, 1), 14, q6.tobytes()),
                ("blk.17.ffn_down_exps.weight", (32, 1), 20, iq4.tobytes()),
                ("blk.17.ffn_gate_up_exps.weight", (64, 1), 40, nvfp4.tobytes()),
                ("blk.17.ffn_gate_up_iq.weight", (256, 1), 18, bytes(98)),
            ],
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_direct_types_are_float32_read_only_and_reversed(self):
        with Weights(self.path) as weights:
            for name, expected in self.expected.items():
                got = weights.tensor(name)
                self.assertEqual(got.dtype, np.float32)
                self.assertFalse(got.flags.writeable)
                np.testing.assert_array_equal(got, expected)
            q8 = weights.tensor("blk.17.attn_k.weight")
            np.testing.assert_array_equal(q8.shape, (2, 32))
            np.testing.assert_allclose(q8, np.broadcast_to(np.arange(-16, 16, dtype=np.float32) * 0.5, (2, 32)))
            q6 = weights.tensor("blk.17.attn_q.weight")
            np.testing.assert_array_equal(q6, np.full((1, 256), -32.0, dtype=np.float32))

    def test_iq4_nl_and_nvfp4_follow_ggml_codebooks(self):
        with Weights(self.path) as weights:
            iq4 = weights.tensor("blk.17.ffn_down_exps.weight")
            np.testing.assert_array_equal(iq4[0, :16], np.full(16, 2.0, dtype=np.float32))
            np.testing.assert_array_equal(iq4[0, 16:], np.full(16, 226.0, dtype=np.float32))
            nvfp4 = weights.tensor("blk.17.ffn_gate_up_exps.weight")
            np.testing.assert_array_equal(nvfp4[0, :8], np.full(8, 0.5, dtype=np.float32))
            np.testing.assert_array_equal(nvfp4[0, 8:16], np.full(8, -4.0, dtype=np.float32))

    def test_q5_rows_are_selected_in_requested_order_and_bounded(self):
        with Weights(self.path) as weights:
            arbitrary = weights.rows("output.weight", [3, 1, 3])
            contiguous = weights.rows("output.weight", range(1, 4))
            self.assertFalse(arbitrary.flags.writeable)
            np.testing.assert_array_equal(arbitrary[:, 0], [3, 1, 3])
            np.testing.assert_array_equal(contiguous[:, 0], [1, 2, 3])
            np.testing.assert_array_equal(weights.rows("output.weight", []), np.empty((0, 256), dtype=np.float32))
            with self.assertRaises(IndexError):
                weights.rows("output.weight", [4])
            with self.assertRaises(NotImplementedError):
                weights.tensor("blk.17.ffn_gate_up_iq.weight")
            with self.assertRaises(ValueError):
                weights.tensor("blk.16.attn_q.weight")

    def test_close_after_f32_result_does_not_hold_the_mapping(self):
        weights = Weights(self.path)
        result = weights.tensor("output_norm.weight")
        weights.close()
        np.testing.assert_array_equal(result, self.expected["output_norm.weight"])


@unittest.skipUnless(MODEL.is_file(), "actual IQ3 GGUF is not present")
class ActualModelTests(unittest.TestCase):
    def test_representative_q5_head_rows_are_finite_and_bounded(self):
        with Weights(MODEL) as weights:
            rows = weights.rows("output.weight", range(41, 45))
            self.assertEqual(rows.shape, (4, 2304))
            self.assertEqual(rows.dtype, np.float32)
            self.assertFalse(rows.flags.writeable)
            self.assertTrue(np.isfinite(rows).all())
            self.assertGreater(float(np.abs(rows).max()), 0.0)

    @unittest.skipUnless(GGML.is_file(), "pinned GGML reference library is not present")
    def test_real_iq3_expert_slice_uses_explicit_digest_pinned_oracle(self):
        with GGML.open("rb") as stream:
            self.assertEqual(hashlib.file_digest(stream, "sha256").hexdigest(), GGML_DIGEST)
        with Weights(MODEL, ggml_library=GGML, ggml_sha256=GGML_DIGEST) as weights:
            expert = weights.tensor("blk.17.ffn_gate_up_exps.weight", 0)
            self.assertEqual(expert.shape, (2304, 2304))
            self.assertEqual(expert.dtype, np.float32)
            self.assertFalse(expert.flags.writeable)
            self.assertTrue(np.isfinite(expert).all())


if __name__ == "__main__":
    unittest.main()
