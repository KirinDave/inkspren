#!/usr/bin/env python3
"""Tests for the pass-specific LoRA IMSA export (``python test_export.py``)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

import export as es

RANK = 4
IN_DIM = 32
OUT_DIM = 48
ALPHA = 12.5


def trained_a(scale=1.0, rank=RANK, in_dim=IN_DIM, seed=1, dtype=np.float32):
    return np.random.default_rng(seed).uniform(-scale, scale, (rank, in_dim)).astype(dtype)


def trained_b(scale=1.0, out_dim=OUT_DIM, rank=RANK, seed=2, dtype=np.float32):
    return np.random.default_rng(seed).uniform(-scale, scale, (out_dim, rank)).astype(dtype)


def export(tmp, name="out.imsa", *, readout=None, layer=6, projection="wq",
           pass_index=1, a=None, b=None, alpha=ALPHA):
    """Run one export into ``tmp`` and return (output path, a, b)."""
    a = trained_a() if a is None else a
    b = trained_b() if b is None else b
    readout = Path(tmp) / "absent.imsa" if readout is None else Path(readout)
    out = Path(tmp) / name
    es.export_imsa(readout, out, layer=layer, projection=projection,
                   pass_index=pass_index, a=a, b=b, alpha=alpha)
    return out, a, b


def entry(name, dtype, shape, offset, nbytes):
    return {"name": name, "dtype": dtype, "shape": shape, "offset": offset, "nbytes": nbytes}


def fill(n):
    """Deterministic filler bytes, like the native parser tests."""
    return bytes((i * 31 + 7) % 256 for i in range(n))


def raw_with_tensors(entries, payload=b"", **scalars):
    header = dict(scalars)
    header["tensors"] = entries
    return es.serialize_adapter(header, payload)


def readout_archive(width=64, tensors=None):
    """A Work157-style readout sidecar: calibration tensors plus scalar metadata."""
    rng = np.random.default_rng(7)
    if tensors is None:
        tensors = [
            ("output_channel_embedding.weight",
             rng.uniform(-1, 1, (es.CHANNELS, width)).astype(np.float32)),
            ("silence_adapter.unembed_delta",
             rng.uniform(-1, 1, (width,)).astype(np.float32)),
            ("silence_adapter.unembed_bias",
             rng.uniform(-1, 1, (1,)).astype(np.float32)),
            ("channel_embedding.weight",
             rng.uniform(-1, 1, (es.CHANNELS, width)).astype(np.float32)),
            ("layers.3.k_sconv.weight",
             rng.uniform(-1, 1, (width, 4)).astype(np.float32)),
        ]
    payload = bytearray()
    entries = []
    for name, block in tensors:
        block = np.ascontiguousarray(block)
        dtype = "f16" if block.dtype == np.float16 else "f32"
        entries.append(entry(name, dtype, list(block.shape), len(payload), block.nbytes))
        payload += block.tobytes()
        payload += b"\x00" * (-len(payload) % 4)
    return es.serialize_adapter(
        {
            "silence_token_id": 111,
            "native_framing": True,
            "preamble": "h\u00e9llo",
            "tensors": entries,
        },
        bytes(payload),
    )


class TestPlanesAndOffsets(unittest.TestCase):
    def test_selected_plane_is_exact_and_others_are_positive_zero(self):
        with tempfile.TemporaryDirectory() as td:
            out, a, b = export(td, name="nested/out.imsa")
            parsed = es.parse_adapter(out.read_bytes())
            payload = parsed["payload"]
            prefix = "layers.6.wq"
            for side, master, shape in (
                ("lora_a", a, [3, RANK, IN_DIM]),
                ("lora_b", b, [3, OUT_DIM, RANK]),
            ):
                t = parsed["tensors"][f"{prefix}.{side}"]
                self.assertEqual(t["dtype"], "f16")
                self.assertEqual(t["shape"], shape)
                planes = np.frombuffer(
                    payload[t["offset"]: t["offset"] + t["nbytes"]], dtype="<f2"
                ).reshape(shape)
                self.assertTrue(np.array_equal(
                    planes[1].view(np.uint16), master.astype("<f2").view(np.uint16)
                ))
                for p in (0, 2):
                    self.assertEqual(planes[p].tobytes(), b"\x00\x00" * (shape[1] * shape[2]))
                    self.assertFalse(np.signbit(planes[p]).any())

    def test_offsets_address_the_payload_and_follow_the_pass_formula(self):
        with tempfile.TemporaryDirectory() as td:
            out, a, b = export(td)
            raw = out.read_bytes()
            parsed = es.parse_adapter(raw)
            payload = parsed["payload"]
            prefix = "layers.6.wq"
            a_t = parsed["tensors"][f"{prefix}.lora_a"]
            b_t = parsed["tensors"][f"{prefix}.lora_b"]
            # The directory addresses the payload, never the file framing.
            self.assertTrue(a_t["offset"] + a_t["nbytes"] <= len(payload))
            self.assertEqual(b_t["offset"], a_t["offset"] + a_t["nbytes"])
            for p in range(es.LORA_PASSES):
                d = es.lora_pass(parsed, prefix, p)
                self.assertEqual(d["a_off"], a_t["offset"] + p * RANK * IN_DIM * 2)
                self.assertEqual(d["b_off"], b_t["offset"] + p * OUT_DIM * RANK * 2)
                self.assertEqual((d["rank"], d["in_dim"], d["out_dim"]),
                                 (RANK, IN_DIM, OUT_DIM))
                plane = np.frombuffer(
                    payload[d["a_off"]: d["a_off"] + RANK * IN_DIM * 2], dtype="<f2"
                ).reshape(RANK, IN_DIM)
                expected = a.astype("<f2") if p == 1 else np.zeros((RANK, IN_DIM), "<f2")
                self.assertTrue(np.array_equal(plane.view(np.uint16),
                                               expected.view(np.uint16)))
            self.assertIsNone(es.lora_pass(parsed, "layers.0.wq", 0))
            # Reconstructing the file from the directory yields the same bytes.
            rebuilt = es.serialize_adapter(parsed["header"], payload)
            self.assertEqual(rebuilt, raw)

    def test_header_carries_the_global_alpha_and_rank_hint(self):
        with tempfile.TemporaryDirectory() as td:
            out, _, _ = export(td, alpha=1 / 3)
            parsed = es.parse_adapter(out.read_bytes())
            self.assertEqual(parsed["lora_alpha"], float(np.float32(1 / 3)))
            self.assertEqual(parsed["lora_rank"], RANK)
            self.assertEqual(parsed["header"]["lora_alpha"], float(np.float32(1 / 3)))
            self.assertEqual(parsed["header"]["lora_rank"], RANK)

    def test_float64_and_float16_masters_round_through_f32(self):
        with tempfile.TemporaryDirectory() as td:
            a64 = trained_a(dtype=np.float64)
            b16 = trained_b(seed=5, dtype=np.float16)
            out, _, _ = export(td, a=a64, b=b16)
            parsed = es.parse_adapter(out.read_bytes())
            payload = parsed["payload"]
            a_t = parsed["tensors"]["layers.6.wq.lora_a"]
            b_t = parsed["tensors"]["layers.6.wq.lora_b"]
            planes_a = np.frombuffer(payload[a_t["offset"]: a_t["offset"] + a_t["nbytes"]],
                                     dtype="<f2").reshape(3, RANK, IN_DIM)
            planes_b = np.frombuffer(payload[b_t["offset"]: b_t["offset"] + b_t["nbytes"]],
                                     dtype="<f2").reshape(3, OUT_DIM, RANK)
            self.assertTrue(np.array_equal(planes_a[1].view(np.uint16),
                                           a64.astype(np.float32).astype("<f2").view(np.uint16)))
            self.assertTrue(np.array_equal(planes_b[1].view(np.uint16),
                                           b16.astype(np.float32).astype("<f2").view(np.uint16)))


class TestPreservesReadout(unittest.TestCase):
    def test_readout_tensors_and_metadata_survive_byte_exact(self):
        with tempfile.TemporaryDirectory() as td:
            sidecar = Path(td) / "readout.imsa"
            raw = readout_archive()
            sidecar.write_bytes(raw)
            base = es.parse_adapter(raw)
            out, _, _ = export(td, readout=sidecar)
            after = es.parse_adapter(out.read_bytes())
            for name, t in base["tensors"].items():
                self.assertEqual(after["tensors"][name], t, name)
                self.assertEqual(
                    after["payload"][t["offset"]: t["offset"] + t["nbytes"]],
                    base["payload"][t["offset"]: t["offset"] + t["nbytes"]],
                    name,
                )
            self.assertEqual(after["silence_id"], 111)
            self.assertTrue(after["native_framing"])
            self.assertEqual(after["preamble"], "h\u00e9llo")
            self.assertEqual(after["lora_alpha"], float(np.float32(ALPHA)))
            self.assertEqual(after["lora_rank"], RANK)
            # New tensors are appended after the old payload, alignment-padded.
            a_t = after["tensors"]["layers.6.wq.lora_a"]
            self.assertEqual(a_t["offset"], (len(base["payload"]) + 3) // 4 * 4)

    def test_second_export_accumulates_and_leaves_the_first_pair_untouched(self):
        with tempfile.TemporaryDirectory() as td:
            sidecar = Path(td) / "readout.imsa"
            sidecar.write_bytes(readout_archive())
            first, _, _ = export(td, readout=sidecar, layer=7, projection="wv",
                                 pass_index=2, alpha=8.0)
            second, _, _ = export(td, name="second.imsa", readout=first, layer=7,
                                  projection="ctrl_q.down", pass_index=1,
                                  a=trained_a(in_dim=2 * es.E, seed=3),
                                  b=trained_b(out_dim=64, seed=4), alpha=16.0)
            after = es.parse_adapter(second.read_bytes())
            self.assertEqual(sorted(after["loras"]), ["layers.7.ctrl_q.down", "layers.7.wv"])
            for side in ("lora_a", "lora_b"):
                t = after["tensors"][f"layers.7.wv.{side}"]
                first_parsed = es.parse_adapter(first.read_bytes())
                t0 = first_parsed["tensors"][f"layers.7.wv.{side}"]
                self.assertEqual(t, t0)
                self.assertEqual(
                    after["payload"][t["offset"]: t["offset"] + t["nbytes"]],
                    first_parsed["payload"][t0["offset"]: t0["offset"] + t0["nbytes"]],
                )
            self.assertEqual(after["lora_alpha"], float(np.float32(16.0)))
            self.assertEqual(after["lora_rank"], RANK)

    def test_same_prefix_export_is_rejected_without_writing(self):
        with tempfile.TemporaryDirectory() as td:
            sidecar = Path(td) / "readout.imsa"
            sidecar.write_bytes(readout_archive())
            first, _, _ = export(td, readout=sidecar)
            before = first.read_bytes()
            with self.assertRaises(ValueError) as ctx:
                export(td, name="again.imsa", readout=first, pass_index=0)
            self.assertIn("duplicate tensor name", str(ctx.exception))
            self.assertEqual(first.read_bytes(), before)
            self.assertFalse((Path(td) / "again.imsa").exists())

    def test_foreign_lora_pairs_are_allowed_and_preserved(self):
        rng = np.random.default_rng(11)
        pair_a = rng.uniform(-1, 1, (1, 8, 64)).astype(np.float32)
        pair_b = rng.uniform(-1, 1, (1, 48, 8)).astype(np.float32)
        tensors = [
            ("layers.0.wq.lora_a", pair_a.astype("<f2")),
            ("layers.0.wq.lora_b", pair_b.astype("<f2")),
        ]
        with tempfile.TemporaryDirectory() as td:
            sidecar = Path(td) / "readout.imsa"
            sidecar.write_bytes(readout_archive(tensors=tensors))
            out, _, _ = export(td, readout=sidecar)
            after = es.parse_adapter(out.read_bytes())
            self.assertEqual(sorted(after["loras"]),
                             ["layers.0.wq", "layers.6.wq"])
            self.assertEqual(after["loras"]["layers.0.wq"]["num_passes"], 1)
            for side in ("lora_a", "lora_b"):
                t = after["tensors"][f"layers.0.wq.{side}"]
                self.assertEqual(t["dtype"], "f16")

    def test_empty_start_variants_all_produce_the_same_minimal_archive(self):
        with tempfile.TemporaryDirectory() as td:
            variants = {
                "missing": None,
                "zero-byte": b"",
                "empty directory": es.serialize_adapter({"tensors": []}, b""),
                "null directory": es.serialize_adapter({"tensors": None}, b""),
            }
            results = {}
            for name, raw in variants.items():
                with self.subTest(name=name):
                    sidecar = Path(td) / f"{name}.imsa"
                    if raw is not None:
                        sidecar.write_bytes(raw)
                    out, _, _ = export(td, name=f"{name}.out.imsa", readout=sidecar)
                    parsed = es.parse_adapter(out.read_bytes())
                    results[name] = parsed["header"]
                    self.assertEqual(sorted(parsed["tensors"]),
                                     ["layers.6.wq.lora_a", "layers.6.wq.lora_b"])
                    self.assertEqual(parsed["silence_id"], es.DEFAULT_SILENCE_ID)
            for header in results.values():
                self.assertEqual(sorted(header), ["lora_alpha", "lora_rank", "tensors"])


class TestArgumentValidation(unittest.TestCase):
    def assert_rejected(self, needle, **kw):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out.imsa"
            with self.assertRaises((ValueError, TypeError)) as ctx:
                export(td, name="rejected.imsa", **kw)
            self.assertIn(needle, str(ctx.exception))
            self.assertFalse(out.exists())

    def test_layer_bounds_and_types(self):
        self.assert_rejected("outside the physical layers", layer=es.N_PHYS)
        self.assert_rejected("outside the physical layers", layer=-1)
        self.assert_rejected("must be an integer", layer=True)
        self.assert_rejected("must be an integer", layer="6")
        self.assert_rejected("must be an integer", layer=6.0)

    def test_projection_bindings(self):
        self.assert_rejected("unsupported projection", projection="mlp.down")
        self.assert_rejected("unsupported projection", projection="ctrl_q")
        self.assert_rejected("unsupported projection", projection="")
        self.assert_rejected("must be a string", projection=7)
        self.assert_rejected("recurrent layers 6..17", layer=5, projection="ctrl_q.down")
        self.assert_rejected("recurrent layers 6..17", layer=18, projection="ctrl_mlp.gain")
        self.assert_rejected("outside the physical layers", layer=25, projection="wq")

    def test_pass_index(self):
        self.assert_rejected("outside the 3 native passes", pass_index=3)
        self.assert_rejected("outside the 3 native passes", pass_index=-1)
        self.assert_rejected("must be an integer", pass_index=True)

    def test_alpha(self):
        self.assert_rejected("not finite as f32", alpha=float("inf"))
        self.assert_rejected("not finite as f32", alpha=float("nan"))
        self.assert_rejected("not finite as f32", alpha=1e40)
        self.assert_rejected("not finite as f32", alpha=10 ** 400)
        self.assert_rejected("must be a number", alpha="2")
        self.assert_rejected("must be a number", alpha=True)

    def test_master_shapes(self):
        self.assert_rejected("must be 2-D", a=trained_a().reshape(-1))
        self.assert_rejected("must be 2-D",
                             b=np.zeros((es.LORA_PASSES, OUT_DIM, RANK), np.float32))
        self.assert_rejected("empty dimension", a=np.zeros((0, IN_DIM), np.float32))
        self.assert_rejected("empty dimension", b=np.zeros((OUT_DIM, 0), np.float32))
        self.assert_rejected("disagrees", b=trained_b(seed=9).T)
        self.assert_rejected("native limit of 64",
                             a=trained_a(rank=65), b=trained_b(rank=65, seed=9))

    def test_nonfinite_and_half_overflow(self):
        bad = trained_a()
        bad[0, 0] = np.nan
        self.assert_rejected("non-finite", a=bad)
        big = trained_a(seed=12)
        big[1, 2] = 65520.0  # above the f16 maximum of 65504
        self.assert_rejected("overflow", a=big)
        wide = trained_b(seed=13)
        wide[2, 1] = 1e5
        self.assert_rejected("overflow", b=wide)

    def test_controller_widths(self):
        self.assert_rejected("expected 4608 \u2192 64, got 32 \u2192 48",
                             layer=7, projection="ctrl_q.down")
        self.assert_rejected("expected 64 \u2192 2304",
                             layer=7, projection="ctrl_v.gain",
                             a=trained_a(in_dim=32), b=trained_b(out_dim=32))
        self.assert_rejected("expected 64 \u2192 2304",
                             layer=6, projection="ctrl_k.forget",
                             a=trained_a(in_dim=2 * es.E), b=trained_b(out_dim=es.E))

    def test_controller_exports_on_recurrent_layers(self):
        with tempfile.TemporaryDirectory() as td:
            out, _, _ = export(td, layer=17, projection="ctrl_mlp.down",
                               a=trained_a(in_dim=2 * es.E, seed=6),
                               b=trained_b(out_dim=64, seed=8), alpha=4.0)
            parsed = es.parse_adapter(out.read_bytes())
            self.assertIn("layers.17.ctrl_mlp.down", parsed["loras"])
            out, _, _ = export(td, name="gain.imsa", layer=6, projection="ctrl_q.gain",
                               a=trained_a(in_dim=64, seed=6),
                               b=trained_b(out_dim=es.E, seed=8), alpha=4.0)
            parsed = es.parse_adapter(out.read_bytes())
            self.assertIn("layers.6.ctrl_q.gain", parsed["loras"])


class TestSidecarValidation(unittest.TestCase):
    def assert_sidecar_rejected(self, raw, needle):
        with tempfile.TemporaryDirectory() as td:
            sidecar = Path(td) / "sidecar.imsa"
            sidecar.write_bytes(raw)
            out = Path(td) / "out.imsa"
            with self.assertRaises(ValueError) as ctx:
                es.export_imsa(sidecar, out, layer=6, projection="wq",
                               pass_index=0, a=trained_a(), b=trained_b(), alpha=8.0)
            self.assertIn(needle, str(ctx.exception))
            self.assertFalse(out.exists())

    def test_framing(self):
        cases = [
            ("short file", b"IMSA", "shorter than the 12-byte"),
            ("bad magic", b"NOTIMSA!" + bytes(8) + b"{}", "bad magic"),
            ("header overrun", es.MAGIC + (9999).to_bytes(4, "little") + b"{}",
             "runs past the"),
            ("header not json", es.MAGIC + (4).to_bytes(4, "little") + b"nope",
             "not valid JSON"),
            ("header not object", es.serialize_adapter(["x"], b""), "must be a JSON object"),
            ("payload over u32", None, "u32 offset space"),
        ]
        for name, raw, needle in cases:
            with self.subTest(name=name):
                if raw is None:
                    self.skipTest("4 GiB payload is not allocatable in a unit test")
                self.assert_sidecar_rejected(raw, needle)

    def test_tensor_directory(self):
        def bad_entry(name, dtype="f32", shape=(2,), offset=0, nbytes=8,
                      payload_size=8):
            return raw_with_tensors(
                [entry(name, dtype, list(shape), offset, nbytes)], fill(payload_size)
            )

        cases = [
            ("tensors not array", raw_with_tensors("nope"), "tensors must be an array"),
            ("entry not object", raw_with_tensors([42]), "must be an object"),
            ("missing name",
             raw_with_tensors([entry(None, "f32", [1], 0, 4)], fill(4)),
             "missing a string name"),
            ("empty name", bad_entry(""), "empty name"),
            ("unknown dtype", bad_entry("x", dtype="f64", nbytes=16, payload_size=16),
             "unknown dtype"),
            ("negative dim", bad_entry("x", shape=[4, -1], nbytes=0), "unsigned integers"),
            ("float dim", bad_entry("x", shape=[1.5], nbytes=0), "unsigned integers"),
            ("nbytes mismatch", bad_entry("x", shape=(2,), nbytes=4), "bytes for shape"),
            ("empty tensor", bad_entry("x", shape=(0,), nbytes=0, payload_size=0),
             "empty tensor"),
            ("misaligned offset", bad_entry("x", offset=2, payload_size=10),
             "not 4-byte aligned"),
            ("offset past payload",
             raw_with_tensors([entry("x", "f32", [2], 16, 8)], fill(8)), "leaves the"),
            ("offset over u32",
             raw_with_tensors([entry("x", "f32", [1], 2 ** 32, 4)], fill(4)), "u32"),
            ("duplicate name",
             raw_with_tensors([entry("x", "f32", [1], 0, 4), entry("x", "f32", [1], 4, 4)],
                              fill(8)),
             "duplicate tensor name"),
        ]
        for name, raw, needle in cases:
            with self.subTest(name=name):
                self.assert_sidecar_rejected(raw, needle)

    def test_lora_pairing(self):
        def pair(a_entry, b_entry, payload):
            return raw_with_tensors([a_entry, b_entry], payload)

        cases = [
            ("lora_a orphan",
             raw_with_tensors([entry("layers.1.wq.lora_a", "f16", [1, 2, 3], 0, 12)],
                              fill(12)),
             "missing its .lora_b half"),
            ("lora_b orphan",
             raw_with_tensors([entry("layers.1.wq.lora_b", "f16", [1, 3, 2], 0, 12)],
                              fill(12)),
             "missing its .lora_a half"),
            ("not f16",
             pair(entry("layers.1.wq.lora_a", "f32", [1, 2, 3], 0, 24),
                  entry("layers.1.wq.lora_b", "f32", [1, 3, 2], 24, 24), fill(48)),
             "must be f16"),
            ("not 3-D",
             pair(entry("layers.1.wq.lora_a", "f16", [2, 3], 0, 12),
                  entry("layers.1.wq.lora_b", "f16", [3, 2], 12, 12), fill(24)),
             "must be 3-D"),
            ("two passes",
             pair(entry("layers.1.wq.lora_a", "f16", [2, 2, 3], 0, 24),
                  entry("layers.1.wq.lora_b", "f16", [2, 3, 2], 24, 24), fill(48)),
             "only 1 or 3"),
            ("rank disagreement",
             pair(entry("layers.1.wq.lora_a", "f16", [3, 2, 3], 0, 36),
                  entry("layers.1.wq.lora_b", "f16", [3, 3, 4], 36, 72), fill(108)),
             "rank 2 disagrees with lora_b rank 4"),
            ("pass disagreement",
             pair(entry("layers.1.wq.lora_a", "f16", [3, 2, 3], 0, 36),
                  entry("layers.1.wq.lora_b", "f16", [1, 3, 2], 36, 12), fill(48)),
             "3 passes, lora_b has 1"),
        ]
        for name, raw, needle in cases:
            with self.subTest(name=name):
                self.assert_sidecar_rejected(raw, needle)

    def test_named_tensors(self):
        def tensors(*entries):
            payload = bytearray()
            sized = []
            for name, dtype, shape in entries:
                item = 4 if dtype == "f32" else 2
                nbytes = int(np.prod(shape)) * item
                sized.append(entry(name, dtype, list(shape), len(payload), nbytes))
                payload += fill(nbytes)
            return raw_with_tensors(sized, bytes(payload))

        cases = [
            ("channel embedding f16",
             tensors(("channel_embedding.weight", "f16", (7, 8))), "must be f32"),
            ("channel embedding shape",
             tensors(("channel_embedding.weight", "f32", (6, 8))),
             "expected shape [7, dim]"),
            ("head incomplete",
             tensors(("output_channel_head.w1", "f32", (4, 2, 8))),
             "w1, b1 and w2 together"),
            ("head rank",
             tensors(("output_channel_head.w1", "f32", (4, 129, 8)),
                     ("output_channel_head.b1", "f32", (4, 129)),
                     ("output_channel_head.w2", "f32", (4, 8, 129))),
             "outside 1..=128"),
            ("head b1 shape",
             tensors(("output_channel_head.w1", "f32", (4, 2, 8)),
                     ("output_channel_head.b1", "f32", (4, 3)),
                     ("output_channel_head.w2", "f32", (4, 8, 2))),
             "expected shape [4, 2]"),
            ("head w2 dim",
             tensors(("output_channel_head.w1", "f32", (4, 2, 8)),
                     ("output_channel_head.b1", "f32", (4, 2)),
                     ("output_channel_head.w2", "f32", (4, 9, 2))),
             "w2: expected shape"),
            ("delta f16", tensors(("silence_adapter.embed_delta", "f16", (8,))),
             "must be f32"),
            ("embed delta 2-D", tensors(("silence_adapter.embed_delta", "f32", (2, 4))),
             "1-D [dim]"),
            ("unembed disagreement",
             tensors(("silence_adapter.unembed_delta", "f32", (10,)),
                     ("tool_adapter.unembed_delta", "f32", (11,))),
             "disagrees with earlier"),
            ("unembed bias", tensors(("silence_adapter.unembed_bias", "f32", (2,))),
             "exactly one f32"),
            ("sconv f16", tensors(("layers.0.k_sconv.weight", "f16", (8, 4))),
             "must be f32"),
            ("sconv shape", tensors(("layers.0.k_sconv.weight", "f32", (8, 5))),
             "short-conv weights must be [dim, 4]"),
            ("model dim disagreement",
             tensors(("output_channel_embedding.weight", "f32", (7, 8)),
                     ("output_channel_head.w1", "f32", (4, 2, 9)),
                     ("output_channel_head.b1", "f32", (4, 2)),
                     ("output_channel_head.w2", "f32", (4, 9, 2))),
             "model dim disagrees"),
        ]
        for name, raw, needle in cases:
            with self.subTest(name=name):
                self.assert_sidecar_rejected(raw, needle)

    def test_header_scalars(self):
        cases = [
            ("silence id string", {"silence_token_id": "x"}, "unsigned 32-bit integer"),
            ("lora alpha string", {"lora_alpha": "x"}, "must be a number"),
            ("lora alpha huge", {"lora_alpha": 1e40}, "finite as f32"),
            ("lora rank negative", {"lora_rank": -1}, "unsigned 32-bit integer"),
            ("preamble int", {"preamble": 5}, "must be a string"),
            ("native framing int", {"native_framing": 1}, "must be a boolean"),
        ]
        for name, scalars, needle in cases:
            with self.subTest(name=name):
                self.assert_sidecar_rejected(raw_with_tensors([], **scalars), needle)

    def test_nonstandard_json_numbers_are_rejected(self):
        header = b'{"lora_alpha": Infinity, "tensors": []}'
        raw = es.MAGIC + len(header).to_bytes(4, "little") + header
        self.assert_sidecar_rejected(raw, "not valid JSON")


if __name__ == "__main__":
    unittest.main()
