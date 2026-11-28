"""Match native prefix vectors to the teacher tape before building a CPU graph."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from export import parse_adapter
from rows import Rows


def readout_tensors(path):
    parsed = parse_adapter(path.read_bytes())
    names = (
        "output_channel_embedding.weight",
        "silence_adapter.unembed_delta",
        "silence_adapter.unembed_bias",
    )
    shapes = ((7, 2304), (2304,), (1,))
    directory = parsed["tensors"]
    if set(directory) - set(names) or parsed["native_framing"] or parsed["preamble"]:
        raise ValueError(
            "LoRA trace must be from a fixed stock-framing readout-only IMSA"
        )
    if [parsed[k] for k in ("silence_id", "tool_id", "peer_id", "eom_id")] != [
        200007,
        200049,
        200009,
        200010,
    ]:
        raise ValueError("LoRA trace must use canonical control IDs")
    result = []
    for name, shape in zip(names, shapes, strict=True):
        tensor = directory.get(name)
        if tensor is None:
            result.append(torch.zeros(shape, dtype=torch.float32))
            continue
        if tensor["dtype"] != "f32" or tensor["shape"] != list(shape):
            raise ValueError(f"malformed readout tensor: {name}")
        value = (
            np.frombuffer(
                parsed["payload"],
                dtype="<f4",
                count=int(np.prod(shape)),
                offset=tensor["offset"],
            )
            .copy()
            .reshape(shape)
        )
        if not np.isfinite(value).all():
            raise ValueError(f"non-finite readout tensor: {name}")
        result.append(torch.from_numpy(value))
    return tuple(result)


def load_trace(source, trace, readout):
    source = Path(source)
    trace = Path(trace)
    (episode,) = map(json.loads, source.read_text().splitlines())
    rows = Rows.teacher(episode["ticks"])
    manifest = json.loads((trace / "manifest.json").read_text())
    if (
        (manifest["version"], manifest["episode"], manifest["ticks"], manifest["rows"])
        != (1, episode["id"], len(episode["ticks"]), len(rows.tokens))
        or manifest["target"]["slot"] != 47
        or manifest["target"]["projection"] != "layers.17.wo"
    ):
        raise ValueError("native trace manifest does not match the requested cut")
    expected_readout = manifest.get("readout_sha256")
    if expected_readout is None:
        expected_readout = hashlib.sha256(
            Path(manifest["readout"]).read_bytes()
        ).hexdigest()
    if hashlib.sha256(readout.read_bytes()).hexdigest() != expected_readout:
        raise ValueError("native and training readout bytes differ")
    cfg = manifest["config"]
    if (
        cfg["backend"] not in {"ROCm", "CUDA"}
        or cfg["profile"] != "Fast"
        or cfg["guidance"] != "Hidden"
        or cfg["adapter"] is None
    ):
        raise ValueError("trace is not from native adapted Fast / LoopCD Hidden")
    meta = [
        json.loads(line) for line in (trace / "rows.jsonl").read_text().splitlines()
    ]
    tape = np.memmap(trace / "tensors.f32le", mode="r", dtype="<f4")
    if len(tape) != manifest["tensor_words"]:
        raise ValueError("native trace tensor file truncated or overwritten")
    channels = rows.channels.tolist()
    active_keys = {row: key for key, row in enumerate(rows.keys.tolist())}
    index = [[] for _ in range(7)]
    labels = dict(zip(rows.supervised.tolist(), rows.targets.tolist(), strict=True))
    for i, (row, channel, tick, token) in enumerate(
        zip(meta, channels, rows.ticks.tolist(), rows.tokens.tolist(), strict=True)
    ):
        observed = (
            row["channel"],
            row["tick"],
            row["token"],
            row["position"],
            row["key"],
            row["supervised"],
        )
        expected = (
            channel,
            tick,
            token,
            len(index[channel]),
            active_keys.get(i),
            None if channel < 3 else i in labels,
        )
        if observed != expected:
            raise ValueError(f"trace row {i}: {observed} != {expected}")
        index[channel].append(i)

    def vector(ref, count):
        offset = ref["offset_words"]
        if ref["count_words"] != count or not 0 <= offset <= len(tape) - count:
            raise ValueError("native vector reference outside typed tape")
        return tape[offset : offset + count]

    def gather(refs, count=2304):
        arr = np.stack([vector(ref, count) for ref in refs])
        if not np.isfinite(arr).all():
            raise ValueError("nonfinite native cut words")
        return torch.from_numpy(arr)

    names = (
        "input_wo",
        "raw_wo",
        "attention_residual",
        "mlp_message",
        "loopcd_mid_reference",
        "loopcd_end_reference",
    )
    cut = {
        name: gather([r[name] for r in meta], 3072 if name == "input_wo" else 2304)
        for name in names
    }
    cut["bank"] = torch.stack(
        [gather([r["bank"][i] for r in meta]) for i in range(3)], dim=1
    )
    stages = {47: gather([r["target_ffn_output"]["output"] for r in meta])}
    for i in range(6):
        coda = [r["coda"][i] for r in meta]
        if any(r["slot"] != i + 18 or r["layer"] != i + 18 for r in coda):
            raise ValueError("coda slot receipt disagrees with native traversal")
        stages[i + 18] = gather([r["output"] for r in coda])
    logits = []
    for i, target in labels.items():
        row = meta[i]["logits"]
        pairs = row["candidates"]
        if row["target"] != target or target not in dict(pairs):
            raise ValueError("native logits do not match supervision")
        logits.append(pairs)
    return rows, cut, {"stages": stages, "logits": logits}, readout_tensors(readout)
