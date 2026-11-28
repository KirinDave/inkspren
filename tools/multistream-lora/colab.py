"""Verify a portable saved prefix, then launch the shared trainer on NVIDIA CUDA."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

FILES = (
    "episode.jsonl",
    "readout.imsa",
    "trace/manifest.json",
    "trace/rows.jsonl",
    "trace/tensors.f32le",
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"{path}: SHA-256 {actual}, expected {expected}")
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--ggml-library", type=Path)
    parser.add_argument("--packed-module", type=Path)
    parser.add_argument("--packed-projection", choices=("staged", "fused"))
    parser.add_argument("--routed-dispatch", choices=("serial", "grouped", "auto"))
    parser.add_argument("--packed-sha256")
    parser.add_argument("--ggml-sha256")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cache-gib", type=int, choices=range(9), default=0)
    parser.add_argument(
        "--check", action="store_true", help="verify bytes without initializing CUDA"
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must not exist")
    root, model = args.inputs.resolve(), args.model.resolve()
    inputs = json.loads((root / "pins.json").read_text())
    verify(model, inputs["model_sha256"])
    for name in FILES:
        verify(root / name, inputs["files"][name])
    provenance = {
        "input_pins_sha256": sha256(root / "pins.json"),
        "model_sha256": inputs["model_sha256"],
    }
    if args.packed_module:
        if (
            args.ggml_library
            or args.ggml_sha256
            or not args.packed_sha256
            or not args.device.startswith("cuda:")
        ):
            parser.error(
                "packed launch requires --device cuda:N and --packed-sha256, without GGML"
            )
        module = args.packed_module.resolve()
        provenance["packed_module_sha256"] = verify(module, args.packed_sha256)
        mode = args.packed_projection or "staged"
        provenance["packed_projection"] = mode
        dispatch = args.routed_dispatch or "serial"
        provenance["routed_dispatch"] = dispatch
        weight_args = [
            "--weight-store",
            "packed",
            "--packed-module",
            str(module),
            "--packed-projection",
            mode,
            "--routed-dispatch",
            dispatch,
        ]
    else:
        if (
            not args.ggml_library
            or not args.ggml_sha256
            or args.packed_sha256
            or args.packed_projection
            or args.routed_dispatch
        ):
            parser.error("decoded launch requires --ggml-library and --ggml-sha256")
        lib = args.ggml_library.resolve()
        provenance["ggml_sha256"] = verify(lib, args.ggml_sha256)
        weight_args = ["--ggml-library", str(lib), "--ggml-sha256", args.ggml_sha256]
    print(json.dumps(provenance), flush=True)
    if args.check:
        return

    import numpy
    import torch

    device = torch.device(args.device)
    provenance.update(
        python=sys.version,
        numpy=numpy.__version__,
        torch=torch.__version__,
        device=str(device),
    )
    if device.type == "cuda":
        if (
            torch.version.cuda is None and torch.version.hip is None
        ) or not torch.cuda.is_available():
            raise RuntimeError(
                "The requested GPU is unavailable in this Torch build; no CPU fallback"
            )
        with torch.cuda.device(device):
            props = torch.cuda.get_device_properties(device)
            provenance.update(
                name=props.name,
                capability=[props.major, props.minor],
                vram_bytes=props.total_memory,
                backend="ROCm" if torch.version.hip else "CUDA",
                cuda_runtime=torch.version.cuda,
                hip_runtime=torch.version.hip,
                gcn_arch=getattr(props, "gcnArchName", None),
                wheel_archs=torch.cuda.get_arch_list(),
                bf16_native=torch.cuda.is_bf16_supported(including_emulation=False),
                dtype="float32, existing float16 rounding boundaries, no BF16 autocast",
            )
    cmd = [
        sys.executable,
        "-B",
        str(Path(__file__).with_name("train.py")),
        "--device",
        str(device),
        "--cache-gib",
        str(args.cache_gib),
        "--model",
        str(model),
        *weight_args,
        "--episode",
        str(root / "episode.jsonl"),
        "--trace",
        str(root / "trace"),
        "--readout",
        str(root / "readout.imsa"),
        "--out",
        str(args.out.resolve()),
    ]
    provenance["argv"] = cmd
    print(json.dumps(provenance), flush=True)
    subprocess.run(cmd, check=True)
    (args.out / "launch.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
