"""Seal a native capture for moving to another training host."""

import argparse
import json
from pathlib import Path

from colab import FILES, sha256, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs",
        type=Path,
        help="capture root containing episode.jsonl, readout.imsa and trace/",
    )
    parser.add_argument("model", type=Path, help="the exact GGUF used for capture")
    args = parser.parse_args()
    root = args.inputs
    pins_path = root / "pins.json"
    if pins_path.exists():
        parser.error("input bundle is already sealed")
    path = root / "trace/manifest.json"
    manifest = json.loads(path.read_text())
    old_manifest = sha256(path)
    verify(root / "episode.jsonl", sha256(Path(manifest["episode_path"])))
    readout_sha = sha256(Path(manifest["readout"]))
    verify(root / "readout.imsa", readout_sha)
    digests = {name: sha256(root / name) for name in FILES}
    model_sha = sha256(args.model)
    manifest["readout_sha256"] = readout_sha
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    digests["trace/manifest.json"] = sha256(path)
    with pins_path.open("x") as out:
        json.dump(
            {
                "schema": 1,
                "model_sha256": model_sha,
                "original_trace_manifest_sha256": old_manifest,
                "files": digests,
            },
            out,
            indent=2,
        )
        out.write("\n")


if __name__ == "__main__":
    main()
