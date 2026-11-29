"""Qualify named CUDA tests on Colab (dry-run by default)."""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import re
import shlex
import stat
import subprocess
import sys
import tarfile
import uuid
from pathlib import Path
from typing import BinaryIO

ROOT = Path(__file__).resolve().parents[1]
ROOT_FILES = ("Cargo.toml", "Cargo.lock", "build.rs")
SOURCE_SUFFIXES = frozenset({".rs", ".h", ".hip", ".cu", ".cuh", ".metal"})
KERNEL_DIR = "src/gpu/kernels"
KERNEL_SUFFIXES = frozenset({".h", ".hip", ".cu", ".cuh"})
ORACLE = "tests/gpu-kernels/oracle.cu"
ORACLE_KERNELS = (
    "paged_attention.hip",
    "paged_attention.h",
    "paged_v8.h",
    "decode_common.h",
    "gpu_compat.h",
    "kv8_device.h",
    "kv8.h",
)
MAX_SOURCE_BYTES = 4 << 20
GPU_ARCH = {"T4": "75", "L4": "89"}
RUST_PATH = 'export PATH="$HOME/.cargo/bin:$PATH"\n'
RUST_BOOTSTRAP = """if ! command -v cargo >/dev/null || ! command -v rustc >/dev/null; then
    curl --disable --proto =https --tlsv1.2 -fsSL https://sh.rustup.rs |
        sh -s -- -y --no-modify-path --profile minimal --default-toolchain 1.99.1
fi
"""
DRIVER_SMOKE = "gpu::driver::tests::graph_and_event_roundtrip"
HF_REV = "8078d149286eec7193795413b9e0643da6d11fa1"
HF_MODEL = {
    "iq3": (
        "Inkling-2-Mini-UD-IQ3_XXS.gguf",
        "fd9ccedae17c1bb89744612fbb46730b5275f2a342133d0419776bd1ae311657",
    ),
    "q4": (
        "Inkling-2-Mini-UD-Q4_K_M.gguf",
        "78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae",
    ),
}
SESSION = r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}"
MODEL_NAME = r"[A-Za-z0-9][A-Za-z0-9_.-]{0,115}\.gguf"
RUST_TEST = r"(?:[A-Za-z_][A-Za-z0-9_]*::)+[A-Za-z_][A-Za-z0-9_]*"


def git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(root), *args])


def allowed(path: str, *, oracle: bool) -> bool:
    root, suffixes = (
        (KERNEL_DIR, KERNEL_SUFFIXES) if oracle else ("src", SOURCE_SUFFIXES)
    )
    return path in ((ORACLE,) if oracle else ROOT_FILES) or (
        path.startswith(f"{root}/")
        and Path(path).suffix in suffixes
        and all(
            re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", p) for p in path.split("/")
        )
    )


def source_archive(
    root: Path, rev: str, *, oracle: bool = False
) -> tuple[str, tuple[str, ...], bytes]:
    commit = (
        git(root, "rev-parse", "--verify", "--end-of-options", f"{rev}^{{commit}}")
        .decode("ascii")
        .strip()
    )
    roots = (ORACLE, KERNEL_DIR) if oracle else (*ROOT_FILES, "src")
    required = (
        (ORACLE, *(f"{KERNEL_DIR}/{name}" for name in ORACLE_KERNELS))
        if oracle
        else (*ROOT_FILES, "src/main.rs")
    )
    tree = git(root, "ls-tree", "-rlz", commit, "--", *roots)
    paths = []
    total = 0
    for record in tree.decode("utf-8", errors="surrogateescape").split("\0")[:-1]:
        metadata, path = record.split("\t", 1)
        if not allowed(path, oracle=oracle):
            continue
        mode, kind, _, size = metadata.split()
        if kind != "blob" or mode not in {"100644", "100755"}:
            raise ValueError(f"not a regular source file: {path}")
        total += int(size)
        paths.append(path)
    if missing := sorted(set(required).difference(paths)):
        raise ValueError(
            f"commit {commit} is missing required source: {', '.join(missing)}"
        )
    if total > MAX_SOURCE_BYTES:
        raise ValueError(
            f"source archive exceeds {MAX_SOURCE_BYTES} bytes uncompressed"
        )
    archive = git(root, "archive", "--format=tar.gz", commit, "--", *paths)
    directories = {str(parent) for path in paths for parent in Path(path).parents} - {
        "."
    }
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        members = []
        for member in tar:
            if member.isdir() and member.name in directories:
                continue
            members.append(member)
        if sorted(m.name for m in members) != sorted(paths) or any(
            not m.isfile() for m in members
        ):
            raise ValueError("archive members do not match the source allowlist")
        if sum(m.size for m in members) > MAX_SOURCE_BYTES:
            raise ValueError("source archive exceeds the uncompressed byte cap")
        for member in members:
            data = tar.extractfile(member).read()
            if b"\0" in data:
                raise ValueError(f"not a text source file: {member.name}")
            data.decode("utf-8")
    return commit, tuple(paths), archive


def cuda_probe(gpu: str) -> str:
    arch = GPU_ARCH[gpu]
    return f"""export PATH="/usr/local/cuda/bin:$PATH"
mapfile -t devices < <(nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader)
[[ ${{#devices[@]}} == 1 ]] || {{ echo "Expected a single Colab GPU" >&2; exit 1; }}
printf '%s\n' "${{devices[0]}}"
IFS=, read -r name cc _ <<< "${{devices[0]}}"
[[ ${{name##* }} == {gpu} && ${{cc//[.[:space:]]/}} == {arch} ]] || {{ echo "Expected {gpu} (sm_{arch})" >&2; exit 1; }}
export INK_CUDA_ARCHS={arch} INK_CUDA_DEVICE=0
nvcc --version
"""


def probe(gpu: str, *, bootstrap: bool = False) -> str:
    install = RUST_BOOTSTRAP if bootstrap else ""
    return cuda_probe(gpu) + RUST_PATH + install + "rustc --version\ncargo --version\n"


def extract_source(digest: str) -> str:
    return f"""work=$(mktemp -d /content/erisinky-source.XXXXXXXXXX)
trap 'rm -rf -- "$work"' EXIT
trap 'exit 143' TERM
cat > "$work/source.tar.gz"
printf '%s  %s\n' {digest} "$work/source.tar.gz" | sha256sum --check
mkdir "$work/source"
cd "$work/source"
tar --extract --gzip --file ../source.tar.gz --no-same-owner --no-same-permissions
rm -- ../source.tar.gz
"""


def qualify(
    gpu: str, digest: str, test: str, *, iq3: bool = False, bootstrap: bool = False
) -> str:
    feature = "cuda,cuda-iq3" if iq3 else "cuda"
    cargo = f"cargo test --release --locked --no-default-features --features {feature} --bin inkspren"
    selector = f"-- --ignored --exact {shlex.quote(test)}"
    return (
        probe(gpu, bootstrap=bootstrap)
        + extract_source(digest)
        + f"""
{cargo} {selector} --list | grep -Fx -- {shlex.quote(test + ": test")}
{cargo} {selector} | tee "$work/result.log"
grep -Fxq -- {shlex.quote("test " + test + " ... ok")} "$work/result.log"
"""
    )


def qualify_oracle(gpu: str, digest: str) -> str:
    nvcc = f"nvcc -arch=sm_{GPU_ARCH[gpu]} -std=c++17 -O3 --fmad=false -I{KERNEL_DIR}"
    return (
        cuda_probe(gpu)
        + extract_source(digest)
        + f"""failed=0
for mode in fp16 kv8; do
    flags=()
    if [[ $mode == kv8 ]]; then flags+=(-DINK_KV8); fi
    binary="$work/oracle-$mode"
    printf '== %s oracle ==\n' "$mode"
    if {nvcc} "${{flags[@]}}" {ORACLE} -o "$binary" && "$binary"; then
        printf '%s oracle passed\n' "$mode"
    else
        printf '%s oracle failed\n' "$mode" >&2
        failed=1
    fi
done
exit "$failed"
"""
    )


def store_model(name: str, digest: str, receive: str) -> str:
    return f"""umask 077
mkdir -p /content/inkling-models
cd /content/inkling-models
verify() {{ printf '%s  %s\n' {digest} "$1" | sha256sum --check; }}
if [[ -e {name} || -L {name} ]]; then
    [[ -f {name} && ! -L {name} ]] || exit 1
    verify {name}
    exit
fi
part=$(mktemp .gguf.XXXXXXXXXX)
trap 'rm -f -- "$part"' EXIT
trap 'exit 143' TERM
{receive}
verify "$part"
ln -T -- "$part" {name}
printf 'model: /content/inkling-models/%s\n' {name}
"""


def fetch_model(name: str) -> str:
    filename, digest = HF_MODEL[name]
    url = f"https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/{HF_REV}/{filename}"
    return store_model(
        filename,
        digest,
        f'curl --disable --fail --location --proto =https --output "$part" {url}',
    )


def ssh_argv(session: str, script: str, minutes: int) -> list[str]:
    # An explicit command does not allocate a missing session in Colab CLI 0.8.0.
    return [
        "colab",
        "ssh",
        "-s",
        session,
        "--",
        "timeout",
        "--kill-after=15s",
        f"{minutes}m",
        "bash",
        "-c",
        "set -euo pipefail\n" + script,
    ]


def remote(
    session: str,
    script: str,
    *,
    data: bytes | None = None,
    stream: BinaryIO | None = None,
    minutes: int = 40,
) -> int:
    argv = ssh_argv(session, script, minutes)
    if data is not None:
        return subprocess.run(
            argv, input=data, check=False, timeout=(minutes + 2) * 60
        ).returncode
    return subprocess.run(
        argv,
        stdin=stream or subprocess.DEVNULL,
        check=False,
        timeout=(minutes + 2) * 60,
    ).returncode


def stop(session: str) -> int:
    return subprocess.run(
        ["colab", "stop", "-s", session],
        stdin=subprocess.DEVNULL,
        check=False,
        timeout=90,
    ).returncode


def allocate(prefix: str, gpu: str) -> tuple[str, int]:
    # Colab CLI `new` can replace an existing local name. Never reuse a name.
    session = f"{prefix}-{uuid.uuid4().hex[:12]}"
    print(f"allocating {gpu} session {session} (may consume compute units)", flush=True)
    print(
        f"if interrupted during allocation, check session {session} before retrying",
        file=sys.stderr,
        flush=True,
    )
    status = subprocess.run(
        ["colab", "new", "-s", session, "--gpu", gpu],
        check=False,
        stdin=subprocess.DEVNULL,
        timeout=240,
    ).returncode
    return session, status


def with_model(path: Path, session: str, execute: bool) -> int:
    name = path.name
    if not re.fullmatch(MODEL_NAME, name):
        raise ValueError(
            "copy-model requires a .gguf file with a simple ASCII basename"
        )
    # Validate the same open file that is hashed and streamed; never recurse or follow a final symlink.
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(path, flags), "rb") as model:
        check = os.fstat(model.fileno())
        if (
            not stat.S_ISREG(check.st_mode)
            or check.st_size < 24
            or model.read(4) != b"GGUF"
        ):
            raise ValueError("copy-model requires one regular GGUF file")
        print(
            f"copy model: {name}, {check.st_size} bytes -> {session}:/content/inkling-models/{name}",
            flush=True,
        )
        if not execute:
            return 0
        os.set_blocking(model.fileno(), True)
        model.seek(0)
        digest = hashlib.file_digest(model, "sha256").hexdigest()
        model.seek(0)
        return remote(
            session,
            store_model(name, digest, 'cat > "$part"'),
            stream=model,
            minutes=75,
        )


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("up", "allocate a persistent Colab session"),
        ("down", "stop a named session"),
        ("burst", "allocate, test, and stop a new session"),
        ("test", "qualify on an existing named session"),
        ("oracle", "run the FP16 and KV8 kernel oracle on an existing named session"),
        ("sync", "copy the committed source-only archive to a new remote directory"),
        ("fetch-model", "download a pinned public model directly to Colab"),
        ("copy-model", "copy one intentional local GGUF to Colab"),
    ):
        p = commands.add_parser(name, help=help_text)
        p.add_argument(
            "-s",
            "--session",
            required=True,
            help="session name (name prefix for up and burst)",
        )
        mode = p.add_mutually_exclusive_group()
        mode.add_argument(
            "--dry-run", action="store_true", help="print plan only (default)"
        )
        mode.add_argument(
            "--execute", action="store_true", help="perform the stated remote action"
        )
        if name in {"up", "burst", "test", "oracle"}:
            p.add_argument("--gpu", choices=GPU_ARCH, required=True)
        if name in {"up", "burst", "test"}:
            p.add_argument(
                "--bootstrap-rust",
                action="store_true",
                help="install pinned Rust if missing (remote public download)",
            )
        if name in {"burst", "test"}:
            p.add_argument(
                "--exact-test",
                default=DRIVER_SMOKE,
                help="fully qualified ignored Rust test (default: driver smoke)",
            )
            p.add_argument(
                "--iq3",
                action="store_true",
                help="also enable the cuda-iq3 Cargo feature; does not fetch a model",
            )
        if name in {"up", "burst"}:
            p.add_argument(
                "--allow-allocation",
                action="store_true",
                help="authorize a potentially billed allocation",
            )
        if name in {"burst", "test", "sync", "oracle"}:
            p.add_argument(
                "--rev",
                default="HEAD",
                required=name == "oracle",
                help="reviewed Git commit (not the worktree)",
            )
        if name == "fetch-model":
            p.add_argument("model", choices=HF_MODEL)
        if name == "copy-model":
            p.add_argument("file", type=Path)
    return cli


def main(argv: list[str] | None = None) -> int:
    cli = parser()
    args = cli.parse_args(argv)
    if not re.fullmatch(SESSION, args.session):
        cli.error(
            "session name must be 1–64 ASCII letters, digits, '.', '_' or '-', starting with a letter or digit"
        )
    if args.command in {"up", "burst"} and len(args.session) > 48:
        cli.error("session prefix must be at most 48 characters")
    if args.command in {"test", "burst"} and not re.fullmatch(
        RUST_TEST, args.exact_test
    ):
        cli.error("--exact-test requires a fully qualified Rust test name")
    if args.command in {"up", "burst"} and args.execute and not args.allow_allocation:
        cli.error("allocating a session requires --execute and --allow-allocation")
    try:
        print(
            f"{args.command}: {args.session}"
            + (" (dry-run; no Colab commands or transfer)" if not args.execute else ""),
            flush=True,
        )
        if args.command == "copy-model":
            return with_model(args.file, args.session, args.execute)
        if args.command == "fetch-model":
            print(
                f"public model: {HF_MODEL[args.model][0]} at {HF_REV} -> /content/inkling-models/",
                flush=True,
            )
            return (
                remote(args.session, fetch_model(args.model), minutes=75)
                if args.execute
                else 0
            )
        if args.command == "down":
            return stop(args.session) if args.execute else 0
        if args.command in {"up", "burst"}:
            print(
                f"new {args.gpu} session: {args.session}-<random> (may consume compute units)",
                flush=True,
            )
        if args.command in {"up", "burst", "test"} and args.bootstrap_rust:
            print("install Rust 1.99.1 only if cargo or rustc is missing", flush=True)
        if args.command == "up":
            if not args.execute:
                return 0
            session, status = allocate(args.session, args.gpu)
            if not status and args.bootstrap_rust:
                return remote(session, probe(args.gpu, bootstrap=True))
            return status

        is_oracle = args.command == "oracle"
        commit, paths, archive = source_archive(ROOT, args.rev, oracle=is_oracle)
        digest = hashlib.sha256(archive).hexdigest()
        print(
            f"source: {commit}, {len(paths)} files, {len(archive)} bytes, sha256:{digest}",
            flush=True,
        )
        if args.command in {"test", "burst"}:
            label = (
                "driver smoke"
                if args.exact_test == DRIVER_SMOKE
                else "single named witness"
            )
            print(
                f"{label}: {args.gpu} (sm_{GPU_ARCH[args.gpu]}), exact test {args.exact_test}",
                flush=True,
            )
        if is_oracle:
            print(
                f"kernel oracle: {args.gpu} (sm_{GPU_ARCH[args.gpu]}), {ORACLE}, FP16 and KV8",
                flush=True,
            )
        if not args.execute:
            print("\n".join(paths))
            return 0
        if is_oracle:
            return remote(args.session, qualify_oracle(args.gpu, digest), data=archive)
        if args.command == "sync":
            return remote(
                args.session,
                extract_source(digest)
                + 'trap - EXIT\nprintf "source: %s/source\\n" "$work"\n',
                data=archive,
            )
        script = qualify(
            args.gpu,
            digest,
            args.exact_test,
            iq3=args.iq3,
            bootstrap=args.bootstrap_rust,
        )
        if args.command == "test":
            return remote(args.session, script, data=archive)
        session, status = allocate(args.session, args.gpu)
        if status:
            return status
        try:
            status = remote(session, script, data=archive)
        finally:
            try:
                stopped = stop(session)
            except (OSError, subprocess.SubprocessError):
                stopped = 1
            if stopped:
                print(
                    f"cleanup failed: check and stop session {session}", file=sys.stderr
                )
        return status or stopped
    except (OSError, ValueError, subprocess.SubprocessError, tarfile.TarError) as error:
        print(f"colab qualification: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
