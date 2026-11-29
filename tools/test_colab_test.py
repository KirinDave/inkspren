import contextlib
import hashlib
import io
import os
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import colab_test as colab


class SourceArchiveTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.git("init", "-q")
        for name in (*colab.ROOT_FILES, "src/main.rs", "src/kernels.hip"):
            self.write(name, b"reviewed source")
        for name in (
            "src/.env",
            "src/.hidden/creds.rs",
            "src/model.gguf",
            "src/credentials.json",
            "tools/private.py",
            "experiments/study.rs",
            "target/release/inkspren",
        ):
            self.write(name, b"excluded")
        self.commit()

    def git(self, *args):
        return colab.git(self.root, *args)

    def write(self, name, contents):
        path = self.root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(contents)

    def commit(self):
        self.git("add", ".")
        self.git(
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "fixture",
        )

    def test_only_allowlisted_committed_bytes_are_archived(self):
        self.write("src/main.rs", b"unreviewed modification")
        self.write("src/not_committed.rs", b"unreviewed addition")
        commit, paths, first = colab.source_archive(self.root, "HEAD")
        self.assertEqual(commit, self.git("rev-parse", "HEAD").decode().strip())
        self.assertEqual(
            set(paths), {*colab.ROOT_FILES, "src/main.rs", "src/kernels.hip"}
        )
        with tarfile.open(fileobj=io.BytesIO(first), mode="r:gz") as tar:
            self.assertEqual(tar.extractfile("src/main.rs").read(), b"reviewed source")
        self.assertEqual(first, colab.source_archive(self.root, commit)[2])

    def test_symlinks_and_binary_blobs_at_source_paths_are_rejected(self):
        path = self.root / "src/other.rs"
        path.symlink_to("/outside/local-secret")
        self.commit()
        with self.assertRaisesRegex(ValueError, "regular source file"):
            colab.source_archive(self.root, "HEAD")
        path.unlink()
        self.write("src/other.rs", b"GGUF\0")
        self.commit()
        with self.assertRaisesRegex(ValueError, "text source"):
            colab.source_archive(self.root, "HEAD")

    def add_oracle(self):
        self.write(colab.ORACLE, b"committed oracle")
        for kernel in colab.ORACLE_KERNELS:
            self.write(f"{colab.KERNEL_DIR}/{kernel}", b"kernel source")
        self.write("tests/gpu-kernels/other.cu", b"not allowlisted")
        self.write("src/gpu/kernels/.hidden.h", b"not allowlisted")
        self.write("src/gpu/kernels/.state/local.hip", b"not allowlisted")
        self.write("src/gpu/kernels/secret.json", b"not allowlisted")
        self.commit()

    def test_oracle_uses_only_committed_kernel_sources_and_exact_fixture(self):
        with self.assertRaisesRegex(ValueError, colab.ORACLE):
            colab.source_archive(self.root, "HEAD", oracle=True)
        self.add_oracle()
        self.write(colab.ORACLE, b"dirty oracle")
        _, paths, archive = colab.source_archive(self.root, "HEAD", oracle=True)
        self.assertEqual(
            set(paths),
            {colab.ORACLE, *(f"{colab.KERNEL_DIR}/{k}" for k in colab.ORACLE_KERNELS)},
        )
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
            self.assertEqual(tar.extractfile(colab.ORACLE).read(), b"committed oracle")
        self.assertNotIn(colab.ORACLE, colab.source_archive(self.root, "HEAD")[1])
        self.write(f"{colab.KERNEL_DIR}/extra.hip", b"not text\0")
        self.commit()
        with self.assertRaisesRegex(ValueError, "not a text source file"):
            colab.source_archive(self.root, "HEAD", oracle=True)

    def test_oracle_attempts_both_variants_and_requires_both_to_pass(self):
        self.add_oracle()
        _, _, archive = colab.source_archive(self.root, "HEAD", oracle=True)
        log = self.root / "oracle.log"
        fake_bin = self.root / "bin"
        fake_bin.mkdir()
        bash = shutil.which("bash")
        self.write("bin/nvidia-smi", f'#!{bash}\ncat <<< "$BOARD"\n'.encode())
        nvcc = """[[ $1 == --version ]] && exit 0
[[ -f tests/gpu-kernels/oracle.cu ]] || exit 70
[[ ! -e Cargo.toml && ! -e tests/gpu-kernels/other.cu ]] || exit 71
printf 'compile %s\n' "$*" >> "$RECORD"
mode=fp16
[[ $* == *-DINK_KV8* ]] && mode=kv8
[[ $FAIL_COMPILE == "$mode" ]] && exit 1
printf '#!%s\nprintf "run %%s\\n" %s >> "$RECORD"\n[[ $FAIL_RUN != %s ]]\n' "$BASH" "$mode" "$mode" > "${!#}"
chmod +x "${!#}"
"""
        self.write("bin/nvcc", (f"#!{bash}\n" + nvcc).encode())
        for exe in fake_bin.iterdir():
            exe.chmod(0o700)
        for gpu, board, fail_compile, fail_run, expected in (
            ("T4", "Tesla T4, 7.5, test", "", "", 0),
            ("L4", "NVIDIA L4, 8.9, test", "", "", 0),
            ("L4", "NVIDIA L4, 8.9, test", "fp16", "", 1),
            ("T4", "Tesla T4, 7.5, test", "", "kv8", 1),
            ("L4", "Tesla T4, 7.5, test", "", "", 1),
        ):
            with self.subTest(
                gpu=gpu, board=board, fail_compile=fail_compile, fail_run=fail_run
            ):
                log.unlink(missing_ok=True)
                command = colab.qualify_oracle(gpu, hashlib.sha256(archive).hexdigest())
                command = command.replace(
                    "/content/erisinky-source.XXXXXXXXXX",
                    shlex.quote(str(self.root / "stage.XXXXXXXXXX")),
                )
                result = subprocess.run(
                    [bash, "-c", "set -euo pipefail\n" + command],
                    input=archive,
                    check=False,
                    capture_output=True,
                    env={
                        **os.environ,
                        "PATH": f"{fake_bin}:{os.environ['PATH']}",
                        "BOARD": board,
                        "RECORD": str(log),
                        "FAIL_COMPILE": fail_compile,
                        "FAIL_RUN": fail_run,
                    },
                )
                self.assertEqual(
                    result.returncode, expected, (result.stdout, result.stderr)
                )
                self.assertEqual(list(self.root.glob("stage.*")), [])
                if gpu not in board:
                    self.assertFalse(log.exists())
                    continue
                rows = log.read_text().splitlines()
                builds = [r for r in rows if r.startswith("compile ")]
                self.assertEqual(len(builds), 2, rows)
                self.assertNotIn("-DINK_KV8", builds[0])
                self.assertIn("-DINK_KV8", builds[1])
                for build in builds:
                    self.assertIn(
                        f"-arch=sm_{colab.GPU_ARCH[gpu]} -std=c++17 -O3 --fmad=false",
                        build,
                    )
                self.assertEqual(
                    [r for r in rows if r.startswith("run ")],
                    [f"run {mode}" for mode in ("fp16", "kv8") if mode != fail_compile],
                )


class SessionPolicyTest(unittest.TestCase):
    archive = ("a" * 40, ("src/main.rs",), b"test archive")

    def main(self, *args):
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            return colab.main(list(args))

    def test_all_dry_runs_use_no_colab_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "fixture.gguf"
            model.write_bytes(b"GGUF" + b"0" * 20)
            with (
                patch.object(colab, "source_archive", return_value=self.archive),
                patch.object(colab.subprocess, "run") as run,
            ):
                for command, flags in (
                    ("up", ["--gpu", "T4"]),
                    ("burst", ["--gpu", "L4"]),
                    ("test", ["--gpu", "L4"]),
                    ("sync", []),
                    ("oracle", ["--gpu", "T4", "--rev", "reviewed"]),
                    ("down", []),
                    ("fetch-model", ["iq3"]),
                    ("copy-model", [str(model)]),
                ):
                    self.assertEqual(
                        self.main(command, "-s", "fixture", *flags), 0, command
                    )
                run.assert_not_called()

    def test_allocation_requires_second_opt_in_and_uses_unique_name(self):
        with patch.object(colab.subprocess, "run") as run:
            with self.assertRaises(SystemExit) as error:
                self.main("burst", "-s", "fixture", "--gpu", "L4", "--execute")
            self.assertEqual(error.exception.code, 2)
            run.assert_not_called()
            run.return_value.returncode = 0
            self.assertEqual(
                self.main(
                    "up",
                    "-s",
                    "fixture",
                    "--gpu",
                    "T4",
                    "--execute",
                    "--allow-allocation",
                ),
                0,
            )
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[:3], ["colab", "new", "-s"])
            self.assertRegex(cmd[3], r"^fixture-[0-9a-f]{12}$")
            self.assertEqual(cmd[4:], ["--gpu", "T4"])

    def test_burst_stops_only_its_allocated_session_even_if_test_fails(self):
        with (
            patch.object(colab, "source_archive", return_value=self.archive),
            patch.object(colab, "allocate", return_value=("new-run", 0)),
            patch.object(colab, "remote", return_value=17) as remote,
            patch.object(colab, "stop", return_value=0) as stop,
        ):
            self.assertEqual(
                self.main(
                    "burst",
                    "-s",
                    "fixture",
                    "--gpu",
                    "T4",
                    "--execute",
                    "--allow-allocation",
                ),
                17,
            )
            self.assertEqual(remote.call_args.args[0], "new-run")
            stop.assert_called_once_with("new-run")

    def test_oracle_execute_uses_existing_session_and_explicit_commit(self):
        with (
            patch.object(colab, "source_archive", return_value=self.archive) as archive,
            patch.object(colab, "remote", return_value=9) as remote,
            patch.object(colab, "allocate") as allocate,
        ):
            with self.assertRaises(SystemExit):
                self.main("oracle", "-s", "fixture", "--gpu", "T4", "--execute")
            remote.assert_not_called()
            self.assertEqual(
                self.main(
                    "oracle",
                    "-s",
                    "fixture",
                    "--gpu",
                    "T4",
                    "--rev",
                    "reviewed",
                    "--execute",
                ),
                9,
            )
            archive.assert_called_once_with(colab.ROOT, "reviewed", oracle=True)
            self.assertEqual(remote.call_args.args[0], "fixture")
            self.assertEqual(remote.call_args.kwargs, {"data": self.archive[2]})
            allocate.assert_not_called()

    def test_existing_test_and_models_are_separate_explicit_transfers(self):
        with (
            patch.object(colab, "source_archive", return_value=self.archive),
            patch.object(colab, "remote", return_value=0) as remote,
        ):
            self.assertEqual(
                self.main("test", "-s", "fixture", "--gpu", "L4", "--execute"), 0
            )
            self.assertEqual(remote.call_args.kwargs, {"data": self.archive[2]})
            script = remote.call_args.args[1]
            self.assertIn("INK_CUDA_ARCHS=89", script)
            self.assertNotIn("huggingface", script)
            self.assertEqual(
                self.main("fetch-model", "-s", "fixture", "q4", "--execute"), 0
            )
            self.assertIn("huggingface.co/unsloth", remote.call_args.args[1])
            self.assertIn(colab.HF_MODEL["q4"][1], remote.call_args.args[1])
            with tempfile.TemporaryDirectory() as directory:
                model = Path(directory) / "fixture.gguf"
                model.write_bytes(b"GGUF" + b"0" * 20)
                remote.side_effect = lambda _session, script, *, stream, minutes: (
                    0
                    if (
                        stream.read() == model.read_bytes()
                        and hashlib.sha256(model.read_bytes()).hexdigest() in script
                    )
                    else 88
                )
                self.assertEqual(
                    self.main("copy-model", "-s", "fixture", str(model), "--execute"), 0
                )
                bad = model.with_name("symlink.gguf")
                bad.symlink_to(model)
                self.assertEqual(
                    self.main("copy-model", "-s", "fixture", str(bad), "--execute"), 1
                )


class RemoteScriptTest(unittest.TestCase):
    def test_shell_rejects_wrong_gpu_hash_or_missing_test(self):
        root = Path(__file__).resolve().parents[1]
        _, _, archive = colab.source_archive(root, "HEAD")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            bin_dir = path / "bin"
            bin_dir.mkdir()
            for name, body in {
                "nvidia-smi": 'printf "%s\n" "$BOARD"',
                "rustc": "true",
                "nvcc": "true",
                "cargo": """if [[ $1 == --version ]]; then exit 0; fi
printf '%s\n' "$*" >> "$RECORD"
if [[ $* == *--list ]]; then
    printf '%s\n' "$LISTED"
else
    printf '%s\n' "$OUTCOME"
fi""",
            }.items():
                binary = bin_dir / name
                binary.write_text(f"#!{shutil.which('bash')}\n{body}\n")
                binary.chmod(0o700)
            script = colab.qualify(
                "T4", hashlib.sha256(archive).hexdigest(), colab.DRIVER_SMOKE
            )
            script = script.replace(
                "/content/erisinky-source.XXXXXXXXXX",
                shlex.quote(str(path / "src.XXXXXXXXXX")),
            )
            record = path / "cargo.log"
            listed = colab.DRIVER_SMOKE + ": test"
            passed = f"test {colab.DRIVER_SMOKE} ... ok"
            t4 = "Tesla T4, 7.5, test"
            for board, data, found, outcome, expected_calls, succeeds in (
                ("NVIDIA L4, 8.9, test", archive, listed, passed, 0, False),
                (t4, b"bad archive", listed, passed, 0, False),
                (t4, archive, "0 tests, 0 benchmarks", passed, 1, False),
                (t4, archive, listed, "running 0 tests", 2, False),
                (t4, archive, listed, passed, 2, True),
            ):
                with self.subTest(
                    board=board,
                    found=found,
                    outcome=outcome,
                    expected_calls=expected_calls,
                ):
                    record.unlink(missing_ok=True)
                    env = {
                        **os.environ,
                        "HOME": directory,
                        "PATH": f"{bin_dir}:{os.environ['PATH']}",
                        "RECORD": str(record),
                        "BOARD": board,
                        "LISTED": found,
                        "OUTCOME": outcome,
                    }
                    result = subprocess.run(
                        ["bash", "-c", "set -euo pipefail\n" + script],
                        input=data,
                        env=env,
                        capture_output=True,
                        check=False,
                    )
                    self.assertEqual(result.returncode == 0, succeeds, result.stderr)
                    calls = record.read_text().splitlines() if record.exists() else []
                    self.assertEqual(len(calls), expected_calls)
                    for cmd in calls:
                        self.assertIn(f"-- --ignored --exact {colab.DRIVER_SMOKE}", cmd)
                    self.assertEqual(list(path.glob("src.*")), [])
