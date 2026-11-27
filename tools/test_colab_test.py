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
            "target/release/inkling",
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
