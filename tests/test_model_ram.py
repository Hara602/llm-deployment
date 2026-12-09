#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_DIR / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import model_ram  # noqa: E402

MODEL_ID = "TestOrg/test-model"
REVISION = "0123456789abcdef"


def make_snapshot(root: Path, payload: bytes = b"weights") -> Path:
    snapshot = root / "test-model" / REVISION
    (snapshot / "sub").mkdir(parents=True)
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    (snapshot / "sub" / "model.safetensors").write_bytes(payload)
    marker = {
        "source": "modelscope",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "file_count": 2,
        "total_bytes": len(b"{}") + len(payload),
    }
    (snapshot / model_ram.MARKER_NAME).write_text(
        json.dumps(marker), encoding="utf-8"
    )
    return snapshot


def copy_args(disk: Path, ram: Path) -> list[str]:
    return [
        "--model-root", str(disk),
        "--ram-root", str(ram),
        "--model-id", MODEL_ID,
        "--revision", REVISION,
    ]


def run_cli(command: str, disk: Path, ram: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "model_ram.py"),
         command, *copy_args(disk, ram)],
        capture_output=True,
        text=True,
        check=False,
    )


def source_common(
    sandbox: Path, variable: str, env_extra: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"LLM_PROFILE", "LLM_ENV_FILE"}
    }
    env["LLM_PROFILE"] = "qwen4-35b-a3b-a"
    env.update(env_extra)
    common_copy = sandbox / "scripts" / "common.sh"
    script = f'source "{common_copy}" >/dev/null 2>&1; printf "%s" "${{{variable}}}"'
    return subprocess.run(
        ["bash", "-c", script],
        cwd=sandbox,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


class CopyTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        base = Path(self._tmp.name)
        self.disk = base / "disk"
        self.ram = base / "ram"
        self.source = make_snapshot(self.disk)

    def test_copy_then_idempotent(self) -> None:
        result = run_cli("copy", self.disk, self.ram)
        self.assertEqual(result.returncode, 0, result.stderr)
        dest = self.ram / "test-model" / REVISION
        self.assertTrue(model_ram.copy_matches(self.source, dest))
        again = run_cli("copy", self.disk, self.ram)
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertIn("already up to date", again.stdout)
        leftovers = [
            path.name for path in (self.ram / "test-model").iterdir()
            if path.name.startswith(".")
        ]
        self.assertEqual(leftovers, [])

    def test_incomplete_copy_is_redone(self) -> None:
        dest = make_snapshot(self.ram, payload=b"short")
        result = run_cli("copy", self.disk, self.ram)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(model_ram.copy_matches(self.source, dest))
        self.assertEqual(
            (dest / "sub" / "model.safetensors").read_bytes(), b"weights"
        )

    def test_missing_marker_is_not_served(self) -> None:
        dest = make_snapshot(self.ram)
        (dest / model_ram.MARKER_NAME).unlink()
        self.assertFalse(model_ram.copy_matches(self.source, dest))

    def test_copy_requires_source_marker(self) -> None:
        (self.source / model_ram.MARKER_NAME).unlink()
        result = run_cli("copy", self.disk, self.ram)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("download-complete.json", result.stderr)

    def test_status_and_drop(self) -> None:
        run_cli("copy", self.disk, self.ram)
        status = run_cli("status", self.disk, self.ram)
        self.assertEqual(status.returncode, 0, status.stderr)
        report = json.loads(status.stdout)
        self.assertTrue(report["ram_copy_present"])
        self.assertTrue(report["ram_copy_matches_disk"])
        self.assertGreater(report["resident_bytes"], 0)
        drop = run_cli("drop", self.disk, self.ram)
        self.assertEqual(drop.returncode, 0, drop.stderr)
        self.assertFalse((self.ram / "test-model" / REVISION).exists())
        self.assertTrue((self.source / "config.json").is_file())


class CommonShSelectionTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.sandbox = Path(self._tmp.name)
        self.ram = self.sandbox / "ram"
        scripts = self.sandbox / "scripts"
        scripts.mkdir()
        for name in ("common.sh", "model-ram.sh", "model_ram.py"):
            (scripts / name).write_bytes((SCRIPTS_DIR / name).read_bytes())
        profiles = self.sandbox / "profiles"
        profiles.mkdir()
        profile_text = (
            PROJECT_DIR / "profiles" / "qwen4-35b-a3b-a.env"
        ).read_text(encoding="utf-8")
        (profiles / "qwen4-35b-a3b-a.env").write_text(
            "\n".join(
                line
                for line in profile_text.splitlines()
                if not line.startswith("MODEL_RAM_DIR=")
            )
            + "\n",
            encoding="utf-8",
        )
        values = dict(
            line.split("=", 1)
            for line in profile_text.splitlines()
            if "=" in line and not line.startswith("#")
        )
        self.profile_snapshot = (
            self.ram
            / values["MODEL_ID"].rsplit("/", 1)[-1]
            / values["MODEL_REVISION"]
        )

    def populate_ram(self) -> None:
        self.profile_snapshot.mkdir(parents=True)
        (self.profile_snapshot / model_ram.MARKER_NAME).write_text(
            "{}", encoding="utf-8"
        )

    def test_populated_ram_copy_is_selected(self) -> None:
        self.populate_ram()
        mount = source_common(
            self.sandbox, "MODEL_MOUNT", {"MODEL_RAM_DIR": str(self.ram)}
        )
        self.assertEqual(mount.returncode, 0, mount.stderr)
        self.assertEqual(mount.stdout, str(self.ram))
        directory = source_common(
            self.sandbox, "MODEL_DIR", {"MODEL_RAM_DIR": str(self.ram)}
        )
        self.assertEqual(directory.stdout, str(self.profile_snapshot))

    def test_empty_ram_dir_falls_back_to_disk(self) -> None:
        mount = source_common(
            self.sandbox, "MODEL_MOUNT", {"MODEL_RAM_DIR": str(self.ram)}
        )
        self.assertEqual(mount.returncode, 0, mount.stderr)
        self.assertEqual(mount.stdout, "/data/chr/llm-models")

    def test_unset_ram_dir_keeps_disk(self) -> None:
        mount = source_common(self.sandbox, "MODEL_MOUNT", {})
        self.assertEqual(mount.returncode, 0, mount.stderr)
        self.assertEqual(mount.stdout, "/data/chr/llm-models")

    def test_relative_ram_dir_is_rejected(self) -> None:
        result = source_common(
            self.sandbox, "MODEL_MOUNT", {"MODEL_RAM_DIR": "relative/path"}
        )
        self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
