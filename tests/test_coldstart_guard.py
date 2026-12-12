#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

PROJECT_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_DIR / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import coldstart_guard  # noqa: E402
import model_ram  # noqa: E402

MODEL_ID = "TestOrg/test-model"
REVISION = "0123456789abcdef"


def write_snapshot(root: Path, payload: bytes = b"weights-data") -> Path:
    snapshot = root / "test-model" / REVISION
    snapshot.mkdir(parents=True, exist_ok=True)
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    (snapshot / "model.safetensors").write_bytes(payload)
    marker = {
        "source": "modelscope",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "file_count": 2,
        "total_bytes": 2 + len(payload),
    }
    (snapshot / model_ram.MARKER_NAME).write_text(
        json.dumps(marker), encoding="utf-8"
    )
    return snapshot


def write_profile(
    profiles_dir: Path,
    name: str,
    *,
    port: int,
    disk_root: Path,
    ram_root: Path,
    gpu_id: str,
) -> None:
    lines = [
        "ENGINE=vllm",
        f"INSTANCE_NAME={name}",
        "VLLM_IMAGE=example/vllm:test",
        "MODEL_SOURCE=modelscope",
        f"MODEL_ID={MODEL_ID}",
        f"MODEL_REVISION={REVISION}",
        f"MODEL_ROOT={disk_root}",
        f"MODEL_RAM_DIR={ram_root}",
        "DTYPE=auto",
        "KV_CACHE_DTYPE=auto",
        f"GPU_IDS={gpu_id}",
        "TP_SIZE=1",
        "LLM_API_HOST=127.0.0.1",
        f"LLM_API_PORT={port}",
        "LLM_SERVED_MODEL_NAME=test-model",
        f"LLM_CONTAINER_NAME=llm-{name}-api",
        f"ADMISSION_CONTAINER_NAME=llm-{name}-admission",
        f"DOCKER_NETWORK_NAME=llm-{name}-net",
        "LONG_REQUEST_THRESHOLD_TOKENS=1024",
        "MAX_CONCURRENT_LONG_REQUESTS=1",
        "LONG_REQUEST_QUEUE_CAPACITY=1",
        "LONG_REQUEST_QUEUE_TIMEOUT_SECONDS=60",
        "ADMISSION_MAX_REQUEST_BYTES=1048576",
        "ADMISSION_UPSTREAM_TIMEOUT_SECONDS=60",
        "ADMISSION_TOKENIZER_TIMEOUT_SECONDS=10",
        "MAX_MODEL_LEN=4096",
        "MAX_NUM_SEQS=1",
        "MAX_NUM_BATCHED_TOKENS=512",
        "GPU_MEMORY_UTILIZATION=0.9",
    ]
    (profiles_dir / f"{name}.env").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def http_json(
    url: str, *, method: str = "GET", payload: dict | None = None
) -> tuple[int, dict]:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=5) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


class ColdstartRamLockTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.sandbox = Path(self._tmp.name)
        (self.sandbox / "profiles").mkdir()
        (self.sandbox / "scripts").mkdir()
        for name in ("common.sh", "model-ram.sh", "model_ram.py"):
            (self.sandbox / "scripts" / name).write_bytes(
                (SCRIPTS_DIR / name).read_bytes()
            )
        self.disk = self.sandbox / "disk"
        self.ram = self.sandbox / "ram"
        self.disk_snap = write_snapshot(self.disk)
        self.ram_snap = write_snapshot(self.ram)
        write_profile(
            self.sandbox / "profiles",
            "rep-a",
            port=19001,
            disk_root=self.disk,
            ram_root=self.ram,
            gpu_id="0",
        )
        write_profile(
            self.sandbox / "profiles",
            "rep-b",
            port=19002,
            disk_root=self.disk,
            ram_root=self.ram,
            gpu_id="1",
        )

    def _start_guard(self, *, ram_mlock: bool = True) -> tuple[coldstart_guard.Guard, str]:
        docker_missing = subprocess.CompletedProcess(["docker"], 1, "", "no docker")
        patcher = mock.patch.object(
            coldstart_guard, "docker_command", return_value=docker_missing
        )
        patcher.start()
        self.addCleanup(patcher.stop)

        guard = coldstart_guard.Guard(
            ["rep-a", "rep-b"],
            idle_seconds=1800.0,
            check_interval_seconds=60.0,
            ready_timeout_seconds=10.0,
            start_failure_backoff_seconds=5.0,
            ram_mlock=ram_mlock,
            project_dir=self.sandbox,
        )
        server = coldstart_guard.GuardHTTPServer(("127.0.0.1", 0), guard)
        port = server.server_address[1]
        guard.start()
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True
        )
        thread.start()

        def _cleanup() -> None:
            server.shutdown()
            server.server_close()
            guard.stop()

        self.addCleanup(_cleanup)
        return guard, f"http://127.0.0.1:{port}"

    def _wait_ram_state(self, base_url: str, expected: str, timeout: float = 5.0) -> dict:
        deadline = time.monotonic() + timeout
        last: dict = {}
        while time.monotonic() < deadline:
            _, stats = http_json(f"{base_url}/coldstart/stats")
            snapshots = stats["ram_lock"]["snapshots"]
            if snapshots and snapshots[0]["state"] == expected:
                return stats
            last = stats
            time.sleep(0.05)
        self.fail(f"expected ram_lock state={expected}, got {last}")

    def test_deduplicates_and_locks_on_start_then_unlock_and_relock(self) -> None:
        _, base_url = self._start_guard(ram_mlock=True)
        stats = self._wait_ram_state(base_url, coldstart_guard.RAM_STATE_LOCKED)
        snapshots = stats["ram_lock"]["snapshots"]
        self.assertEqual(len(snapshots), 1)
        self.assertEqual(snapshots[0]["profiles"], ["rep-a", "rep-b"])
        expected_bytes = sum(model_ram.scan_tree(self.ram_snap).values())
        self.assertEqual(snapshots[0]["locked_bytes"], expected_bytes)

        code, unlocked = http_json(
            f"{base_url}/coldstart/ram/unlock",
            method="POST",
            payload={"ram_snapshot": str(self.ram_snap)},
        )
        self.assertEqual(code, 200)
        self.assertEqual(
            unlocked["snapshots"][0]["state"], coldstart_guard.RAM_STATE_UNLOCKED
        )
        self.assertEqual(unlocked["snapshots"][0]["locked_bytes"], 0)

        code, relocked = http_json(
            f"{base_url}/coldstart/ram/lock",
            method="POST",
            payload={"ram_snapshot": str(self.ram_snap)},
        )
        self.assertEqual(code, 200)
        self._wait_ram_state(base_url, coldstart_guard.RAM_STATE_LOCKED)

    def test_drop_script_unlocks_guard_and_transitions_to_absent(self) -> None:
        guard, base_url = self._start_guard(ram_mlock=True)
        self._wait_ram_state(base_url, coldstart_guard.RAM_STATE_LOCKED)
        port = base_url.rsplit(":", 1)[1]
        env = {
            key: value
            for key, value in os.environ.items()
            if key not in {"LLM_PROFILE", "LLM_ENV_FILE"}
        }
        env["LLM_PROFILE"] = "rep-a"
        env["COLDSTART_HOST"] = "127.0.0.1"
        env["COLDSTART_PORT"] = port

        drop = subprocess.run(
            ["bash", str(self.sandbox / "scripts" / "model-ram.sh"), "drop"],
            cwd=self.sandbox,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(drop.returncode, 0, drop.stderr)
        self.assertFalse(self.ram_snap.exists())
        guard.ram_lock.reconcile()
        stats = self._wait_ram_state(base_url, coldstart_guard.RAM_STATE_ABSENT)
        self.assertEqual(stats["ram_lock"]["snapshots"][0]["locked_bytes"], 0)

    def test_ram_mlock_can_be_disabled(self) -> None:
        _, base_url = self._start_guard(ram_mlock=False)
        _, stats = http_json(f"{base_url}/coldstart/stats")
        self.assertFalse(stats["ram_lock"]["enabled"])
        self.assertEqual(stats["ram_lock"]["snapshots"], [])

    def test_removed_snapshot_is_unlocked_on_reconcile(self) -> None:
        guard, base_url = self._start_guard(ram_mlock=True)
        self._wait_ram_state(base_url, coldstart_guard.RAM_STATE_LOCKED)
        shutil.rmtree(self.ram_snap)
        guard.ram_lock.reconcile()
        self._wait_ram_state(base_url, coldstart_guard.RAM_STATE_ABSENT)


if __name__ == "__main__":
    unittest.main()
