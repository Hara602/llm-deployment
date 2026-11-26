#!/usr/bin/env python3
"""End-to-end test for sleep-mode wake-on-request.

Run against the currently deployed service:

    python3 scripts/test-auto-wake.py -v

The test forces the engine to sleep through the admission proxy, then sends
one chat completion without calling /admission/wake.  It verifies that the
request wakes the engine, succeeds, and restores the awake GPU footprint.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


PROJECT_DIR = Path(__file__).resolve().parent.parent

# Determine env file: LLM_PROFILE > LLM_ENV_FILE > .env
if os.environ.get("LLM_PROFILE"):
    ENV_PATH = PROJECT_DIR / "profiles" / f"{os.environ['LLM_PROFILE']}.env"
elif os.environ.get("LLM_ENV_FILE"):
    ENV_PATH = Path(os.environ["LLM_ENV_FILE"])
else:
    ENV_PATH = PROJECT_DIR / ".env"

AWAKE_MIN_MIB = 15_000
ASLEEP_MAX_MIB = 8_192
_MISSING = object()


def load_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


class AutoWakeE2ETest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not ENV_PATH.exists():
            raise unittest.SkipTest(f"missing {ENV_PATH}")

        cls.env = load_env(ENV_PATH)
        # Load secrets if present
        secrets_path = PROJECT_DIR / ".secrets.env"
        if secrets_path.exists():
            secrets = load_env(secrets_path)
            cls.env.update(
                {key: value for key, value in secrets.items() if value}
            )

        host = cls.env.get("LLM_API_HOST", "127.0.0.1")
        if host in {"0.0.0.0", "::"}:
            host = "127.0.0.1"
        port = cls.env.get("LLM_API_PORT", "18000")
        cls.base_url = f"http://{host}:{port}"
        cls.api_key = cls.env.get("LLM_API_KEY", "")
        cls.model = cls.env.get("LLM_SERVED_MODEL_NAME", "local-llm")
        cls.gpu_ids = [
            int(item)
            for item in cls.env.get("GPU_IDS", "").split(",")
            if item.strip().isdigit()
        ]
        cls.transition_timeout = max(
            60.0,
            float(cls.env.get("SLEEP_TRANSITION_TIMEOUT_SECONDS", "300")),
        )
        cls.chat_timeout = 120.0
        cls.http = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        try:
            stats = cls._stats()
        except Exception as exc:
            raise unittest.SkipTest(
                f"service is not reachable at {cls.base_url}: {exc}"
            ) from exc

        sleep = stats.get("sleep") or {}
        if not sleep.get("enabled"):
            raise unittest.SkipTest("sleep mode is disabled on this deployment")
        if not sleep.get("wake_on_request"):
            raise unittest.SkipTest("wake_on_request is disabled")
        if sleep.get("state") == "failed":
            raise AssertionError(
                "engine is in failed state; restart the backend container first"
            )
        if not cls.api_key:
            raise unittest.SkipTest("LLM_API_KEY is missing from .env")
        if not cls.gpu_ids:
            raise unittest.SkipTest("GPU_IDS is missing from .env")
        if shutil.which("nvidia-smi") is None:
            raise unittest.SkipTest("nvidia-smi is not available")

    @classmethod
    def _json(
        cls,
        method: str,
        path: str,
        *,
        payload: Any = _MISSING,
        auth: bool = False,
        timeout: float = 10.0,
    ) -> tuple[int, Any]:
        data = None
        headers: dict[str, str] = {}
        if payload is not _MISSING:
            data = b"" if payload is None else json.dumps(payload).encode("utf-8")
            if payload is not None:
                headers["Content-Type"] = "application/json"
        if auth:
            headers["Authorization"] = f"Bearer {cls.api_key}"
        request = urllib.request.Request(
            cls.base_url + path,
            data=data,
            headers=headers,
            method=method,
        )
        try:
            with cls.http.open(request, timeout=timeout) as response:
                raw = response.read()
                return response.status, json.loads(raw) if raw else None
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            raise AssertionError(
                f"{method} {path} returned HTTP {exc.code}: {body}"
            ) from exc

    @classmethod
    def _stats(cls) -> dict[str, Any]:
        _, body = cls._json("GET", "/admission/stats", timeout=5.0)
        assert isinstance(body, dict)
        return body

    @classmethod
    def _gpu_mib(cls) -> dict[int, int]:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        )
        memory: dict[int, int] = {}
        for line in output.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit():
                memory[int(parts[0])] = int(float(parts[1]))
        missing = [gpu for gpu in cls.gpu_ids if gpu not in memory]
        if missing:
            raise AssertionError(
                f"nvidia-smi did not report GPU(s) {missing}: {output!r}"
            )
        return {gpu: memory[gpu] for gpu in cls.gpu_ids}

    def _wait_state(self, state: str, timeout: float = 15.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        last: dict[str, Any] | None = None
        while time.monotonic() < deadline:
            last = self._stats()
            if last["sleep"]["state"] == state:
                return last
            time.sleep(0.2)
        self.fail(
            f"sleep state did not become {state!r}; "
            f"last stats={json.dumps(last, ensure_ascii=False)}"
        )

    def _wait_gpu(
        self,
        predicate,
        description: str,
        timeout: float = 15.0,
    ) -> dict[int, int]:
        deadline = time.monotonic() + timeout
        last: dict[int, int] | None = None
        while time.monotonic() < deadline:
            last = self._gpu_mib()
            if all(predicate(mib) for mib in last.values()):
                return last
            time.sleep(0.2)
        self.fail(f"{description}; last GPU memory={last}")

    def _ensure_awake(self) -> None:
        try:
            if self._stats()["sleep"]["state"] != "awake":
                self._json(
                    "POST",
                    "/admission/wake",
                    payload=None,
                    timeout=self.transition_timeout,
                )
        except Exception as exc:
            print(f"cleanup: could not wake engine: {exc}", file=sys.stderr)

    def test_auto_wake_on_inference_request(self) -> None:
        self.addCleanup(self._ensure_awake)

        stats = self._stats()
        if stats["sleep"]["state"] != "awake":
            self._json(
                "POST",
                "/admission/wake",
                payload=None,
                timeout=self.transition_timeout,
            )
        stats = self._wait_state("awake", timeout=15.0)
        awake_before = self._wait_gpu(
            lambda mib: mib >= AWAKE_MIN_MIB,
            "model did not occupy GPU memory before sleep",
        )
        before = stats["sleep"]

        status, sleep_body = self._json(
            "POST",
            "/admission/sleep?level=1",
            payload=None,
            timeout=self.transition_timeout,
        )
        self.assertEqual(status, 200, sleep_body)
        self.assertEqual(sleep_body["state"], "asleep")

        stats = self._wait_state("asleep", timeout=15.0)
        asleep = self._wait_gpu(
            lambda mib: mib <= ASLEEP_MAX_MIB,
            "GPU memory did not drop after sleep",
        )
        after_sleep = stats["sleep"]
        self.assertGreaterEqual(
            after_sleep["sleep_count"],
            before["sleep_count"] + 1,
        )

        request_body = {
            "model": self.model,
            "messages": [{"role": "user", "content": "只回答两个字：唤醒。"}],
            "max_tokens": 16,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        started = time.monotonic()
        status, chat = self._json(
            "POST",
            "/v1/chat/completions",
            payload=request_body,
            auth=True,
            timeout=self.chat_timeout,
        )
        request_ms = (time.monotonic() - started) * 1000

        self.assertEqual(status, 200)
        self.assertEqual(chat.get("model"), self.model, chat)
        content = (
            chat["choices"][0]["message"].get("content") or ""
        ).strip()
        self.assertTrue(content, chat)

        stats = self._wait_state("awake", timeout=15.0)
        after = stats["sleep"]
        self.assertGreaterEqual(
            after["wake_count"],
            before["wake_count"] + 1,
        )
        self.assertEqual(after["wake_failures"], before["wake_failures"])
        self.assertEqual(after["wake_skips"], before["wake_skips"])
        self.assertIsNotNone(after["last_wake_ms"])

        awake_after = self._wait_gpu(
            lambda mib: mib >= AWAKE_MIN_MIB,
            "GPU memory did not recover after automatic wake-up",
        )
        summary = {
            "result": "pass",
            "base_url": self.base_url,
            "model": self.model,
            "gpu_ids": self.gpu_ids,
            "sleep_count_delta": after["sleep_count"] - before["sleep_count"],
            "wake_count_delta": after["wake_count"] - before["wake_count"],
            "request_ms": round(request_ms, 1),
            "last_sleep_ms": after["last_sleep_ms"],
            "last_wake_ms": after["last_wake_ms"],
            "gpu_mib": {
                "awake_before": awake_before,
                "asleep": asleep,
                "awake_after": awake_after,
            },
            "reply": content[:200],
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    unittest.main()
