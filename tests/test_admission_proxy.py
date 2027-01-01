#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit


PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "scripts"))

import admission_proxy  # noqa: E402


class FakeUpstreamServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), FakeUpstreamHandler)
        self.active_generations = 0
        self.active_long_generations = 0
        self.max_active_long_generations = 0
        self.sleeping = False
        self.sleep_calls: list[int] = []
        self.wake_calls = 0
        self.wake_fails = False
        self.sleep_delay = 0.0
        self.engine = "vllm"
        self.admin_api_key: str | None = None
        self.tokenize_max_model_len = 262144
        self.release_bodies: list = []
        self.resume_bodies: list = []
        self.control_auth_headers: list[str | None] = []
        self.release_fails = False
        self.lock = threading.Lock()
        self.first_event_received = threading.Event()


class FakeUpstreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:
        if self.path == "/health":
            self._json(200, {"status": "ok"})
            return
        if urlsplit(self.path).path == "/is_sleeping":
            server: FakeUpstreamServer = self.server  # type: ignore[assignment]
            with server.lock:
                self._json(200, {"is_sleeping": server.sleeping})
            return
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length)
        path = urlsplit(self.path).path
        server: FakeUpstreamServer = self.server  # type: ignore[assignment]
        if path == "/sleep":
            level = int(parse_qs(urlsplit(self.path).query).get("level", ["1"])[0])
            if server.sleep_delay:
                time.sleep(server.sleep_delay)
            with server.lock:
                server.sleeping = True
                server.sleep_calls.append(level)
            self._json(200, {})
            return
        if path == "/wake_up":
            with server.lock:
                server.wake_calls += 1
                if server.wake_fails:
                    self._json(500, {
                        "error": {
                            "message": "CUDA Error: out of memory",
                            "code": 500,
                        },
                    })
                    return
                server.sleeping = False
            self._json(200, {})
            return

        if path in {"/release_memory_occupation", "/resume_memory_occupation"}:
            auth = self.headers.get("Authorization")
            document = json.loads(raw_body) if raw_body else None
            with server.lock:
                server.control_auth_headers.append(auth)
                if path == "/release_memory_occupation":
                    server.release_bodies.append(document)
                else:
                    server.resume_bodies.append(document)
            if server.admin_api_key and auth != f"Bearer {server.admin_api_key}":
                self._json(401, {"error": {"message": "admin key required"}})
                return
            if path == "/release_memory_occupation":
                if server.sleep_delay:
                    time.sleep(server.sleep_delay)
                with server.lock:
                    if server.release_fails:
                        self._json(400, {
                            "error": {
                                "message": "still running or queued requests",
                            },
                        })
                        return
                    if server.active_generations > 0:
                        self._json(400, {
                            "error": {
                                "message": "still running or queued requests",
                            },
                        })
                        return
                    server.sleeping = True
            else:
                with server.lock:
                    server.wake_calls += 1
                    if server.wake_fails:
                        self._json(500, {
                            "error": {"message": "CUDA Error: out of memory"},
                        })
                        return
                    server.sleeping = False
            self._json(200, {})
            return

        body = json.loads(raw_body)
        if self.path == "/tokenize":
            text = json.dumps(body.get("messages", body.get("prompt", "")), ensure_ascii=False)
            if "huge" in text:
                count = 300000
            elif "long" in text:
                count = 90
            else:
                count = 5
            self._json(200, {
                "count": count,
                "max_model_len": server.tokenize_max_model_len,
                "tokens": list(range(count)),
            })
            return
        if self.path == "/v1/chat/completions":
            server: FakeUpstreamServer = self.server  # type: ignore[assignment]
            is_long = "long" in json.dumps(
                body.get("messages", ""),
                ensure_ascii=False,
            )
            with server.lock:
                server.active_generations += 1
                if is_long:
                    server.active_long_generations += 1
                    server.max_active_long_generations = max(
                        server.max_active_long_generations,
                        server.active_long_generations,
                    )
            try:
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    self._send_chunk(b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n')
                    # Only finish the stream if the client saw the first event.
                    if server.first_event_received.wait(timeout=3):
                        self._send_chunk(b"data: [DONE]\n\n")
                    self.wfile.write(b"0\r\n\r\n")
                    return
                time.sleep(1.0 if is_long else 0.01)
                self._json(200, {
                    "id": "fake",
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }],
                })
            finally:
                with server.lock:
                    server.active_generations -= 1
                    if is_long:
                        server.active_long_generations -= 1
            return
        self._json(404, {"error": "not found"})

    def _send_chunk(self, payload: bytes) -> None:
        self.wfile.write(f"{len(payload):x}\r\n".encode() + payload + b"\r\n")
        self.wfile.flush()

    def _json(self, status: int, document: dict) -> None:
        body = json.dumps(document, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def log_message(self, *_args) -> None:
        pass


class AdmissionProxyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.upstream = FakeUpstreamServer()
        cls.upstream_thread = threading.Thread(
            target=cls.upstream.serve_forever,
            daemon=True,
        )
        cls.upstream_thread.start()

        upstream_port = cls.upstream.server_address[1]
        config = admission_proxy.ProxyConfig(
            listen_host="127.0.0.1",
            listen_port=0,
            upstream=admission_proxy.Upstream.parse(
                f"http://127.0.0.1:{upstream_port}"
            ),
            long_threshold=50,
            max_long_requests=1,
            queue_capacity=0,
            queue_timeout_seconds=1,
            max_request_bytes=1024 * 1024,
            upstream_timeout_seconds=10,
            tokenizer_timeout_seconds=5,
        )
        cls.proxy = admission_proxy.AdmissionHTTPServer(
            ("127.0.0.1", 0),
            config,
        )
        cls.proxy_thread = threading.Thread(
            target=cls.proxy.serve_forever,
            daemon=True,
        )
        cls.proxy_thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.proxy.server_address[1]}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.proxy.shutdown()
        cls.proxy.server_close()
        cls.upstream.shutdown()
        cls.upstream.server_close()

    def _chat(self, keyword: str, max_tokens: int, *, stream: bool = False):
        body = {
            "model": "local-llm",
            "messages": [{"role": "user", "content": keyword}],
            "max_tokens": max_tokens,
            "stream": stream,
        }
        request = urllib.request.Request(
            self.base_url + "/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        return urllib.request.urlopen(request, timeout=10)

    def test_sse_first_event_arrives_before_upstream_finishes(self) -> None:
        self.upstream.first_event_received.clear()
        with self._chat("short", 5, stream=True) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(response.headers.get_content_type(), "text/event-stream")
            self.assertEqual(
                response.readline(), b'data: {"choices":[{"delta":{"content":"hi"}}]}\n'
            )
            self.assertEqual(response.readline(), b"\n")
            self.upstream.first_event_received.set()
            self.assertEqual(
                response.read(), b"data: [DONE]\n\n",
                "Upstream timed out waiting for the client to receive the first event",
            )

    def test_long_concurrency_limit_and_short_bypass(self) -> None:
        result: dict[str, int] = {}

        def send_long() -> None:
            with self._chat("long", 20) as response:
                result["status"] = response.status

        long_thread = threading.Thread(target=send_long)
        long_thread.start()

        deadline = time.monotonic() + 2
        while self.upstream.max_active_long_generations < 1:
            if time.monotonic() >= deadline:
                self.fail("long generation did not start")
            time.sleep(0.01)

        with self._chat("short", 5) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(response.headers["X-Admission-Mode"], "short")

        with self.assertRaises(urllib.error.HTTPError) as raised:
            self._chat("long", 20)
        self.assertEqual(raised.exception.code, 429)
        error = json.loads(raised.exception.read())
        self.assertEqual(error["error"]["code"], "long_request_queue_full")

        long_thread.join(timeout=5)
        self.assertEqual(result["status"], 200)
        self.assertEqual(self.upstream.max_active_long_generations, 1)

        with urllib.request.urlopen(
            self.base_url + "/admission/stats",
            timeout=5,
        ) as response:
            stats = json.load(response)
        self.assertEqual(stats["active_long_requests"], 0)
        self.assertEqual(stats["queue_full_rejections"], 1)

    def test_health_proxy(self) -> None:
        with urllib.request.urlopen(self.base_url + "/health", timeout=5) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(json.load(response)["status"], "ok")

    def test_internal_batch_endpoint_is_blocked(self) -> None:
        request = urllib.request.Request(
            self.base_url + "/v1/chat/completions/batch",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as raised:
            urllib.request.urlopen(request, timeout=5)
        self.assertEqual(raised.exception.code, 501)

    def test_long_request_waits_for_available_slot(self) -> None:
        gate = admission_proxy.AdmissionGate(1, 1, 2)
        gate.enter_long()
        queue_ms: list[float] = []
        thread = threading.Thread(target=lambda: queue_ms.append(gate.enter_long()))
        thread.start()
        time.sleep(0.05)
        self.assertEqual(gate.snapshot()["waiting_long_requests"], 1)
        gate.leave_long()
        thread.join(timeout=2)
        self.assertFalse(thread.is_alive())
        self.assertGreater(queue_ms[0], 0)
        gate.leave_long()

    def test_long_request_wait_timeout(self) -> None:
        gate = admission_proxy.AdmissionGate(1, 1, 0.05)
        gate.enter_long()
        with self.assertRaises(admission_proxy.LongRequestWaitTimeout):
            gate.enter_long()
        self.assertEqual(gate.snapshot()["queue_timeouts"], 1)
        gate.leave_long()



class SleepModeProxyTest(unittest.TestCase):
    def make_harness(
        self,
        *,
        idle_sleep_seconds: float,
        wake_on_request: bool = True,
        initially_sleeping: bool = False,
        min_free_mib_per_gpu: int = 0,
        gpu_free_mib_provider=None,
    ):
        upstream = FakeUpstreamServer()
        upstream.sleeping = initially_sleeping
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        config = admission_proxy.ProxyConfig(
            listen_host="127.0.0.1",
            listen_port=0,
            upstream=admission_proxy.Upstream.parse(
                f"http://127.0.0.1:{upstream.server_address[1]}"
            ),
            long_threshold=50,
            max_long_requests=1,
            queue_capacity=0,
            queue_timeout_seconds=1,
            max_request_bytes=1024 * 1024,
            upstream_timeout_seconds=10,
            tokenizer_timeout_seconds=5,
            sleep_enabled=True,
            idle_sleep_seconds=idle_sleep_seconds,
            sleep_level=1,
            sleep_check_interval_seconds=0.05,
            sleep_transition_timeout_seconds=5,
            wake_on_request=wake_on_request,
            min_free_mib_per_gpu=min_free_mib_per_gpu,
            gpu_free_mib_provider=gpu_free_mib_provider,
        )
        proxy = admission_proxy.AdmissionHTTPServer(("127.0.0.1", 0), config)
        threading.Thread(target=proxy.serve_forever, daemon=True).start()
        base_url = f"http://127.0.0.1:{proxy.server_address[1]}"

        def close() -> None:
            proxy.shutdown()
            proxy.server_close()
            upstream.shutdown()
            upstream.server_close()

        self.addCleanup(close)
        return upstream, base_url

    def _chat_request(self, base_url: str, keyword: str, max_tokens: int):
        body = {
            "model": "local-llm",
            "messages": [{"role": "user", "content": keyword}],
            "max_tokens": max_tokens,
        }
        return urllib.request.Request(
            base_url + "/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

    def _chat(self, base_url: str, keyword: str, max_tokens: int):
        return urllib.request.urlopen(
            self._chat_request(base_url, keyword, max_tokens),
            timeout=10,
        )

    def _post(self, url: str) -> dict:
        request = urllib.request.Request(url, data=b"", method="POST")
        with urllib.request.urlopen(request, timeout=10) as response:
            return json.load(response)

    def _stats(self, base_url: str) -> dict:
        with urllib.request.urlopen(base_url + "/admission/stats", timeout=5) as response:
            return json.load(response)

    def _wait_until(self, predicate, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(0.02)
        return False

    def test_auto_sleep_then_wake_on_request(self) -> None:
        upstream, base_url = self.make_harness(idle_sleep_seconds=0.3)
        self.assertTrue(self._wait_until(lambda: upstream.sleeping, 3.0))
        stats = self._stats(base_url)
        self.assertEqual(stats["sleep"]["state"], "asleep")
        self.assertGreaterEqual(stats["sleep"]["sleep_count"], 1)
        with self._chat(base_url, "short", 5) as response:
            self.assertEqual(response.status, 200)
        self.assertFalse(upstream.sleeping)
        self.assertTrue(
            self._wait_until(
                lambda: self._stats(base_url)["sleep"]["state"] == "awake",
                3.0,
            )
        )
        self.assertGreaterEqual(self._stats(base_url)["sleep"]["wake_count"], 1)

    def test_manual_sleep_and_wake(self) -> None:
        upstream, base_url = self.make_harness(idle_sleep_seconds=0)
        response = self._post(base_url + "/admission/sleep")
        self.assertEqual(response["state"], "asleep")
        self.assertTrue(upstream.sleeping)
        self.assertEqual(self._stats(base_url)["sleep"]["state"], "asleep")
        response = self._post(base_url + "/admission/wake")
        self.assertEqual(response["state"], "awake")
        self.assertFalse(upstream.sleeping)

    def test_sleep_is_rejected_while_a_request_is_in_flight(self) -> None:
        upstream, base_url = self.make_harness(idle_sleep_seconds=5.0)
        result: dict[str, int] = {}

        def send() -> None:
            with self._chat(base_url, "long", 20) as response:
                result["status"] = response.status

        thread = threading.Thread(target=send)
        thread.start()
        self.assertTrue(
            self._wait_until(
                lambda: upstream.active_long_generations >= 1,
                2.0,
            )
        )
        request = urllib.request.Request(
            base_url + "/admission/sleep",
            data=b"",
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as raised:
            urllib.request.urlopen(request, timeout=5)
        self.assertEqual(raised.exception.code, 409)
        error = json.loads(raised.exception.read())
        self.assertEqual(error["error"]["code"], "engine_busy")
        thread.join(timeout=5)
        self.assertEqual(result["status"], 200)
        self.assertFalse(upstream.sleeping)

    def test_internal_sleep_endpoint_is_blocked(self) -> None:
        upstream, base_url = self.make_harness(idle_sleep_seconds=0)
        for path in (
            "/sleep",
            "/wake_up",
            "/pause",
            "/collective_rpc",
            "/sleep/",
            "//sleep",
            "/%73leep",
            "/x/../sleep",
        ):
            with self.subTest(path=path):
                request = urllib.request.Request(
                    base_url + path,
                    data=b"",
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as raised:
                    urllib.request.urlopen(request, timeout=5)
                self.assertEqual(raised.exception.code, 404)
        self.assertEqual(upstream.sleep_calls, [])
        self.assertFalse(upstream.sleeping)

    def test_auto_sleep_can_be_disabled(self) -> None:
        upstream, _base_url = self.make_harness(idle_sleep_seconds=0)
        time.sleep(0.5)
        self.assertFalse(upstream.sleeping)

    def test_wake_on_request_can_be_disabled(self) -> None:
        upstream, base_url = self.make_harness(
            idle_sleep_seconds=0.2,
            wake_on_request=False,
        )
        self.assertTrue(self._wait_until(lambda: upstream.sleeping, 3.0))
        with self.assertRaises(urllib.error.HTTPError) as raised:
            self._chat(base_url, "short", 5)
        self.assertEqual(raised.exception.code, 503)
        error = json.loads(raised.exception.read())
        self.assertEqual(error["error"]["code"], "engine_asleep")
        self.assertTrue(upstream.sleeping)
        self._post(base_url + "/admission/wake")
        self.assertFalse(upstream.sleeping)

    def test_proxy_recognizes_an_already_sleeping_backend(self) -> None:
        upstream, base_url = self.make_harness(
            idle_sleep_seconds=0,
            initially_sleeping=True,
        )
        self.assertEqual(self._stats(base_url)["sleep"]["state"], "asleep")
        with self._chat(base_url, "short", 5) as response:
            self.assertEqual(response.status, 200)
        self.assertFalse(upstream.sleeping)

    def test_wake_is_skipped_when_memory_is_short(self) -> None:
        free = {"mib": [30000, 30000]}
        upstream, base_url = self.make_harness(
            idle_sleep_seconds=0.2,
            min_free_mib_per_gpu=20000,
            gpu_free_mib_provider=lambda: list(free["mib"]),
        )
        self.assertTrue(self._wait_until(lambda: upstream.sleeping, 3.0))
        # A neighbour now holds most of the memory: waking would OOM.
        free["mib"] = [17000, 17000]
        with self.assertRaises(urllib.error.HTTPError) as raised:
            self._chat(base_url, "short", 5)
        self.assertEqual(raised.exception.code, 503)
        error = json.loads(raised.exception.read())
        self.assertEqual(error["error"]["code"], "engine_wake_skipped")
        # The engine stayed asleep and never attempted a doomed wake-up.
        self.assertTrue(upstream.sleeping)
        self.assertEqual(upstream.wake_calls, 0)
        snapshot = self._stats(base_url)["sleep"]
        self.assertEqual(snapshot["state"], "asleep")
        self.assertGreaterEqual(snapshot["wake_skips"], 1)
        self.assertEqual(snapshot["last_free_mib_per_gpu"], [17000, 17000])

    def test_wake_recovers_once_memory_is_released(self) -> None:
        free = {"mib": [30000, 30000]}
        upstream, base_url = self.make_harness(
            idle_sleep_seconds=0.2,
            min_free_mib_per_gpu=20000,
            gpu_free_mib_provider=lambda: list(free["mib"]),
        )
        self.assertTrue(self._wait_until(lambda: upstream.sleeping, 3.0))
        free["mib"] = [15000, 15000]
        with self.assertRaises(urllib.error.HTTPError):
            self._chat(base_url, "short", 5)
        self.assertTrue(upstream.sleeping)
        # The neighbour exits; the next request wakes the engine on its own.
        free["mib"] = [29000, 29000]
        with self._chat(base_url, "short", 5) as response:
            self.assertEqual(response.status, 200)
        self.assertFalse(upstream.sleeping)
        self.assertGreaterEqual(upstream.wake_calls, 1)

    def test_manual_wake_reports_skipped_memory(self) -> None:
        free = {"mib": [10000, 10000]}
        upstream, base_url = self.make_harness(
            idle_sleep_seconds=0,
            min_free_mib_per_gpu=20000,
            gpu_free_mib_provider=lambda: list(free["mib"]),
        )
        self._post(base_url + "/admission/sleep")
        self.assertTrue(upstream.sleeping)
        request = urllib.request.Request(
            base_url + "/admission/wake",
            data=b"",
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as raised:
            urllib.request.urlopen(request, timeout=5)
        self.assertEqual(raised.exception.code, 503)
        error = json.loads(raised.exception.read())
        self.assertEqual(error["error"]["code"], "engine_wake_skipped")
        self.assertTrue(upstream.sleeping)

    def test_memory_query_failure_does_not_block_wake(self) -> None:
        def boom() -> list[int]:
            raise RuntimeError("nvidia-smi unavailable")

        upstream, base_url = self.make_harness(
            idle_sleep_seconds=0.2,
            min_free_mib_per_gpu=20000,
            gpu_free_mib_provider=boom,
        )
        self.assertTrue(self._wait_until(lambda: upstream.sleeping, 3.0))
        with self._chat(base_url, "short", 5) as response:
            self.assertEqual(response.status, 200)
        self.assertFalse(upstream.sleeping)

    def test_wake_failure_latches_the_engine_as_failed(self) -> None:
        upstream, base_url = self.make_harness(idle_sleep_seconds=0)
        upstream.wake_fails = True
        self._post(base_url + "/admission/sleep")
        self.assertTrue(upstream.sleeping)
        # The OOM wake-up wedges the engine; the proxy must latch FAILED and
        # stop retrying rather than hammering a broken engine.
        with self.assertRaises(urllib.error.HTTPError) as raised:
            self._chat(base_url, "short", 5)
        self.assertEqual(raised.exception.code, 503)
        self.assertEqual(
            json.loads(raised.exception.read())["error"]["code"],
            "engine_failed",
        )
        snapshot = self._stats(base_url)["sleep"]
        self.assertEqual(snapshot["state"], "failed")
        self.assertEqual(snapshot["wake_failures"], 1)
        first_wake_calls = upstream.wake_calls
        # Further requests get a clear failure without new wake attempts.
        time.sleep(0.3)
        with self.assertRaises(urllib.error.HTTPError) as raised:
            self._chat(base_url, "short", 5)
        self.assertEqual(raised.exception.code, 503)
        self.assertEqual(
            json.loads(raised.exception.read())["error"]["code"],
            "engine_failed",
        )
        self.assertEqual(upstream.wake_calls, first_wake_calls)
        self.assertEqual(
            self._stats(base_url)["sleep"]["wake_failures"], 1
        )


class SGLangSleepModeProxyTest(unittest.TestCase):
    ADMIN_KEY = "test-admin-key"

    def make_harness(
        self,
        *,
        idle_sleep_seconds: float,
        wake_on_request: bool = True,
        initially_sleeping: bool = False,
        min_free_mib_per_gpu: int = 0,
        gpu_free_mib_provider=None,
        admin_api_key: str | None = ADMIN_KEY,
        max_model_len: int | None = None,
        tokenize_max_model_len: int = 1048576,
    ):
        upstream = FakeUpstreamServer()
        upstream.engine = "sglang"
        upstream.admin_api_key = admin_api_key
        upstream.tokenize_max_model_len = tokenize_max_model_len
        upstream.sleeping = initially_sleeping
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        config = admission_proxy.ProxyConfig(
            listen_host="127.0.0.1",
            listen_port=0,
            upstream=admission_proxy.Upstream.parse(
                f"http://127.0.0.1:{upstream.server_address[1]}"
            ),
            long_threshold=50,
            max_long_requests=1,
            queue_capacity=0,
            queue_timeout_seconds=1,
            max_request_bytes=1024 * 1024,
            upstream_timeout_seconds=10,
            tokenizer_timeout_seconds=5,
            sleep_enabled=True,
            idle_sleep_seconds=idle_sleep_seconds,
            sleep_level=1,
            sleep_check_interval_seconds=0.05,
            sleep_transition_timeout_seconds=5,
            wake_on_request=wake_on_request,
            min_free_mib_per_gpu=min_free_mib_per_gpu,
            gpu_free_mib_provider=gpu_free_mib_provider,
            engine="sglang",
            admin_api_key=admin_api_key,
            max_model_len=max_model_len,
        )
        proxy = admission_proxy.AdmissionHTTPServer(("127.0.0.1", 0), config)
        threading.Thread(target=proxy.serve_forever, daemon=True).start()
        base_url = f"http://127.0.0.1:{proxy.server_address[1]}"

        def close() -> None:
            proxy.shutdown()
            proxy.server_close()
            upstream.shutdown()
            upstream.server_close()

        self.addCleanup(close)
        return upstream, base_url

    def _chat(self, base_url: str, keyword: str, max_tokens: int):
        body = {
            "model": "local-llm",
            "messages": [{"role": "user", "content": keyword}],
            "max_tokens": max_tokens,
        }
        request = urllib.request.Request(
            base_url + "/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        return urllib.request.urlopen(request, timeout=10)

    def _post(self, url: str) -> dict:
        request = urllib.request.Request(url, data=b"", method="POST")
        with urllib.request.urlopen(request, timeout=10) as response:
            return json.load(response)

    def _stats(self, base_url: str) -> dict:
        with urllib.request.urlopen(
            base_url + "/admission/stats", timeout=5
        ) as response:
            return json.load(response)

    def test_sleep_and_wake_use_memory_occupation_endpoints(self) -> None:
        upstream, base_url = self.make_harness(idle_sleep_seconds=0)
        expected_body = {"tags": ["kv_cache", "weights"]}
        self.assertTrue(upstream.resume_bodies)
        self.assertEqual(upstream.resume_bodies[0], expected_body)

        self._post(base_url + "/admission/sleep")
        self.assertTrue(upstream.sleeping)
        self.assertEqual(upstream.release_bodies[-1], expected_body)
        self.assertEqual(upstream.sleep_calls, [])

        with self._chat(base_url, "short", 5) as response:
            self.assertEqual(response.status, 200)
        self.assertFalse(upstream.sleeping)
        self.assertGreaterEqual(upstream.wake_calls, 1)
        self.assertTrue(all(
            header == f"Bearer {self.ADMIN_KEY}"
            for header in upstream.control_auth_headers
        ))

    def test_startup_resume_wakes_an_already_sleeping_backend(self) -> None:
        upstream, base_url = self.make_harness(
            idle_sleep_seconds=0,
            initially_sleeping=True,
        )
        self.assertFalse(upstream.sleeping)
        self.assertEqual(self._stats(base_url)["sleep"]["state"], "awake")
        with self._chat(base_url, "short", 5) as response:
            self.assertEqual(response.status, 200)

    def test_busy_release_keeps_the_engine_awake(self) -> None:
        upstream, base_url = self.make_harness(idle_sleep_seconds=0)
        upstream.release_fails = True
        with self.assertRaises(urllib.error.HTTPError) as raised:
            self._post(base_url + "/admission/sleep")
        self.assertEqual(raised.exception.code, 503)
        self.assertEqual(
            json.loads(raised.exception.read())["error"]["code"],
            "engine_sleep_failed",
        )
        snapshot = self._stats(base_url)["sleep"]
        self.assertEqual(snapshot["state"], "awake")
        self.assertEqual(snapshot["sleep_failures"], 1)
        upstream.release_fails = False
        with self._chat(base_url, "short", 5) as response:
            self.assertEqual(response.status, 200)

    def test_wrong_admin_key_is_reported_as_sleep_failure(self) -> None:
        upstream, base_url = self.make_harness(
            idle_sleep_seconds=0,
            admin_api_key="wrong-key",
        )
        upstream.admin_api_key = self.ADMIN_KEY
        with self.assertRaises(urllib.error.HTTPError) as raised:
            self._post(base_url + "/admission/sleep")
        self.assertEqual(raised.exception.code, 503)
        snapshot = self._stats(base_url)["sleep"]
        self.assertEqual(snapshot["state"], "awake")
        self.assertIn("401", snapshot["last_error"])

    def test_tokenize_limit_is_clamped_to_max_model_len(self) -> None:
        _, base_url = self.make_harness(
            idle_sleep_seconds=0,
            max_model_len=262144,
        )
        with self.assertRaises(urllib.error.HTTPError) as raised:
            self._chat(base_url, "huge", 16)
        self.assertEqual(raised.exception.code, 400)
        self.assertEqual(
            json.loads(raised.exception.read())["error"]["code"],
            "context_length_exceeded",
        )
        with self._chat(base_url, "short", 16) as response:
            self.assertEqual(response.status, 200)

    def test_sglang_control_and_native_endpoints_are_blocked(self) -> None:
        _, base_url = self.make_harness(idle_sleep_seconds=0)
        for path in (
            "/generate",
            "/flush_cache",
            "/release_memory_occupation",
            "/resume_memory_occupation",
            "/update_weights_from_disk",
            "/pause_generation",
        ):
            request = urllib.request.Request(
                base_url + path,
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.subTest(path=path):
                with self.assertRaises(urllib.error.HTTPError) as raised:
                    urllib.request.urlopen(request, timeout=5)
                self.assertIn(raised.exception.code, {404, 501})

    def test_parse_args_requires_admin_key_for_sglang_sleep(self) -> None:
        env_backup = {
            key: os.environ.get(key)
            for key in ("ENGINE", "SLEEP_MODE_ENABLED", "SGLANG_ADMIN_API_KEY")
        }
        argv_backup = sys.argv
        try:
            os.environ["ENGINE"] = "sglang"
            os.environ["SLEEP_MODE_ENABLED"] = "true"
            os.environ.pop("SGLANG_ADMIN_API_KEY", None)
            admission_proxy.FILE_ENV.pop("SGLANG_ADMIN_API_KEY", None)
            sys.argv = ["admission_proxy.py"]
            with self.assertRaises(SystemExit) as raised:
                admission_proxy.parse_args()
            self.assertEqual(raised.exception.code, 2)
            os.environ["SGLANG_ADMIN_API_KEY"] = self.ADMIN_KEY
            args = admission_proxy.parse_args()
            self.assertEqual(args.engine, "sglang")
            self.assertEqual(args.admin_api_key, self.ADMIN_KEY)
        finally:
            sys.argv = argv_backup
            for key, value in env_backup.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


if __name__ == "__main__":
    unittest.main()
