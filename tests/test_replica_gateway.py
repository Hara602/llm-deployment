#!/usr/bin/env python3
from __future__ import annotations

import json
import socket
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "scripts"))

import replica_gateway  # noqa: E402


class FakeReplicaServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, name: str) -> None:
        super().__init__(("127.0.0.1", 0), FakeReplicaHandler)
        self.name = name
        self.healthy = True
        self.fail_status: int | None = None
        self.max_model_len: int | None = None
        self.tokenize_count: int | None = None
        self.context_error = False
        self.generation_context_error = False
        self.requests: list[dict] = []
        self.lock = threading.Lock()


class FakeReplicaHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: FakeReplicaServer

    def log_message(self, format: str, *args) -> None:
        pass

    def do_GET(self) -> None:
        if self.path == "/health":
            status = 200 if self.server.healthy else 503
            self._json(status, {"status": "ok" if status == 200 else "down"})
            return
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        document = json.loads(raw or b"{}")
        if self.path == "/tokenize":
            if self.server.tokenize_count is not None:
                count = self.server.tokenize_count
            else:
                text = json.dumps(
                    document.get("messages", document.get("prompt", "")),
                    ensure_ascii=False,
                )
                count = max(1, len(text) // 4)
            self._json(200, {"count": count, "max_model_len": 1048576})
            return
        with self.server.lock:
            self.server.requests.append(
                {
                    "path": self.path,
                    "headers": dict(self.headers),
                    "document": document,
                }
            )
        if self.server.fail_status is not None:
            self._json(self.server.fail_status, {"error": "unavailable"})
            return
        if self.server.context_error:
            self._json(400, {
                "error": {
                    "message": "Request exceeds the configured context limit",
                    "code": "context_length_exceeded",
                },
            })
            return
        if (
            self.server.generation_context_error
            and self.path == "/v1/chat/completions"
        ):
            self._json(400, {
                "error": {
                    "message": "Request exceeds the configured context limit",
                    "code": "context_length_exceeded",
                },
            })
            return
        if document.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for event in (
                f'data: {{"replica": "{self.server.name}"}}\n\n'.encode(),
                b"data: [DONE]\n\n",
            ):
                self.wfile.write(f"{len(event):x}\r\n".encode("ascii"))
                self.wfile.write(event)
                self.wfile.write(b"\r\n")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            return
        payload = json.dumps({"replica": self.server.name}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def closed_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class GatewayHarness:
    def __init__(
        self,
        upstream_urls: list[str],
        *,
        long_context_threshold: int = 0,
        capacities: list[int | None] | None = None,
        max_context_tokens: int = 0,
    ) -> None:
        self.upstreams = [
            replica_gateway.Upstream.parse(url) for url in upstream_urls
        ]
        for index, capacity in enumerate(capacities or []):
            self.upstreams[index].max_model_len = capacity
        self.state = replica_gateway.GatewayState(
            replica_gateway.GatewayConfig(
                upstreams=self.upstreams,
                upstream_timeout_seconds=10,
                health_interval_seconds=0,
                long_context_threshold=long_context_threshold,
                max_context_tokens=max_context_tokens,
            )
        )
        self.server = replica_gateway.GatewayHTTPServer(
            ("127.0.0.1", 0), self.state
        )
        self.thread = threading.Thread(
            target=self.server.serve_forever, daemon=True
        )
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"
        self.opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({})
        )

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def post(self, payload: dict) -> tuple[int, str, dict[str, str]]:
        request = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer test-key",
            },
            method="POST",
        )
        with self.opener.open(request, timeout=10) as response:
            return (
                response.status,
                response.read().decode(),
                dict(response.headers),
            )

    def get(self, path: str) -> tuple[int, str]:
        with self.opener.open(f"{self.base_url}{path}", timeout=10) as response:
            return response.status, response.read().decode()


class ReplicaGatewayTest(unittest.TestCase):
    def setUp(self) -> None:
        self.replica_a = FakeReplicaServer("a")
        self.replica_b = FakeReplicaServer("b")
        self.threads = []
        for replica in (self.replica_a, self.replica_b):
            thread = threading.Thread(
                target=replica.serve_forever, daemon=True
            )
            thread.start()
            self.threads.append(thread)
        self.gateway = GatewayHarness(
            [
                f"http://127.0.0.1:{self.replica_a.server_port}",
                f"http://127.0.0.1:{self.replica_b.server_port}",
            ]
        )

    def tearDown(self) -> None:
        self.gateway.close()
        for replica in (self.replica_a, self.replica_b):
            replica.shutdown()
            replica.server_close()
        for thread in self.threads:
            thread.join(timeout=5)

    def test_requests_are_distributed_across_replicas(self) -> None:
        replicas = [
            json.loads(self.gateway.post({"messages": []})[1])["replica"]
            for _ in range(4)
        ]
        self.assertEqual(replicas.count("a"), 2)
        self.assertEqual(replicas.count("b"), 2)

    def test_authorization_and_body_are_forwarded(self) -> None:
        self.gateway.post({"messages": [{"role": "user", "content": "hi"}]})
        received = self.replica_a.requests + self.replica_b.requests
        self.assertEqual(len(received), 1)
        self.assertEqual(
            received[0]["headers"].get("Authorization"),
            "Bearer test-key",
        )
        self.assertEqual(
            received[0]["document"]["messages"][0]["content"],
            "hi",
        )

    def test_streaming_response_is_relayed(self) -> None:
        status, body, headers = self.gateway.post(
            {"messages": [], "stream": True}
        )
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", headers.get("Content-Type", ""))
        self.assertIn("data: [DONE]", body)
        self.assertRegex(body, r'data: \{"replica": "[ab]"\}')

    def test_unhealthy_replica_is_skipped(self) -> None:
        self.replica_b.healthy = False
        self.gateway.upstreams[1].healthy = False
        replicas = [
            json.loads(self.gateway.post({"messages": []})[1])["replica"]
            for _ in range(3)
        ]
        self.assertEqual(replicas, ["a", "a", "a"])

    def test_503_from_one_replica_fails_over(self) -> None:
        self.replica_a.fail_status = 503
        replicas = [
            json.loads(self.gateway.post({"messages": []})[1])["replica"]
            for _ in range(2)
        ]
        self.assertEqual(replicas, ["b", "b"])
        self.assertGreaterEqual(self.gateway.state.snapshot()["failures_total"], 2)

    def test_all_replicas_unavailable_returns_503(self) -> None:
        gateway = GatewayHarness(
            [
                f"http://127.0.0.1:{closed_port()}",
                f"http://127.0.0.1:{closed_port()}",
            ]
        )
        try:
            with self.assertRaises(urllib.error.HTTPError) as raised:
                gateway.post({"messages": []})
            self.assertEqual(raised.exception.code, 503)
            payload = json.loads(raised.exception.read().decode())
            self.assertEqual(payload["error"]["type"], "gateway_unavailable")
        finally:
            gateway.close()

    def test_stats_reports_upstreams_and_counts(self) -> None:
        self.gateway.post({"messages": []})
        self.gateway.post({"messages": []})
        status, body = self.gateway.get("/gateway/stats")
        self.assertEqual(status, 200)
        stats = json.loads(body)
        self.assertEqual(len(stats["upstreams"]), 2)
        self.assertEqual(stats["requests_total"], 2)

    def test_gateway_health(self) -> None:
        status, body = self.gateway.get("/gateway/health")
        self.assertEqual(status, 200)
        self.assertIn("upstreams", json.loads(body))


class ContextRoutingTest(unittest.TestCase):
    def make_harness(self, *, threshold: int = 1000):
        short_a = FakeReplicaServer("short-a")
        short_b = FakeReplicaServer("short-b")
        long_d = FakeReplicaServer("long-d")
        servers = [short_a, short_b, long_d]
        threads = []
        for server in servers:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            threads.append(thread)
        gateway = GatewayHarness(
            [f"http://127.0.0.1:{server.server_address[1]}" for server in servers],
            long_context_threshold=threshold,
            capacities=[5000, 5000, 20000],
        )
        for upstream in gateway.upstreams:
            upstream.healthy = True

        def close() -> None:
            gateway.close()
            for server in servers:
                server.shutdown()
                server.server_close()

        self.addCleanup(close)
        return gateway, short_a, short_b, long_d

    def test_short_request_goes_to_small_context_replica(self) -> None:
        gateway, short_a, short_b, long_d = self.make_harness()
        status, body, _ = gateway.post({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 16,
        })
        self.assertEqual(status, 200)
        self.assertIn(json.loads(body)["replica"], {"short-a", "short-b"})
        self.assertEqual(long_d.requests, [])

    def test_long_request_goes_to_large_context_replica(self) -> None:
        gateway, short_a, short_b, long_d = self.make_harness()
        long_d.tokenize_count = 8000
        short_a.tokenize_count = 8000
        status, body, _ = gateway.post({
            "messages": [{"role": "user", "content": "x" * 100}],
            "max_tokens": 16,
        })
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["replica"], "long-d")

    def test_context_error_reroutes_to_larger_replica(self) -> None:
        gateway, short_a, short_b, long_d = self.make_harness()
        short_a.generation_context_error = True
        short_b.generation_context_error = True
        status, body, _ = gateway.post({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 16,
        })
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["replica"], "long-d")
        self.assertGreaterEqual(gateway.state.routing_counters["context_reroutes"], 1)

    def test_long_request_waits_for_stopped_large_replica(self) -> None:
        gateway, short_a, short_b, long_d = self.make_harness()
        long_d.healthy = False
        gateway.upstreams[2].healthy = False
        long_d.tokenize_count = 8000
        short_a.tokenize_count = 8000
        status, body, _ = gateway.post({
            "messages": [{"role": "user", "content": "x" * 100}],
            "max_tokens": 16,
        })
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["replica"], "long-d")

    def test_heuristic_fallback_when_tokenizer_unavailable(self) -> None:
        gateway, short_a, short_b, long_d = self.make_harness()
        for upstream in gateway.upstreams:
            upstream.healthy = False
        status, body, _ = gateway.post({
            "messages": [{"role": "user", "content": "x" * 8000}],
            "max_tokens": 16,
        })
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["replica"], "long-d")
        self.assertEqual(gateway.state.routing_counters["heuristic_fallback"], 1)

    def test_routing_counters_in_stats(self) -> None:
        gateway, *_ = self.make_harness()
        gateway.post({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8})
        status, body = gateway.get("/gateway/stats")
        stats = json.loads(body)
        self.assertEqual(stats["long_context_threshold"], 1000)
        self.assertEqual(stats["routing"]["short"], 1)
        self.assertEqual(stats["upstreams"][2]["max_model_len"], 20000)

    def test_over_deployment_limit_rejected_before_routing(self) -> None:
        short_a = FakeReplicaServer("short-a")
        long_d = FakeReplicaServer("long-d")
        servers = [short_a, long_d]
        for server in servers:
            threading.Thread(target=server.serve_forever, daemon=True).start()
        gateway = GatewayHarness(
            [f"http://127.0.0.1:{server.server_address[1]}" for server in servers],
            long_context_threshold=1000,
            capacities=[5000, 20000],
            max_context_tokens=20000,
        )
        for upstream in gateway.upstreams:
            upstream.healthy = True
        long_d.tokenize_count = 25000
        short_a.tokenize_count = 25000

        def close() -> None:
            gateway.close()
            for server in servers:
                server.shutdown()
                server.server_close()

        self.addCleanup(close)
        with self.assertRaises(urllib.error.HTTPError) as raised:
            gateway.post({
                "messages": [{"role": "user", "content": "x" * 100}],
                "max_tokens": 16,
            })
        self.assertEqual(raised.exception.code, 400)
        payload = json.loads(raised.exception.read().decode())
        self.assertEqual(payload["error"]["code"], "context_length_exceeded")
        self.assertEqual(payload["error"]["estimated_context_tokens"], 25016)
        self.assertEqual(short_a.requests, [])
        self.assertEqual(long_d.requests, [])
        self.assertEqual(gateway.state.routing_counters["over_limit_rejected"], 1)

    def test_at_deployment_limit_is_allowed(self) -> None:
        short_a = FakeReplicaServer("short-a")
        long_d = FakeReplicaServer("long-d")
        servers = [short_a, long_d]
        for server in servers:
            threading.Thread(target=server.serve_forever, daemon=True).start()
        gateway = GatewayHarness(
            [f"http://127.0.0.1:{server.server_address[1]}" for server in servers],
            long_context_threshold=1000,
            capacities=[5000, 20000],
            max_context_tokens=20000,
        )
        for upstream in gateway.upstreams:
            upstream.healthy = True
        long_d.tokenize_count = 19984
        short_a.tokenize_count = 19984

        def close() -> None:
            gateway.close()
            for server in servers:
                server.shutdown()
                server.server_close()

        self.addCleanup(close)
        status, body, _ = gateway.post({
            "messages": [{"role": "user", "content": "x" * 100}],
            "max_tokens": 16,
        })
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["replica"], "long-d")


if __name__ == "__main__":
    unittest.main()
