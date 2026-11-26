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
    def __init__(self, upstream_urls: list[str]) -> None:
        self.upstreams = [
            replica_gateway.Upstream.parse(url) for url in upstream_urls
        ]
        self.state = replica_gateway.GatewayState(
            replica_gateway.GatewayConfig(
                upstreams=self.upstreams,
                upstream_timeout_seconds=10,
                health_interval_seconds=0,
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


if __name__ == "__main__":
    unittest.main()
