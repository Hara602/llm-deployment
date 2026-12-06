#!/usr/bin/env python3
"""Round-robin gateway for identical vLLM replicas.

Fronts several admission proxies that serve the same model alias. Requests are
balanced with least-in-flight selection and round-robin tie-breaking; streaming
responses are relayed chunk by chunk. A 503 from one replica (for example a
skipped wake-up) is retried on another replica before anything is sent to the
client.
"""
from __future__ import annotations

import argparse
import http.client
import json
import signal
import sys
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit


HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "trailers",
    "transfer-encoding",
    "upgrade",
}
RETRYABLE_STATUS = {502, 503, 504}
MAX_ERROR_BODY_BYTES = 1_048_576
GENERATION_PATHS = {
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/messages",
    "/v1/responses",
}


@dataclass
class Upstream:
    url: str
    host: str
    port: int
    profile: str | None = None
    max_model_len: int | None = None
    healthy: bool | None = None
    inflight: int = 0
    total_requests: int = 0
    total_failures: int = 0
    last_error: str | None = None

    @classmethod
    def parse(cls, url: str) -> "Upstream":
        parsed = urlsplit(url)
        if parsed.scheme != "http" or not parsed.hostname:
            raise ValueError(f"upstream must be an http URL: {url}")
        port = parsed.port or 80
        if parsed.path not in {"", "/"} or parsed.query:
            raise ValueError(f"upstream must not include a path: {url}")
        return cls(
            url=f"http://{parsed.hostname}:{port}",
            host=parsed.hostname,
            port=port,
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "profile": self.profile,
            "max_model_len": self.max_model_len,
            "healthy": self.healthy,
            "inflight": self.inflight,
            "total_requests": self.total_requests,
            "total_failures": self.total_failures,
            "last_error": self.last_error,
        }


@dataclass
class GatewayConfig:
    upstreams: list[Upstream]
    upstream_timeout_seconds: float = 1200.0
    max_request_bytes: int = 16 * 1024 * 1024
    health_interval_seconds: float = 30.0
    health_timeout_seconds: float = 5.0
    coldstart_url: str | None = None
    coldstart_timeout_seconds: float = 900.0
    long_context_threshold: int = 0
    tokenize_timeout_seconds: float = 30.0
    max_context_tokens: int = 0
    max_inflight: int = 0


class GatewayState:
    def __init__(self, config: GatewayConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._rotation = 0
        self._stop_event = threading.Event()
        self._monitor: threading.Thread | None = None
        self._opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({})
        )
        self.routing_counters = {
            "short": 0,
            "long": 0,
            "heuristic_fallback": 0,
            "context_reroutes": 0,
            "over_limit_rejected": 0,
            "overload_rejected": 0,
            "queue_full_reroutes": 0,
        }
        self._active_requests = 0

    def try_enter(self) -> bool:
        limit = self.config.max_inflight
        with self._lock:
            if limit > 0 and self._active_requests >= limit:
                self.routing_counters["overload_rejected"] += 1
                return False
            self._active_requests += 1
            return True

    def leave(self) -> None:
        with self._lock:
            self._active_requests -= 1

    def pick(
        self,
        excluded: set[int],
        estimated_context: int | None = None,
    ) -> Upstream | None:
        with self._lock:
            candidates = [
                upstream for upstream in self.config.upstreams
                if id(upstream) not in excluded
            ]
            if not candidates:
                return None
            threshold = self.config.long_context_threshold
            if estimated_context is not None and threshold > 0:
                fitting = [
                    upstream for upstream in candidates
                    if upstream.max_model_len is None
                    or estimated_context <= upstream.max_model_len
                ]
                if fitting:
                    candidates = fitting
                if estimated_context >= threshold:
                    largest_cap = max(
                        (
                            upstream.max_model_len
                            for upstream in candidates
                            if upstream.max_model_len
                        ),
                        default=0,
                    )
                    pool = [
                        upstream for upstream in candidates
                        if not upstream.max_model_len
                        or upstream.max_model_len == largest_cap
                    ]
                else:
                    pool = candidates
                healthy_pool = [
                    upstream for upstream in pool
                    if upstream.healthy is not False
                ]
                if healthy_pool:
                    pool = healthy_pool
                self.routing_counters[
                    "long" if estimated_context >= threshold else "short"
                ] += 1
            else:
                healthy = [
                    upstream for upstream in candidates
                    if upstream.healthy is not False
                ]
                pool = healthy or candidates
            least_inflight = min(upstream.inflight for upstream in pool)
            pool = [
                upstream for upstream in pool
                if upstream.inflight == least_inflight
            ]
            chosen = pool[self._rotation % len(pool)]
            self._rotation += 1
            return chosen

    def estimate_context(
        self,
        path: str,
        body: bytes,
        headers: dict[str, str],
    ) -> int | None:
        """Estimate prompt+output tokens for routing.

        Exact count via /tokenize on any healthy replica when possible;
        otherwise a conservative byte-based heuristic (UTF-8 text averages
        >= 2 bytes per token, so bytes//2 overestimates and errs toward the
        long-context pool).
        """
        if self.config.long_context_threshold <= 0:
            return None
        try:
            document = json.loads(body)
            if not isinstance(document, dict):
                return None
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None
        output = document.get("max_completion_tokens")
        if output is None:
            output = document.get("max_tokens")
        try:
            output_reserve = max(int(output), 0) if output is not None else 4096
        except (TypeError, ValueError):
            output_reserve = 4096

        prompt_tokens = self._tokenize_prompt(path, document, headers)
        if prompt_tokens is None:
            with self._lock:
                self.routing_counters["heuristic_fallback"] += 1
            return len(body) // 2 + output_reserve
        return prompt_tokens + output_reserve

    def over_context_limit(self, estimated_context: int | None) -> bool:
        limit = self.config.max_context_tokens
        if limit <= 0 or estimated_context is None:
            return False
        return estimated_context > limit

    def _tokenize_prompt(
        self,
        path: str,
        document: dict[str, Any],
        headers: dict[str, str],
    ) -> int | None:
        if path == "/v1/chat/completions":
            messages = document.get("messages")
            if not isinstance(messages, list):
                return None
            tokenize_document: dict[str, Any] = {
                "model": document.get("model"),
                "messages": messages,
                "add_generation_prompt": True,
                "add_special_tokens": False,
            }
            for key in ("chat_template_kwargs", "tools"):
                if key in document:
                    tokenize_document[key] = document[key]
        elif path == "/v1/completions":
            prompt = document.get("prompt")
            if isinstance(prompt, list) and all(
                isinstance(item, int) for item in prompt
            ):
                return len(prompt)
            if not isinstance(prompt, str):
                return None
            tokenize_document = {
                "model": document.get("model"),
                "prompt": prompt,
                "add_special_tokens": True,
            }
        else:
            return None

        with self._lock:
            healthy = [
                upstream for upstream in self.config.upstreams
                if upstream.healthy is not False
            ]
        if not healthy:
            return None
        target = min(healthy, key=lambda upstream: upstream.inflight)
        payload = json.dumps(tokenize_document, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            f"{target.url}/tokenize",
            data=payload,
            headers={
                "Content-Type": "application/json",
                **{
                    key: value for key, value in headers.items()
                    if key.lower() == "authorization"
                },
            },
            method="POST",
        )
        try:
            with self._opener.open(
                request, timeout=self.config.tokenize_timeout_seconds
            ) as response:
                result = json.loads(response.read())
            count = int(result["count"])
            return count if count >= 0 else None
        except (OSError, urllib.error.URLError, ValueError, KeyError, json.JSONDecodeError):
            return None

    def mark_success(self, upstream: Upstream) -> None:
        with self._lock:
            upstream.healthy = True
            upstream.total_requests += 1
            upstream.last_error = None

    def mark_failure(self, upstream: Upstream, error: str) -> None:
        with self._lock:
            upstream.total_failures += 1
            upstream.last_error = error

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            upstreams = [upstream.snapshot() for upstream in self.config.upstreams]
            return {
                "service": "replica-gateway",
                "long_context_threshold": self.config.long_context_threshold,
                "max_context_tokens": self.config.max_context_tokens,
                "max_inflight": self.config.max_inflight,
                "active_requests": self._active_requests,
                "routing": dict(self.routing_counters),
                "upstreams": upstreams,
                "healthy_upstreams": sum(
                    1 for upstream in upstreams
                    if upstream["healthy"] is not False
                ),
                "requests_total": sum(
                    upstream["total_requests"] for upstream in upstreams
                ),
                "failures_total": sum(
                    upstream["total_failures"] for upstream in upstreams
                ),
            }

    def start_health_monitor(self) -> None:
        if self._monitor is not None or self.config.health_interval_seconds <= 0:
            return
        self._monitor = threading.Thread(
            target=self._monitor_loop,
            name="upstream-health",
            daemon=True,
        )
        self._monitor.start()

    def stop(self) -> None:
        self._stop_event.set()
        monitor = self._monitor
        if monitor is not None and monitor.is_alive():
            monitor.join(timeout=5)

    def _monitor_loop(self) -> None:
        while not self._stop_event.wait(self.config.health_interval_seconds):
            for upstream in self.config.upstreams:
                self.check_health(upstream)

    def check_health(self, upstream: Upstream) -> bool:
        request = urllib.request.Request(f"{upstream.url}/health", method="GET")
        try:
            with self._opener.open(
                request, timeout=self.config.health_timeout_seconds
            ) as response:
                healthy = 200 <= response.status < 300
        except (OSError, urllib.error.URLError):
            healthy = False
        with self._lock:
            upstream.healthy = healthy
        return healthy

    def coldstart_notify(self, endpoint: str, profile: str | None) -> None:
        base = self.config.coldstart_url
        if not base or not profile:
            return
        payload = json.dumps({"profile": profile}).encode("utf-8")
        request = urllib.request.Request(
            base.rstrip("/") + endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        timeout = (
            self.config.coldstart_timeout_seconds
            if endpoint == "/coldstart/ensure"
            else 10.0
        )
        try:
            with self._opener.open(request, timeout=timeout) as response:
                response.read()
        except (OSError, urllib.error.URLError) as exc:
            print(f"coldstart notify failed for {profile}: {exc}", flush=True)


class GatewayHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], state: GatewayState) -> None:
        super().__init__(address, GatewayRequestHandler)
        self.state = state


class GatewayRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: GatewayHTTPServer

    def do_GET(self) -> None:
        self._dispatch()

    def do_POST(self) -> None:
        self._dispatch()

    def do_PUT(self) -> None:
        self._dispatch()

    def do_PATCH(self) -> None:
        self._dispatch()

    def do_DELETE(self) -> None:
        self._dispatch()

    def do_HEAD(self) -> None:
        self._dispatch()

    def do_OPTIONS(self) -> None:
        self._dispatch()

    def log_message(self, format: str, *args: Any) -> None:
        print(
            f"{self.address_string()} {format % args}",
            file=sys.stderr,
            flush=True,
        )

    def _dispatch(self) -> None:
        path = urlsplit(self.path).path
        if path == "/gateway/stats":
            self._send_json(200, self.server.state.snapshot())
            return
        if path == "/gateway/health":
            snapshot = self.server.state.snapshot()
            status = 200 if snapshot["healthy_upstreams"] else 503
            self._send_json(status, snapshot)
            return
        self._proxy()

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_json_with_headers(
        self,
        status: int,
        payload: dict[str, Any],
        extra_headers: dict[str, str],
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for name, value in extra_headers.items():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _read_request_body(self) -> bytes | None:
        if self.command in {"GET", "HEAD", "DELETE", "OPTIONS"}:
            return b""
        if "chunked" in self.headers.get("Transfer-Encoding", "").lower():
            self._send_json(
                411,
                {"error": {"message": "chunked request bodies are not supported"}},
            )
            return None
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            return b""
        try:
            length = int(raw_length)
        except ValueError:
            self._send_json(400, {"error": {"message": "invalid Content-Length"}})
            return None
        if length < 0 or length > self.server.state.config.max_request_bytes:
            self._send_json(
                413,
                {"error": {"message": "request body exceeds the gateway limit"}},
            )
            return None
        return self.rfile.read(length)

    def _forward_headers(self, body: bytes | None) -> dict[str, str]:
        headers: dict[str, str] = {}
        for name, value in self.headers.items():
            lowered = name.lower()
            if lowered in HOP_BY_HOP_HEADERS:
                continue
            if lowered in {"host", "content-length"}:
                continue
            headers[name] = value
        if body is not None:
            headers["Content-Length"] = str(len(body))
        return headers

    def _proxy(self) -> None:
        self._response_started = False
        body = self._read_request_body()
        if body is None:
            return
        request_path = urlsplit(self.path).path
        if request_path in GENERATION_PATHS:
            if not self.server.state.try_enter():
                self._send_json_with_headers(
                    429,
                    {
                        "error": {
                            "message": (
                                "The gateway is at its concurrent request limit "
                                f"({self.server.state.config.max_inflight}); retry later"
                            ),
                            "type": "rate_limit_error",
                            "code": "gateway_overloaded",
                        }
                    },
                    {"Retry-After": "5"},
                )
                return
            try:
                self._proxy_generation(request_path, body)
            finally:
                self.server.state.leave()
            return
        self._proxy_generation(request_path, body)

    def _proxy_generation(self, request_path: str, body: bytes | None) -> None:
        estimated_context: int | None = None
        if request_path in GENERATION_PATHS:
            estimated_context = self.server.state.estimate_context(
                request_path, body or b"", self._forward_headers(body)
            )
        if self.server.state.over_context_limit(estimated_context):
            with self.server.state._lock:
                self.server.state.routing_counters["over_limit_rejected"] += 1
            self._send_json(
                400,
                {
                    "error": {
                        "message": (
                            "Request exceeds the deployment context limit "
                            f"({self.server.state.config.max_context_tokens} tokens)"
                        ),
                        "type": "invalid_request_error",
                        "code": "context_length_exceeded",
                        "estimated_context_tokens": estimated_context,
                    }
                },
            )
            return
        upstreams = self.server.state.config.upstreams
        excluded: set[int] = set()
        tried = 0
        while tried < len(upstreams):
            upstream = self.server.state.pick(excluded, estimated_context)
            if upstream is None:
                break
            excluded.add(id(upstream))
            tried += 1
            if upstream.healthy is False and upstream.profile:
                if request_path in GENERATION_PATHS:
                    self.server.state.coldstart_notify("/coldstart/ensure", upstream.profile)
                    self.server.state.check_health(upstream)
                    if upstream.healthy is False:
                        continue
                else:
                    continue
            is_generation = request_path in GENERATION_PATHS
            if is_generation and upstream.profile:
                self.server.state.coldstart_notify("/coldstart/begin", upstream.profile)
            with self.server.state._lock:
                upstream.inflight += 1
            connection: http.client.HTTPConnection | None = None
            try:
                connection = http.client.HTTPConnection(
                    upstream.host,
                    upstream.port,
                    timeout=self.server.state.config.upstream_timeout_seconds,
                )
                connection.request(
                    self.command,
                    self.path,
                    body=body,
                    headers=self._forward_headers(body),
                )
                response = connection.getresponse()
                if (
                    response.status == 400
                    and request_path in GENERATION_PATHS
                    and tried < len(upstreams)
                ):
                    detail = response.read(MAX_ERROR_BODY_BYTES).decode(
                        "utf-8", errors="replace"
                    )
                    if "context_length_exceeded" in detail:
                        with self.server.state._lock:
                            self.server.state.routing_counters[
                                "context_reroutes"
                            ] += 1
                        if upstream.profile:
                            self.server.state.coldstart_notify(
                                "/coldstart/end", upstream.profile
                            )
                        connection.close()
                        continue
                    self._relay_bytes(upstream, response, detail.encode("utf-8"))
                    return
                if (
                    response.status == 429
                    and request_path in GENERATION_PATHS
                    and tried < len(upstreams)
                ):
                    detail = response.read(MAX_ERROR_BODY_BYTES).decode(
                        "utf-8", errors="replace"
                    )
                    if "long_request_queue_full" in detail or "short_request_limit" in detail:
                        with self.server.state._lock:
                            self.server.state.routing_counters[
                                "queue_full_reroutes"
                            ] += 1
                        if upstream.profile:
                            self.server.state.coldstart_notify(
                                "/coldstart/end", upstream.profile
                            )
                        connection.close()
                        continue
                    self._relay_bytes(upstream, response, detail.encode("utf-8"))
                    return
                if (
                    response.status in RETRYABLE_STATUS
                    and tried < len(upstreams)
                ):
                    detail = response.read(MAX_ERROR_BODY_BYTES).decode(
                        "utf-8", errors="replace"
                    )[:500]
                    self.server.state.mark_failure(
                        upstream, f"HTTP {response.status}: {detail}"
                    )
                    connection.close()
                    if is_generation and upstream.profile:
                        self.server.state.coldstart_notify("/coldstart/end", upstream.profile)
                    continue
                self._relay(upstream, response)
                if is_generation and upstream.profile:
                    self.server.state.coldstart_notify("/coldstart/end", upstream.profile)
                return
            except (OSError, http.client.HTTPException) as exc:
                self.server.state.mark_failure(
                    upstream, f"{type(exc).__name__}: {exc}"
                )
                if is_generation and upstream.profile:
                    self.server.state.coldstart_notify("/coldstart/end", upstream.profile)
                if connection is not None:
                    connection.close()
                if self._response_started:
                    self.close_connection = True
                    return
                continue
            finally:
                with self.server.state._lock:
                    upstream.inflight -= 1
                if connection is not None:
                    connection.close()

        self._send_json(
            503,
            {
                "error": {
                    "message": "no healthy upstream replica is available",
                    "type": "gateway_unavailable",
                }
            },
        )

    def _relay_bytes(
        self,
        upstream: Upstream,
        response: http.client.HTTPResponse,
        body: bytes,
    ) -> None:
        self._response_started = True
        self.send_response(response.status, response.reason)
        for name, value in response.getheaders():
            if name.lower() in HOP_BY_HOP_HEADERS:
                continue
            if name.lower() == "content-length":
                continue
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)
        response.close()

    def _relay(
        self,
        upstream: Upstream,
        response: http.client.HTTPResponse,
    ) -> None:
        try:
            self._response_started = True
            self.send_response(response.status, response.reason)
            for name, value in response.getheaders():
                if name.lower() in HOP_BY_HOP_HEADERS:
                    continue
                if name.lower() == "content-length":
                    continue
                self.send_header(name, value)

            declared_length = response.getheader("Content-Length")
            bodyless = self.command == "HEAD" or response.status in {204, 304}
            use_chunked = not bodyless and declared_length is None
            if declared_length is not None and not bodyless:
                self.send_header("Content-Length", declared_length)
            if use_chunked:
                self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            if bodyless:
                self.server.state.mark_success(upstream)
                return

            while True:
                chunk = response.read1(65536)
                if not chunk:
                    break
                if use_chunked:
                    self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii"))
                    self.wfile.write(chunk)
                    self.wfile.write(b"\r\n")
                else:
                    self.wfile.write(chunk)
                self.wfile.flush()
            if use_chunked:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            self.server.state.mark_success(upstream)
        finally:
            response.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Round-robin gateway in front of identical model replicas.",
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--upstream",
        action="append",
        required=True,
        help="Replica URL, for example http://llm-adapter-a:8000. Repeatable.",
    )
    parser.add_argument("--upstream-timeout-seconds", type=float, default=1200.0)
    parser.add_argument("--health-interval-seconds", type=float, default=30.0)
    parser.add_argument("--health-timeout-seconds", type=float, default=5.0)
    parser.add_argument(
        "--max-request-bytes",
        type=int,
        default=16 * 1024 * 1024,
    )
    parser.add_argument(
        "--coldstart-url",
        default=None,
        help="Base URL of coldstart_guard.py; enables idle-stop/cold-start.",
    )
    parser.add_argument("--coldstart-timeout-seconds", type=float, default=900.0)
    parser.add_argument(
        "--long-context-threshold",
        type=int,
        default=0,
        help=(
            "Route requests with estimated context >= this many tokens to "
            "the largest-context replicas; 0 disables context routing."
        ),
    )
    parser.add_argument(
        "--upstream-max-model-len",
        action="append",
        type=int,
        default=[],
        help="Context capacity per --upstream, in the same order. Repeatable.",
    )
    parser.add_argument("--tokenize-timeout-seconds", type=float, default=30.0)
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=0,
        help=(
            "Hard deployment-wide context ceiling; requests estimated above "
            "it are rejected with 400 before any replica is contacted. "
            "0 disables the check."
        ),
    )
    parser.add_argument(
        "--max-inflight",
        type=int,
        default=0,
        help=(
            "Global concurrent generation-request limit; requests above it "
            "are rejected with 429 gateway_overloaded. 0 disables the check."
        ),
    )
    parser.add_argument(
        "--upstream-profile",
        action="append",
        default=[],
        help="Profile name per --upstream, in the same order. Repeatable.",
    )
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.upstream_timeout_seconds <= 0:
        parser.error("--upstream-timeout-seconds must be positive")
    if args.health_interval_seconds < 0:
        parser.error("--health-interval-seconds must be zero or greater")
    if args.health_timeout_seconds <= 0:
        parser.error("--health-timeout-seconds must be positive")
    if args.max_request_bytes <= 0:
        parser.error("--max-request-bytes must be positive")
    if args.upstream_profile and len(args.upstream_profile) != len(args.upstream):
        parser.error("--upstream-profile count must match --upstream count")
    if args.upstream_max_model_len and len(args.upstream_max_model_len) != len(args.upstream):
        parser.error("--upstream-max-model-len count must match --upstream count")
    if args.long_context_threshold < 0:
        parser.error("--long-context-threshold must be zero or greater")
    if args.max_context_tokens < 0:
        parser.error("--max-context-tokens must be zero or greater")
    if args.max_inflight < 0:
        parser.error("--max-inflight must be zero or greater")
    return args


def main() -> int:
    args = parse_args()
    try:
        upstreams = [Upstream.parse(url) for url in args.upstream]
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    for index, profile in enumerate(args.upstream_profile):
        upstreams[index].profile = profile
    for index, capacity in enumerate(args.upstream_max_model_len):
        upstreams[index].max_model_len = capacity

    state = GatewayState(
        GatewayConfig(
            upstreams=upstreams,
            upstream_timeout_seconds=args.upstream_timeout_seconds,
            max_request_bytes=args.max_request_bytes,
            health_interval_seconds=args.health_interval_seconds,
            health_timeout_seconds=args.health_timeout_seconds,
            coldstart_url=args.coldstart_url,
            coldstart_timeout_seconds=args.coldstart_timeout_seconds,
            long_context_threshold=args.long_context_threshold,
            tokenize_timeout_seconds=args.tokenize_timeout_seconds,
            max_context_tokens=args.max_context_tokens,
            max_inflight=args.max_inflight,
        )
    )
    server = GatewayHTTPServer((args.host, args.port), state)

    def stop_server(_signum: int, _frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop_server)
    signal.signal(signal.SIGINT, stop_server)
    state.start_health_monitor()
    print(
        json.dumps(
            {
                "service": "replica-gateway",
                "listen": f"{args.host}:{args.port}",
                "upstreams": [upstream.url for upstream in upstreams],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        server.server_close()
        state.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
