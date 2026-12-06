#!/usr/bin/env python3
"""Idle stop / on-demand cold start for SGLang replicas.

The engine's own sleep endpoint crashes on this Qwen4 build (CUDA illegal
memory access in the MTP draft-weight release path), so GPU release is done
by stopping the whole replica container after an idle period and cold
starting it again when a request arrives. The gateway forwards generation
requests here first; this guard wakes the replica, waits for readiness and
then the gateway retries the upstream.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit


PROJECT_DIR = Path(__file__).resolve().parent.parent
PROFILES_DIR = PROJECT_DIR / "profiles"
GENERATION_PATHS = {
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/messages",
    "/v1/responses",
}
STATE_STOPPED = "stopped"
STATE_STARTING = "starting"
STATE_RUNNING = "running"
STATE_FAILED = "failed"


def load_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        values[key.strip()] = value
    return values


def docker_command(*args: str, timeout: float = 120) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["docker", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


@dataclass
class Replica:
    profile: str
    env: dict[str, str]
    state: str = STATE_STOPPED
    last_activity: float = field(default_factory=time.monotonic)
    last_error: str | None = None
    start_count: int = 0
    stop_count: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)
    ready_event: threading.Event = field(default_factory=threading.Event)

    @property
    def container(self) -> str:
        return self.env["LLM_CONTAINER_NAME"]

    @property
    def health_url(self) -> str:
        host = self.env.get("LLM_API_HOST", "127.0.0.1")
        if host in {"0.0.0.0", "::"}:
            host = "127.0.0.1"
        return f"http://{host}:{self.env['LLM_API_PORT']}/health"

    def snapshot(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "container": self.container,
            "state": self.state,
            "idle_for_seconds": round(time.monotonic() - self.last_activity, 1),
            "start_count": self.start_count,
            "stop_count": self.stop_count,
            "last_error": self.last_error,
        }


class Guard:
    def __init__(
        self,
        profiles: list[str],
        *,
        idle_seconds: float,
        check_interval_seconds: float,
        ready_timeout_seconds: float,
        start_failure_backoff_seconds: float,
        project_dir: Path = PROJECT_DIR,
    ) -> None:
        self.project_dir = project_dir
        self.idle_seconds = idle_seconds
        self.check_interval_seconds = check_interval_seconds
        self.ready_timeout_seconds = ready_timeout_seconds
        self.start_failure_backoff_seconds = start_failure_backoff_seconds
        self.replicas: dict[str, Replica] = {}
        for profile in profiles:
            env = load_env_file(project_dir / "profiles" / f"{profile}.env")
            for key in ("LLM_CONTAINER_NAME", "LLM_API_PORT"):
                if key not in env:
                    raise ValueError(f"profile {profile} is missing {key}")
            self.replicas[profile] = Replica(profile=profile, env=env)
        self._stop_event = threading.Event()
        self._monitor: threading.Thread | None = None
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._start_not_before: dict[str, float] = {}
        self._generation_inflight: dict[str, int] = {p: 0 for p in profiles}
        self._inflight_lock = threading.Lock()

    def start(self) -> None:
        for replica in self.replicas.values():
            self._sync_state(replica)
        self._monitor = threading.Thread(
            target=self._monitor_loop, name="coldstart-monitor", daemon=True
        )
        self._monitor.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._monitor is not None and self._monitor.is_alive():
            self._monitor.join(timeout=5)

    def _sync_state(self, replica: Replica) -> None:
        result = docker_command(
            "inspect", "--format", "{{.State.Running}}", replica.container
        )
        running = result.returncode == 0 and result.stdout.strip() == "true"
        with replica.lock:
            if running:
                replica.state = STATE_RUNNING
                replica.ready_event.set()
            else:
                replica.state = STATE_STOPPED
                replica.ready_event.clear()

    def _healthy(self, replica: Replica) -> bool:
        try:
            request = urllib.request.Request(replica.health_url, method="GET")
            with self._opener.open(request, timeout=5) as response:
                return 200 <= response.status < 300
        except (OSError, urllib.error.URLError):
            return False

    def touch(self, profile: str) -> Replica | None:
        replica = self.replicas.get(profile)
        if replica is None:
            return None
        with replica.lock:
            replica.last_activity = time.monotonic()
        return replica

    def begin_generation(self, profile: str) -> None:
        with self._inflight_lock:
            self._generation_inflight[profile] = (
                self._generation_inflight.get(profile, 0) + 1
            )
        self.touch(profile)

    def end_generation(self, profile: str) -> None:
        with self._inflight_lock:
            self._generation_inflight[profile] = max(
                0, self._generation_inflight.get(profile, 0) - 1
            )
        self.touch(profile)

    def ensure_running(self, profile: str) -> dict[str, Any]:
        replica = self.touch(profile)
        if replica is None:
            return {"error": f"unknown profile: {profile}"}
        with replica.lock:
            if replica.state == STATE_RUNNING and replica.ready_event.is_set():
                return {"state": STATE_RUNNING, "profile": profile}
            if replica.state == STATE_FAILED:
                return {
                    "state": STATE_FAILED,
                    "profile": profile,
                    "error": replica.last_error,
                }
            if replica.state == STATE_STARTING:
                pass
            else:
                not_before = self._start_not_before.get(profile, 0.0)
                if time.monotonic() < not_before:
                    return {
                        "state": STATE_STOPPED,
                        "profile": profile,
                        "error": "start backoff active after a previous failure",
                    }
                replica.state = STATE_STARTING
                replica.ready_event.clear()
                threading.Thread(
                    target=self._start_worker,
                    args=(replica,),
                    name=f"coldstart-{profile}",
                    daemon=True,
                ).start()
        deadline = time.monotonic() + self.ready_timeout_seconds
        while not replica.ready_event.wait(timeout=1.0):
            if time.monotonic() >= deadline:
                return {
                    "state": replica.state,
                    "profile": profile,
                    "error": "replica did not become ready in time",
                }
            if replica.state == STATE_FAILED:
                return {
                    "state": STATE_FAILED,
                    "profile": profile,
                    "error": replica.last_error,
                }
        return {"state": STATE_RUNNING, "profile": profile}

    def _run_script(self, script: str, replica: Replica, timeout: float) -> subprocess.CompletedProcess:
        env = dict(os.environ)
        env["LLM_PROFILE"] = replica.profile
        env["REQUIRE_API_KEY"] = "1"
        return subprocess.run(
            ["bash", str(self.project_dir / "scripts" / script)],
            cwd=self.project_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    def _start_worker(self, replica: Replica) -> None:
        profile = replica.profile
        try:
            result = docker_command(
                "inspect", "--format", "{{.State.Running}}", replica.container
            )
            already_running = result.returncode == 0 and result.stdout.strip() == "true"
            if not already_running:
                docker_command("rm", "-f", replica.container, timeout=60)
                admission = replica.env.get("ADMISSION_CONTAINER_NAME")
                if admission:
                    docker_command("rm", "-f", admission, timeout=60)
                started = self._run_script("start.sh", replica, timeout=300)
                if started.returncode != 0:
                    raise RuntimeError(
                        f"start.sh failed: {started.stderr.strip()[-500:]}"
                    )
            ready = self._run_script(
                "wait-ready.sh", replica, timeout=self.ready_timeout_seconds + 60
            )
            if ready.returncode != 0 or not self._healthy(replica):
                raise RuntimeError(
                    f"wait-ready failed: {ready.stderr.strip()[-500:]}"
                )
        except (RuntimeError, subprocess.TimeoutExpired, OSError) as exc:
            with replica.lock:
                replica.state = STATE_FAILED
                replica.last_error = str(exc)
                replica.ready_event.set()
            self._start_not_before[profile] = (
                time.monotonic() + self.start_failure_backoff_seconds
            )
            print(f"coldstart {profile} FAILED: {exc}", flush=True)
            return
        with replica.lock:
            replica.state = STATE_RUNNING
            replica.start_count += 1
            replica.last_error = None
            replica.last_activity = time.monotonic()
            replica.ready_event.set()
        print(f"coldstart {profile} ready", flush=True)

    def stop_replica(self, replica: Replica) -> None:
        profile = replica.profile
        try:
            result = self._run_script("stop.sh", replica, timeout=180)
            if result.returncode != 0:
                raise RuntimeError(result.stderr.strip()[-500:])
        except (RuntimeError, subprocess.TimeoutExpired, OSError) as exc:
            with replica.lock:
                replica.last_error = f"stop failed: {exc}"
            print(f"coldstop {profile} failed: {exc}", flush=True)
            return
        with replica.lock:
            replica.state = STATE_STOPPED
            replica.stop_count += 1
            replica.ready_event.clear()
        print(f"coldstop {profile} done (idle GPU released)", flush=True)

    def _monitor_loop(self) -> None:
        while not self._stop_event.wait(self.check_interval_seconds):
            for replica in self.replicas.values():
                try:
                    self._maybe_idle_stop(replica)
                except Exception as exc:
                    print(f"coldstart monitor error: {exc}", flush=True)

    def _maybe_idle_stop(self, replica: Replica) -> None:
        with replica.lock:
            if replica.state != STATE_RUNNING:
                if replica.state == STATE_FAILED:
                    not_before = self._start_not_before.get(replica.profile, 0.0)
                    if time.monotonic() >= not_before:
                        replica.state = STATE_STOPPED
                        replica.last_error = None
                elif replica.state == STATE_STOPPED:
                    result = docker_command(
                        "inspect", "--format", "{{.State.Running}}", replica.container
                    )
                    if result.returncode == 0 and result.stdout.strip() == "true":
                        replica.state = STATE_RUNNING
                        replica.ready_event.set()
                        replica.last_activity = time.monotonic()
                        print(
                            f"coldstart {replica.profile}: external start detected, adopted",
                            flush=True,
                        )
                return
            idle = time.monotonic() - replica.last_activity
            if self.idle_seconds <= 0 or idle < self.idle_seconds:
                return
            with self._inflight_lock:
                if self._generation_inflight.get(replica.profile, 0) > 0:
                    return
            replica.state = STATE_STOPPED
            replica.ready_event.clear()
        self.stop_replica(replica)

    def snapshot(self) -> dict[str, Any]:
        return {
            "service": "coldstart-guard",
            "idle_seconds": self.idle_seconds,
            "replicas": [replica.snapshot() for replica in self.replicas.values()],
        }


class GuardHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], guard: Guard) -> None:
        self.guard = guard
        super().__init__(address, GuardHandler)


class GuardHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: GuardHTTPServer

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/coldstart/health":
            self._send_json(200, {"status": "ok"})
            return
        if path == "/coldstart/stats":
            self._send_json(200, self.server.guard.snapshot())
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length) if length else b"{}"
        path = urlsplit(self.path).path
        if path == "/coldstart/touch":
            try:
                document = json.loads(raw or b"{}")
            except json.JSONDecodeError:
                document = {}
            profile = document.get("profile", "")
            replica = self.server.guard.touch(profile)
            if replica is None:
                self._send_json(404, {"error": f"unknown profile: {profile}"})
                return
            self._send_json(200, replica.snapshot())
            return
        if path == "/coldstart/begin":
            try:
                document = json.loads(raw or b"{}")
            except json.JSONDecodeError:
                document = {}
            profile = document.get("profile", "")
            if profile not in self.server.guard.replicas:
                self._send_json(404, {"error": f"unknown profile: {profile}"})
                return
            self.server.guard.begin_generation(profile)
            self._send_json(200, {"profile": profile, "inflight": True})
            return
        if path == "/coldstart/end":
            try:
                document = json.loads(raw or b"{}")
            except json.JSONDecodeError:
                document = {}
            profile = document.get("profile", "")
            if profile not in self.server.guard.replicas:
                self._send_json(404, {"error": f"unknown profile: {profile}"})
                return
            self.server.guard.end_generation(profile)
            self._send_json(200, {"profile": profile, "inflight": False})
            return
        if path == "/coldstart/ensure":
            try:
                document = json.loads(raw or b"{}")
            except json.JSONDecodeError:
                document = {}
            profile = document.get("profile", "")
            result = self.server.guard.ensure_running(profile)
            status = 200 if result.get("state") == STATE_RUNNING else 503
            self._send_json(status, result)
            return
        if path == "/coldstart/stop":
            try:
                document = json.loads(raw or b"{}")
            except json.JSONDecodeError:
                document = {}
            replica = self.server.guard.replicas.get(document.get("profile", ""))
            if replica is None:
                self._send_json(404, {"error": "unknown profile"})
                return
            self.server.guard.stop_replica(replica)
            self._send_json(200, replica.snapshot())
            return
        self._send_json(404, {"error": "not found"})

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)
        self.close_connection = True

    def log_message(self, format_string: str, *args: Any) -> None:
        print(
            f"{self.client_address[0]} {format_string % args}",
            flush=True,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="append", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18020)
    parser.add_argument("--idle-seconds", type=float, default=1800.0)
    parser.add_argument("--check-interval-seconds", type=float, default=30.0)
    parser.add_argument("--ready-timeout-seconds", type=float, default=900.0)
    parser.add_argument("--start-failure-backoff-seconds", type=float, default=300.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        guard = Guard(
            args.profile,
            idle_seconds=args.idle_seconds,
            check_interval_seconds=args.check_interval_seconds,
            ready_timeout_seconds=args.ready_timeout_seconds,
            start_failure_backoff_seconds=args.start_failure_backoff_seconds,
        )
    except (ValueError, OSError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    server = GuardHTTPServer((args.host, args.port), guard)
    guard.start()
    print(
        json.dumps(
            {
                "service": "coldstart-guard",
                "listen": f"{args.host}:{args.port}",
                "profiles": args.profile,
                "idle_seconds": args.idle_seconds,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        guard.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
