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
import signal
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

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import model_ram  # noqa: E402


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

RAM_STATE_ABSENT = "absent"
RAM_STATE_LOCKING = "locking"
RAM_STATE_LOCKED = "locked"
RAM_STATE_UNLOCKED = "unlocked"
RAM_STATE_FAILED = "failed"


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


@dataclass
class RamSnapshotEntry:
    ram_snapshot: Path
    disk_snapshot: Path
    ram_root: Path
    model_id: str
    revision: str
    profiles: list[str]
    locker: model_ram.SnapshotLock
    state: str = RAM_STATE_ABSENT
    total_bytes: int = 0
    locked_bytes: int = 0
    file_count: int = 0
    last_error: str | None = None
    last_lock_duration_seconds: float | None = None
    retry_not_before: float = 0.0
    manual_unlock: bool = False
    lock_requested: bool = False
    cancel_event: threading.Event = field(default_factory=threading.Event)

    def snapshot_dict(self) -> dict[str, Any]:
        return {
            "ram_snapshot": str(self.ram_snapshot),
            "model_id": self.model_id,
            "revision": self.revision,
            "profiles": list(self.profiles),
            "state": self.state,
            "file_count": self.file_count,
            "total_bytes": self.total_bytes,
            "locked_bytes": self.locked_bytes,
            "last_lock_duration_seconds": self.last_lock_duration_seconds,
            "last_error": self.last_error,
        }


class RamLockManager:
    """Keep profile MODEL_RAM_DIR snapshots mlock()ed in physical RAM."""

    def __init__(
        self,
        replicas: dict[str, Replica],
        *,
        enabled: bool = True,
        failure_backoff_seconds: float = 300.0,
        project_dir: Path = PROJECT_DIR,
    ) -> None:
        self.enabled = enabled
        self.failure_backoff_seconds = failure_backoff_seconds
        self.entries: dict[str, RamSnapshotEntry] = {}
        self._cond = threading.Condition()
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        if not enabled:
            return
        for profile, replica in replicas.items():
            ram_dir = replica.env.get("MODEL_RAM_DIR", "").strip()
            if not ram_dir:
                continue
            model_id = replica.env.get("MODEL_ID", "").strip()
            revision = replica.env.get("MODEL_REVISION", "").strip()
            if not model_id or not revision:
                continue
            ram_root = Path(ram_dir)
            if not ram_root.is_absolute():
                raise ValueError(
                    f"profile {profile} MODEL_RAM_DIR must be absolute: {ram_dir}"
                )
            model_root = Path(
                replica.env.get("MODEL_ROOT", "").strip()
                or str(project_dir / "models")
            )
            ram_snap = model_ram.snapshot_dir(ram_root, model_id, revision)
            disk_snap = model_ram.snapshot_dir(model_root, model_id, revision)
            key = str(ram_snap)
            if key in self.entries:
                self.entries[key].profiles.append(profile)
            else:
                self.entries[key] = RamSnapshotEntry(
                    ram_snapshot=ram_snap,
                    disk_snapshot=disk_snap,
                    ram_root=ram_root,
                    model_id=model_id,
                    revision=revision,
                    profiles=[profile],
                    locker=model_ram.SnapshotLock(
                        ram_snap, lock_path=ram_root / ".model-ram.lock"
                    ),
                )

    def start(self) -> None:
        if not self.enabled or not self.entries:
            return
        self._stop_event.clear()
        self._worker = threading.Thread(
            target=self._worker_loop, name="coldstart-ram-lock", daemon=True
        )
        self._worker.start()
        self.reconcile()

    def stop(self) -> None:
        if not self.enabled:
            return
        self._stop_event.set()
        self.unlock(for_shutdown=True)
        with self._cond:
            self._cond.notify_all()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=10)

    def _matches(
        self,
        entry: RamSnapshotEntry,
        *,
        profile: str | None,
        ram_snapshot: str | None,
    ) -> bool:
        if profile and profile not in entry.profiles:
            return False
        if ram_snapshot and str(entry.ram_snapshot) != ram_snapshot:
            return False
        return True

    def _snapshot_ready(
        self, entry: RamSnapshotEntry
    ) -> tuple[tuple[str, int, int, int, int], ...] | None:
        marker = model_ram.read_marker(entry.ram_snapshot)
        if marker is None:
            return None
        if (
            marker.get("model_id") != entry.model_id
            or marker.get("revision") != entry.revision
        ):
            return None
        if entry.disk_snapshot.is_dir() and not model_ram.copy_matches(
            entry.disk_snapshot, entry.ram_snapshot
        ):
            return None
        return model_ram.snapshot_fingerprint(entry.ram_snapshot)

    def reconcile(
        self,
        *,
        force: bool = False,
        profile: str | None = None,
        ram_snapshot: str | None = None,
    ) -> None:
        if not self.enabled or self._stop_event.is_set():
            return
        for entry in self.entries.values():
            if not self._matches(entry, profile=profile, ram_snapshot=ram_snapshot):
                continue
            fp = self._snapshot_ready(entry)
            if fp is None:
                with self._cond:
                    if entry.state == RAM_STATE_LOCKING:
                        entry.cancel_event.set()
                        entry.lock_requested = False
                        continue
                entry.locker.unlock()
                with self._cond:
                    entry.state = RAM_STATE_ABSENT
                    entry.manual_unlock = False
                    entry.lock_requested = False
                    entry.total_bytes = 0
                    entry.locked_bytes = 0
                    entry.file_count = 0
                    entry.last_error = None
                continue

            if entry.locker.is_locked and entry.locker.fingerprint != fp:
                entry.locker.unlock()

            with self._cond:
                if entry.state == RAM_STATE_LOCKING:
                    continue
                if entry.locker.is_locked:
                    entry.state = RAM_STATE_LOCKED
                    continue
                if force:
                    entry.manual_unlock = False
                    entry.retry_not_before = 0.0
                if entry.manual_unlock:
                    entry.state = RAM_STATE_UNLOCKED
                    continue
                if (
                    entry.state == RAM_STATE_FAILED
                    and time.monotonic() < entry.retry_not_before
                ):
                    continue
                entry.lock_requested = True
                self._cond.notify_all()

    def unlock(
        self,
        *,
        profile: str | None = None,
        ram_snapshot: str | None = None,
        for_shutdown: bool = False,
        timeout: float = 15.0,
    ) -> None:
        if not self.enabled:
            return
        for entry in self.entries.values():
            if not self._matches(entry, profile=profile, ram_snapshot=ram_snapshot):
                continue
            with self._cond:
                if not for_shutdown:
                    entry.manual_unlock = True
                entry.lock_requested = False
                entry.cancel_event.set()
                deadline = time.monotonic() + timeout
                while entry.state == RAM_STATE_LOCKING:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._cond.wait(timeout=remaining)
            entry.locker.unlock()
            with self._cond:
                if entry.state != RAM_STATE_LOCKING:
                    entry.state = (
                        RAM_STATE_UNLOCKED if not for_shutdown else entry.state
                    )
                    entry.locked_bytes = 0
                    entry.total_bytes = 0
                    entry.file_count = 0
                    entry.last_error = None
                    self._cond.notify_all()

    def _next_pending(self) -> RamSnapshotEntry | None:
        for entry in self.entries.values():
            if entry.lock_requested and not entry.manual_unlock:
                return entry
        return None

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._cond:
                entry = self._next_pending()
                while entry is None and not self._stop_event.is_set():
                    self._cond.wait(timeout=1.0)
                    entry = self._next_pending()
                if self._stop_event.is_set() or entry is None:
                    return
                entry.lock_requested = False
                entry.cancel_event.clear()
                entry.state = RAM_STATE_LOCKING
                entry.last_error = None
                entry.locked_bytes = 0
                self._cond.notify_all()

            self._lock_one(entry)

    def _lock_one(self, entry: RamSnapshotEntry) -> None:
        started = time.monotonic()

        def _on_progress(locked: int, total: int) -> None:
            with self._cond:
                entry.locked_bytes = locked
                entry.total_bytes = total

        try:
            if self._snapshot_ready(entry) is None:
                raise FileNotFoundError(
                    f"RAM snapshot missing or stale: {entry.ram_snapshot}"
                )
            entry.locker.lock(
                cancel_event=entry.cancel_event,
                progress_cb=_on_progress,
            )
        except (InterruptedError, FileNotFoundError) as exc:
            entry.locker.unlock()
            with self._cond:
                if entry.manual_unlock and isinstance(exc, InterruptedError):
                    entry.state = RAM_STATE_UNLOCKED
                else:
                    entry.state = RAM_STATE_ABSENT
                entry.locked_bytes = 0
                entry.total_bytes = 0
                entry.file_count = 0
                self._cond.notify_all()
            return
        except (MemoryError, OSError) as exc:
            entry.locker.unlock()
            with self._cond:
                entry.state = RAM_STATE_FAILED
                entry.last_error = str(exc)
                entry.locked_bytes = 0
                entry.retry_not_before = (
                    time.monotonic() + self.failure_backoff_seconds
                )
                self._cond.notify_all()
            print(f"ram-mlock FAILED {entry.ram_snapshot}: {exc}", flush=True)
            return

        duration = round(time.monotonic() - started, 2)
        with self._cond:
            cancelled = entry.cancel_event.is_set() or self._stop_event.is_set()
        if cancelled:
            entry.locker.unlock()
            with self._cond:
                entry.state = (
                    RAM_STATE_UNLOCKED if entry.manual_unlock else RAM_STATE_ABSENT
                )
                entry.locked_bytes = 0
                entry.total_bytes = 0
                entry.file_count = 0
                self._cond.notify_all()
            return

        with self._cond:
            entry.state = RAM_STATE_LOCKED
            entry.total_bytes = entry.locker.total_bytes
            entry.locked_bytes = entry.locker.locked_bytes
            entry.file_count = entry.locker.file_count
            entry.last_lock_duration_seconds = duration
            entry.last_error = None
            entry.retry_not_before = 0.0
            self._cond.notify_all()
        print(
            f"ram-mlock ready: {entry.ram_snapshot} "
            f"({entry.locked_bytes / 2**30:.2f} GiB in {duration:.2f}s)",
            flush=True,
        )

    def snapshot(self) -> dict[str, Any]:
        with self._cond:
            return {
                "enabled": self.enabled,
                "snapshots": [entry.snapshot_dict() for entry in self.entries.values()],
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
        ram_mlock: bool = True,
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
        self.ram_lock = RamLockManager(
            self.replicas,
            enabled=ram_mlock,
            failure_backoff_seconds=start_failure_backoff_seconds,
            project_dir=project_dir,
        )
        self._stop_event = threading.Event()
        self._monitor: threading.Thread | None = None
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._start_not_before: dict[str, float] = {}
        self._generation_inflight: dict[str, int] = {p: 0 for p in profiles}
        self._inflight_lock = threading.Lock()

    def start(self) -> None:
        for replica in self.replicas.values():
            self._sync_state(replica)
        self.ram_lock.start()
        self._monitor = threading.Thread(
            target=self._monitor_loop, name="coldstart-monitor", daemon=True
        )
        self._monitor.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._monitor is not None and self._monitor.is_alive():
            self._monitor.join(timeout=5)
        self.ram_lock.stop()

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
                started = self._run_script("start.sh", replica, timeout=600)
                if started.returncode != 0:
                    raise RuntimeError(
                        f"start.sh failed: {started.stderr.strip()[-500:]}"
                    )
                self.ram_lock.reconcile(force=True, profile=profile)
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
            try:
                self.ram_lock.reconcile()
            except Exception as exc:
                print(f"coldstart ram-lock monitor error: {exc}", flush=True)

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
            "ram_lock": self.ram_lock.snapshot(),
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
        if path == "/coldstart/ram/lock":
            try:
                document = json.loads(raw or b"{}")
            except json.JSONDecodeError:
                document = {}
            self.server.guard.ram_lock.reconcile(
                force=True,
                profile=document.get("profile") or None,
                ram_snapshot=document.get("ram_snapshot") or None,
            )
            self._send_json(200, self.server.guard.ram_lock.snapshot())
            return
        if path == "/coldstart/ram/unlock":
            try:
                document = json.loads(raw or b"{}")
            except json.JSONDecodeError:
                document = {}
            self.server.guard.ram_lock.unlock(
                profile=document.get("profile") or None,
                ram_snapshot=document.get("ram_snapshot") or None,
            )
            self._send_json(200, self.server.guard.ram_lock.snapshot())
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
    parser.add_argument(
        "--ram-mlock",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="mlock MODEL_RAM_DIR snapshots in physical RAM (default: enabled)",
    )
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
            ram_mlock=args.ram_mlock,
        )
    except (ValueError, OSError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    server = GuardHTTPServer((args.host, args.port), guard)

    def _handle_sigterm(_signum: int, _frame: object) -> None:
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _handle_sigterm)
    guard.start()
    print(
        json.dumps(
            {
                "service": "coldstart-guard",
                "listen": f"{args.host}:{args.port}",
                "profiles": args.profile,
                "idle_seconds": args.idle_seconds,
                "ram_mlock": args.ram_mlock,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    try:
        server.serve_forever(poll_interval=0.5)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        server.server_close()
        guard.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
