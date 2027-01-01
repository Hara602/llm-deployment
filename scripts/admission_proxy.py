#!/usr/bin/env python3
from __future__ import annotations

import argparse
import http.client
import json
import os
import posixpath
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, unquote, urlsplit


PROJECT_DIR = Path(__file__).resolve().parent.parent
EXACT_TOKENIZATION_ENDPOINTS = {
    "/v1/chat/completions",
    "/v1/completions",
}
CONSERVATIVE_LONG_ENDPOINTS = {
    "/v1/messages",
    "/v1/responses",
}
BLOCKED_BATCH_ENDPOINTS = {
    "/generate",
    "/generative_scoring",
    "/inference/v1/generate",
    "/invocations",
    "/v1/chat/completions/batch",
}
# Operator and development endpoints of the vLLM / SGLang server. vLLM sleep
# mode requires VLLM_SERVER_DEV_MODE=1, which exposes these routes without
# API-key checks; SGLang guards its control routes with SGLANG_ADMIN_API_KEY.
# The backend is only reachable from the admission proxy, so the proxy must
# reject them before forwarding.
INTERNAL_ONLY_ENDPOINTS = {
    "/abort_requests",
    "/collective_rpc",
    "/continue_generation",
    "/destroy_weights_update_group",
    "/finish_weight_update",
    "/flush_cache",
    "/get_internal_state",
    "/get_world_size",
    "/init_weights_update_group",
    "/init_weight_transfer_engine",
    "/is_paused",
    "/is_sleeping",
    "/pause",
    "/pause_generation",
    "/release_memory_occupation",
    "/reset_encoder_cache",
    "/reset_mm_cache",
    "/reset_prefix_cache",
    "/resume",
    "/resume_memory_occupation",
    "/server_info",
    "/set_internal_state",
    "/sleep",
    "/slow_down",
    "/start_draft_weight_update",
    "/start_profile",
    "/start_weight_update",
    "/stop_profile",
    "/update_weight_version",
    "/update_weights",
    "/update_weights_from_disk",
    "/update_weights_from_distributed",
    "/update_weights_from_instance",
    "/update_weights_from_tensor",
    "/wake_up",
    "/weight_info",
}
# Requests that do not need the GPU. They are served while the engine sleeps.
NO_WAKE_ENDPOINTS = {
    "/detokenize",
    "/tokenize",
    "/tokenizer_info",
}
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


def load_env(path: Path) -> dict[str, str]:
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


# Determine env file: LLM_PROFILE > LLM_ENV_FILE > .env
if os.environ.get("LLM_PROFILE"):
    ENV_PATH = PROJECT_DIR / "profiles" / f"{os.environ['LLM_PROFILE']}.env"
elif os.environ.get("LLM_ENV_FILE"):
    ENV_PATH = Path(os.environ["LLM_ENV_FILE"])
else:
    ENV_PATH = PROJECT_DIR / ".env"

FILE_ENV = load_env(ENV_PATH)

# Load secrets if present
SECRETS_PATH = PROJECT_DIR / ".secrets.env"
if SECRETS_PATH.exists():
    FILE_ENV.update(
        {key: value for key, value in load_env(SECRETS_PATH).items() if value}
    )


def normalized_request_path(request_target: str) -> str:
    """Return the path the backend will route, before endpoint checks."""
    raw_path = urlsplit(request_target).path
    if not raw_path:
        return "/"
    normalized = posixpath.normpath(unquote(raw_path))
    return "/" + normalized.lstrip("/")


def setting(name: str, default: str) -> str:
    return os.environ.get(name, FILE_ENV.get(name, default))


def positive_int(value: str, name: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise ValueError(f"{name} must be greater than zero")
    return parsed


def nonnegative_int(value: str, name: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise ValueError(f"{name} must be zero or greater")
    return parsed


def boolean_setting(name: str, default: str) -> bool:
    return setting(name, default).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Upstream:
    scheme: str
    host: str
    port: int
    base_path: str

    @classmethod
    def parse(cls, value: str) -> "Upstream":
        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("ADMISSION_UPSTREAM_URL must be an http(s) URL")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("ADMISSION_UPSTREAM_URL must not contain credentials or query data")
        default_port = 443 if parsed.scheme == "https" else 80
        return cls(
            scheme=parsed.scheme,
            host=parsed.hostname,
            port=parsed.port or default_port,
            base_path=parsed.path.rstrip("/"),
        )

    def connection(self, timeout: float) -> http.client.HTTPConnection:
        connection_type = (
            http.client.HTTPSConnection
            if self.scheme == "https"
            else http.client.HTTPConnection
        )
        return connection_type(self.host, self.port, timeout=timeout)

    def path(self, request_path: str) -> str:
        return f"{self.base_path}{request_path}"


@dataclass
class TokenEstimate:
    prompt_tokens: int
    output_tokens: int | None
    estimated_context_tokens: int
    max_model_len: int | None
    is_long: bool


@dataclass
class Waiter:
    granted: bool = False
    cancelled: bool = False
    enqueued_at: float = 0.0


class LongRequestQueueFull(RuntimeError):
    pass


class LongRequestWaitTimeout(RuntimeError):
    pass


class AdmissionGate:
    def __init__(
        self,
        max_long_requests: int,
        queue_capacity: int,
        queue_timeout_seconds: float,
    ) -> None:
        self.max_long_requests = max_long_requests
        self.queue_capacity = queue_capacity
        self.queue_timeout_seconds = queue_timeout_seconds
        self._condition = threading.Condition()
        self._active_long = 0
        self._active_short = 0
        self._waiters: deque[Waiter] = deque()
        self._total_long = 0
        self._total_short = 0
        self._queue_full = 0
        self._queue_timeouts = 0

    def enter_short(self) -> None:
        with self._condition:
            self._active_short += 1
            self._total_short += 1

    def leave_short(self) -> None:
        with self._condition:
            self._active_short -= 1
            self._condition.notify_all()

    def enter_long(self) -> float:
        started = time.monotonic()
        deadline = started + self.queue_timeout_seconds
        with self._condition:
            if (
                self._active_long < self.max_long_requests
                and not self._waiters
            ):
                self._active_long += 1
                self._total_long += 1
                return 0.0

            if len(self._waiters) >= self.queue_capacity:
                self._queue_full += 1
                raise LongRequestQueueFull

            waiter = Waiter(enqueued_at=started)
            self._waiters.append(waiter)
            while not waiter.granted:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    waiter.cancelled = True
                    try:
                        self._waiters.remove(waiter)
                    except ValueError:
                        pass
                    self._queue_timeouts += 1
                    self._condition.notify_all()
                    raise LongRequestWaitTimeout
                self._condition.wait(remaining)
            self._total_long += 1
            return (time.monotonic() - started) * 1000

    def leave_long(self) -> None:
        with self._condition:
            self._active_long -= 1
            while (
                self._waiters
                and self._active_long < self.max_long_requests
            ):
                waiter = self._waiters.popleft()
                if waiter.cancelled:
                    continue
                waiter.granted = True
                self._active_long += 1
            self._condition.notify_all()

    def snapshot(self) -> dict[str, int | float]:
        with self._condition:
            return {
                "active_long_requests": self._active_long,
                "waiting_long_requests": len(self._waiters),
                "active_short_requests": self._active_short,
                "total_long_requests": self._total_long,
                "total_short_requests": self._total_short,
                "queue_full_rejections": self._queue_full,
                "queue_timeouts": self._queue_timeouts,
                "queue_timeout_seconds": self.queue_timeout_seconds,
            }


class TokenizationRejected(RuntimeError):
    def __init__(self, status: int, body: bytes) -> None:
        super().__init__(f"tokenization rejected with HTTP {status}")
        self.status = status
        self.body = body


class UpstreamUnavailable(RuntimeError):
    pass


class TokenEstimator:
    def __init__(
        self,
        upstream: Upstream,
        timeout_seconds: float,
        max_model_len_limit: int | None = None,
    ) -> None:
        self.upstream = upstream
        self.timeout_seconds = timeout_seconds
        self.max_model_len_limit = max_model_len_limit

    def estimate(
        self,
        path: str,
        request_document: dict[str, Any],
        headers: dict[str, str],
        admission_config: dict[str, int],
    ) -> TokenEstimate:
        if path == "/v1/chat/completions":
            prompt_tokens, max_model_len = self._chat_prompt_tokens(
                request_document,
                headers,
            )
            prompt_counts = [prompt_tokens]
        else:
            prompt_counts, max_model_len = self._completion_prompt_tokens(
                request_document,
                headers,
            )

        if self.max_model_len_limit is not None:
            max_model_len = (
                self.max_model_len_limit
                if max_model_len is None
                else min(max_model_len, self.max_model_len_limit)
            )

        truncate_at = request_document.get("truncate_prompt_tokens")
        if isinstance(truncate_at, int) and truncate_at > 0:
            prompt_counts = [min(count, truncate_at) for count in prompt_counts]

        max_output = request_document.get("max_completion_tokens")
        if max_output is None:
            max_output = request_document.get("max_tokens")
        n = request_document.get("n", 1)
        n = 1 if n is None else int(n)
        n = max(n, 1)

        output_tokens: int | None = None
        if max_output is not None:
            output_tokens = max(int(max_output), 0) * n

        prompt_total = sum(prompt_counts)
        if output_tokens is None:
            estimated_context = max(prompt_total, 1) + (
                max_model_len or admission_config["long_threshold"]
            )
            is_long = True
        else:
            max_single_context = max(
                prompt_count + output_tokens
                for prompt_count in prompt_counts
            )
            estimated_context = max(
                max_single_context,
                prompt_total + output_tokens * len(prompt_counts),
            )
            is_long = estimated_context >= admission_config["long_threshold"]
            if max_model_len is not None and max_single_context > max_model_len:
                raise ValueError(
                    "estimated prompt plus output tokens exceed "
                    f"max_model_len={max_model_len}"
                )

        if max_model_len is not None and prompt_total > max_model_len:
            raise ValueError(
                f"estimated prompt tokens exceed max_model_len={max_model_len}"
            )

        return TokenEstimate(
            prompt_tokens=prompt_total,
            output_tokens=output_tokens,
            estimated_context_tokens=estimated_context,
            max_model_len=max_model_len,
            is_long=is_long,
        )

    def _chat_prompt_tokens(
        self,
        request_document: dict[str, Any],
        headers: dict[str, str],
    ) -> tuple[int, int | None]:
        messages = request_document.get("messages")
        if not isinstance(messages, list):
            raise ValueError("messages must be a list")

        tokenize_document: dict[str, Any] = {
            "model": request_document.get("model"),
            "messages": messages,
            "continue_final_message": request_document.get(
                "continue_final_message",
                False,
            ),
            "add_generation_prompt": request_document.get(
                "add_generation_prompt",
                not request_document.get("continue_final_message", False),
            ),
            "add_special_tokens": request_document.get("add_special_tokens", False),
        }
        for key in (
            "chat_template",
            "chat_template_kwargs",
            "tools",
            "documents",
            "media_io_kwargs",
            "mm_processor_kwargs",
        ):
            if key in request_document:
                tokenize_document[key] = request_document[key]

        status, response_body = self._post_json(
            "/tokenize",
            tokenize_document,
            headers,
        )
        if status != 200:
            if 400 <= status < 500:
                raise TokenizationRejected(status, response_body)
            raise UpstreamUnavailable(
                f"tokenizer returned HTTP {status}: "
                f"{response_body.decode('utf-8', errors='replace')[:500]}"
            )
        response = json.loads(response_body)
        count = int(response["count"])
        max_model_len = response.get("max_model_len")
        return count, int(max_model_len) if max_model_len is not None else None

    def _completion_prompt_tokens(
        self,
        request_document: dict[str, Any],
        headers: dict[str, str],
    ) -> tuple[list[int], int | None]:
        prompt = request_document.get("prompt")
        if isinstance(prompt, str):
            count, max_model_len = self._text_prompt_tokens(
                prompt,
                request_document.get("add_special_tokens", True),
                headers,
            )
            return [count], max_model_len
        if isinstance(prompt, list):
            if all(isinstance(item, int) for item in prompt):
                return [len(prompt)], None
            if all(isinstance(item, list) for item in prompt):
                if not all(
                    all(isinstance(token, int) for token in item)
                    for item in prompt
                ):
                    raise ValueError("prompt contains invalid token IDs")
                return [len(item) for item in prompt], None
            if all(isinstance(item, str) for item in prompt):
                if len(prompt) > 16:
                    raise ValueError(
                        "completion batches with more than 16 text prompts "
                        "cannot be admitted safely"
                    )
                counts: list[int] = []
                max_model_len: int | None = None
                for text in prompt:
                    count, current_max = self._text_prompt_tokens(
                        text,
                        request_document.get("add_special_tokens", True),
                        headers,
                    )
                    counts.append(count)
                    max_model_len = current_max or max_model_len
                return counts, max_model_len
        raise ValueError("prompt must be text, token IDs, or a supported prompt batch")

    def _text_prompt_tokens(
        self,
        prompt: str,
        add_special_tokens: bool,
        headers: dict[str, str],
    ) -> tuple[int, int | None]:
        status, response_body = self._post_json(
            "/tokenize",
            {
                "model": setting("LLM_SERVED_MODEL_NAME", "local-llm"),
                "prompt": prompt,
                "add_special_tokens": bool(add_special_tokens),
            },
            headers,
        )
        if status != 200:
            if 400 <= status < 500:
                raise TokenizationRejected(status, response_body)
            raise UpstreamUnavailable(
                f"tokenizer returned HTTP {status}: "
                f"{response_body.decode('utf-8', errors='replace')[:500]}"
            )
        response = json.loads(response_body)
        max_model_len = response.get("max_model_len")
        return (
            int(response["count"]),
            int(max_model_len) if max_model_len is not None else None,
        )

    def _post_json(
        self,
        path: str,
        document: dict[str, Any],
        headers: dict[str, str],
    ) -> tuple[int, bytes]:
        body = json.dumps(document, ensure_ascii=False).encode("utf-8")
        forward_headers = {
            key: value
            for key, value in headers.items()
            if key.lower() in {"authorization", "content-type"}
        }
        forward_headers["Content-Type"] = "application/json"
        connection = self.upstream.connection(self.timeout_seconds)
        try:
            connection.request(
                "POST",
                self.upstream.path(path),
                body=body,
                headers=forward_headers,
            )
            response = connection.getresponse()
            return response.status, response.read()
        except (OSError, http.client.HTTPException) as exc:
            raise UpstreamUnavailable(f"tokenizer request failed: {exc}") from exc
        finally:
            connection.close()


NVIDIA_SMI_QUERY = (
    "nvidia-smi",
    "--query-gpu=memory.free",
    "--format=csv,noheader,nounits",
)


def nvidia_smi_free_mib() -> list[int]:
    """Return free MiB per visible GPU, or an empty list if unavailable.

    Runs nvidia-smi in utility mode, which does not create a CUDA context and
    therefore neither reserves memory nor appears in the compute-apps list.
    """
    binary = shutil.which("nvidia-smi")
    if binary is None:
        return []
    completed = subprocess.run(
        (binary,) + NVIDIA_SMI_QUERY[1:],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            completed.stderr.strip()[:200] or f"exit {completed.returncode}"
        )
    values: list[int] = []
    for line in completed.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        values.append(int(line.split(",")[0].strip()))
    return values


SLEEP_STATE_AWAKE = "awake"
SLEEP_STATE_SLEEPING = "sleeping"
SLEEP_STATE_ASLEEP = "asleep"
SLEEP_STATE_WAKING = "waking"
# The engine attempted a wake-up, ran out of GPU memory mid-mapping, and can
# neither serve, sleep, nor wake again. Only a container restart recovers it.
SLEEP_STATE_FAILED = "failed"


class EngineBusy(RuntimeError):
    pass


class EngineAsleep(RuntimeError):
    pass


class EngineAwakeTimeout(RuntimeError):
    pass


class EngineWakeSkipped(RuntimeError):
    """Not enough free GPU memory to wake safely; the engine stays asleep."""


class EngineFailed(RuntimeError):
    """The engine is in an unrecoverable state and must be restarted."""


class EngineSleepController:
    """Wake the engine on demand and release the GPUs after an idle period.

    Sleep level 1 offloads model weights to pinned host memory and discards
    the KV cache, so the engine can wake without reloading from disk. Only
    level 1 is supported here: level 2 discards the weights and the vLLM
    wake-up path does not restore them.
    """

    WAKE_RETRY_BACKOFF_SECONDS = 5.0
    SLEEP_RETRY_BACKOFF_SECONDS = 300.0
    WAKE_SKIP_RETRY_SECONDS = 5.0

    def __init__(
        self,
        upstream: Upstream,
        *,
        enabled: bool,
        idle_seconds: float,
        level: int,
        check_interval_seconds: float,
        transition_timeout_seconds: float,
        wake_on_request: bool,
        min_free_mib_per_gpu: int = 0,
        gpu_free_mib_provider: "Callable[[], list[int]] | None" = None,
        engine: str = "vllm",
        admin_api_key: str | None = None,
    ) -> None:
        self.upstream = upstream
        self.engine = engine
        self.admin_api_key = admin_api_key
        self.enabled = enabled
        self.idle_seconds = idle_seconds
        self.level = level
        self.check_interval_seconds = check_interval_seconds
        self.transition_timeout_seconds = transition_timeout_seconds
        self.wake_on_request = wake_on_request
        self.min_free_mib_per_gpu = min_free_mib_per_gpu
        self._gpu_free_mib = (
            gpu_free_mib_provider
            if gpu_free_mib_provider is not None
            else nvidia_smi_free_mib
        )
        self._condition = threading.Condition()
        self._state = SLEEP_STATE_AWAKE
        self._inflight = 0
        self._last_activity = time.monotonic()
        self._last_error: str | None = None
        self._sleep_count = 0
        self._wake_count = 0
        self._sleep_failures = 0
        self._wake_failures = 0
        self._wake_skips = 0
        self._last_sleep_ms: float | None = None
        self._last_wake_ms: float | None = None
        self._last_free_mib: list[int] | None = None
        self._wake_thread: threading.Thread | None = None
        self._wake_not_before = 0.0
        self._sleep_not_before = 0.0
        self._stop_event = threading.Event()
        self._monitor_thread: threading.Thread | None = None

    def _memory_ok_for_wake(self) -> tuple[bool, str | None, list[int] | None]:
        """Pre-flight check that wake-up will not OOM and wedge the engine.

        A failed wake-up leaves the engine unrecoverable, so when free memory
        is below the threshold we skip the wake entirely and stay asleep.
        Returns (ok, reason, free_mib_list). A query failure is treated as OK:
        we never block wake-up merely because nvidia-smi is unavailable.
        """
        if self.min_free_mib_per_gpu <= 0:
            return True, None, None
        try:
            free = self._gpu_free_mib()
        except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as exc:
            return True, f"gpu query unavailable ({exc})", None
        if not free:
            return True, "no GPU reported", None
        if min(free) < self.min_free_mib_per_gpu:
            return (
                False,
                f"insufficient free memory: min={min(free)} MiB "
                f"< required={self.min_free_mib_per_gpu} MiB",
                list(free),
            )
        return True, None, list(free)

    def start(self) -> None:
        if not self.enabled:
            return
        self._sync_backend_state()
        if self.idle_seconds > 0:
            self._monitor_thread = threading.Thread(
                target=self._monitor_loop,
                name="engine-sleep-monitor",
                daemon=True,
            )
            self._monitor_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._condition:
            self._condition.notify_all()
        monitor = self._monitor_thread
        if monitor is not None and monitor.is_alive():
            monitor.join(timeout=5)

    def begin_request(self) -> None:
        """Mark a request in flight, waking the engine if needed."""
        with self._condition:
            if self.wake_on_request and self._state != SLEEP_STATE_AWAKE:
                self._inflight += 1
                self._last_activity = time.monotonic()
                try:
                    self._wait_until_awake_locked(
                        time.monotonic() + self.transition_timeout_seconds * 2,
                        fail_fast_on_skip=True,
                    )
                except BaseException:
                    self._inflight -= 1
                    self._condition.notify_all()
                    raise
                return
            if self._state != SLEEP_STATE_AWAKE:
                raise EngineAsleep("the engine is asleep")
            self._inflight += 1
            self._last_activity = time.monotonic()

    def end_request(self) -> None:
        with self._condition:
            if self._inflight > 0:
                self._inflight -= 1
            self._last_activity = time.monotonic()
            self._condition.notify_all()

    def sleep_now(self, level: int | None = None) -> str:
        if not self.enabled:
            raise EngineBusy("sleep mode is disabled")
        requested_level = self.level if level is None else level
        if requested_level != 1:
            raise EngineBusy("only sleep level 1 preserves restorable weights")
        with self._condition:
            if self._state == SLEEP_STATE_FAILED:
                raise EngineFailed(
                    self._last_error or "engine is unrecoverable"
                )
            if self._state == SLEEP_STATE_ASLEEP:
                return self._state
            if self._state != SLEEP_STATE_AWAKE:
                raise EngineBusy("an engine transition is already in progress")
            if self._inflight > 0:
                raise EngineBusy("requests are still in flight")
            self._state = SLEEP_STATE_SLEEPING
        self._perform_sleep(requested_level)
        with self._condition:
            return self._state

    def wake_now(self) -> str:
        if not self.enabled:
            raise EngineBusy("sleep mode is disabled")
        with self._condition:
            self._wait_until_awake_locked(
                time.monotonic() + self.transition_timeout_seconds * 2,
                fail_fast_on_skip=True,
            )
            return self._state

    def is_awake(self) -> bool:
        with self._condition:
            return self._state == SLEEP_STATE_AWAKE

    def snapshot(self) -> dict[str, Any]:
        with self._condition:
            now = time.monotonic()
            return {
                "enabled": self.enabled,
                "state": self._state,
                "idle_sleep_seconds": self.idle_seconds,
                "sleep_level": self.level,
                "wake_on_request": self.wake_on_request,
                "inflight_requests": self._inflight,
                "idle_for_seconds": round(now - self._last_activity, 1),
                "sleep_count": self._sleep_count,
                "wake_count": self._wake_count,
                "sleep_failures": self._sleep_failures,
                "wake_failures": self._wake_failures,
                "wake_skips": self._wake_skips,
                "min_free_mib_per_gpu": self.min_free_mib_per_gpu,
                "last_free_mib_per_gpu": self._last_free_mib,
                "last_sleep_ms": self._last_sleep_ms,
                "last_wake_ms": self._last_wake_ms,
                "last_error": self._last_error,
            }

    def _wait_until_awake_locked(
        self,
        deadline: float,
        *,
        fail_fast_on_skip: bool = False,
    ) -> None:
        while self._state != SLEEP_STATE_AWAKE:
            if self._state == SLEEP_STATE_FAILED:
                raise EngineFailed(
                    self._last_error or "engine is unrecoverable"
                )
            if (
                self._state == SLEEP_STATE_ASLEEP
                and self._wake_thread is None
                and time.monotonic() >= self._wake_not_before
            ):
                # A wake-up that runs out of memory wedges the engine beyond
                # recovery, so refuse to start one unless enough is free. When
                # it is short we stay asleep and re-check, recovering on our
                # own once the neighbour releases memory.
                ok, reason, free = self._memory_ok_for_wake()
                if free is not None:
                    self._last_free_mib = free
                if not ok:
                    self._wake_skips += 1
                    self._last_error = f"wake pending: {reason}"
                    self._wake_not_before = (
                        time.monotonic() + self.WAKE_SKIP_RETRY_SECONDS
                    )
                    if fail_fast_on_skip:
                        raise EngineWakeSkipped(reason)
                else:
                    self._state = SLEEP_STATE_WAKING
                    self._wake_thread = threading.Thread(
                        target=self._wake_worker,
                        name="engine-wake",
                        daemon=True,
                    )
                    self._wake_thread.start()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if self._state == SLEEP_STATE_ASLEEP:
                    raise EngineWakeSkipped(
                        self._last_error or "insufficient free GPU memory"
                    )
                raise EngineAwakeTimeout(
                    "the engine did not become awake in time"
                )
            self._condition.wait(min(remaining, 1.0))

    def _monitor_loop(self) -> None:
        while not self._stop_event.wait(self.check_interval_seconds):
            try:
                self._maybe_auto_sleep()
            except Exception as exc:  # keep the monitor alive
                print(f"sleep monitor error: {exc}", flush=True)

    def _maybe_auto_sleep(self) -> None:
        if self.idle_seconds <= 0:
            return
        with self._condition:
            if self._state != SLEEP_STATE_AWAKE or self._inflight > 0:
                return
            now = time.monotonic()
            if now < self._sleep_not_before:
                return
            if now - self._last_activity < self.idle_seconds:
                return
            self._state = SLEEP_STATE_SLEEPING
        self._perform_sleep(self.level)

    def _perform_sleep(self, level: int) -> None:
        started = time.monotonic()
        with self._condition:
            if self._state != SLEEP_STATE_SLEEPING or self._inflight > 0:
                if self._state == SLEEP_STATE_SLEEPING:
                    self._state = SLEEP_STATE_AWAKE
                self._condition.notify_all()
                return
        try:
            if self.engine == "sglang":
                self._call_backend(
                    "/release_memory_occupation",
                    self.transition_timeout_seconds,
                    body=json.dumps(
                        {"tags": ["kv_cache", "weights"]}
                    ).encode("utf-8"),
                    auth=True,
                )
            else:
                self._call_backend(
                    f"/sleep?level={level}&mode=wait",
                    self.transition_timeout_seconds,
                )
        except RuntimeError as exc:
            with self._condition:
                self._state = SLEEP_STATE_AWAKE
                self._sleep_failures += 1
                self._last_error = f"sleep failed: {exc}"
                self._sleep_not_before = time.monotonic() + (
                    self.SLEEP_RETRY_BACKOFF_SECONDS
                )
                self._condition.notify_all()
            print(f"engine sleep failed: {exc}", flush=True)
            return
        with self._condition:
            self._state = SLEEP_STATE_ASLEEP
            self._sleep_count += 1
            self._last_sleep_ms = round(
                (time.monotonic() - started) * 1000,
                1,
            )
            self._last_error = None
            self._condition.notify_all()
        print(
            f"engine asleep: level={level} "
            f"duration_ms={self._last_sleep_ms}",
            flush=True,
        )

    def _wake_worker(self) -> None:
        started = time.monotonic()
        error: str | None = None
        try:
            if self.engine == "sglang":
                self._call_backend(
                    "/resume_memory_occupation",
                    self.transition_timeout_seconds,
                    body=json.dumps(
                        {"tags": ["kv_cache", "weights"]}
                    ).encode("utf-8"),
                    auth=True,
                )
            else:
                self._call_backend("/wake_up", self.transition_timeout_seconds)
        except RuntimeError as exc:
            error = str(exc)
        with self._condition:
            self._wake_thread = None
            if error is None:
                self._state = SLEEP_STATE_AWAKE
                self._wake_count += 1
                self._last_wake_ms = round(
                    (time.monotonic() - started) * 1000,
                    1,
                )
                self._last_error = None
            else:
                # An out-of-memory wake-up leaves the engine half-mapped: it
                # can no longer serve, sleep, or wake again. Retrying only
                # burns time and keeps the wedged memory held, so latch the
                # failure and require an operator restart.
                self._state = SLEEP_STATE_FAILED
                self._wake_failures += 1
                self._last_error = (
                    f"wake_up failed and the engine is unrecoverable; "
                    f"restart the backend container. {error}"
                )
            self._condition.notify_all()
        if error is None:
            print(
                f"engine awake: duration_ms={self._last_wake_ms}",
                flush=True,
            )
        else:
            print(
                "FATAL engine wake-up failed; engine wedged, restart "
                f"required: {error}",
                flush=True,
            )

    def _sync_backend_state(self) -> None:
        if self.engine == "sglang":
            # SGLang has no /is_sleeping. Resume is idempotent (it only
            # restores tags that were released), so one call guarantees the
            # engine is awake after a proxy restart.
            try:
                self._call_backend(
                    "/resume_memory_occupation",
                    self.transition_timeout_seconds,
                    body=json.dumps(
                        {"tags": ["kv_cache", "weights"]}
                    ).encode("utf-8"),
                    auth=True,
                )
            except RuntimeError as exc:
                print(
                    f"could not resume engine on startup: {exc}",
                    flush=True,
                )
                return
            with self._condition:
                self._state = SLEEP_STATE_AWAKE
                self._last_activity = time.monotonic()
            print("engine resume on startup completed; engine is awake", flush=True)
            return
        try:
            document = self._get_backend_json("/is_sleeping", 10.0)
        except RuntimeError as exc:
            print(f"could not query engine sleep state: {exc}", flush=True)
            return
        if bool(document.get("is_sleeping")):
            with self._condition:
                self._state = SLEEP_STATE_ASLEEP
                self._last_activity = time.monotonic()
            print("engine is already asleep; wake-on-request is armed", flush=True)

    def _call_backend(
        self,
        path: str,
        timeout: float,
        body: bytes | None = None,
        auth: bool = False,
    ) -> None:
        connection = self.upstream.connection(timeout)
        try:
            payload = body if body is not None else b""
            headers = {"Content-Length": str(len(payload))}
            if body is not None:
                headers["Content-Type"] = "application/json"
            if auth and self.admin_api_key:
                headers["Authorization"] = f"Bearer {self.admin_api_key}"
            connection.request(
                "POST",
                self.upstream.path(path),
                body=payload,
                headers=headers,
            )
            response = connection.getresponse()
            body = response.read()
            if response.status != 200:
                raise RuntimeError(
                    f"{path.split('?')[0]} returned HTTP {response.status}: "
                    f"{body.decode('utf-8', errors='replace')[:300]}"
                )
        except (OSError, http.client.HTTPException) as exc:
            raise RuntimeError(f"{path.split('?')[0]} request failed: {exc}") from exc
        finally:
            connection.close()

    def _get_backend_json(self, path: str, timeout: float) -> dict[str, Any]:
        connection = self.upstream.connection(timeout)
        try:
            connection.request("GET", self.upstream.path(path))
            response = connection.getresponse()
            body = response.read()
            if response.status != 200:
                raise RuntimeError(
                    f"{path} returned HTTP {response.status}: "
                    f"{body.decode('utf-8', errors='replace')[:300]}"
                )
            document = json.loads(body)
            if not isinstance(document, dict):
                raise RuntimeError(f"{path} did not return a JSON object")
            return document
        except (OSError, http.client.HTTPException, json.JSONDecodeError) as exc:
            raise RuntimeError(f"{path} request failed: {exc}") from exc
        finally:
            connection.close()


@dataclass(frozen=True)
class ProxyConfig:
    listen_host: str
    listen_port: int
    upstream: Upstream
    long_threshold: int
    max_long_requests: int
    queue_capacity: int
    queue_timeout_seconds: float
    max_request_bytes: int
    upstream_timeout_seconds: float
    tokenizer_timeout_seconds: float
    sleep_enabled: bool = False
    idle_sleep_seconds: float = 0.0
    sleep_level: int = 1
    sleep_check_interval_seconds: float = 30.0
    sleep_transition_timeout_seconds: float = 300.0
    wake_on_request: bool = True
    min_free_mib_per_gpu: int = 0
    gpu_free_mib_provider: Any = None
    engine: str = "vllm"
    admin_api_key: str | None = None
    max_model_len: int | None = None


class AdmissionHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        config: ProxyConfig,
    ) -> None:
        self.config = config
        self.gate = AdmissionGate(
            config.max_long_requests,
            config.queue_capacity,
            config.queue_timeout_seconds,
        )
        self.estimator = TokenEstimator(
            config.upstream,
            config.tokenizer_timeout_seconds,
            max_model_len_limit=config.max_model_len,
        )
        self.sleep_controller = EngineSleepController(
            config.upstream,
            enabled=config.sleep_enabled,
            idle_seconds=config.idle_sleep_seconds,
            level=config.sleep_level,
            check_interval_seconds=config.sleep_check_interval_seconds,
            transition_timeout_seconds=(
                config.sleep_transition_timeout_seconds
            ),
            wake_on_request=config.wake_on_request,
            min_free_mib_per_gpu=config.min_free_mib_per_gpu,
            gpu_free_mib_provider=config.gpu_free_mib_provider,
            engine=config.engine,
            admin_api_key=config.admin_api_key,
        )
        super().__init__(server_address, AdmissionRequestHandler)
        self.sleep_controller.start()

    def server_close(self) -> None:
        self.sleep_controller.stop()
        super().server_close()


class AdmissionRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "llm-admission-proxy/1.0"

    @property
    def admission_server(self) -> AdmissionHTTPServer:
        return self.server  # type: ignore[return-value]

    def do_GET(self) -> None:
        path = normalized_request_path(self.path)
        if path == "/admission/health":
            self._send_json(200, {
                "status": "ok",
                "service": "admission-proxy",
                "sleep": self.admission_server.sleep_controller.snapshot(),
            })
            return
        if path == "/admission/stats":
            self._send_json(200, self._stats_document())
            return
        if path in INTERNAL_ONLY_ENDPOINTS:
            self._send_unavailable_endpoint(path)
            return
        self._proxy_request(None, {})

    def do_HEAD(self) -> None:
        path = normalized_request_path(self.path)
        if path in INTERNAL_ONLY_ENDPOINTS:
            self._send_unavailable_endpoint(path)
            return
        self._proxy_request(None, {})

    def do_POST(self) -> None:
        body = self._read_body()
        if body is None:
            return
        path = normalized_request_path(self.path)
        if path in INTERNAL_ONLY_ENDPOINTS:
            self._send_unavailable_endpoint(path)
            return
        if path == "/admission/sleep":
            self._handle_sleep_request()
            return
        if path == "/admission/wake":
            self._handle_wake_request()
            return
        if path in BLOCKED_BATCH_ENDPOINTS:
            self._send_json(
                501,
                self._error(
                    "This generation endpoint bypasses the long-request queue",
                    "invalid_request_error",
                    "admission_endpoint_not_supported",
                    details="Use /v1/chat/completions or /v1/completions.",
                ),
            )
            return
        if path in NO_WAKE_ENDPOINTS:
            self._handle_post(path, body)
            return

        controller = self.admission_server.sleep_controller
        try:
            controller.begin_request()
        except EngineFailed as exc:
            self._send_json(
                503,
                self._error(
                    "The model engine is unrecoverable and must be restarted",
                    "server_error",
                    "engine_failed",
                    details=str(exc),
                ),
                {"Retry-After": "300"},
            )
            return
        except EngineWakeSkipped as exc:
            self._send_json(
                503,
                self._error(
                    "The model engine stays asleep: not enough free GPU memory "
                    "to wake up safely",
                    "server_error",
                    "engine_wake_skipped",
                    details=str(exc),
                ),
                {"Retry-After": "30"},
            )
            return
        except EngineAsleep as exc:
            self._send_json(
                503,
                self._error(
                    "The model engine is asleep",
                    "server_error",
                    "engine_asleep",
                    details=str(exc),
                ),
                {"Retry-After": "30"},
            )
            return
        except EngineAwakeTimeout as exc:
            self._send_json(
                503,
                self._error(
                    "The model engine did not wake up in time",
                    "server_error",
                    "engine_wake_timeout",
                    details=str(exc),
                ),
                {"Retry-After": "10"},
            )
            return
        try:
            self._handle_post(path, body)
        finally:
            controller.end_request()

    def _handle_sleep_request(self) -> None:
        controller = self.admission_server.sleep_controller
        query = parse_qs(urlsplit(self.path).query)
        raw_level = query.get("level", [None])[0]
        level: int | None = None
        if raw_level:
            try:
                level = int(raw_level)
            except ValueError:
                self._send_json(
                    400,
                    self._error(
                        "level must be an integer",
                        "invalid_request_error",
                        "invalid_sleep_level",
                    ),
                )
                return
        try:
            state = controller.sleep_now(level)
        except EngineFailed as exc:
            self._send_json(
                503,
                self._error(
                    "The model engine is unrecoverable and must be restarted",
                    "server_error",
                    "engine_failed",
                    details=str(exc),
                ),
                {"Retry-After": "300"},
            )
            return
        except EngineBusy as exc:
            self._send_json(
                409,
                self._error(
                    "Cannot sleep the model engine now",
                    "server_error",
                    "engine_busy",
                    details=str(exc),
                ),
            )
            return
        snapshot = controller.snapshot()
        if state != SLEEP_STATE_ASLEEP:
            self._send_json(
                503,
                self._error(
                    "The model engine did not enter sleep mode",
                    "server_error",
                    "engine_sleep_failed",
                    details=snapshot.get("last_error"),
                ),
                {"Retry-After": "30"},
            )
            return
        self._send_json(200, {"state": state, "sleep": snapshot})

    def _handle_wake_request(self) -> None:
        controller = self.admission_server.sleep_controller
        try:
            state = controller.wake_now()
        except EngineFailed as exc:
            self._send_json(
                503,
                self._error(
                    "The model engine is unrecoverable and must be restarted",
                    "server_error",
                    "engine_failed",
                    details=str(exc),
                ),
                {"Retry-After": "300"},
            )
            return
        except EngineWakeSkipped as exc:
            self._send_json(
                503,
                self._error(
                    "Not enough free GPU memory to wake up safely; the engine "
                    "stays asleep and will wake automatically once memory is "
                    "released",
                    "server_error",
                    "engine_wake_skipped",
                    details=str(exc),
                ),
                {"Retry-After": "30"},
            )
            return
        except EngineBusy as exc:
            self._send_json(
                409,
                self._error(
                    "Cannot wake the model engine now",
                    "server_error",
                    "engine_busy",
                    details=str(exc),
                ),
            )
            return
        except EngineAwakeTimeout as exc:
            snapshot = controller.snapshot()
            details = str(exc)
            if snapshot.get("last_error"):
                details = f"{details}; last_error={snapshot['last_error']}"
            self._send_json(
                503,
                self._error(
                    "The model engine did not wake up in time",
                    "server_error",
                    "engine_wake_timeout",
                    details=details,
                ),
                {"Retry-After": "10"},
            )
            return
        self._send_json(200, {
            "state": state,
            "sleep": controller.snapshot(),
        })

    def _send_unavailable_endpoint(self, path: str) -> None:
        self._send_json(
            404,
            self._error(
                "This endpoint is not exposed through the admission proxy",
                "invalid_request_error",
                "endpoint_not_available",
                details=f"{path} is reserved for local engine control",
            ),
        )

    def _handle_post(self, path: str, body: bytes) -> None:
        if (
            path not in EXACT_TOKENIZATION_ENDPOINTS
            and path not in CONSERVATIVE_LONG_ENDPOINTS
        ):
            self._proxy_request(body, {})
            return

        headers = self._incoming_headers()
        extra_response_headers: dict[str, str] = {}
        request_id = uuid.uuid4().hex
        started = time.monotonic()

        try:
            request_document = json.loads(body)
            if not isinstance(request_document, dict):
                raise ValueError("request body must be a JSON object")
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            self._send_json(
                400,
                self._error(
                    "Invalid JSON request body",
                    "invalid_request_error",
                    "invalid_json",
                    details=str(exc),
                ),
            )
            return

        if path in CONSERVATIVE_LONG_ENDPOINTS:
            estimate = TokenEstimate(
                prompt_tokens=0,
                output_tokens=None,
                estimated_context_tokens=(
                    self.admission_server.config.long_threshold
                ),
                max_model_len=None,
                is_long=True,
            )
            extra_response_headers["X-Admission-Counting-Mode"] = "conservative"
        else:
            try:
                estimate = self.admission_server.estimator.estimate(
                    path,
                    request_document,
                    headers,
                    {
                        "long_threshold": (
                            self.admission_server.config.long_threshold
                        ),
                    },
                )
            except TokenizationRejected:
                estimate = TokenEstimate(
                    prompt_tokens=0,
                    output_tokens=None,
                    estimated_context_tokens=(
                        self.admission_server.config.long_threshold
                    ),
                    max_model_len=None,
                    is_long=True,
                )
                extra_response_headers["X-Admission-Counting-Mode"] = (
                    "conservative-fallback"
                )
            except ValueError as exc:
                self._send_json(
                    400,
                    self._error(
                        "Request exceeds the configured context limit",
                        "invalid_request_error",
                        "context_length_exceeded",
                        details=str(exc),
                    ),
                )
                return
            except UpstreamUnavailable as exc:
                self._send_json(
                    503,
                    self._error(
                        "The model tokenizer is unavailable",
                        "server_error",
                        "tokenizer_unavailable",
                        details=str(exc),
                    ),
                    {"Retry-After": "10"},
                )
                return

        extra_response_headers.update({
            "X-Admission-Request-Id": request_id,
            "X-Estimated-Prompt-Tokens": (
                "unknown"
                if "X-Admission-Counting-Mode" in extra_response_headers
                else str(estimate.prompt_tokens)
            ),
            "X-Estimated-Context-Tokens": str(
                estimate.estimated_context_tokens
            ),
            "X-Admission-Mode": "long",
        })
        if estimate.output_tokens is not None:
            extra_response_headers["X-Estimated-Output-Tokens"] = str(
                estimate.output_tokens
            )

        if not estimate.is_long:
            extra_response_headers["X-Admission-Mode"] = "short"
            self.admission_server.gate.enter_short()
            try:
                self._proxy_request(body, extra_response_headers)
            finally:
                self.admission_server.gate.leave_short()
            return

        try:
            queue_ms = self.admission_server.gate.enter_long()
        except LongRequestQueueFull:
            self._send_json(
                429,
                self._error(
                    "Another long request is active and the long-request "
                    "queue is full",
                    "rate_limit_error",
                    "long_request_queue_full",
                    request_id=request_id,
                ),
                {"Retry-After": "30", **extra_response_headers},
            )
            return
        except LongRequestWaitTimeout:
            self._send_json(
                429,
                self._error(
                    "Timed out waiting for a long-request slot",
                    "rate_limit_error",
                    "long_request_wait_timeout",
                    request_id=request_id,
                ),
                {"Retry-After": "30", **extra_response_headers},
            )
            return

        extra_response_headers["X-Long-Request-Queue-Ms"] = f"{queue_ms:.1f}"
        try:
            self._proxy_request(body, extra_response_headers)
        finally:
            self.admission_server.gate.leave_long()

    def _read_body(self) -> bytes | None:
        content_length = self.headers.get("Content-Length")
        if content_length is None:
            self._send_json(
                411,
                self._error(
                    "Content-Length is required",
                    "invalid_request_error",
                    "length_required",
                ),
            )
            return None
        try:
            length = int(content_length)
        except ValueError as exc:
            self._send_json(
                400,
                self._error(
                    "Invalid Content-Length",
                    "invalid_request_error",
                    "invalid_content_length",
                ),
            )
            return None
        if length < 0 or length > self.admission_server.config.max_request_bytes:
            self._send_json(
                413,
                self._error(
                    "Request body is too large",
                    "invalid_request_error",
                    "request_too_large",
                ),
            )
            return None
        body = self.rfile.read(length)
        if len(body) != length:
            return None
        return body

    def _proxy_request(
        self,
        body: bytes | None,
        extra_response_headers: dict[str, str],
    ) -> None:
        config = self.admission_server.config
        headers = self._incoming_headers()
        headers.pop("Host", None)
        headers.pop("Content-Length", None)

        connection = config.upstream.connection(config.upstream_timeout_seconds)
        response = None
        try:
            connection.request(
                self.command,
                config.upstream.path(self.path),
                body=body,
                headers=headers,
            )
            response = connection.getresponse()
            self.send_response(response.status, response.reason)
            for key, value in response.getheaders():
                if key.lower() in HOP_BY_HOP_HEADERS:
                    continue
                self.send_header(key, value)
            for key, value in extra_response_headers.items():
                self.send_header(key, value)
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            if self.command == "HEAD":
                return

            streaming = response.getheader("Content-Type", "").startswith("text/event-stream")
            # read(n) can wait for several HTTP chunks and hide the first tokens.
            read = response.read1 if streaming else response.read
            while True:
                chunk = read(64 * 1024)
                if not chunk:
                    break
                self.wfile.write(chunk)
                if streaming:
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except (OSError, http.client.HTTPException) as exc:
            if response is None:
                self._send_json(
                    503,
                    self._error(
                        "The model backend is unavailable",
                        "server_error",
                        "backend_unavailable",
                        details=str(exc),
                    ),
                    {"Retry-After": "10", **extra_response_headers},
                )
            else:
                self.close_connection = True
        finally:
            connection.close()

    def _incoming_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        for key, value in self.headers.items():
            if key.lower() in HOP_BY_HOP_HEADERS:
                continue
            headers[key] = value
        return headers

    def _stats_document(self) -> dict[str, Any]:
        config = self.admission_server.config
        document: dict[str, Any] = {
            "service": "admission-proxy",
            "long_request_threshold_tokens": config.long_threshold,
            "max_concurrent_long_requests": config.max_long_requests,
            "long_request_queue_capacity": config.queue_capacity,
            "request_body_limit_bytes": config.max_request_bytes,
            "upstream": {
                "scheme": config.upstream.scheme,
                "host": config.upstream.host,
                "port": config.upstream.port,
            },
        }
        document.update(self.admission_server.gate.snapshot())
        document["sleep"] = self.admission_server.sleep_controller.snapshot()
        return document

    def _send_json(
        self,
        status: int,
        document: dict[str, Any],
        headers: dict[str, str] | None = None,
    ) -> None:
        body = json.dumps(document, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)
        self.close_connection = True

    @staticmethod
    def _error(
        message: str,
        error_type: str,
        code: str,
        *,
        details: str | None = None,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        error: dict[str, Any] = {
            "message": message,
            "type": error_type,
            "code": code,
        }
        if details:
            error["details"] = details
        if request_id:
            error["request_id"] = request_id
        return {"error": error}

    def log_message(self, format_string: str, *args: Any) -> None:
        print(
            f"{self.log_date_time_string()} "
            f"{self.client_address[0]} {format_string % args}",
            flush=True,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Limit concurrent long-context requests in front of vLLM.",
    )
    parser.add_argument(
        "--host",
        default=setting("ADMISSION_LISTEN_HOST", "127.0.0.1"),
    )
    parser.add_argument(
        "--port",
        type=int,
        default=positive_int(
            setting("ADMISSION_LISTEN_PORT", "18001"),
            "ADMISSION_LISTEN_PORT",
        ),
    )
    parser.add_argument(
        "--upstream",
        default=setting(
            "ADMISSION_UPSTREAM_URL",
            "http://127.0.0.1:18000",
        ),
    )
    parser.add_argument(
        "--long-threshold",
        type=int,
        default=positive_int(
            os.environ.get(
                "LONG_REQUEST_THRESHOLD_TOKENS",
                FILE_ENV.get("LONG_REQUEST_THRESHOLD_TOKENS", "131072"),
            ),
            "LONG_REQUEST_THRESHOLD_TOKENS",
        ),
    )
    parser.add_argument(
        "--max-long-requests",
        type=int,
        default=positive_int(
            os.environ.get(
                "MAX_CONCURRENT_LONG_REQUESTS",
                FILE_ENV.get("MAX_CONCURRENT_LONG_REQUESTS", "1"),
            ),
            "MAX_CONCURRENT_LONG_REQUESTS",
        ),
    )
    parser.add_argument(
        "--queue-capacity",
        type=int,
        default=nonnegative_int(
            os.environ.get(
                "LONG_REQUEST_QUEUE_CAPACITY",
                FILE_ENV.get("LONG_REQUEST_QUEUE_CAPACITY", "2"),
            ),
            "LONG_REQUEST_QUEUE_CAPACITY",
        ),
    )
    parser.add_argument(
        "--queue-timeout-seconds",
        type=float,
        default=float(
            os.environ.get(
                "LONG_REQUEST_QUEUE_TIMEOUT_SECONDS",
                FILE_ENV.get("LONG_REQUEST_QUEUE_TIMEOUT_SECONDS", "900"),
            )
        ),
    )
    parser.add_argument(
        "--max-request-bytes",
        type=int,
        default=positive_int(
            os.environ.get(
                "ADMISSION_MAX_REQUEST_BYTES",
                FILE_ENV.get("ADMISSION_MAX_REQUEST_BYTES", "16777216"),
            ),
            "ADMISSION_MAX_REQUEST_BYTES",
        ),
    )
    parser.add_argument(
        "--upstream-timeout-seconds",
        type=float,
        default=float(
            os.environ.get(
                "ADMISSION_UPSTREAM_TIMEOUT_SECONDS",
                FILE_ENV.get("ADMISSION_UPSTREAM_TIMEOUT_SECONDS", "1200"),
            )
        ),
    )
    parser.add_argument(
        "--tokenizer-timeout-seconds",
        type=float,
        default=float(
            os.environ.get(
                "ADMISSION_TOKENIZER_TIMEOUT_SECONDS",
                FILE_ENV.get("ADMISSION_TOKENIZER_TIMEOUT_SECONDS", "60"),
            )
        ),
    )
    parser.add_argument(
        "--sleep-enabled",
        action=argparse.BooleanOptionalAction,
        default=boolean_setting("SLEEP_MODE_ENABLED", "false"),
        help="Wake the engine on demand and release the GPUs when idle.",
    )
    parser.add_argument(
        "--idle-sleep-seconds",
        type=float,
        default=float(
            os.environ.get(
                "IDLE_SLEEP_SECONDS",
                FILE_ENV.get("IDLE_SLEEP_SECONDS", "0"),
            )
        ),
        help="Idle seconds before sleeping the engine; 0 disables auto-sleep.",
    )
    parser.add_argument(
        "--sleep-level",
        type=int,
        default=int(
            os.environ.get(
                "SLEEP_LEVEL",
                FILE_ENV.get("SLEEP_LEVEL", "1"),
            )
        ),
    )
    parser.add_argument(
        "--sleep-check-interval-seconds",
        type=float,
        default=float(
            os.environ.get(
                "SLEEP_CHECK_INTERVAL_SECONDS",
                FILE_ENV.get("SLEEP_CHECK_INTERVAL_SECONDS", "30"),
            )
        ),
    )
    parser.add_argument(
        "--sleep-transition-timeout-seconds",
        type=float,
        default=float(
            os.environ.get(
                "SLEEP_TRANSITION_TIMEOUT_SECONDS",
                FILE_ENV.get("SLEEP_TRANSITION_TIMEOUT_SECONDS", "300"),
            )
        ),
    )
    parser.add_argument(
        "--wake-on-request",
        action=argparse.BooleanOptionalAction,
        default=boolean_setting("WAKE_ON_REQUEST", "true"),
    )
    parser.add_argument(
        "--min-free-mib-per-gpu",
        type=int,
        default=nonnegative_int(
            os.environ.get(
                "MIN_FREE_MIB_PER_GPU",
                FILE_ENV.get("MIN_FREE_MIB_PER_GPU", "0"),
            ),
            "MIN_FREE_MIB_PER_GPU",
        ),
        help=(
            "Free MiB each GPU must report before wake-up. Below this the "
            "engine stays asleep instead of risking an OOM that wedges it. "
            "0 disables the check."
        ),
    )
    parser.add_argument(
        "--engine",
        default=setting("ENGINE", "vllm"),
        choices=("vllm", "sglang"),
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=(
            positive_int(setting("MAX_MODEL_LEN", "0"), "MAX_MODEL_LEN")
            if setting("MAX_MODEL_LEN", "0") != "0"
            else None
        ),
        help=(
            "Clamp the context limit reported by the backend tokenizer. "
            "SGLang reports the tokenizer maximum instead of the served "
            "context length, so the proxy must enforce MAX_MODEL_LEN itself."
        ),
    )
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.queue_timeout_seconds <= 0:
        parser.error("--queue-timeout-seconds must be positive")
    if args.upstream_timeout_seconds <= 0:
        parser.error("--upstream-timeout-seconds must be positive")
    if args.tokenizer_timeout_seconds <= 0:
        parser.error("--tokenizer-timeout-seconds must be positive")
    if args.idle_sleep_seconds < 0:
        parser.error("--idle-sleep-seconds must be zero or greater")
    if args.sleep_check_interval_seconds <= 0:
        parser.error("--sleep-check-interval-seconds must be positive")
    if args.sleep_transition_timeout_seconds <= 0:
        parser.error("--sleep-transition-timeout-seconds must be positive")
    if args.sleep_level != 1:
        parser.error(
            "--sleep-level must be 1: level 2 discards the weights and "
            "cannot be woken without reloading them"
        )
    if args.idle_sleep_seconds > 0 and not args.sleep_enabled:
        parser.error("--idle-sleep-seconds requires --sleep-enabled")
    admin_api_key = setting("SGLANG_ADMIN_API_KEY", "") or None
    if args.engine == "sglang" and args.sleep_enabled and not admin_api_key:
        parser.error(
            "SGLANG_ADMIN_API_KEY is required for SGLang sleep mode "
            "(release/resume endpoints use admin authentication)"
        )
    args.admin_api_key = admin_api_key
    return args


def main() -> int:
    args = parse_args()
    try:
        upstream = Upstream.parse(args.upstream)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    config = ProxyConfig(
        listen_host=args.host,
        listen_port=args.port,
        upstream=upstream,
        long_threshold=args.long_threshold,
        max_long_requests=args.max_long_requests,
        queue_capacity=args.queue_capacity,
        queue_timeout_seconds=args.queue_timeout_seconds,
        max_request_bytes=args.max_request_bytes,
        upstream_timeout_seconds=args.upstream_timeout_seconds,
        tokenizer_timeout_seconds=args.tokenizer_timeout_seconds,
        sleep_enabled=args.sleep_enabled,
        idle_sleep_seconds=args.idle_sleep_seconds,
        sleep_level=args.sleep_level,
        sleep_check_interval_seconds=args.sleep_check_interval_seconds,
        sleep_transition_timeout_seconds=args.sleep_transition_timeout_seconds,
        wake_on_request=args.wake_on_request,
        min_free_mib_per_gpu=args.min_free_mib_per_gpu,
        engine=args.engine,
        admin_api_key=args.admin_api_key,
        max_model_len=args.max_model_len,
    )
    server = AdmissionHTTPServer(
        (config.listen_host, config.listen_port),
        config,
    )

    def stop_server(_signum: int, _frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop_server)
    signal.signal(signal.SIGINT, stop_server)
    print(
        json.dumps({
            "service": "admission-proxy",
            "engine": config.engine,
            "listen": f"{config.listen_host}:{config.listen_port}",
            "upstream": args.upstream,
            "long_request_threshold_tokens": config.long_threshold,
            "max_concurrent_long_requests": config.max_long_requests,
            "long_request_queue_capacity": config.queue_capacity,
            "long_request_queue_timeout_seconds": config.queue_timeout_seconds,
            "max_model_len": config.max_model_len,
            "sleep": {
                "enabled": config.sleep_enabled,
                "idle_sleep_seconds": config.idle_sleep_seconds,
                "sleep_level": config.sleep_level,
                "wake_on_request": config.wake_on_request,
                "check_interval_seconds": config.sleep_check_interval_seconds,
                "min_free_mib_per_gpu": config.min_free_mib_per_gpu,
                "transition_timeout_seconds": (
                    config.sleep_transition_timeout_seconds
                ),
            },
        }, ensure_ascii=False),
        flush=True,
    )
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
