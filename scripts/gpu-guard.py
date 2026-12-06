#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_REPORT = PROJECT_DIR / "reports" / "stability" / "gpu-guard-latest.json"


@dataclass
class GpuState:
    index: int
    uuid: str
    memory_total_mib: int
    memory_used_mib: int
    memory_free_mib: int
    utilization_percent: int
    temperature_c: int
    compute_mode: str


@dataclass
class GpuProcess:
    gpu_uuid: str
    pid: int
    name: str
    used_memory_mib: int


def load_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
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


def run_command(command: list[str], timeout: float = 15) -> str:
    completed = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return completed.stdout.strip()


def query_gpus() -> list[GpuState]:
    output = run_command([
        "nvidia-smi",
        "--query-gpu="
        "index,uuid,memory.total,memory.used,memory.free,"
        "utilization.gpu,temperature.gpu,compute_mode",
        "--format=csv,noheader,nounits",
    ])
    gpus: list[GpuState] = []
    for line in output.splitlines():
        fields = [field.strip() for field in line.split(",", 7)]
        if len(fields) != 8:
            raise RuntimeError(f"Unexpected nvidia-smi GPU row: {line}")
        gpus.append(GpuState(
            index=int(fields[0]),
            uuid=fields[1],
            memory_total_mib=int(fields[2]),
            memory_used_mib=int(fields[3]),
            memory_free_mib=int(fields[4]),
            utilization_percent=int(fields[5]),
            temperature_c=int(fields[6]),
            compute_mode=fields[7],
        ))
    return gpus


def query_processes() -> list[GpuProcess]:
    output = run_command([
        "nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    ])
    processes: list[GpuProcess] = []
    for line in output.splitlines():
        fields = [field.strip() for field in line.split(",", 3)]
        if len(fields) != 4:
            raise RuntimeError(f"Unexpected nvidia-smi process row: {line}")
        processes.append(GpuProcess(
            gpu_uuid=fields[0],
            pid=int(fields[1]),
            name=fields[2],
            used_memory_mib=int(fields[3]),
        ))
    return processes


def http_json(url: str, api_key: str | None = None, timeout: float = 10) -> Any:
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read().decode("utf-8", errors="replace")
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {body[:1000]}")
        return json.loads(body) if body else None


def check_docker(container_name: str) -> tuple[bool, str]:
    if shutil.which("docker") is None:
        return False, "docker client is unavailable"
    try:
        output = run_command([
            "docker",
            "inspect",
            "--format",
            "{{.State.Status}}|{{.HostConfig.RestartPolicy.Name}}",
            container_name,
        ])
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
        return False, f"docker inspect failed: {exc}"
    fields = output.split("|", 1)
    if len(fields) != 2:
        return False, f"unexpected docker inspect output: {output}"
    status, policy = fields
    healthy = status == "running" and policy in {"always", "unless-stopped", "on-failure"}
    return healthy, f"status={status}, restart_policy={policy}"


def write_report(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.chmod(0o600)
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check reserved GPU isolation and local model service health.",
    )
    parser.add_argument(
        "--min-free-mib",
        type=int,
        default=2048,
        help="Minimum free memory required on each reserved GPU.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT,
        help="JSON report output path.",
    )
    parser.add_argument(
        "--profile",
        type=str,
        help="Profile name (e.g., qwen3.8-27b). Overrides LLM_PROFILE env var.",
    )
    parser.add_argument("--json", action="store_true", help="Print the JSON report.")
    args = parser.parse_args()

    # Determine env file: --profile > LLM_PROFILE > LLM_ENV_FILE > .env
    active_profile = args.profile or os.environ.get("LLM_PROFILE", "")
    if args.profile:
        env_path = PROJECT_DIR / "profiles" / f"{args.profile}.env"
    elif active_profile:
        env_path = PROJECT_DIR / "profiles" / f"{active_profile}.env"
    elif os.environ.get("LLM_ENV_FILE"):
        env_path = Path(os.environ["LLM_ENV_FILE"])
    else:
        env_path = PROJECT_DIR / ".env"

    try:
        env = load_env(env_path)
        # Load secrets if present
        secrets_path = PROJECT_DIR / ".secrets.env"
        if secrets_path.exists():
            secrets = load_env(secrets_path)
            env.update({key: value for key, value in secrets.items() if value})

        required = {
            "GPU_IDS",
            "LLM_API_HOST",
            "LLM_API_PORT",
            "LLM_SERVED_MODEL_NAME",
            "LLM_CONTAINER_NAME",
            "ADMISSION_CONTAINER_NAME",
            "LONG_REQUEST_THRESHOLD_TOKENS",
            "MAX_CONCURRENT_LONG_REQUESTS",
            "LLM_API_KEY",
        }
        missing = sorted(required.difference(env))
        if missing:
            raise RuntimeError(f"Configuration is missing: {', '.join(missing)}")
        gpu_ids = [int(value) for value in env["GPU_IDS"].split(",")]
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    report_path = args.report
    if report_path == DEFAULT_REPORT and active_profile:
        report_path = DEFAULT_REPORT.with_name(
            f"gpu-guard-{active_profile}-latest.json"
        )

    issues: list[str] = []
    checks: dict[str, Any] = {}

    try:
        all_gpus = query_gpus()
        processes = query_processes()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError, RuntimeError) as exc:
        print(f"nvidia-smi query failed: {exc}", file=sys.stderr)
        return 2

    by_index = {gpu.index: gpu for gpu in all_gpus}
    selected_gpus: list[GpuState] = []
    for gpu_id in gpu_ids:
        gpu = by_index.get(gpu_id)
        if gpu is None:
            issues.append(f"reserved GPU {gpu_id} is not visible")
            continue
        selected_gpus.append(gpu)
        if gpu.memory_free_mib < args.min_free_mib:
            issues.append(
                f"GPU {gpu_id} free memory {gpu.memory_free_mib} MiB "
                f"is below {args.min_free_mib} MiB"
            )
        if gpu.temperature_c >= 85:
            issues.append(f"GPU {gpu_id} temperature is {gpu.temperature_c} C")

    selected_uuids = {gpu.uuid for gpu in selected_gpus}
    selected_processes = [
        process for process in processes
        if process.gpu_uuid in selected_uuids
    ]
    if env.get("ENGINE", "vllm") == "sglang":
        expected_prefixes = (
            "sglang::scheduler",
            "sglang::tokenizer",
            "sglang::detokenizer",
            "/opt/sglang/bin/python",
        )
    else:
        expected_prefixes = ("VLLM::Worker",)
    foreign_processes = [
        process for process in selected_processes
        if not any(marker in process.name for marker in expected_prefixes)
    ]
    if foreign_processes:
        issues.append(
            "unexpected compute process(es) on reserved GPUs: "
            + ", ".join(
                f"pid={process.pid} name={process.name} gpu={process.gpu_uuid}"
                for process in foreign_processes
            )
        )

    host = env["LLM_API_HOST"]
    port = env["LLM_API_PORT"]
    try:
        http_json(f"http://{host}:{port}/health")
        checks["health"] = True
    except (OSError, urllib.error.URLError, RuntimeError) as exc:
        checks["health"] = False
        issues.append(f"/health failed: {exc}")

    try:
        models = http_json(
            f"http://{host}:{port}/v1/models",
            api_key=env["LLM_API_KEY"],
        )
        model_ids = {
            model.get("id")
            for model in (models or {}).get("data", [])
        }
        checks["models"] = sorted(model_ids)
        if env["LLM_SERVED_MODEL_NAME"] not in model_ids:
            issues.append(f"model {env['LLM_SERVED_MODEL_NAME']} is not served")
    except (OSError, urllib.error.URLError, RuntimeError, AttributeError) as exc:
        checks["models"] = None
        issues.append(f"/v1/models failed: {exc}")

    try:
        admission = http_json(f"http://{host}:{port}/admission/stats")
        checks["admission"] = {
            "long_request_threshold_tokens": admission.get(
                "long_request_threshold_tokens"
            ),
            "max_concurrent_long_requests": admission.get(
                "max_concurrent_long_requests"
            ),
            "active_long_requests": admission.get("active_long_requests"),
            "waiting_long_requests": admission.get("waiting_long_requests"),
            "sleep": admission.get("sleep"),
        }
        if admission.get("long_request_threshold_tokens") != int(
            env["LONG_REQUEST_THRESHOLD_TOKENS"]
        ):
            issues.append("admission proxy long-request threshold is unexpected")
        if admission.get("max_concurrent_long_requests") != int(
            env["MAX_CONCURRENT_LONG_REQUESTS"]
        ):
            issues.append("admission proxy long-request concurrency is unexpected")
        sleep_state = (admission.get("sleep") or {}).get("state")
        if sleep_state == "failed":
            last_error = (admission.get("sleep") or {}).get("last_error")
            issues.append(
                "model engine is unrecoverable after a failed wake-up; "
                f"restart the backend container (last_error={last_error})"
            )
    except (OSError, urllib.error.URLError, RuntimeError, AttributeError) as exc:
        checks["admission"] = None
        issues.append(f"/admission/stats failed: {exc}")

    docker_details: dict[str, str] = {}
    for container_key, container_name in (
        ("backend", env["LLM_CONTAINER_NAME"]),
        ("admission_proxy", env["ADMISSION_CONTAINER_NAME"]),
    ):
        docker_healthy, docker_detail = check_docker(container_name)
        docker_details[container_key] = docker_detail
        if not docker_healthy:
            issues.append(
                f"{container_key} container check failed: {docker_detail}"
            )
    checks["docker"] = docker_details

    report = {
        "checked_at": datetime.now().astimezone().isoformat(),
        "status": "pass" if not issues else "fail",
        "issues": issues,
        "reserved_gpu_ids": gpu_ids,
        "gpus": [asdict(gpu) for gpu in selected_gpus],
        "compute_processes": [asdict(process) for process in selected_processes],
        "checks": checks,
    }
    write_report(report, report_path)

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"GPU guard: {report['status'].upper()}")
        for gpu in selected_gpus:
            print(
                f"  GPU {gpu.index}: used={gpu.memory_used_mib} MiB, "
                f"free={gpu.memory_free_mib} MiB, "
                f"util={gpu.utilization_percent}%, temp={gpu.temperature_c} C, "
                f"compute_mode={gpu.compute_mode}"
            )
        print(f"  processes on reserved GPUs: {len(selected_processes)}")
        print(f"  health={checks.get('health')} models={checks.get('models')}")
        print(f"  admission={checks.get('admission')}")
        print(f"  docker={checks.get('docker')}")
        for issue in issues:
            print(f"  ISSUE: {issue}")
        print(f"  report: {report_path}")

    return 0 if not issues else 1


if __name__ == "__main__":
    raise SystemExit(main())
