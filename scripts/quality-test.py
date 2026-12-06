#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import pathlib
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter
from typing import Any


class HTTPFailure(RuntimeError):
    def __init__(self, status: int, body: str) -> None:
        super().__init__(f"HTTP {status}: {body[:1000]}")
        self.status = status
        self.body = body


class TestFailure(AssertionError):
    pass


def project_dir() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent.parent


def load_env() -> dict[str, str]:
    """Load environment from profile or .env file."""
    # Determine env file: LLM_PROFILE > LLM_ENV_FILE > .env
    if os.environ.get("LLM_PROFILE"):
        env_path = project_dir() / "profiles" / f"{os.environ['LLM_PROFILE']}.env"
    elif os.environ.get("LLM_ENV_FILE"):
        env_path = pathlib.Path(os.environ["LLM_ENV_FILE"])
    else:
        env_path = project_dir() / ".env"

    env: dict[str, str] = {}
    for line in env_path.read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            env[key] = value.strip().strip('"').strip("'")

    # Load secrets if present
    secrets_path = project_dir() / ".secrets.env"
    if secrets_path.exists():
        for line in secrets_path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                value = value.strip().strip('"').strip("'")
                if value:
                    env[key] = value

    return env


def request_bytes(
    url: str,
    body: dict[str, Any],
    api_key: str,
    timeout: float,
) -> tuple[int, str]:
    payload = json.dumps(body, ensure_ascii=False).encode()
    request = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode(errors="replace")
    except urllib.error.URLError as exc:
        raise HTTPFailure(0, str(exc)) from exc


def request_json(
    url: str,
    body: dict[str, Any],
    api_key: str,
    timeout: float = 180,
) -> dict[str, Any]:
    status, text = request_bytes(url, body, api_key, timeout)
    if status != 200:
        raise HTTPFailure(status, text)
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise TestFailure(f"response is not JSON: {text[:1000]}") from exc


def token_count(
    base_url: str,
    api_key: str,
    model: str,
    text: str,
) -> int:
    result = request_json(
        f"{base_url}/tokenize",
        {"model": model, "prompt": text},
        api_key,
        timeout=60,
    )
    return int(result["count"])


def build_needle_prompt(
    case: dict[str, Any],
    base_url: str,
    api_key: str,
    model: str,
) -> str:
    config = case["needle_context"]
    target = int(config["target_input_tokens"])
    filler_unit = config["filler_unit"]
    prefix = config["prefix"]
    needle = config["needle"]
    question = config["question"]

    unit_tokens = max(1, token_count(base_url, api_key, model, filler_unit))
    remaining = max(0, target - token_count(
        base_url, api_key, model, prefix + needle + question
    ))
    unit_count = max(1, math.ceil(remaining / unit_tokens))

    for _ in range(10):
        left = unit_count // 2
        right = unit_count - left
        fill_left = "\n".join(f"{filler_unit} {index + 1}" for index in range(left))
        fill_right = "\n".join(
            f"{filler_unit} {index + left + 1}" for index in range(right)
        )
        prompt = "\n".join(
            part for part in (prefix, fill_left, needle, fill_right, question) if part
        )
        actual = token_count(base_url, api_key, model, prompt)
        difference = target - actual
        if abs(difference) <= 64:
            return prompt
        adjustment = round(difference / unit_tokens)
        if adjustment == 0:
            adjustment = 1 if difference > 0 else -1
        unit_count = max(1, unit_count + adjustment)

    return prompt


def extract_json(text: str) -> Any:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.I | re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        starts = [position for position in (text.find("{"), text.find("[")) if position >= 0]
        if not starts:
            raise TestFailure("response does not contain JSON")
        start = min(starts)
        decoder = json.JSONDecoder()
        value, _ = decoder.raw_decode(text[start:])
        return value


def get_path(value: Any, path: str) -> Any:
    current = value
    for part in path.split("."):
        match = re.fullmatch(r"([^\[]+)\[(\d+)\]", part)
        if match:
            current = current[match.group(1)]
            current = current[int(match.group(2))]
        else:
            current = current[part]
    return current


def extract_python_code(text: str) -> str:
    blocks = re.findall(
        r"```(?:python|py)?\s*(.*?)```",
        text,
        flags=re.I | re.S,
    )
    if blocks:
        return max(blocks, key=len).strip()
    stripped = text.strip()
    if re.search(r"(?m)^\s*(def |class |from |import )", stripped):
        return stripped
    raise TestFailure("response does not contain a Python code block")


def run_code_tests(code: str, settings: dict[str, Any], image: str) -> list[dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="quality-code-") as directory:
        test_file = pathlib.Path(directory) / "test_solution.py"
        test_file.write_text(
            code
            + "\n\n# --- deployment quality harness ---\n"
            + settings["harness"]
            + "\n",
            encoding="utf-8",
        )
        command = [
            "docker",
            "run",
            "--rm",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--pids-limit=64",
            "--memory=1g",
            "--tmpfs=/tmp:rw,noexec,nosuid,size=64m",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "PYTHONHASHSEED=0",
            "-v",
            f"{directory}:/work:ro",
            "--entrypoint",
            "python3",
            image,
            "/work/test_solution.py",
        ]
        try:
            completed = subprocess.run(
                command,
                text=True,
                capture_output=True,
                timeout=int(settings.get("timeout_seconds", 15)),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return [{
                "name": "sandbox execution",
                "passed": False,
                "detail": f"timed out after {exc.timeout}s",
            }]
        output = (completed.stdout + "\n" + completed.stderr).strip()
        marker = "CODE_TESTS_PASS"
        return [{
            "name": "sandbox execution",
            "passed": completed.returncode == 0 and marker in output,
            "detail": output[-2000:],
        }]


def normalize(text: str) -> str:
    return re.sub(r"\s+", "", text.strip())


def tool_calls_of(message: dict[str, Any]) -> list[dict[str, Any]]:
    calls = message.get("tool_calls") or []
    if calls:
        return calls
    function = message.get("function_call")
    if function:
        return [{"type": "function", "function": function}]
    return []


def evaluate_check(
    check: dict[str, Any],
    content: str,
    message: dict[str, Any],
) -> dict[str, Any]:
    kind = check["type"]
    try:
        if kind == "not_empty":
            passed = bool(content.strip())
            detail = f"chars={len(content)}"
        elif kind == "exact":
            passed = content.strip() == check["value"]
            detail = f"expected={check['value']!r} actual={content.strip()!r}"
        elif kind == "contains_all":
            missing = [value for value in check["values"] if value not in content]
            passed = not missing
            detail = f"missing={missing}"
        elif kind == "contains_any":
            matched = [value for value in check["values"] if value in content]
            passed = bool(matched)
            detail = f"matched={matched}"
        elif kind == "contains_none":
            found = [value for value in check["values"] if value in content]
            passed = not found
            detail = f"found={found}"
        elif kind == "regex_all":
            missing = [
                pattern for pattern in check["patterns"]
                if re.search(pattern, content, flags=re.S) is None
            ]
            passed = not missing
            detail = f"missing_patterns={missing}"
        elif kind == "regex_count":
            count = len(re.findall(check["pattern"], content, flags=re.M))
            passed = count == int(check["count"])
            detail = f"count={count}"
        elif kind == "max_chars":
            passed = len(content.strip()) <= int(check["value"])
            detail = f"chars={len(content.strip())}"
        elif kind == "min_chars":
            passed = len(content.strip()) >= int(check["value"])
            detail = f"chars={len(content.strip())}"
        elif kind == "reasoning_min_chars":
            reasoning = (
                message.get("reasoning")
                or message.get("reasoning_content")
                or ""
            )
            passed = len(reasoning.strip()) >= int(check["value"])
            detail = f"reasoning_chars={len(reasoning.strip())}"
        elif kind in {
            "json_valid",
            "json_path_equals",
            "json_path_in",
            "json_path_contains_all",
            "json_list_len",
        }:
            value = extract_json(content)
            if kind == "json_valid":
                passed = True
                detail = f"type={type(value).__name__}"
            elif kind == "json_path_equals":
                actual = get_path(value, check["path"])
                passed = actual == check["value"]
                detail = f"{check['path']}={actual!r}"
            elif kind == "json_path_in":
                actual = get_path(value, check["path"])
                passed = actual in check["values"]
                detail = f"{check['path']}={actual!r}"
            elif kind == "json_path_contains_all":
                actual = str(get_path(value, check["path"]))
                missing = [part for part in check["values"] if part not in actual]
                passed = not missing
                detail = f"{check['path']}={actual!r} missing={missing}"
            else:
                actual = get_path(value, check["path"])
                passed = len(actual) == int(check["value"])
                detail = f"{check['path']} length={len(actual)}"
        elif kind == "tool_call_name":
            calls = tool_calls_of(message)
            names = [call.get("function", {}).get("name") for call in calls]
            passed = check["value"] in names
            detail = f"names={names}"
        elif kind == "tool_argument_equals":
            calls = tool_calls_of(message)
            matched = False
            details = []
            for call in calls:
                function = call.get("function", {})
                arguments = function.get("arguments", {})
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except json.JSONDecodeError:
                        details.append({"raw": arguments})
                        continue
                actual = get_path(arguments, check["path"])
                details.append(actual)
                if actual == check["value"]:
                    matched = True
            passed = matched
            detail = f"values={details}"
        elif kind == "no_tool_call":
            calls = tool_calls_of(message)
            passed = not calls
            detail = f"tool_calls={len(calls)}"
        else:
            raise TestFailure(f"unsupported check type: {kind}")
    except (KeyError, TypeError, IndexError, TestFailure) as exc:
        passed = False
        detail = f"{type(exc).__name__}: {exc}"
    return {"type": kind, "passed": passed, "detail": detail}


def send_case(
    case: dict[str, Any],
    base_url: str,
    api_key: str,
    model: str,
    image: str,
) -> dict[str, Any]:
    started = time.monotonic()
    request = {
        "model": model,
        "messages": [],
        "max_tokens": int(case.get("max_tokens", 256)),
        "temperature": 0,
        "top_p": 0.8,
        "top_k": 20,
        "seed": int(case.get("seed", 42)),
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": False,
    }
    if case.get("system"):
        request["messages"].append({"role": "system", "content": case["system"]})
    prompt = case.get("prompt")
    if "needle_context" in case:
        prompt = build_needle_prompt(case, base_url, api_key, model)
    if not prompt:
        raise TestFailure(f"{case['id']}: missing prompt")
    request["messages"].append({"role": "user", "content": prompt})
    if "enable_thinking" in case:
        request["chat_template_kwargs"]["enable_thinking"] = bool(case["enable_thinking"])
    for key in ("tools", "tool_choice", "response_format", "presence_penalty"):
        if key in case:
            request[key] = case[key]

    expected_status = case.get("expected_http_status")
    if expected_status is not None:
        status, body = request_bytes(
            f"{base_url}/v1/chat/completions",
            request,
            api_key,
            timeout=float(case.get("timeout_seconds", 180)),
        )
        elapsed = time.monotonic() - started
        passed = status in expected_status
        checks = [{
            "type": "http_status",
            "passed": passed,
            "detail": f"expected={expected_status} actual={status}; body={body[:500]}",
        }]
        return {
            "id": case["id"],
            "category": case["category"],
            "weight": int(case.get("weight", 1)),
            "elapsed_seconds": round(elapsed, 3),
            "prompt_chars": len(prompt),
            "response_chars": len(body),
            "response_content": "",
            "tool_calls": [],
            "checks": checks,
            "passed": passed,
        }

    response = request_json(
        f"{base_url}/v1/chat/completions",
        request,
        api_key,
        timeout=float(case.get("timeout_seconds", 180)),
    )
    elapsed = time.monotonic() - started
    message = response["choices"][0]["message"]
    finish_reason = response["choices"][0].get("finish_reason")
    content = message.get("content") or ""
    usage = response.get("usage") or {}
    checks = [
        evaluate_check(check, content, message)
        for check in case.get("checks", [])
    ]
    checks.append({
        "type": "not_truncated",
        "passed": finish_reason != "length" or bool(case.get("allow_truncation")),
        "detail": f"finish_reason={finish_reason!r}",
    })
    if case.get("code_tests"):
        code = extract_python_code(content)
        checks.extend(run_code_tests(code, case["code_tests"], image))
    passed = all(check["passed"] for check in checks)
    return {
        "id": case["id"],
        "category": case["category"],
        "weight": int(case.get("weight", 1)),
        "elapsed_seconds": round(elapsed, 3),
        "prompt_chars": len(prompt),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "response_chars": len(content),
        "response_content": content,
        "reasoning_chars": len(
            message.get("reasoning")
            or message.get("reasoning_content")
            or ""
        ),
        "finish_reason": finish_reason,
        "tool_calls": tool_calls_of(message),
        "checks": checks,
        "passed": passed,
    }


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    category_total: Counter[str] = Counter()
    category_passed: Counter[str] = Counter()
    weight_total = 0
    weight_passed = 0
    for result in results:
        category = result["category"]
        weight = result["weight"]
        category_total[category] += weight
        weight_total += weight
        if result["passed"]:
            category_passed[category] += weight
            weight_passed += weight
    categories = {
        category: {
            "passed_weight": category_passed[category],
            "total_weight": total,
        }
        for category, total in sorted(category_total.items())
    }
    return {
        "passed_cases": sum(1 for result in results if result["passed"]),
        "total_cases": len(results),
        "passed_weight": weight_passed,
        "total_weight": weight_total,
        "weighted_pass_rate": round(weight_passed / weight_total, 4) if weight_total else 0,
        "categories": categories,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=pathlib.Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=project_dir() / "reports" / "quality-tests",
    )
    args = parser.parse_args()

    env = load_env()
    base_url = f"http://{env['LLM_API_HOST']}:{env['LLM_API_PORT']}"
    api_key = env["LLM_API_KEY"]
    model = env["LLM_SERVED_MODEL_NAME"]
    image = (
        env["SGLANG_IMAGE"]
        if env.get("ENGINE", "vllm") == "sglang"
        else env["VLLM_IMAGE"]
    )
    cases_document = json.loads(args.cases.read_text())
    cases = cases_document["cases"]

    started = time.monotonic()
    results: list[dict[str, Any]] = []
    for index, case in enumerate(cases, start=1):
        print(f"[{index:02d}/{len(cases):02d}] {case['id']}", flush=True)
        try:
            result = send_case(case, base_url, api_key, model, image)
        except Exception as exc:
            result = {
                "id": case["id"],
                "category": case["category"],
                "weight": int(case.get("weight", 1)),
                "passed": False,
                "checks": [{
                    "type": "runner_exception",
                    "passed": False,
                    "detail": f"{type(exc).__name__}: {exc}",
                }],
                "response_content": "",
                "tool_calls": [],
            }
        results.append(result)
        print(
            f"  {'PASS' if result['passed'] else 'FAIL'} "
            f"{result.get('elapsed_seconds', 0):.3f}s "
            f"{result.get('completion_tokens', '-')} output tokens",
            flush=True,
        )

    duration = time.monotonic() - started
    summary = summarize(results)
    completed_at = dt.datetime.now().astimezone()
    report = {
        "label": args.label,
        "completed_at": completed_at.isoformat(),
        "model": model,
        "kv_cache_dtype": env.get("KV_CACHE_DTYPE"),
        "deployment_config": {
            "gpu_ids": env.get("GPU_IDS"),
            "tensor_parallel_size": int(env["TP_SIZE"]),
            "gpu_memory_utilization": float(env["GPU_MEMORY_UTILIZATION"]),
            "max_model_len": int(env["MAX_MODEL_LEN"]),
            "max_num_seqs": int(env["MAX_NUM_SEQS"]),
            "max_num_batched_tokens": int(env["MAX_NUM_BATCHED_TOKENS"]),
        },
        "base_url": base_url,
        "cases_file": str(args.cases),
        "cases_version": cases_document.get("version"),
        "cases_description": cases_document.get("description"),
        "duration_seconds": round(duration, 3),
        "summary": summary,
        "results": results,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / (
        completed_at.strftime("%Y-%m-%d-%H%M%S") + f"-{args.label}.json"
    )
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    print(
        f"quality summary: {summary['passed_cases']}/{summary['total_cases']} cases, "
        f"weighted {summary['weighted_pass_rate']:.1%}"
    )
    print(f"report: {output_path}")
    return 0 if summary["passed_cases"] == summary["total_cases"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
