#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


PROJECT_DIR = Path(__file__).resolve().parent.parent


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Send a manual test request to the local vLLM OpenAI-compatible API.",
    )
    parser.add_argument(
        "--profile",
        type=str,
        help="Profile name (e.g., qwen3.8-27b). Overrides LLM_PROFILE env var.",
    )
    parser.add_argument(
        "prompt",
        nargs="*",
        help="Question to send. If omitted, read it from stdin or an interactive prompt.",
    )
    parser.add_argument(
        "--file",
        type=Path,
        help="Attach a UTF-8 text document before sending the question.",
    )
    parser.add_argument(
        "--prompt-file",
        type=Path,
        help="Read the user question from a UTF-8 text file.",
    )
    parser.add_argument("--system", default="", help="Optional system prompt.")
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=10000,
        help="Output token budget (default: 10000).",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="Enable Qwen thinking mode. It is disabled by default.",
    )
    parser.add_argument("--stream", action="store_true", help="Print an incremental stream.")
    parser.add_argument(
        "--timeout",
        type=float,
        default=900.0,
        help="HTTP timeout in seconds. Long-context requests need a large value.",
    )
    args = parser.parse_args()

    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.temperature < 0:
        parser.error("--temperature must be non-negative")
    if not 0 < args.top_p <= 1:
        parser.error("--top-p must be in (0, 1]")
    if args.prompt_file and args.prompt:
        parser.error("use either positional prompt or --prompt-file, not both")
    return args


def read_prompt(args: argparse.Namespace) -> str:
    if args.prompt_file:
        return args.prompt_file.read_text(encoding="utf-8").strip()
    if args.prompt:
        return " ".join(args.prompt).strip()
    if not sys.stdin.isatty():
        return sys.stdin.read().strip()
    return input("请输入问题: ").strip()


def build_user_content(prompt: str, document_file: Path | None) -> str:
    if document_file is None:
        return prompt
    document = document_file.read_text(encoding="utf-8")
    return (
        "请根据以下材料完成任务。\n\n"
        "===== 材料开始 =====\n"
        f"{document}\n"
        "===== 材料结束 =====\n\n"
        f"任务：{prompt}"
    )


def build_request(
    args: argparse.Namespace,
    env: dict[str, str],
    prompt: str,
) -> dict[str, Any]:
    messages: list[dict[str, str]] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({
        "role": "user",
        "content": build_user_content(prompt, args.file),
    })
    return {
        "model": env["LLM_SERVED_MODEL_NAME"],
        "messages": messages,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": args.seed,
        "stream": args.stream,
        "chat_template_kwargs": {
            "enable_thinking": args.thinking,
        },
    }


def request_url(env: dict[str, str]) -> str:
    return (
        f"http://{env['LLM_API_HOST']}:{env['LLM_API_PORT']}"
        "/v1/chat/completions"
    )


def open_request(
    env: dict[str, str],
    request_document: dict[str, Any],
    timeout: float,
):
    data = json.dumps(request_document, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        request_url(env),
        data=data,
        headers={
            "Authorization": f"Bearer {env['LLM_API_KEY']}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    return urllib.request.urlopen(request, timeout=timeout)


def print_nonstream_response(response_data: dict[str, Any]) -> None:
    choice = response_data["choices"][0]
    message = choice.get("message") or {}
    content = message.get("content") or ""
    reasoning = message.get("reasoning") or ""

    print("\n回答:")
    print(content)
    if not content and reasoning:
        print("\n思考内容:")
        print(reasoning)

    metadata = {
        "model": response_data.get("model"),
        "id": response_data.get("id"),
        "finish_reason": choice.get("finish_reason"),
        "usage": response_data.get("usage"),
    }
    print("\n元数据:")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    if choice.get("finish_reason") == "length":
        print(
            "\n警告：回答达到 max_tokens 上限，可能被截断。",
            file=sys.stderr,
        )


def print_stream_response(response) -> None:
    printed_content = False
    printed_reasoning_header = False
    for raw_line in response:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        try:
            event = json.loads(payload)
        except json.JSONDecodeError:
            continue
        choices = event.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
        if reasoning:
            if not printed_reasoning_header:
                print("\n[思考]\n", end="", flush=True)
                printed_reasoning_header = True
            print(reasoning, end="", flush=True)
        content = delta.get("content") or ""
        if content:
            if not printed_content:
                print("\n\n[回答]\n", end="", flush=True)
                printed_content = True
            print(content, end="", flush=True)
    print()


def main() -> int:
    args = parse_args()

    # Determine env file: --profile > LLM_PROFILE > LLM_ENV_FILE > .env
    if args.profile:
        env_path = PROJECT_DIR / "profiles" / f"{args.profile}.env"
        if not env_path.exists():
            print(f"Profile not found: {env_path}", file=sys.stderr)
            return 2
    elif os.environ.get("LLM_PROFILE"):
        env_path = PROJECT_DIR / "profiles" / f"{os.environ['LLM_PROFILE']}.env"
    elif os.environ.get("LLM_ENV_FILE"):
        env_path = Path(os.environ["LLM_ENV_FILE"])
    else:
        env_path = PROJECT_DIR / ".env"

    try:
        env = load_env(env_path)
    except OSError as exc:
        print(f"读取配置失败 ({env_path}): {exc}", file=sys.stderr)
        return 2

    # Load secrets if present
    secrets_path = PROJECT_DIR / ".secrets.env"
    if secrets_path.exists():
        try:
            secrets = load_env(secrets_path)
            env.update({key: value for key, value in secrets.items() if value})
        except OSError as exc:
            print(f"读取 .secrets.env 失败: {exc}", file=sys.stderr)
            return 2

    required = {
        "LLM_API_HOST",
        "LLM_API_PORT",
        "LLM_SERVED_MODEL_NAME",
        "LLM_API_KEY",
    }
    missing = sorted(required.difference(env))
    if missing:
        print(f"配置缺少字段: {', '.join(missing)}", file=sys.stderr)
        return 2

    try:
        prompt = read_prompt(args)
    except OSError as exc:
        print(f"读取提示词失败: {exc}", file=sys.stderr)
        return 2
    if not prompt:
        print("问题不能为空。", file=sys.stderr)
        return 2
    if args.file and not args.file.is_file():
        print(f"文档文件不存在: {args.file}", file=sys.stderr)
        return 2

    request_document = build_request(args, env, prompt)
    print(
        f"调用 {env['LLM_SERVED_MODEL_NAME']}，"
        f"stream={str(args.stream).lower()}，max_tokens={args.max_tokens}",
        file=sys.stderr,
    )
    started = time.monotonic()
    try:
        with open_request(env, request_document, args.timeout) as response:
            if args.stream:
                print_stream_response(response)
            else:
                response_data = json.loads(
                    response.read().decode("utf-8", errors="replace")
                )
                print_nonstream_response(response_data)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        print(f"HTTP {exc.code}: {body}", file=sys.stderr)
        return 1
    except urllib.error.URLError as exc:
        print(f"请求失败: {exc.reason}", file=sys.stderr)
        return 1
    except (TimeoutError, json.JSONDecodeError) as exc:
        print(f"响应处理失败: {exc}", file=sys.stderr)
        return 1

    print(f"\n耗时: {time.monotonic() - started:.3f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
