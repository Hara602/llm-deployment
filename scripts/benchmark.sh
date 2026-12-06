#!/usr/bin/env bash
set -Eeuo pipefail

# shellcheck source=common.sh
REQUIRE_API_KEY=1
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

concurrency="${1:-1}"
num_prompts="${2:-20}"
input_len="${3:-512}"
output_len="${4:-128}"

for value in "$concurrency" "$num_prompts" "$input_len" "$output_len"; do
  if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
    echo "Concurrency, prompt count, input length and output length must be positive integers." >&2
    exit 1
  fi
done

if [[ "$(container_docker inspect --format '{{.State.Running}}' "$LLM_CONTAINER_NAME")" != "true" ]]; then
  echo "Container is not running: $LLM_CONTAINER_NAME" >&2
  exit 1
fi

mkdir -p "$CACHE_MOUNT/benchmarks"

# Docker copies this value into the exec process without placing the secret in
# the command line or benchmark result.
export OPENAI_API_KEY="$LLM_API_KEY"
tokenizer="/models/$MODEL_SNAPSHOT_NAME/$MODEL_REVISION"

echo "Benchmark: concurrency=$concurrency prompts=$num_prompts input=$input_len output=$output_len"
if [[ "$ENGINE" == "sglang" ]]; then
  container_docker exec \
    --env OPENAI_API_KEY \
    "$LLM_CONTAINER_NAME" \
    python3 -m sglang.benchmark.serving \
    --backend sglang-oai \
    --host 127.0.0.1 \
    --port 8000 \
    --model "$LLM_SERVED_MODEL_NAME" \
    --tokenizer "$tokenizer" \
    --dataset-name random-ids \
    --random-input-len "$input_len" \
    --random-output-len "$output_len" \
    --num-prompts "$num_prompts" \
    --warmup-requests 1 \
    --max-concurrency "$concurrency" \
    --request-rate inf \
    --temperature 0 \
    --output-file "/cache/benchmarks/${INSTANCE_NAME:-local-llm}-c$concurrency.jsonl"
else
  container_docker exec \
    --env OPENAI_API_KEY \
    "$LLM_CONTAINER_NAME" \
    vllm bench serve \
    --backend openai \
    --host 127.0.0.1 \
    --port 8000 \
    --endpoint /v1/completions \
    --model "$LLM_SERVED_MODEL_NAME" \
    --tokenizer "$tokenizer" \
    --dataset-name random \
    --random-input-len "$input_len" \
    --random-output-len "$output_len" \
    --num-prompts "$num_prompts" \
    --num-warmups 1 \
    --max-concurrency "$concurrency" \
    --request-rate inf \
    --temperature 0 \
    --ignore-eos \
    --percentile-metrics ttft,tpot,itl,e2el \
    --metric-percentiles 50,99 \
    --save-result \
    --result-dir /cache/benchmarks \
    --label "${INSTANCE_NAME:-local-llm}-c$concurrency"
fi
