#!/usr/bin/env bash
set -Eeuo pipefail

# shellcheck source=common.sh
REQUIRE_API_KEY=1
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

base_url="http://$LLM_API_HOST:$LLM_API_PORT"
report="$PROJECT_DIR/reports/deployment-verification-${INSTANCE_NAME}-$(date +%Y-%m-%d-%H%M%S).json"

health="$(curl -fsS --max-time 10 "$base_url/health")"
models="$(curl -fsS --max-time 10 \
  -H "Authorization: Bearer $LLM_API_KEY" \
  "$base_url/v1/models")"
admission_stats="$(curl -fsS --max-time 10 \
  "$base_url/admission/stats")"

MODELS_JSON="$models" EXPECTED_MODEL="$LLM_SERVED_MODEL_NAME" python3 - <<'PY'
import json
import os

models = json.loads(os.environ["MODELS_JSON"])
expected = os.environ["EXPECTED_MODEL"]
assert any(item.get("id") == expected for item in models.get("data", [])), models
print(f"model list contains {expected}")
PY

ADMISSION_JSON="$admission_stats" \
EXPECTED_LONG_THRESHOLD="$LONG_REQUEST_THRESHOLD_TOKENS" \
EXPECTED_LONG_CONCURRENCY="$MAX_CONCURRENT_LONG_REQUESTS" \
EXPECTED_SLEEP_ENABLED="$SLEEP_MODE_ENABLED" \
python3 - <<'PY'
import json
import os

stats = json.loads(os.environ["ADMISSION_JSON"])
assert stats["long_request_threshold_tokens"] == int(os.environ["EXPECTED_LONG_THRESHOLD"]), stats
assert stats["max_concurrent_long_requests"] == int(os.environ["EXPECTED_LONG_CONCURRENCY"]), stats
expected_sleep = os.environ["EXPECTED_SLEEP_ENABLED"].strip().lower() == "true"
assert stats["sleep"]["enabled"] == expected_sleep, stats
if expected_sleep:
    assert stats["sleep"]["sleep_level"] == 1, stats
print(
    "admission limits:",
    stats["long_request_threshold_tokens"],
    stats["max_concurrent_long_requests"],
    "sleep:",
    stats["sleep"]["state"],
)
PY

chat="$(curl -fsS --max-time 120 \
  -H "Authorization: Bearer $LLM_API_KEY" \
  -H 'Content-Type: application/json' \
  "$base_url/v1/chat/completions" \
  --data "{
    \"model\": \"$LLM_SERVED_MODEL_NAME\",
    \"messages\": [{\"role\": \"user\", \"content\": \"只回答两个字：你好。\"}],
    \"max_tokens\": 64,
    \"temperature\": 0,
    \"chat_template_kwargs\": {\"enable_thinking\": false}
  }")"

CHAT_JSON="$chat" python3 - <<'PY'
import json
import os

payload = json.loads(os.environ["CHAT_JSON"])
message = payload["choices"][0]["message"]
content = message.get("content") or ""
assert content.strip(), payload
print("chat content:", content.strip()[:200])
PY

stream_events="$(curl -fsS --max-time 120 \
  -H "Authorization: Bearer $LLM_API_KEY" \
  -H 'Content-Type: application/json' \
  "$base_url/v1/chat/completions" \
  --data "{
    \"model\": \"$LLM_SERVED_MODEL_NAME\",
    \"messages\": [{\"role\": \"user\", \"content\": \"用一句话说明你在运行。\"}],
    \"max_tokens\": 64,
    \"temperature\": 0,
    \"stream\": true,
    \"chat_template_kwargs\": {\"enable_thinking\": false}
  }")"

grep -q '^data:' <<<"$stream_events"
grep -q '\[DONE\]' <<<"$stream_events"
stream_event_count="$(grep -c '^data:' <<<"$stream_events")"

unauthorized_status="$(curl -sS -o /dev/null -w '%{http_code}' --max-time 10 \
  "$base_url/v1/models")"
test "$unauthorized_status" = "401"

HEALTH="$health" MODELS="$models" CHAT="$chat" ADMISSION="$admission_stats" \
UNAUTHORIZED_STATUS="$unauthorized_status" \
STREAM_EVENT_COUNT="$stream_event_count" \
python3 - "$report" <<'PY'
import json
import os
import pathlib
import sys

report = {
    "health": os.environ["HEALTH"],
    "models": json.loads(os.environ["MODELS"]),
    "chat": json.loads(os.environ["CHAT"]),
    "admission": json.loads(os.environ["ADMISSION"]),
    "stream_event_count": int(os.environ["STREAM_EVENT_COUNT"]),
    "unauthorized_status": int(os.environ["UNAUTHORIZED_STATUS"]),
}
path = pathlib.Path(sys.argv[1])
path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
print(path)
PY

echo "Verification passed: $report"
