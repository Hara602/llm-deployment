#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

umask 077

extract_key() {
  local file="$1"
  [[ -f "$file" ]] || return 1
  awk '/^LLM_API_KEY=/ { sub(/^LLM_API_KEY=/, ""); print; exit }' "$file"
}

api_key="$(extract_key .secrets.env || true)"
if [[ -z "$api_key" ]]; then
  api_key="$(extract_key .env || true)"
fi
if [[ -z "$api_key" ]]; then
  api_key="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
fi

if [[ -e .secrets.env ]]; then
  echo ".secrets.env already exists; kept as is."
else
  cat > .secrets.env <<EOF
# Secrets shared by all deployment profiles (gitignored, chmod 600).
# LLM_API_KEY is generated on first run; HF_TOKEN is optional.
LLM_API_KEY=$api_key
HF_TOKEN=
MODELSCOPE_API_TOKEN=
EOF
  chmod 600 .secrets.env
  echo "Created .secrets.env with an API key (value intentionally hidden)."
fi

if [[ -e .env ]]; then
  echo ".env already exists; kept as is (legacy single-instance config)."
else
  sed "s|^LLM_API_KEY=.*|LLM_API_KEY=$api_key|" .env.example > .env
  chmod 600 .env
  echo "Created .env from .env.example with the generated API key."
fi

echo ""
echo "Profiles (select with LLM_PROFILE=<name>):"
ls -1 profiles/*.env 2>/dev/null | sed 's|.*/||; s|\.env$||; s/^/  - /' || true
echo ""
echo "Example:"
echo "  LLM_PROFILE=qwen3.8-27b bash scripts/start.sh"
echo "  bash scripts/profile.sh status"
