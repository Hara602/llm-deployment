#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

if [[ -e .env ]]; then
  echo ".env already exists; refusing to overwrite it." >&2
  exit 1
fi

umask 077
api_key="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
sed "s|^LLM_API_KEY=.*|LLM_API_KEY=$api_key|" .env.example > .env
chmod 600 .env

echo "Created .env with a generated API key (value intentionally hidden)."
