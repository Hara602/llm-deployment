#!/usr/bin/env bash
set -Eeuo pipefail

# shellcheck source=common.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

mkdir -p "$MODEL_DIR" "$CACHE_MOUNT/huggingface"

if ! container_docker image inspect "$VLLM_IMAGE" >/dev/null 2>&1; then
  echo "Image is not loaded locally: $VLLM_IMAGE" >&2
  echo "Import it first with scripts/import-image.sh." >&2
  exit 1
fi

echo "Downloading $MODEL_ID at revision $MODEL_REVISION"
echo "Destination: $MODEL_DIR"

container_docker run --rm \
  --network host \
  --user "$(id -u):$(id -g)" \
  -e MODEL_ID \
  -e MODEL_REVISION \
  -e MODEL_SNAPSHOT_NAME="$MODEL_SNAPSHOT_NAME" \
  -e HF_TOKEN \
  -e HF_HOME=/cache/huggingface \
  -e HF_ENDPOINT \
  -e HF_HUB_DISABLE_XET \
  -e HTTP_PROXY \
  -e HTTPS_PROXY \
  -e ALL_PROXY \
  -e http_proxy \
  -e https_proxy \
  -e all_proxy \
  -e NO_PROXY="huggingface.co,hf.co,hf-mirror.com,xethub.hf.co,localhost,127.0.0.1" \
  -e no_proxy="huggingface.co,hf.co,hf-mirror.com,xethub.hf.co,localhost,127.0.0.1" \
  -v "$MODEL_MOUNT:/models" \
  -v "$CACHE_MOUNT:/cache" \
  --entrypoint python3 \
  "$VLLM_IMAGE" -c '
import os
from huggingface_hub import snapshot_download

revision = os.environ["MODEL_REVISION"]
snapshot_name = os.environ["MODEL_SNAPSHOT_NAME"]
token = os.environ.get("HF_TOKEN") or None
snapshot_download(
    repo_id=os.environ["MODEL_ID"],
    revision=revision,
    token=token,
    local_dir=f"/models/{snapshot_name}/{revision}",
    max_workers=8,
)
'

test -s "$MODEL_DIR/config.json"
test -s "$MODEL_DIR/model.safetensors.index.json"

MODEL_DIR="$MODEL_DIR" MODEL_ID="$MODEL_ID" MODEL_REVISION="$MODEL_REVISION" \
python3 - <<'PY'
import json
import os
import pathlib

root = pathlib.Path(os.environ["MODEL_DIR"])
files = [
    path for path in root.iterdir()
    if path.is_file() and path.name != "download-complete.json"
]
metadata = {
    "model_id": os.environ["MODEL_ID"],
    "revision": os.environ["MODEL_REVISION"],
    "file_count": len(files),
    "total_bytes": sum(path.stat().st_size for path in files),
}
(root / "download-complete.json").write_text(
    json.dumps(metadata, indent=2) + "\n"
)
print(json.dumps(metadata))
PY

echo "Model download completed and core files are present."
