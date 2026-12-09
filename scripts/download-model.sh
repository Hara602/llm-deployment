#!/usr/bin/env bash
set -Eeuo pipefail

# shellcheck source=common.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

MODEL_SOURCE="${MODEL_SOURCE:-huggingface}"
case "$MODEL_SOURCE" in
  huggingface|hf)
    MODEL_SOURCE="huggingface"
    ;;
  modelscope|ms)
    MODEL_SOURCE="modelscope"
    ;;
  *)
    echo "Unsupported MODEL_SOURCE: $MODEL_SOURCE (use huggingface or modelscope)." >&2
    exit 2
    ;;
esac

mkdir -p "$MODEL_DIR"

if ! container_docker image inspect "$ENGINE_IMAGE" >/dev/null 2>&1; then
  echo "Image is not loaded locally: $ENGINE_IMAGE" >&2
  echo "Import it first with scripts/import-image.sh." >&2
  exit 1
fi

echo "Downloading $MODEL_ID at revision $MODEL_REVISION from $MODEL_SOURCE"
echo "Destination: $MODEL_DIR"

if [[ "$MODEL_SOURCE" == "huggingface" ]]; then
  mkdir -p "$CACHE_MOUNT/huggingface"
  container_docker run --rm \
    --network host \
    --user "$(id -u):$(id -g)" \
    -e MODEL_ID \
    -e MODEL_REVISION \
    -e MODEL_DIR="/models/$MODEL_SNAPSHOT_NAME/$MODEL_REVISION" \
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
    "$ENGINE_IMAGE" -c '
import os
from huggingface_hub import snapshot_download

token = os.environ.get("HF_TOKEN") or None
snapshot_download(
    repo_id=os.environ["MODEL_ID"],
    revision=os.environ["MODEL_REVISION"],
    token=token,
    local_dir=os.environ["MODEL_DIR"],
    max_workers=8,
)
'
else
  mkdir -p "$CACHE_MOUNT/modelscope" "$CACHE_MOUNT/pip"
  container_docker run --rm \
    --network host \
    --user "$(id -u):$(id -g)" \
    -e MODEL_ID \
    -e MODEL_REVISION \
    -e MODEL_DIR="/models/$MODEL_SNAPSHOT_NAME/$MODEL_REVISION" \
    -e "MODELSCOPE_API_TOKEN=${MODELSCOPE_API_TOKEN:-}" \
    -e MODELSCOPE_CACHE=/cache/modelscope \
    -e PIP_CACHE_DIR=/cache/pip \
    -e HOME=/cache/home \
    -e HTTP_PROXY \
    -e HTTPS_PROXY \
    -e ALL_PROXY \
    -e http_proxy \
    -e https_proxy \
    -e all_proxy \
    -v "$MODEL_MOUNT:/models" \
    -v "$CACHE_MOUNT:/cache" \
    --entrypoint python3 \
    "$ENGINE_IMAGE" -c '
import importlib
import os
import subprocess
import sys

# The engine images do not ship modelscope; install it into the mounted cache
# once so repeated downloads reuse the same package directory.
package_dir = "/cache/modelscope-pkg"
if package_dir not in sys.path:
    sys.path.insert(0, package_dir)

try:
    import modelscope  # noqa: F401
except ImportError:
    subprocess.check_call([
        sys.executable, "-m", "pip", "install",
        "--disable-pip-version-check", "--no-input",
        "--target", package_dir, "modelscope",
    ])
    importlib.invalidate_caches()

from modelscope import snapshot_download

snapshot_download(
    os.environ["MODEL_ID"],
    revision=os.environ["MODEL_REVISION"],
    cache_dir=os.environ["MODELSCOPE_CACHE"],
    local_dir=os.environ["MODEL_DIR"],
)
'
fi

MODEL_DIR="$MODEL_DIR" python3 - <<'PY'
import os
import pathlib

root = pathlib.Path(os.environ["MODEL_DIR"])
config = root / "config.json"
assert config.is_file() and config.stat().st_size > 0, f"missing {config}"
weights = list(root.rglob("*.safetensors")) + list(root.rglob("*.bin"))
assert weights, f"no model weight files in {root}"
PY

MODEL_DIR="$MODEL_DIR" MODEL_ID="$MODEL_ID" MODEL_REVISION="$MODEL_REVISION" \
MODEL_SOURCE="$MODEL_SOURCE" \
python3 - <<'PY'
import json
import os
import pathlib

root = pathlib.Path(os.environ["MODEL_DIR"])
files = [
    path for path in root.rglob("*")
    if path.is_file() and path.name != "download-complete.json"
]
metadata = {
    "source": os.environ["MODEL_SOURCE"],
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

if [[ -n "$MODEL_RAM_DIR" ]]; then
  bash "$PROJECT_DIR/scripts/model-ram.sh" sync
fi
