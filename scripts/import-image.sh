#!/usr/bin/env bash
set -Eeuo pipefail

# shellcheck source=common.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

CRANE="$PROJECT_DIR/.tools/crane"
CRANE_VERSION="v0.22.1"
# Derive archive name from image name to support multiple vLLM images
IMAGE_ARCHIVE_NAME="$(echo "$VLLM_IMAGE" | tr '/:' '-')"
ARCHIVE="$PROJECT_DIR/cache/${IMAGE_ARCHIVE_NAME}-linux-amd64.tar"
IMAGE_MIRROR="${VLLM_IMAGE_MIRROR:-docker.m.daocloud.io}"
MIRRORED_IMAGE="$IMAGE_MIRROR/$VLLM_IMAGE"

install_crane() {
  local release_url checksum_url archive_url expected actual
  release_url="https://github.com/google/go-containerregistry/releases/download/$CRANE_VERSION"
  archive_url="$release_url/go-containerregistry_Linux_x86_64.tar.gz"
  checksum_url="$release_url/checksums.txt"

  mkdir -p "$PROJECT_DIR/.tools"
  curl -fL --retry 3 --max-time 180 \
    -o "$PROJECT_DIR/.tools/go-containerregistry_Linux_x86_64.tar.gz" "$archive_url"
  curl -fsSL --retry 3 --max-time 60 \
    -o "$PROJECT_DIR/.tools/checksums.txt" "$checksum_url"

  expected="$(awk \
    '$2=="go-containerregistry_Linux_x86_64.tar.gz" {print $1}' \
    "$PROJECT_DIR/.tools/checksums.txt")"
  actual="$(sha256sum \
    "$PROJECT_DIR/.tools/go-containerregistry_Linux_x86_64.tar.gz" | awk '{print $1}')"
  [[ -n "$expected" && "$expected" = "$actual" ]] || {
    echo "crane archive checksum verification failed." >&2
    return 1
  }

  tar -xzf "$PROJECT_DIR/.tools/go-containerregistry_Linux_x86_64.tar.gz" \
    -C "$PROJECT_DIR/.tools" crane
  chmod 0755 "$CRANE"
}

if container_docker image inspect "$VLLM_IMAGE" >/dev/null 2>&1; then
  echo "Image is already loaded: $VLLM_IMAGE"
else
  if [[ ! -x "$CRANE" ]]; then
    install_crane
  fi
  expected_digest="${VLLM_IMAGE_DIGEST:?VLLM_IMAGE_DIGEST is required}"
  mirror_digest="$(env -u HTTPS_PROXY -u HTTP_PROXY -u ALL_PROXY \
    -u https_proxy -u http_proxy -u all_proxy \
    "$CRANE" digest --platform=linux/amd64 "$MIRRORED_IMAGE")"
  if [[ "$mirror_digest" != "$expected_digest" ]]; then
    echo "Mirror manifest does not match the official digest: $mirror_digest" >&2
    exit 1
  fi

  mkdir -p "$(dirname -- "$ARCHIVE")"
  if [[ ! -s "$ARCHIVE" ]]; then
    env -u HTTPS_PROXY -u HTTP_PROXY -u ALL_PROXY \
      -u https_proxy -u http_proxy -u all_proxy \
      "$CRANE" pull --platform linux/amd64 --format legacy \
      "$MIRRORED_IMAGE" "$ARCHIVE"
  fi

  container_docker load -i "$ARCHIVE"
  container_docker tag "$MIRRORED_IMAGE" "$VLLM_IMAGE"
fi

image_commit="$(container_docker image inspect "$VLLM_IMAGE" \
  --format '{{index .Config.Labels "ai.vllm.build.commit"}}')"
vllm_version="$(container_docker image inspect "$VLLM_IMAGE" \
  --format '{{index .Config.Env}}' | tr ' ' '\n' | sed -n 's/^VLLM_BUILD_COMMIT=//p')"

echo "Loaded image: $VLLM_IMAGE"
echo "vLLM source commit: ${image_commit:-unknown}"
echo "Image platform digest: $VLLM_IMAGE_DIGEST"
