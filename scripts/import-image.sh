#!/usr/bin/env bash
set -Eeuo pipefail

# shellcheck source=common.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

CRANE="$PROJECT_DIR/.tools/crane"
CRANE_VERSION="v0.22.1"
# Derive archive name from image name to support multiple engine images
IMAGE_ARCHIVE_NAME="$(echo "$ENGINE_IMAGE" | tr '/:' '-')"
ARCHIVE="$PROJECT_DIR/cache/${IMAGE_ARCHIVE_NAME}-linux-amd64.tar"
IMAGE_MIRROR="$ENGINE_IMAGE_MIRROR"
if [[ "$IMAGE_MIRROR" == "docker.io" ]]; then
  MIRRORED_IMAGE="$ENGINE_IMAGE"
else
  MIRRORED_IMAGE="$IMAGE_MIRROR/$ENGINE_IMAGE"
fi

# Domestic mirrors must bypass the proxy; Docker Hub direct pulls need it.
CRANE_PROXY_STRIP=(env -u HTTPS_PROXY -u HTTP_PROXY -u ALL_PROXY
  -u https_proxy -u http_proxy -u all_proxy)
if [[ "$IMAGE_MIRROR" == "docker.io" ]]; then
  CRANE_PROXY_STRIP=(env)
fi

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

if container_docker image inspect "$ENGINE_IMAGE" >/dev/null 2>&1; then
  echo "Image is already loaded: $ENGINE_IMAGE"
else
  if [[ ! -x "$CRANE" ]]; then
    install_crane
  fi
  expected_digest="${ENGINE_IMAGE_DIGEST:?ENGINE_IMAGE_DIGEST is required}"
  mirror_digest="$("${CRANE_PROXY_STRIP[@]}" \
    "$CRANE" digest --platform=linux/amd64 "$MIRRORED_IMAGE")"
  if [[ "$mirror_digest" != "$expected_digest" ]]; then
    echo "Mirror manifest does not match the official digest: $mirror_digest" >&2
    exit 1
  fi

  mkdir -p "$(dirname -- "$ARCHIVE")"
  if [[ ! -s "$ARCHIVE" ]]; then
    "${CRANE_PROXY_STRIP[@]}" \
      "$CRANE" pull --platform linux/amd64 --format legacy \
      "$MIRRORED_IMAGE" "$ARCHIVE"
  fi

  container_docker load -i "$ARCHIVE"
  container_docker tag "$MIRRORED_IMAGE" "$ENGINE_IMAGE"
fi

if [[ "$ENGINE" == "vllm" ]]; then
  image_commit="$(container_docker image inspect "$ENGINE_IMAGE" \
    --format '{{index .Config.Labels "ai.vllm.build.commit"}}')"
  echo "vLLM source commit: ${image_commit:-unknown}"
else
  image_commit="$(container_docker image inspect "$ENGINE_IMAGE" \
    --format '{{index .Config.Labels "org.opencontainers.image.revision"}}')"
  echo "$ENGINE source commit: ${image_commit:-unknown}"
fi

echo "Loaded image: $ENGINE_IMAGE"
echo "Image platform digest: $ENGINE_IMAGE_DIGEST"
