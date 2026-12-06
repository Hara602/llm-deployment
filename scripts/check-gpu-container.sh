#!/usr/bin/env bash
set -Eeuo pipefail

# shellcheck source=common.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

container_docker run --rm \
  "${GPU_DOCKER_ARGS[@]}" \
  -e GPU_IDS \
  -e ENGINE \
  --entrypoint python3 \
  "$ENGINE_IMAGE" -c '
import os
import torch
import transformers

expected = len(os.environ["GPU_IDS"].split(","))
count = torch.cuda.device_count()
if os.environ.get("ENGINE", "vllm") == "sglang":
    import sglang
    print("SGLang:", sglang.__version__)
else:
    import vllm
    print("vLLM:", vllm.__version__)
print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda)
print("Transformers:", transformers.__version__)
print("visible GPUs:", count)
assert count == expected, (count, expected)

for index in range(count):
    x = torch.randn(128, 128, device=f"cuda:{index}")
    result = (x @ x).sum().item()
    print(
        index,
        torch.cuda.get_device_name(index),
        torch.cuda.get_device_capability(index),
        result,
    )
'
