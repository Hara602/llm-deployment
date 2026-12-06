# SGLang 集成代码改动 Plan（2026-12-04）

配套文档：`reports/sglang-qwen4-deployment-plan-2026-12-04.md`（部署方案，参数/显存/风险的
唯一依据）。本文档只回答"代码改什么"：逐文件、逐函数的改动规格、执行顺序与验收标准。
**当前状态：代码改动已全部完成（2026-12-04）**，45 个单测全绿（2 个 skip 为无 legacy
`.env` 的预期跳过），`bash -n`/`py_compile` 通过，老 profile 加载回归一致。
`GPU_IDS=1` 按推荐方案 A 预写，**停 9B 副本 B 与启动部署仍待用户确认**。

行号基于当前 worktree（HEAD `1aa9a85`），执行时以函数名/锚点为准。

## 0. 前置决策与已完成事项

| 事项 | 状态 |
| --- | --- |
| GPU 选择 | **待拍板**。推荐方案 A：停 9B 副本 B（`llm-qwen35-9b-b-*` 容器）→ Qwen4 用 GPU 1；备选 GPU 4/5（共享池，需协调）。profile 的 `GPU_IDS` 以此为准 |
| 模型权重 | 用户手动 `modelscope download` 进行中 → `/data/chr/llm-models/Qwen4-35B-A3B-NVFP4/bccb3d95…`；完成后核对 36 文件 / 46.9 GB / 11 分片 |
| 镜像 | 用户手动 crane 从 Docker Hub 拉取进行中（~6 MB/s）→ `/data/chr/images/sglang-qwen4-linux-amd64.tar`；完成后 `docker load`（按 tag 拉的 tar 自带 `lmsysorg/sglang:qwen4` 标签，无需再 tag） |
| `.secrets.env` | 本 worktree 不存在（主 checkout 才有）；见改动 6 |

改动原则：`ENGINE` 缺省 `vllm`，现有 3 个 vLLM profile（9b-a / 9b-b / 27b）与 legacy `.env`
行为零变化；不启动容器、不部署；总规模约 400 行。

## 1. 改动总览

| # | 文件 | 规模 | 性质 | 阻塞启动？ |
| --- | --- | --- | --- | --- |
| 1 | `profiles/qwen4-35b-a3b.env`（新增） | ~60 行 | 纯配置 | 是 |
| 2 | `scripts/common.sh` | ~25 行 | 引擎开关 + MODEL_ROOT | 是 |
| 3 | `scripts/start.sh` | ~90 行 | sglang 启动分支 | 是 |
| 4 | `scripts/admission_proxy.py` | ~150 行 | sleep/wake/截断/封锁 | 是 |
| 5 | `scripts/download-model.sh` + `import-image.sh` | ~40 行 | 变量泛化 + 代理保留 | 否（已手动完成） |
| 6 | `.secrets.env` | 1 行 | 新增 admin key | 是（sleep 开启时） |
| 7 | `tests/test_profiles.py` | ~30 行 | REQUIRED_KEYS 按引擎拆分 | 是（过测试） |
| 8 | `tests/test_admission_proxy.py` | ~120 行 | SGLang 假后端测试 | 建议同批 |
| 9 | 周边四脚本（见 §3.7） | ~30 行 | 小修 | 否，可后置 |

不动：`verify.sh`、`call.py`、`stop.sh`、`wait-ready.sh`、`power.sh`、`profile.sh`、
`gateway.sh`、`replica_gateway.py`（已核实无引擎耦合）。

## 2. 兼容性约束

1. 所有新逻辑挂 `ENGINE=sglang` 分支；`ENGINE` 未设或 `vllm` 时走原路径，逐字节等价。
2. 新增环境变量均有默认值，老 profile 不需要补任何 key（`tests/test_profiles.py`
   REQUIRED_KEYS 按引擎拆分后验证）。
3. 代理的公开接口（`/admission/health|stats|sleep|wake`、响应头 `X-Admission-*`、
   错误码语义）不变，`verify.sh` / `test-auto-wake.py` 无需感知引擎。
4. 权重/缓存路径通过 `MODEL_ROOT` 覆盖实现，**不在 `models/` 下建符号链接**
   （容器内挂载会断）。

## 3. 逐文件改动规格

### 3.1 新增 `profiles/qwen4-35b-a3b.env`

内容以部署方案 §5.1 为准，补充/修正以下 key（方案示意未列全的部分）：

```bash
ENGINE=sglang
INSTANCE_NAME=qwen4-35b-a3b
SGLANG_IMAGE=lmsysorg/sglang:qwen4
SGLANG_IMAGE_DIGEST=sha256:1a2931d9cb1e2815cc08b05b9c92a83a0e319ccf9519514dc31ccb2affc8165f
SGLANG_IMAGE_MIRROR=docker.io
MODEL_SOURCE=modelscope
MODEL_ID=RadixArk/Qwen4-35B-A3B-NVFP4
MODEL_REVISION=bccb3d957c23761ea00833b7c3912af3de71a805
MODEL_ROOT=/data/chr/llm-models
DTYPE=auto
KV_CACHE_DTYPE=auto
GPU_IDS=1                      # ← 待 §0 决策，A=1 / B=4 或 5
TP_SIZE=1
LLM_API_HOST=127.0.0.1
LLM_API_PORT=18003
LLM_SERVED_MODEL_NAME=qwen4-35b-a3b
LLM_CONTAINER_NAME=llm-qwen4-35b-a3b-api
ADMISSION_CONTAINER_NAME=llm-qwen4-35b-a3b-admission
DOCKER_NETWORK_NAME=llm-qwen4-35b-a3b-net
MAX_MODEL_LEN=262144
MAX_NUM_SEQS=2
MAX_NUM_BATCHED_TOKENS=4096    # 映射为 --chunked-prefill-size
GPU_MEMORY_UTILIZATION=0.93    # 映射为 --mem-fraction-static
SGLANG_MAX_TOTAL_TOKENS=262144
LONG_REQUEST_THRESHOLD_TOKENS=131072
MAX_CONCURRENT_LONG_REQUESTS=1
LONG_REQUEST_QUEUE_CAPACITY=2
LONG_REQUEST_QUEUE_TIMEOUT_SECONDS=900
ADMISSION_MAX_REQUEST_BYTES=16777216
ADMISSION_UPSTREAM_TIMEOUT_SECONDS=1200
ADMISSION_TOKENIZER_TIMEOUT_SECONDS=60
SLEEP_MODE_ENABLED=true
IDLE_SLEEP_SECONDS=300
SLEEP_LEVEL=1
SLEEP_CHECK_INTERVAL_SECONDS=30
SLEEP_TRANSITION_TIMEOUT_SECONDS=300
WAKE_ON_REQUEST=true
MIN_FREE_MIB_PER_GPU=29000     # 首期沿用，sleep 实测后按残留显存校准（方案 §6.6）
REASONING_PARSER=qwen4
TOOL_CALL_PARSER=qwen4
SGLANG_PLE_OFFLOAD_EMBEDDING=true
SGLANG_DISABLE_RADIX_CACHE=true
SGLANG_SPECULATIVE_ALGORITHM=NEXTN
SGLANG_SPECULATIVE_NUM_STEPS=3
SGLANG_SPECULATIVE_EAGLE_TOPK=1
SGLANG_SPECULATIVE_NUM_DRAFT_TOKENS=4
SGLANG_QSA_INDEXER_DTYPE=fp8_e4m3
SGLANG_LINEAR_ATTN_PREFILL_BACKEND=flashinfer
SGLANG_LINEAR_ATTN_DECODE_BACKEND=flashinfer
SGLANG_MAMBA_SSM_DTYPE=bfloat16
SGLANG_CUDA_GRAPH_MAX_BS_DECODE=4
SGLANG_CUDA_GRAPH_BACKEND_PREFILL=disabled
SGLANG_EXTRA_ARGS=""
```

说明：`MAX_NUM_SEQS`/`MAX_NUM_BATCHED_TOKENS`/`GPU_MEMORY_UTILIZATION` 沿用现有 key 名
（测试与运维习惯一致），由 start.sh 的 sglang 分支映射到对应 SGLang 旗标；
`ENFORCE_EAGER`/`LANGUAGE_MODEL_ONLY`/`VLLM_EXTRA_ARGS` 不适用，不写入。

### 3.2 `scripts/common.sh`

| 锚点 | 现状 | 改动 |
| --- | --- | --- |
| L61 `: "${VLLM_IMAGE:?…}"` | 硬性要求 VLLM_IMAGE | 替换为引擎开关（下方代码块） |
| L94–99 vLLM 默认值区 | `REASONING_PARSER=qwen3` 等 | 保留；sglang profile 自带 qwen4 值覆盖。新增 `SGLANG_*` 默认值块（§3.1 中各 key，默认取官方 recipe 值） |
| L126–127 `MODEL_DIR`/`MODEL_MOUNT` | 写死 `$PROJECT_DIR/models` | `: "${MODEL_ROOT:=$PROJECT_DIR/models}"`；`MODEL_DIR="$MODEL_ROOT/$MODEL_SNAPSHOT_NAME/$MODEL_REVISION"`；`MODEL_MOUNT="$MODEL_ROOT"`。容器内路径仍是 `/models/<name>/<rev>`，start.sh 的 `--model-path`/挂载不用改写法 |
| L128 `CACHE_MOUNT` | `$PROJECT_DIR/cache`（根分区） | `: "${CACHE_ROOT:=$PROJECT_DIR/cache}"`；profile 可选设 `/data/chr/llm-cache`（JIT 编译缓存数 GiB，方案 §4.3）。默认不变 |

引擎开关代码：

```bash
: "${ENGINE:=vllm}"
case "$ENGINE" in
  vllm)
    : "${VLLM_IMAGE:?VLLM_IMAGE is required}"
    ENGINE_IMAGE="$VLLM_IMAGE"
    ENGINE_IMAGE_DIGEST="${VLLM_IMAGE_DIGEST:-}"
    ENGINE_IMAGE_MIRROR="${VLLM_IMAGE_MIRROR:-docker.m.daocloud.io}"
    ;;
  sglang)
    : "${SGLANG_IMAGE:?SGLANG_IMAGE is required}"
    ENGINE_IMAGE="$SGLANG_IMAGE"
    ENGINE_IMAGE_DIGEST="${SGLANG_IMAGE_DIGEST:-}"
    ENGINE_IMAGE_MIRROR="${SGLANG_IMAGE_MIRROR:-docker.io}"
    ;;
  *) echo "Unsupported ENGINE: $ENGINE (use vllm or sglang)." >&2; exit 2 ;;
esac
export ENGINE ENGINE_IMAGE ENGINE_IMAGE_DIGEST ENGINE_IMAGE_MIRROR
```

### 3.3 `scripts/start.sh`

vLLM 路径（L63–160）整体不动，包进 `if [[ "$ENGINE" == "vllm" ]]`；新增 sglang 分支：

1. **后端容器**：复用现有 `container_docker run` 骨架（`--runtime=nvidia`、
   `--user $(id -u):$(id -g)`、`--ipc=host`、`--ulimit memlock=-1`（PLE pin 必需）、
   healthcheck 打 `http://127.0.0.1:8000/health`、只读权重挂载 `-v "$MODEL_MOUNT:/models:ro"`、
   `-v "$CACHE_MOUNT:/cache"`），差异：
   - 镜像 `$ENGINE_IMAGE`；入口 `sglang serve`（镜像内 CLI）。
   - 参数 = 部署方案 §2 表（官方 recipe 逐字 + 256K 四项调整）：

     ```
     --model-path /models/$MODEL_SNAPSHOT_NAME/$MODEL_REVISION
     --served-model-name $LLM_SERVED_MODEL_NAME  --api-key $LLM_API_KEY
     --trust-remote-code  --tp $TP_SIZE  --host 0.0.0.0  --port 8000
     --context-length $MAX_MODEL_LEN
     --max-total-tokens $SGLANG_MAX_TOTAL_TOKENS
     --max-running-requests $MAX_NUM_SEQS
     --chunked-prefill-size $MAX_NUM_BATCHED_TOKENS
     --mem-fraction-static $GPU_MEMORY_UTILIZATION
     --qsa-indexer-dtype $SGLANG_QSA_INDEXER_DTYPE
     --linear-attn-prefill-backend $SGLANG_LINEAR_ATTN_PREFILL_BACKEND
     --linear-attn-decode-backend $SGLANG_LINEAR_ATTN_DECODE_BACKEND
     --mamba-ssm-dtype $SGLANG_MAMBA_SSM_DTYPE
     --cuda-graph-max-bs-decode $SGLANG_CUDA_GRAPH_MAX_BS_DECODE
     --cuda-graph-backend-prefill $SGLANG_CUDA_GRAPH_BACKEND_PREFILL
     --reasoning-parser $REASONING_PARSER  --tool-call-parser $TOOL_CALL_PARSER
     [--ple-offload-embedding]        # SGLANG_PLE_OFFLOAD_EMBEDDING=true
     [--disable-radix-cache]          # SGLANG_DISABLE_RADIX_CACHE=true
     [--speculative-algorithm NEXTN --speculative-num-steps 3
      --speculative-eagle-topk 1 --speculative-num-draft-tokens 4]
     $SGLANG_EXTRA_ARGS               # OOM 回退入口（方案 §6.1），首期空
     ```

   - sleep 开启时追加 `--enable-memory-saver --enable-weights-cpu-backup`，并注入
     `-e SGLANG_ADMIN_API_KEY`（来自 secrets）；**不设** `VLLM_SERVER_DEV_MODE`。
     `SLEEP_MODE_ENABLED=true` 但 admin key 缺失 → 启动前报错退出（fail fast）。
   - 环境变量：`SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=false`（/health 不生成 token，
     避免休眠期误唤醒）、`SGLANG_CACHE_DIR=/cache/sglang`、`HOME=/cache/home`、
     `HF_HOME=/cache/huggingface`、`HF_HUB_OFFLINE=1`、`XDG_CACHE_HOME=/cache/xdg`、
     `TRITON_CACHE_DIR=/cache/triton`、`TORCHINDUCTOR_CACHE_DIR=/cache/torchinductor`。
   - `SGLANG_MEMORY_SAVER_CUDA_GRAPH` 首期不设（方案 §6.6）。
2. **准入代理容器**（L177–217）：镜像 `$VLLM_IMAGE` → `$ENGINE_IMAGE`（sglang 镜像含
   python3，代理脚本照挂）；env 追加三个：`ENGINE`、`MAX_MODEL_LEN`、
   `SGLANG_ADMIN_API_KEY`（仅 sleep 开启时）。其余参数逐字不动。
3. `--proxy-only` 模式逻辑不变（自动继承上述 env）。

### 3.4 `scripts/admission_proxy.py`（最大项）

| 锚点 | 改动 |
| --- | --- |
| `INTERNAL_ONLY_ENDPOINTS`（L43） | 增补 SGLang 控制/原生路由：`/generate`、`/flush_cache`、`/update_weights_from_disk`、`/update_weights_from_instance`、`/update_weights_from_distributed`、`/update_weights_from_tensor`、`/init_weights_update_group`、`/destroy_weights_update_group`、`/release_memory_occupation`、`/resume_memory_occupation`、`/pause_generation`、`/continue_generation`、`/set_internal_state`、`/slow_down`、`/get_internal_state`、`/start_profile`、`/stop_profile`（去重）。对 vLLM 是无害超集，不按引擎拆分 |
| `TokenEstimator.__init__`（L311） | 新增可选参 `max_model_len_limit: int \| None`；`estimate()` 拿到上游返回值后 `min(upstream_value, limit)`。原因：SGLang `/tokenize` 返回 tokenizer 上限 1,048,576 而非实际 256K，不截断则超限拒绝失效。limit 来自新配置（见下） |
| `EngineSleepController.__init__`（L611） | 新增 `engine: str = "vllm"`、`admin_api_key: str \| None = None` |
| `_perform_sleep`（L859） | vllm：原样 `POST /sleep?level=1&mode=wait`。sglang：`POST /release_memory_occupation`，JSON body `{"tags":["kv_cache","weights"]}`，头带 admin key。400 "still running or queued" 走现有失败退避（`SLEEP_RETRY_BACKOFF_SECONDS=300`），不改重试语义 |
| `_wake_worker`（L898） | sglang：`POST /resume_memory_occupation` 同 body/鉴权。失败仍 latch `SLEEP_STATE_FAILED`（半恢复同样不可服务） |
| `_sync_backend_state`（L939） | vllm：原样 GET `/is_sleeping`。sglang：无此端点 → 启动时调一次幂等 resume（只恢复已释放 tag，awake 时 no-op）；成功后状态置 AWAKE，失败仅告警不置 FAILED（区别于请求路径上的唤醒失败） |
| `_call_backend`（L951） | 签名扩展 `body: bytes \| None`、`auth: bool`；auth=True 时加 `Authorization: Bearer <admin_api_key>`。vllm 调用点传 None/False，行为不变 |
| `ProxyConfig`（L994） | 新增字段 `engine: str = "vllm"`、`admin_api_key: str \| None = None`、`max_model_len: int \| None = None`，在 `AdmissionHTTPServer.__init__` 接线到 controller/estimator |
| `parse_args`/`main`（L1625+） | 读 `ENGINE`（校验 vllm/sglang）、`SGLANG_ADMIN_API_KEY`、`MAX_MODEL_LEN`（可选正整数）。`engine=sglang && sleep_enabled && !admin_api_key` → `parser.error`。启动 JSON 摘要加 `engine` 字段（verify/test-auto-wake 不读该字段，无影响） |

不动：`AdmissionGate` 长请求队列、显存预检 `_memory_ok_for_wake`、`NO_WAKE_ENDPOINTS`
（SGLang `/tokenize`、`/detokenize` 同为 CPU 路径）、`/v1/messages`、`/v1/responses`
保守长请求策略、全部响应头与错误码。

### 3.5 `scripts/download-model.sh` / `scripts/import-image.sh`

用户已手动完成下载/导入，此改动只为仓库流程可复现，不阻塞。

- `download-model.sh`：L23/L55/L89 `$VLLM_IMAGE` → `$ENGINE_IMAGE`（3 处）；
  `MODEL_DIR`/`MODEL_MOUNT` 由 common.sh 的 `MODEL_ROOT` 自动生效，脚本内
  `/models/<name>/<rev>` 容器路径不变。modelscope 分支的
  "pip 装到 `/cache/modelscope-pkg`" 逻辑对 sglang 镜像同样适用，不改。
- `import-image.sh`：
  - L10–13/L42–76 `$VLLM_IMAGE*` → `$ENGINE_IMAGE*`；mirror 默认值由 common.sh 提供
    （vllm=daocloud，sglang=docker.io）。
  - `MIRRORED_IMAGE`：mirror 为 `docker.io` 时直接用 `$ENGINE_IMAGE`（不加前缀）。
  - **代理处理**：现在无条件 `env -u HTTPS_PROXY …` 剥代理（为国内 mirror 设计）；
    改为 mirror=docker.io 时**保留**代理环境变量（Docker Hub 直连需要）。
  - digest 校验流程不变：`crane digest --platform=linux/amd64` ≠ 锁定值即拒绝。
  - 末尾 L69–76 读 `ai.vllm.build.commit` label / `VLLM_BUILD_COMMIT` env：按引擎条件化，
    sglang 分支改读镜像构建 commit label（无则输出 unknown），不报错。

### 3.6 `.secrets.env`（配置，非代码）

本 worktree 无此文件。执行时：从主 checkout 复制（含 `LLM_API_KEY`），追加一行
`SGLANG_ADMIN_API_KEY=<openssl rand -hex 32>`，`chmod 600`。common.sh 的 secrets
加载循环支持任意 key，无需改代码。**部署方案 §5.3 已注明：SGLang 控制端点是
admin_force 鉴权，普通 api-key 无效，必须独立 key。**

### 3.7 周边小改（可后置，不阻塞启动）

| 文件 | 锚点 | 改动 |
| --- | --- | --- |
| `scripts/gpu-guard.py` | L258 `"VLLM::Worker" not in process.name` | 按 `env.get("ENGINE","vllm")` 选白名单：sglang 匹配前缀 `sglang::scheduler`、`sglang::tokenizer`、`sglang::detokenizer`（TP=1 时进程名可能带 `_TP0` 后缀，用前缀匹配） |
| `scripts/quality-test.py` | L317、L479 `message.get("reasoning")` | 补 `or message.get("reasoning_content")` 回退（SGLang OpenAI 响应字段名）；L532 `env["VLLM_IMAGE"]` → 按 ENGINE 取 `SGLANG_IMAGE`/`VLLM_IMAGE` |
| `scripts/benchmark.sh` | L36 `vllm bench serve` | sglang 分支：`python3 -m sglang.benchmark.serving --backend sglang-oai`（该镜像无 `sglang.bench_serving` 模块，已核对），`--host/--port/--model/--tokenizer/--num-prompts/--random-*` 参数名对齐，结果落 `/cache/benchmarks`；`OPENAI_API_KEY` 注入方式不变 |
| `scripts/check-gpu-container.sh` | L11 `$VLLM_IMAGE` | → `$ENGINE_IMAGE`（1 行） |

### 3.8 测试改动

- `tests/test_profiles.py`：
  - REQUIRED_KEYS 拆为公共集 + 引擎集：`VLLM_IMAGE` 移出公共集；profile 含
    `ENGINE=sglang` 时要求 `SGLANG_IMAGE/SGLANG_IMAGE_DIGEST/SGLANG_MAX_TOTAL_TOKENS`，
    否则要求 `VLLM_IMAGE`（缺省 vllm，老 profile 不用改）。
  - 新增 `test_sglang_profile`：断言端口 18003、`MODEL_SOURCE=modelscope`、
    `MODEL_ROOT=/data/chr/llm-models`、`MAX_MODEL_LEN=262144`、
    `MAX_CONCURRENT_LONG_REQUESTS=1`、镜像 digest 锁定值。
  - 既有 distinct-instance / 副本 GPU 不相交测试自动覆盖新 profile，无需改。
- `tests/test_admission_proxy.py`：新增 `SGLangSleepModeProxyTest`（复用现有
  假后端骨架，L45–66 的路由改为 SGLang 版）：
  1. `/release_memory_occupation`/`/resume_memory_occupation` 收到正确 JSON body
     与 `Authorization: Bearer <admin>`；无 key/错 key 时假后端回 401 → 代理按失败处理。
  2. 自动 sleep → 请求触发 wake 全链路（对照 `test_auto_sleep_then_wake_on_request`）。
  3. 启动幂等 resume：假后端初始 asleep，代理 start 后状态 AWAKE。
  4. 忙时 release 400 → sleep 失败退避，状态回 AWAKE。
  5. `/tokenize` 返回 `max_model_len=1048576` 时按配置 262144 截断：
     270K prompt 被 400 拒绝（`context_length_exceeded`）。
  6. `/generate`、`/flush_cache` 等被 501/403 拦截（对照现有 internal-endpoint 测试）。
  7. 缺 admin key + sleep 开启 → 启动报错。

## 4. 执行顺序

1. 用户拍板 GPU（§0）→ 写入 profile。
2. 改动 1→2→3（profile/common/start，可先 `bash -n` 语法检查）。
3. 改动 4（代理）+ 8（代理测试）同批。
4. 改动 7（profile 测试）→ 跑 §5 静态验收。
5. 改动 6（secrets）。
6. 改动 5、9（周边，可与部署验收并行）。
7. 部署验收（启动容器、256K 实测、sleep/wake 实测）**另行授权**，按部署方案 §7–8。

## 5. 验收标准（本批代码改动）

```bash
python3 -m unittest tests/test_profiles.py tests/test_admission_proxy.py -v
bash -n scripts/common.sh scripts/start.sh scripts/download-model.sh \
        scripts/import-image.sh scripts/benchmark.sh
# 回归：老 profile 加载结果与改动前一致
LLM_PROFILE=qwen3.8-27b bash -c 'source scripts/common.sh >/dev/null; \
  echo "$ENGINE $ENGINE_IMAGE $MODEL_DIR"'   # 期望 vllm vllm/vllm-openai:qwen38 <repo>/models/…
LLM_PROFILE=qwen4-35b-a3b bash -c 'source scripts/common.sh >/dev/null; \
  echo "$ENGINE $ENGINE_IMAGE $MODEL_DIR"'   # 期望 sglang lmsysorg/sglang:qwen4 /data/chr/llm-models/…
```

- 全部测试绿（含既有 vLLM 用例零回归）。
- 本机无 shellcheck，用 `bash -n` 代替；不新增格式化工具。
- 不启动容器、不触碰运行中的 6 个业务容器与 3 个 vLLM 实例。

## 6. 明确不做（本期）

- 不部署、不启动、不动 GPU 上现有进程（停 9B 副本 B 属部署步骤，需单独确认）。
- 不做调优项（`--moe-runner-backend flashinfer_cutlass`、跳过视觉塔等，方案 §2 已列后续）。
- 不开 `SGLANG_MEMORY_SAVER_CUDA_GRAPH`（sleep 残留显存实测后再议）。
- 不处理 vllm qwen38 镜像 digest 漂移（无关问题，方案 §3 已记录）。
- 不 git commit（除非用户要求）。
