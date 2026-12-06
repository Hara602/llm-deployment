# SGLang 部署 Qwen4-35B-A3B 方案（2026-12-04）

目标：在现有 llm-deployment 仓库中新增 SGLang 引擎支持，按官方 cookbook 的
`hw=rtx5090 & variant=35b-a3b & quant=nvfp4 & strategy=mtp` 路线部署
`RadixArk/Qwen4-35B-A3B-NVFP4`，与现有 vLLM 实例并存、互不影响。
本文档为实施方案，尚未执行部署。
修订：2026-12-04 第二版——上下文目标由官方 recipe 的 16K 改为 **256K**（业务要求），
显存账见 2.1，风险与回退顺序见第 6 节。
修订：2026-12-04 第三版——新增魔搭（ModelScope）下载源，与 HF 权重逐字节核对一致；
下载命令与版本锁定见 3.1。
修订：2026-12-05 第四版——**已部署并验收**。用户决策改用 GPU 4,5,6,7（TP=4），
256K 大海捞针实测通过；sleep 因上游 CUDA illegal memory access 回退关闭。
最终配置、实测数据与问题处置见 `sglang-qwen4-tp4-acceptance-2026-12-05.md`（验收报告），
本文档 §4.2 的 GPU 决策与 §5.1 的单卡示意参数以验收报告为准。

参考页：https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B#hw=rtx5090&variant=35b-a3b&quant=nvfp4&strategy=mtp

## 1. 结论摘要

- 单卡 TP=1 即可运行（官方已验证 recipe），NVFP4 权重 + FP8 PLE 表，峰值显存约 28.8 GiB。
- PLE n-gram 嵌入表（约 19 GiB 权重）offload 到宿主内存，需约 25 GiB 可用 RAM；本机 503 GiB 内存满足。
- 上下文目标 **256K（262,144 tokens）**：官方 5090 recipe 只验证到 16K/32K，但 Qwen4 混合架构
  （40 层中仅 10 层全注意力，其余 30 层 GDN 状态恒定）加默认 FP4 KV，使 256K 的 KV 仅约 1.33 GiB，
  单卡余量可容纳（见 2.1）。这是超出官方验证范围的外推，必须实测，失败有回退路径（第 6 节）。
- MTP 投机解码用 checkpoint 内置 MTP head：`--speculative-algorithm NEXTN`，3 steps / top-k 1 / 4 draft tokens。
- 镜像 `lmsysorg/sglang:qwen4`（含 Qwen4 day-0 支持 PR #55182），CUDA 13.0，与本机驱动 580.126.20 兼容。
- 复用现有 Profile / 准入代理 / sleep / verify 体系，需要少量引擎适配（见第 5 节）。

## 2. 官方启动命令（RTX 5090 + NVFP4 + MTP，已验证）

来源：SGLang 仓库 `python/sglang/cli/_commands/RadixArk--Qwen4-35B-A3B-NVFP4.json`（与参考页命令面板一致）。

```bash
sglang serve \
  --model-path RadixArk/Qwen4-35B-A3B-NVFP4 \
  --trust-remote-code \
  --tp 1 \
  --qsa-indexer-dtype fp8_e4m3 \
  --linear-attn-prefill-backend flashinfer \
  --linear-attn-decode-backend flashinfer \
  --mamba-ssm-dtype bfloat16 \
  --ple-offload-embedding \
  --disable-radix-cache \
  --mem-fraction-static 0.93 \
  --max-total-tokens 16384 \
  --max-running-requests 4 \
  --chunked-prefill-size 512 \
  --cuda-graph-max-bs-decode 4 \
  --cuda-graph-backend-prefill disabled \
  --speculative-algorithm NEXTN \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4 \
  --reasoning-parser qwen4 \
  --tool-call-parser qwen4 \
  --host 0.0.0.0 \
  --port 30000
```

本项目落地时的等价替换：

| 官方参数 | 本项目取值 | 说明 |
| --- | --- | --- |
| `--model-path` | `/models/Qwen4-35B-A3B-NVFP4/<revision>` | 本地固定 revision，只读挂载 |
| `--host/--port` | `0.0.0.0:8000`（仅 Docker 内网） | 宿主端口由准入代理发布 `127.0.0.1:18003` |
| `--served-model-name` | `qwen4-35b-a3b` | 新增，官方命令未含 |
| `--api-key` | `$LLM_API_KEY` | 新增，OpenAI 接口鉴权 |
| `--context-length` | `262144` | 新增，256K 目标，供准入代理做超限拒绝 |
| `--max-total-tokens` | `262144` | 官方 `16384` → 256K KV 池，满 256K 名义并发 1.0 |
| `--max-running-requests` | `2` | 官方 `4` → 2，收紧长请求并发，省激活/状态余量 |
| `--chunked-prefill-size` | `4096` | 官方 `512` → 4096，否则 256K 预填充过慢；激活显存略增，需实测 |
| `--enable-memory-saver --enable-weights-cpu-backup` | 开启 | 新增，支撑空闲释放显存（见 5.3） |
| 环境变量 `SGLANG_ADMIN_API_KEY` | 独立 admin key | sleep/wake 控制端点鉴权 |
| 环境变量 `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=false` | 设置 | `/health` 不做生成探测，避免休眠期误唤醒 |
| 环境变量 `SGLANG_CACHE_DIR=/cache/sglang`、`HF_HUB_OFFLINE=1`、`HOME=/cache/home` | 设置 | JIT/编译缓存落挂载盘，离线加载 |

除上述 256K 相关调整外，其余参数逐字保留官方 recipe，不做"优化"改动；调优
（如 `--moe-runner-backend flashinfer_cutlass`、`--json-model-override-args '{"language_model_only": true}'`
跳过视觉塔）列为后续验证项，不进首期。

### 2.1 256K 显存账（外推依据）

模型 config（已核对 `config.json`）：40 层、`full_attention_interval=4` → 仅 **10 层全注意力**；
每层 2 个 KV head、head_dim 256；QSA indexer 按 4:1 压缩（128 维、1 head、FP8）；
其余 30 层 GDN 循环状态按请求恒定（约 31 MiB/请求，不随上下文增长）。
Qwen4 默认 KV 为 FP4（`fp4_e4m3_block16`，源码确认）。

256K（262,144 tokens）单请求的 KV 占用：

| KV 精度 | 全注意力 KV | QSA indexer | 合计 | 单卡可容 |
| --- | --- | --- | --- | --- |
| FP4（默认） | 1.25 GiB | 0.08 GiB | **约 1.33 GiB** | 是 |
| FP8 | 2.50 GiB | 0.08 GiB | 约 2.58 GiB | 紧张（备用） |
| BF16 | 5.00 GiB | 0.16 GiB | 约 5.16 GiB | 否 |

预算：`mem-fraction 0.93 × 31.84 GiB ≈ 29.6 GiB` 静态预算，GPU 侧权重（44 GiB checkpoint
减去约 19 GiB PLE，含 MTP head）约 25–26 GiB，留给 KV 池约 3.5–4.5 GiB。FP4 的 1.33 GiB 可容纳，
`--max-total-tokens 262144` 下满 256K 名义并发 1.0；准入代理将 128K+ 长请求限为同时 1 条，
与现有 27B/9B 的治理一致。短请求在池有余量时仍可并发。

注意：官方只在 5090 验证过 16K/32K，以上为架构外推；启动后必须核对 KV 池实际分配，
并跑满 256K 检索实测（第 7/8 节）。Qwen4 被 unified memory（KV offload 到宿主）明确拒绝，
没有 host KV 兜底，FP4 KV 是单卡装下 256K 的唯一手段。

## 3. 版本锁定

| 项目 | 值 | 核查日期 |
| --- | --- | --- |
| 镜像 | `lmsysorg/sglang:qwen4` | 2026-12-04 |
| linux/amd64 manifest digest | `sha256:1a2931d9cb1e2815cc08b05b9c92a83a0e319ccf9519514dc31ccb2affc8165f` | docker.io 与 daocloud 镜像一致 |
| manifest list digest | `sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd` | 同上 |
| 镜像构建 commit | `6df5d32`（含 Qwen4 PR #55182，head `b69214f`） | 镜像 label |
| 压缩体积 | 约 14.46 GiB（71 层） | crane manifest |
| 模型 | `RadixArk/Qwen4-35B-A3B-NVFP4` | 公开、无 gated |
| 模型 revision（HF） | `7d83fac3c8f038eebf69d6373e332853fb5001a7` | HF API |
| 模型 revision（魔搭） | `bccb3d957c23761ea00833b7c3912af3de71a805`（master） | ModelScope API |
| 模型体积 | 46,920,516,696 bytes ≈ 43.70 GiB（11 个 safetensors 分片） | HF tree |
| 量化 | ModelOpt NVFP4 routed experts（W4A4）+ FP8 PLE；SM12x 上 SGLang 自动选 Marlin | 模型卡 |

### 3.1 下载源与命令

两个源均可，权重内容一致（2026-12-04 核对）：魔搭 `RadixArk/Qwen4-35B-A3B-NVFP4`
共 36 个文件、46,920,517,119 bytes，11 个 safetensors 分片字节数与 HF 逐一相同，
`config.json` sha256 两边一致（`a8ef4663…`）。魔搭多出的约 423 bytes 为仓库元数据文件，
不影响权重。选哪个源，Profile 的 `MODEL_SOURCE` / `MODEL_REVISION` 就用对应值。

落盘一律到 `/data`（根分区仅剩 17 GiB，见 4.3），下载后在仓库 `models/` 下建符号链接：

```bash
# 方式一：魔搭（推荐，国内直连无需代理）
pip install --user modelscope
mkdir -p /data/chr/llm-models
modelscope download \
  --model RadixArk/Qwen4-35B-A3B-NVFP4 \
  --revision bccb3d957c23761ea00833b7c3912af3de71a805 \
  --local_dir /data/chr/llm-models/Qwen4-35B-A3B-NVFP4/bccb3d957c23761ea00833b7c3912af3de71a805

# 方式二：Hugging Face（走 hf-mirror）
pip install --user -U huggingface_hub
mkdir -p /data/chr/llm-models
HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 hf download \
  RadixArk/Qwen4-35B-A3B-NVFP4 \
  --revision 7d83fac3c8f038eebf69d6373e332853fb5001a7 \
  --local-dir /data/chr/llm-models/Qwen4-35B-A3B-NVFP4/7d83fac3c8f038eebf69d6373e332853fb5001a7

# 仓库内符号链接（<revision> 取所选源的 sha）
mkdir -p models/Qwen4-35B-A3B-NVFP4
ln -s /data/chr/llm-models/Qwen4-35B-A3B-NVFP4/<revision> \
  models/Qwen4-35B-A3B-NVFP4/<revision>
```

- 公开仓库，两边都无需 token；魔搭限流时在 `.secrets.env` 加 `MODELSCOPE_API_TOKEN`。
- 两个 CLI 均支持断点续传，中断后重跑同一命令。
- 完成校验：`config.json`、`model.safetensors.index.json`、11 个 `model-*.safetensors`，总量约 46.9 GB。
- 代码集成后也可直接用仓库脚本（复用容器内 SDK，无需宿主安装）：
  `LLM_PROFILE=qwen4-35b-a3b bash scripts/download-model.sh`（`MODEL_SOURCE=modelscope` 时
  走现有 modelscope 安装/缓存逻辑，见 5.2）。

注意：`qwen4` 是滚动 tag。导入时沿用 `import-image.sh` 的 crane digest 校验流程，
digest 不一致即拒绝；长期运行建议后续换成带日期的固定 tag。
另发现现有 `vllm/vllm-openai:qwen38` 的 daocloud 镜像 digest 已漂移
（`4a2f33a8…` ≠ 锁定的 `d392f621…`），本地已加载镜像不受影响，但重新导入会失败，需另行处理。

### 3.2 镜像下载（Docker Hub 直连 + 自有代理，推荐）

daocloud 实测仅 1.5–2.2 MB/s，弃用。`docker pull` 由 dockerd 守护进程执行，
**不读 shell 的 `HTTPS_PROXY`**；给 daemon 配代理需改 systemd 并重启 dockerd，
本机 `live-restore=false` 且有 6 个业务容器在跑，重启会全部停掉。
因此用 crane（用户态进程，直接读代理环境变量）拉 tar 后 `docker load`，不动 daemon：

```bash
# 换成自己开的代理地址
export HTTPS_PROXY=http://10.201.164.43:7897 HTTP_PROXY=http://10.201.164.43:7897
CRANE=/home/chr/llm-deployment/.tools/crane

# 1) 校验滚动 tag 仍指向锁定 digest
$CRANE digest --platform=linux/amd64 lmsysorg/sglang:qwen4
# 期望：sha256:1a2931d9cb1e2815cc08b05b9c92a83a0e319ccf9519514dc31ccb2affc8165f
# 不一致说明滚动 tag 已更新：停止导入，回到第 3 节重新锁版本

# 2) 按锁定 digest 拉取（约 14.5 GiB，落 /data，根分区放不下）
mkdir -p /data/chr/images
$CRANE pull --platform=linux/amd64 \
  lmsysorg/sglang@sha256:1a2931d9cb1e2815cc08b05b9c92a83a0e319ccf9519514dc31ccb2affc8165f \
  /data/chr/images/sglang-qwen4-linux-amd64.tar

# 3) 导入并打 tag（按 digest 拉的 tar 不带 tag，用加载出的 ID 打标）
IMAGE_ID=$(docker load -q -i /data/chr/images/sglang-qwen4-linux-amd64.tar | sed -n 's/^Loaded image ID: //p')
docker tag "$IMAGE_ID" lmsysorg/sglang:qwen4
docker images lmsysorg/sglang
```

- crane pull 无断点续传，中断后整条重跑；`docker pull` 已完成的层保留在
  `/data/docker`，重跑自动跳过（Ctrl-C 中断无损，无需清理），且与 `docker load`
  按 blob digest 去重复用。
- 备选：坚持原生 `docker pull lmsysorg/sglang:qwen4`（可断点续传），需给 dockerd
  配 systemd 代理 drop-in（`HTTP_PROXY`/`HTTPS_PROXY`/`NO_PROXY`）并
  `systemctl restart docker`——会中断 6 个运行中容器，需协调停机窗口，不推荐。
- 导入后校验：`docker inspect` 确认镜像存在、`docker run --rm lmsysorg/sglang:qwen4
  python3 -c "import sglang; print(sglang.__version__)"` 可执行。

## 4. 资源评估与决策点

### 4.1 显存 / 内存

- 单卡峰值约 28.8 GiB / 32 GiB（官方实测），`--mem-fraction-static 0.93`。
- PLE 表 pinned 宿主内存约 25 GiB；启动另需余量。本机 available 约 361 GiB，满足；
  但 swap 已用 391 GiB，启动前复查 `free -h`，避免 pin 内存失败。
- sleep 后权重撤到宿主内存（CPU backup），KV 丢弃；CUDA graph 显存默认不释放
  （需 `SGLANG_MEMORY_SAVER_CUDA_GRAPH=1` 才 pause graph，首期不开），残留约 1–2 GiB/卡，与 vLLM 行为类似。
- 256K KV（FP4）约 1.33 GiB，在静态预算余量内（见 2.1）；GDN 状态约 31 MiB/请求，
  `--max-running-requests 2` 加 MTP draft 状态合计 <0.2 GiB，不改变结论。

### 4.2 GPU 选择（需用户拍板）

现状：GPU 0/1（9B 双副本）、6/7（27B）已占满项目 4 卡边界；GPU 3 有外部 llama-server；2/4/5 空闲但属共享池。

| 选项 | 做法 | 代价 |
| --- | --- | --- |
| A（推荐） | 停掉 9B 副本 B，Qwen4 用 GPU 1 | 保持 4 卡边界；9B 吞吐减半，网关需摘除副本 B |
| B | 用 GPU 4 或 5 | 突破"项目保留 0/1/6/7"约定，需与其他用户协调 |
| C | 项目边界扩到 5 卡 | 需修改 SPEC 的 4 卡上限 |

sleep 共存不可行：9B 休眠仍占约 1.6 GiB 且唤醒预检 `MIN_FREE_MIB_PER_GPU=29000` 会互相拦截，
同卡分时需完全 stop 另一实例。

### 4.3 磁盘（硬约束）

根分区仅剩 17 GiB，放不下 43.7 GiB 权重 + 14.5 GiB 镜像 tar。Docker 根目录在 `/data/docker`（剩 2.4 TiB）。

- 权重：下载到 `/data/chr/llm-models/Qwen4-35B-A3B-NVFP4/<revision>`，
  在仓库 `models/` 下建符号链接指向它（`download-model.sh` 增加 `MODEL_ROOT` 覆盖或直接用 symlink，挂载时解析真实路径）。
- 镜像：Docker Hub 直连（自有代理）crane 拉 tar 到 `/data/chr/images` 后
  `docker load` + `docker tag`（命令见 3.2）；tar 与层数据（`/data/docker`）均在 `/data`。
  `import-image.sh` 为 sglang 增加 crane 直拉路径。
- JIT/编译缓存：`cache/` 在根分区，SGLang 首次编译可能写数 GiB；
  建议 `SGLANG_CACHE_DIR` 也指向 `/data/chr/llm-cache/sglang` 并 symlink 进 `cache/`。

## 5. 仓库集成设计

### 5.1 Profile 与 common.sh

新增 `profiles/qwen4-35b-a3b.env`（示意，GPU 以 4.2 决策为准）：

```bash
ENGINE=sglang
INSTANCE_NAME=qwen4-35b-a3b
SGLANG_IMAGE=lmsysorg/sglang:qwen4
SGLANG_IMAGE_DIGEST=sha256:1a2931d9cb1e2815cc08b05b9c92a83a0e319ccf9519514dc31ccb2affc8165f
SGLANG_IMAGE_MIRROR=docker.io
MODEL_SOURCE=modelscope
MODEL_ID=RadixArk/Qwen4-35B-A3B-NVFP4
MODEL_REVISION=bccb3d957c23761ea00833b7c3912af3de71a805
DTYPE=auto
KV_CACHE_DTYPE=auto
GPU_IDS=1
TP_SIZE=1
LLM_API_HOST=127.0.0.1
LLM_API_PORT=18003
LLM_SERVED_MODEL_NAME=qwen4-35b-a3b
LLM_CONTAINER_NAME=llm-qwen4-35b-a3b-api
ADMISSION_CONTAINER_NAME=llm-qwen4-35b-a3b-admission
DOCKER_NETWORK_NAME=llm-qwen4-35b-a3b-net
MAX_MODEL_LEN=262144
MAX_NUM_SEQS=2
MAX_NUM_BATCHED_TOKENS=4096
GPU_MEMORY_UTILIZATION=0.93
SGLANG_MAX_TOTAL_TOKENS=262144
LONG_REQUEST_THRESHOLD_TOKENS=131072
MAX_CONCURRENT_LONG_REQUESTS=1
LONG_REQUEST_QUEUE_CAPACITY=2
SLEEP_MODE_ENABLED=true
IDLE_SLEEP_SECONDS=300
MIN_FREE_MIB_PER_GPU=29000
REASONING_PARSER=qwen4
TOOL_CALL_PARSER=qwen4
SGLANG_PLE_OFFLOAD_EMBEDDING=true
SGLANG_DISABLE_RADIX_CACHE=true
SGLANG_SPECULATIVE_ALGORITHM=NEXTN
SGLANG_CUDA_GRAPH_MAX_BS_DECODE=4
SGLANG_CUDA_GRAPH_BACKEND_PREFILL=disabled
```

`common.sh`：新增 `ENGINE`（默认 `vllm`，保持 legacy 行为），按引擎选
`ENGINE_IMAGE / ENGINE_IMAGE_DIGEST / ENGINE_IMAGE_MIRROR`；新增 `SGLANG_*` 默认值
（mem-fraction、max-total-tokens、chunked-prefill、QSA/GDN backend、MTP 参数等）。
`tests/test_profiles.py` 的 REQUIRED_KEYS 按引擎拆分。

### 5.2 start.sh / download-model.sh / import-image.sh

- `start.sh` 增加 `ENGINE=sglang` 分支：入口 `sglang serve`（镜像内 CLI），
  参数按第 2 节表生成；容器仍 `--runtime=nvidia` + `NVIDIA_VISIBLE_DEVICES`、
  `--user $(id -u):$(id -g)`、`--ipc=host`、`--ulimit memlock=-1`（PLE pin 需要）、
  只读权重挂载、healthcheck 打后端 `/health`。准入代理容器不变（纯 Python，复用镜像）。
- `download-model.sh`：把 `$VLLM_IMAGE` 换成 `$ENGINE_IMAGE`；sglang 镜像自带
  `huggingface_hub`，HF 下载逻辑原样复用；`MODEL_SOURCE=modelscope` 时复用现有
  "pip 安装到 `cache/modelscope-pkg` + snapshot_download" 逻辑（sglang 镜像同样带 pip）；
  `MODEL_ROOT` 支持指向 `/data`。两个源的 revision 与命令见 3.1。
- `import-image.sh`：泛化为 `$ENGINE_IMAGE`；sglang 走"pull + digest 校验 + tag"免 tar 路径。

### 5.3 准入代理适配（admission_proxy.py）

已核对 SGLang 源码（PR head `b69214f`），差异与对策：

| 能力 | vLLM | SGLang | 对策 |
| --- | --- | --- | --- |
| 精确 tokenize | `POST /tokenize` → `{count,max_model_len}` | 同形状，支持 `messages`/`prompt`、`chat_template_kwargs` | 直接复用；但 `max_model_len` 返回 tokenizer 的 1,048,576 而非实际上下文，代理按 `MAX_MODEL_LEN` 截断（新增 setting） |
| sleep | `POST /sleep?level=1&mode=wait` | `POST /release_memory_occupation`，JSON `{"tags":["kv_cache","weights"]}` | 按 ENGINE 映射；需 `--enable-memory-saver --enable-weights-cpu-backup` |
| wake | `POST /wake_up` | `POST /resume_memory_occupation`（同 tags） | 同上；resume 幂等（只恢复已释放 tag） |
| 状态查询 | `GET /is_sleeping` | 无对应端点 | 代理启动时先调一次 resume（幂等）保证 awake，状态由代理自持 |
| 控制端点鉴权 | dev 路由无鉴权（代理拦截） | release/resume 为 admin_force：必须 `SGLANG_ADMIN_API_KEY`，普通 api-key 无效 | `.secrets.env` 新增独立 `SGLANG_ADMIN_API_KEY`；代理用 admin key 调控制端点，转发推理仍用用户 key |
| 忙时拒绝 | sleep 返回错误 | release 在仍有请求时返回 400 + "still running or queued" | 映射为现有 sleep 失败/重试逻辑 |
| 健康检查 | `/health` 轻量 | `/health` 默认生成 1 token | 设 `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=false` |

另需把 SGLang 控制/原生端点加入 `INTERNAL_ONLY_ENDPOINTS` / `BLOCKED_BATCH_ENDPOINTS`：
`/release_memory_occupation`、`/resume_memory_occupation`、`/update_weights_from_disk`、
`/flush_cache`、`/pause_generation`、`/continue_generation`、`/start_profile`、`/stop_profile`、
`/set_internal_state`、`/slow_down`、`/generate`（绕过排队）等。
`/v1/messages`、`/v1/responses` SGLang 也提供，保守长请求路径不变。
唤醒前 `nvidia-smi` 显存预检逻辑完全复用。

### 5.4 周边脚本

- `verify.sh`：流程不变；思考关闭用 `chat_template_kwargs.enable_thinking=false`
  （Qwen4 原生 tokenizer 支持，等价 `reasoning_effort="off"`）。
- `call.py`：已兼容 `reasoning_content`/`reasoning` 双字段，无需改。
- `quality-test.py`：`message.get("reasoning")` 需补 `reasoning_content` 回退；
  代码沙箱镜像变量 `VLLM_IMAGE` → `ENGINE_IMAGE`。
- `gpu-guard.py`：进程白名单 `VLLM::Worker` 扩为按引擎匹配
  `sglang::scheduler*` / `sglang::tokenizer_worker*` / `sglang::detokenizer*`。
- `benchmark.sh`：sglang 分支用 `python3 -m sglang.benchmark.serving`
  （该镜像无 `sglang.bench_serving` 模块），`--backend sglang-oai` 走代理的
  `/v1/completions`，`OPENAI_API_KEY` 注入方式不变，`--output-file` 落 JSONL。
- `power.sh` / `profile.sh` / `stop.sh` / `wait-ready.sh`：接口不变，自动适配。
- 采样默认：跟随 checkpoint `generation_config.json`（temperature=1.0、top_p=0.95、top_k=20）；
  冒烟/质量测试用 temperature=0。思考默认开启（reasoning_effort=high），
  `preserve_thinking` 默认 true，多轮需回传 `reasoning_content`。

## 6. 风险与限制

1. **256K 是超出官方验证范围的外推**（5090 只验证过 16K/32K）：启动后必须核对 KV 池实际分配，
   再跑满 256K 检索实测。OOM 时按顺序回退：`--chunked-prefill-size` 4096→2048→512 →
   关 MTP（去掉 `--speculative-*`；MTP verify 窗口在超长上下文下的显存未验证）→
   `--mem-fraction-static` 0.93→0.90 → 最后降上下文到 128K/64K，并把最终可用值写入报告。
2. 256K 预填充 TTFT 为分钟级（单卡 + 分块预填充），与现有 27B 双卡 256K 的体验不同；
   客户端必须设大超时（如 900s），准入代理 `ADMISSION_UPSTREAM_TIMEOUT_SECONDS` 与队列超时同步放宽。
3. `--disable-radix-cache`（官方 MTP recipe 要求）：无前缀缓存复用，多轮重复 prompt 全量重算，
   256K 多轮场景下代价被放大。
4. Qwen4 被 unified memory（KV offload 到宿主）明确拒绝（model overrides refuse），没有 host KV 兜底；
   不能改 BF16 KV（256K 需约 5.2 GiB，放不下），FP8（约 2.6 GiB）作为 FP4 路径出问题时的备用精度。
5. PLE offload 依赖宿主内存带宽，decode 吞吐受 PCIe/内存影响；官方 8K 输入场景有实测表可对照。
6. sleep 后 CUDA graph 显存不释放（首期不开 `SGLANG_MEMORY_SAVER_CUDA_GRAPH`），残留高于 vLLM 的 1.6 GiB 基线，唤醒预检阈值按实测校准。
7. `qwen4` 镜像 tag 滚动 + Qwen4 支持 PR 尚未合入 main：digest 锁定是复现的唯一保障；升级需重跑全部验收。
8. 根分区磁盘紧张：权重/缓存必须落 `/data`，启动前检查剩余空间。
9. MTP + memory-saver 组合官方未单独验证过 sleep/wake，需按第 8 节实测；失败则回退 `SLEEP_MODE_ENABLED=false` 常驻。
10. 现有 vLLM qwen38 镜像 mirror digest 已漂移（见第 3 节），与本次无关但重新导入会失败。

## 7. 实施步骤

```bash
# 0. 决策 GPU（4.2）与磁盘路径（4.3）；复查 free -h / df -h / nvidia-smi
# 1. 代码改动（5.1–5.4），跑 python3 -m unittest tests/test_profiles.py tests/test_admission_proxy.py
# 2. 导入镜像（digest 校验）
LLM_PROFILE=qwen4-35b-a3b bash scripts/import-image.sh
# 3. 容器内 GPU 冒烟（SM120 矩阵运算）
LLM_PROFILE=qwen4-35b-a3b bash scripts/check-gpu-container.sh
# 4. 下载权重（约 43.7 GiB，落 /data；魔搭/HF 直下命令见 3.1）
LLM_PROFILE=qwen4-35b-a3b bash scripts/download-model.sh
# 5. 启动 + 等待就绪（首次含 JIT 编译，预留 15 分钟）
LLM_PROFILE=qwen4-35b-a3b bash scripts/start.sh
LLM_PROFILE=qwen4-35b-a3b bash scripts/wait-ready.sh 900
# 6. 功能验收
LLM_PROFILE=qwen4-35b-a3b bash scripts/verify.sh
python3 scripts/call.py --profile qwen4-35b-a3b '你好'
# 6b. 256K 验证：先确认启动日志 KV 池 >= 262144 tokens，再跑近 256K 检索与超限拒绝
docker logs llm-qwen4-35b-a3b-api 2>&1 | grep -iE 'KV Cache|max_total_num_tokens'
LLM_PROFILE=qwen4-35b-a3b bash scripts/quality-test.sh context-256k tests/quality/context-256k.json
# 7. sleep/wake 实测（记录显存回落与唤醒耗时）
LLM_PROFILE=qwen4-35b-a3b bash scripts/power.sh sleep
LLM_PROFILE=qwen4-35b-a3b bash scripts/power.sh wake
LLM_PROFILE=qwen4-35b-a3b python3 scripts/test-auto-wake.py
# 8. 基准与质量
LLM_PROFILE=qwen4-35b-a3b bash scripts/benchmark.sh 1 20 512 128
LLM_PROFILE=qwen4-35b-a3b bash scripts/quality-test.sh qwen4-nvfp4-mtp
```

## 8. 验收标准

- `verify.sh` 全过：/health、模型列表、非流式、流式 [DONE]、无 key 401、准入参数一致。
- 256K 边界：启动日志 KV 池 ≥ 262,144 tokens；近 256K 检索请求成功（记录 TTFT 与端到端耗时）；
  超限请求被代理 400 拒绝。失败时按第 6 节回退顺序执行，并记录最终可用上下文。
- sleep：空闲 300s 自动释放，显存回落至残留基线（实测记录）；请求自动唤醒成功；
  显存不足时 `503 engine_wake_skipped` 且邻居释放后自愈。
- MTP 生效：`/server_info` 的 `avg_spec_accept_length` > 1；benchmark 记录 TTFT/TPOT/吞吐。
- 质量集通过率与失败集合归档到 `reports/quality-tests/`，与 27B/9B 基线对比。
- 现有 27B / 9B 实例全程不受影响（端口、容器、网络、GPU 隔离）。

## 9. 后续可选优化（不在首期）

- `--moe-runner-backend flashinfer_cutlass`（W4A4）：长 prompt TTFT 与高并发 NEXTN 收益，官方有数据。
- `--json-model-override-args '{"language_model_only": true}'`：跳过视觉塔省显存（`--language-model-only`
   flag 本身不支持 Qwen4 架构，只能走 config override），需单独验证。
- DFlash2 策略（需额外 draft 模型与镜像补丁，官方标注 qwen4 镜像尚缺 hidden-state capture 改动）。
- `SGLANG_MEMORY_SAVER_CUDA_GRAPH=1`：sleep 时连 CUDA graph 一起释放，降低残留。
- 固定日期 tag 替换滚动的 `qwen4` tag。
- 若单卡 256K 实测不通过且业务硬性要求 256K：评估 TP=2 双卡（每卡 KV 余量约翻倍，
  BF16 KV 也能容纳），代价是多占一张卡与 PCIe 通信开销，需在项目 GPU 预算内重新决策。

