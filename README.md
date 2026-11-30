# 本地大模型部署

本项目使用 Docker 和 vLLM 提供兼容 OpenAI API 的本地文本推理服务。当前共使用 **4 张 RTX 5090**：`Qwen3.8-27B-FP8` 运行在 GPU 6、7（TP=2），两个 `Qwen3.5-9B` 副本运行在 GPU 0、1（TP=1），9B 双副本通过统一网关对外提供单一端点。

**27B 当前状态（2026-11-27 起）：** GPU 6、7 独占，`GPU_MEMORY_UTILIZATION=0.90`，KV 池实测 **804,510 tokens**（满 256K 名义并发 3.07x），每卡唤醒占用约 28.6 GiB。262,144 token（256K）总上下文不变；40 项质量门禁最近一次全量结果为 38/40（95%，0.65 时期），扩容后已复测 256K 检索与超限拒绝（2/2）。长请求准入代理：**128K 以上 context 同时运行 2 条，额外请求最多排队 4 条**；短请求仍按 `MAX_NUM_SEQS=4` 并行。服务通过 Docker 的 `nvidia` runtime 运行，没有使用 CDI。扩容验收见 [KV 扩容报告](reports/kv-expansion-2026-11-27.md)；历史结果见 [256K 验证报告](reports/context-256k-validation-2026-11-15.md)、[质量报告](reports/quality-report-2026-11-15.md)、[长请求并发验收](reports/admission-control-2026-11-15.md) 和 [部署报告](reports/deployment-report-2026-11-15.md)。

完整设计、资源边界、优化路线和验收标准见 [SPEC.md](SPEC.md)。

## 多模型部署管理

本项目支持通过 **Profile** 机制同时管理多个模型部署。每个模型有独立的配置文件、容器、网络和端口，互不干扰。

### 快速开始

1. **初始化密钥**（只需一次）：
   ```bash
   bash scripts/init-env.sh
   ```
   生成 `.secrets.env`（权限 600）保存共享的 API key / HF token；已有 `.env` 不会被覆盖，缺失时按旧方式生成。

2. **选择 Profile 并启动**：
   ```bash
   LLM_PROFILE=qwen3.8-27b bash scripts/download-model.sh
   LLM_PROFILE=qwen3.8-27b bash scripts/start.sh

   # 旧的单实例方式仍可用：脚本在未设置 LLM_PROFILE 时读取 .env
   ```

3. **查看和管理实例**：
   ```bash
   bash scripts/profile.sh list          # Profile 一览
   bash scripts/profile.sh status        # 所有实例的容器与端口状态
   bash scripts/profile.sh start qwen3.5-9b-a
   bash scripts/profile.sh start qwen3.5-9b-b
   bash scripts/profile.sh stop qwen3.8-27b   # 仅当 27B 由 Profile 启动
   # legacy 27B 用 bash scripts/stop.sh
   ```

   不同实例使用不同端口、容器名和 Docker 网络，可以**同时常驻**；各自独立执行 sleep/wake，不会互相停掉对方。若共用 GPU，则必须先 sleep 一个再唤醒另一个。

### 可用 Profile

- `profiles/qwen3.8-27b.env` - Qwen3.8-27B-FP8（GPU 6,7，TP=2，端口 18000）
- `profiles/qwen3.5-9b-a.env` - Qwen3.5-9B 副本 A（GPU 0，TP=1，端口 18001）
- `profiles/qwen3.5-9b-b.env` - Qwen3.5-9B 副本 B（GPU 1，TP=1，端口 18002）

27B 目前仍由 legacy `.env` 启动（容器名 `llm-deployment-api` / `llm-admission-proxy`，GPU 6,7），`profiles/qwen3.8-27b.env` 是可迁移的等价配置。`profile.sh status` 会同时显示 Profile 实例和 legacy `.env` 实例；切换到 Profile 管理前需先停掉 legacy 实例，避免端口和容器冲突。

### 双 9B 副本提高吞吐

两个 9B 副本使用同一模型别名 `qwen3.5-9b`，各自拥有独立的长请求队列和 sleep 状态机。它们运行在 GPU 0、1 上，**27B 继续占用 GPU 6、7 运行，无需停止**：

```bash
# 0. 确认 GPU 0、1 空闲（27B 应只占用 GPU 6、7）
nvidia-smi

# 1. 准备同一个权威权重（第二次调用会复用已下载文件）
LLM_PROFILE=qwen3.5-9b-a bash scripts/download-model.sh
LLM_PROFILE=qwen3.5-9b-b bash scripts/download-model.sh

# 2. 启动两个副本并检查状态
bash scripts/profile.sh start qwen3.5-9b-a
bash scripts/profile.sh start qwen3.5-9b-b
bash scripts/profile.sh status
```

#### 从魔搭（ModelScope）下载

两个 9B Profile 默认 `MODEL_SOURCE=modelscope`、`MODEL_REVISION=master`，下载命令不变：

```bash
LLM_PROFILE=qwen3.5-9b-a bash scripts/download-model.sh
LLM_PROFILE=qwen3.5-9b-b bash scripts/download-model.sh
```

- 首次下载会在容器内把 `modelscope` SDK 安装到 `cache/modelscope-pkg`（已挂载缓存，不入镜像），需要 pip 和网络访问。
- 公开模型无需 token；如遇限流或私有仓库，在 `.secrets.env` 增加 `MODELSCOPE_API_TOKEN=...`。
- 验证阶段可用 `master`；长期使用应改成魔搭上的 tag/commit，并把两个 Profile 固定为同一 revision。
- 也可以手工下载到 Profile 约定的目录（`MODEL_SNAPSHOT_NAME` 取自 `MODEL_ID` 最后一段）：

  ```bash
  pip install modelscope
  modelscope download --model Qwen/Qwen3.5-9B --local_dir models/Qwen3.5-9B/master
  ```

  或使用 git-lfs：`git clone https://www.modelscope.cn/Qwen/Qwen3.5-9B.git models/Qwen3.5-9B/master`。
  手工下载后仍需保证目录内有 `config.json` 和权重文件，`download-model.sh` 的完成标记可省略。

两个端点：

- `http://127.0.0.1:18001/v1`（副本 A，GPU 0）
- `http://127.0.0.1:18002/v1`（副本 B，GPU 1）

这样合计使用 4 张卡（0、1、6、7），符合项目“最多 4 张 GPU”的边界；27B 仍在 `127.0.0.1:18000` 提供服务，三套实例的容器、网络和休眠互不影响。

当前 9B 配置（独占 GPU 0、1）：`MAX_MODEL_LEN=262144`、BF16 KV、`GPU_MEMORY_UTILIZATION=0.90`、`MAX_NUM_SEQS=8`。启动日志中 KV pool 为 A `290,807` / B `316,344` tokens；已实测 257,959 token 输入经统一网关成功返回（42.6 s），sleep/wake 正常（唤醒 0.48 s）。运行记录见 [9B 双副本报告](reports/9b-replicas-2026-11-26.md)。

#### 单一端点（内置网关）

两个副本可以直接使用上面的端口，也可以在前面加一层轻量 round-robin 网关，对外只暴露一个地址：

```bash
bash scripts/gateway.sh start    # 默认 127.0.0.1:18010
bash scripts/gateway.sh status
bash scripts/gateway.sh logs
bash scripts/gateway.sh stop
```

- 统一入口：`http://127.0.0.1:18010/v1`，模型别名仍为 `qwen3.5-9b`。
- 调度策略：优先选择在途请求最少的健康副本，同分时按轮询；一个副本返回 `503`（如唤醒被显存预检拦截）时自动换另一个副本重试。
- 流式响应按 chunk 原样转发，不缓冲完整回答；`Authorization` 等请求头原样透传。
- 状态接口：`/gateway/health`、`/gateway/stats`。
- 网关自身不占 GPU，只 join 两个副本的 Docker 网络；27B 的 `:18000` 完全不受影响。

网关镜像复用副本的 vLLM 镜像，启动前两个副本的网络必须已存在（即副本至少启动过一次）。
停止时建议先 `bash scripts/gateway.sh stop` 再停副本，避免网关占用副本网络导致网络清理被跳过。

### Profile 配置说明

每个 Profile 包含：
- **实例标识**：`INSTANCE_NAME`、容器名、网络名、端口
- **模型配置**：`MODEL_ID`、`MODEL_REVISION`、`DTYPE`、`KV_CACHE_DTYPE`
- **硬件资源**：`GPU_IDS`、`TP_SIZE`、`GPU_MEMORY_UTILIZATION`
- **vLLM 参数**：`MAX_MODEL_LEN`、`MAX_NUM_SEQS`、`LANGUAGE_MODEL_ONLY` 等
- **准入控制**：长请求阈值、并发限制、队列容量
- **Sleep 模式**：空闲休眠、唤醒预检等

### 常用命令

```bash
# 查看某个实例的 sleep 状态
LLM_PROFILE=qwen3.8-27b bash scripts/power.sh status

# 手动休眠/唤醒
LLM_PROFILE=qwen3.8-27b bash scripts/power.sh sleep
LLM_PROFILE=qwen3.8-27b bash scripts/power.sh wake

# 验证服务
LLM_PROFILE=qwen3.5-9b-a bash scripts/verify.sh

# 统一 9B 入口
bash scripts/gateway.sh status

# 调用测试
python3 scripts/call.py --profile qwen3.8-27b "你好"

# GPU 监控
python3 scripts/gpu-guard.py --profile qwen3.8-27b --json
```

### 添加新模型

1. 复制现有 Profile：`cp profiles/qwen3.8-27b.env profiles/my-model.env`
2. 修改配置：`INSTANCE_NAME`、`MODEL_ID`、`MODEL_REVISION`、`GPU_IDS`、`LLM_API_PORT`、容器名和网络名
3. 下载模型：`LLM_PROFILE=my-model bash scripts/download-model.sh`
4. 启动服务：`LLM_PROFILE=my-model bash scripts/start.sh`

`LLM_PROFILE` 名称仅允许小写字母、数字、点、下划线和连字符；配置文件必须位于 `profiles/<name>.env`。模型专属的 `LANGUAGE_MODEL_ONLY`、`REASONING_PARSER`、`TOOL_CALL_PARSER` 和 `VLLM_EXTRA_ARGS` 也在 Profile 中设置。

配置优先级：`profiles/<name>.env`（或 `.env`）先加载，`.secrets.env` 中的非空值覆盖同名变量；Profile 文件不保存密钥。

---

显卡是共用资源。服务支持 **vLLM sleep mode**：空闲 `IDLE_SLEEP_SECONDS`（默认 300 秒）后把权重撤到宿主内存，每卡显存从约 `20.5 GiB` 降到约 `1.6 GiB`，休眠约 `0.7 s`；有请求时自动唤醒，恢复约 `0.65 s`，客户端只感知一次约 `0.8 s` 的普通请求。设计与风险见 [空闲释放显卡报告](reports/idle-gpu-release-2026-11-17.md)。

针对当前双卡配置的性能检查、参数试验顺序、MTP / NUMA / 并行方案和回退标准，见 [性能优化方案](reports/performance-optimization-2026-11-15.md)。文档区分现有实测与待验证建议。

## 首期配置

以下表格为 2026-11-15 的首期部署记录（当时 27B 在 GPU 0、1）；当前 GPU 分配见“多模型部署管理”：27B 在 GPU 6、7，9B 双副本在 GPU 0、1。

| 项目 | 配置 |
| --- | --- |
| 模型 | `Qwen/Qwen3.8-27B-FP8` |
| 模型 revision | `c3a462cc3d38cf351f3b26cbd763469eeb74ef81` |
| 权重 | 官方 block-scaled FP8；模型顶层文件约 28.77 GiB / 30.89 GB |
| 推理引擎 | vLLM `0.26` 系列，Qwen3.8 官方镜像 |
| 镜像 | `vllm/vllm-openai:qwen38` |
| linux/amd64 镜像摘要 | `sha256:d392f621bb3e372ecc09f0b0cb88099afe9fa05d37a0450de45eeb8c12b6787e` |
| GPU | RTX 5090 `0,1`，TP=2、PP=1 |
| 单卡显存占用 | 唤醒约 `20.5 GiB`；休眠约 `1.6 GiB`（`GPU_MEMORY_UTILIZATION=0.65`） |
| 上下文 | 262,144 tokens，包含请求模板、历史、输入和输出 |
| 同时执行序列 | vLLM 最多 4 条；128K 以上 context 由准入代理限制为同时 1 条 |
| 空闲释放 | `IDLE_SLEEP_SECONDS=300` 后自动 sleep；每卡降至约 `1.6 GiB` |
| 切换耗时 | 休眠约 `0.7 s`，唤醒约 `0.65 s`（首次休眠 `16 s`） |
| KV cache | FP8；约 271,183 tokens，可容纳 1 条满 256K 请求 |
| API 地址 | `http://127.0.0.1:18000/v1` |
| 服务入口 | `llm-admission-proxy` 发布 `127.0.0.1:18000`；vLLM 只在 Docker 内网监听 |
| 模型别名 | `local-llm` |
| API 访问 | Bearer API key；真实值只保存在权限 `600` 的 `.env` |

官方 vLLM recipe 的 `2×RTX 5090` 路线使用 FP8 checkpoint 和 FP8 KV cache。BF16 权重约 51.7 GiB，会留下很少空间给缓存与 CUDA graphs，因此作为按需质量对照，不作为首期默认配置。

## 为什么使用 Docker

Docker 把 vLLM、PyTorch、CUDA 用户态库、Python 和 Transformers 固定在同一个镜像中，避免升级宿主依赖时破坏推理服务。镜像摘要与模型 revision 一起锁定后，可以复现相同运行环境；失败时删除并重建容器即可回到已知版本，模型权重放在宿主目录中也不随容器删除。

宿主仍负责 NVIDIA 驱动和 Docker GPU 运行时。容器不能替代驱动兼容性检查，也不能让不足的显存放得下模型。这里选择 Docker 是为了隔离与可重复性，vLLM 负责连续批处理、分页 KV cache、分块预填充和 OpenAI 兼容接口。

## 当前机器

检查时系统为 Ubuntu 22.04.5，Docker `29.3.0`，NVIDIA 驱动 `580.126.20`。8 张 RTX 5090 每张由驱动报告 `32607 MiB` 显存。镜像目标 CUDA 13.0，包含 SM120 编译目标，镜像声明的驱动范围覆盖本机驱动。

首期选择 GPU 0、1（下表为当时的 UUID 记录）：

| GPU | UUID | PCI Bus |
| --- | --- | --- |
| 0 | `GPU-f91c40dc-939b-86fd-1f12-0ea1b49fee4d` | `00000000:01:00.0` |
| 1 | `GPU-70adb66c-29ad-6f18-513c-27fb84a91d1a` | `00000000:21:00.0` |

2026-11-26 当前分配：27B 使用 GPU 6、7，9B 副本 A/B 使用 GPU 0、1；启动前仍应重新检查各卡占用。

`nvidia-smi topo -m` 对这些卡显示 `SYS`，没有 NVLink 标记。TP=2 的 NCCL 通信开销必须通过实际启动和负载测试确认。

Docker 当前有 5 个不属于本项目的运行容器。Docker 未启用 live restore，因此安装 NVIDIA runtime 后的重启由项目脚本记录并恢复这些容器。运行前应再次确认共享机器上的维护窗口。

## 目录

```text
llm-deployment/
├── README.md
├── SPEC.md
├── .env.example
├── .env                         # 权限 600；包含自动生成的 API key
├── .secrets.env                 # 权限 600；共享的 API key / HF token
├── .gitignore
├── profiles/                    # 多模型实例配置（无密钥）
│   ├── qwen3.8-27b.env
│   ├── qwen3.5-9b-a.env        # 副本 A：GPU 0，:18001
│   └── qwen3.5-9b-b.env        # 副本 B：GPU 1，:18002
├── cache/                       # 镜像 tar、Hugging Face 和编译缓存
├── models/                      # 固定 revision 的模型权重
├── reports/                     # 环境、选择、启动、质量和验收入口
├── scripts/
    ├── setup-nvidia-docker.sh
    ├── import-image.sh
    ├── init-env.sh
    ├── profile.sh
    ├── gateway.sh
    ├── download-model.sh
    ├── check-gpu-container.sh
    ├── start.sh
    ├── wait-ready.sh
    ├── verify.sh
    ├── benchmark.sh
    ├── quality-test.sh
    ├── quality-test.py
    ├── call.py
    ├── admission_proxy.py
    ├── replica_gateway.py
    ├── gpu-guard.py
    ├── power.sh
    └── stop.sh
└── tests/
    ├── quality/                 # 通用质量集、真实业务集模板和说明
    ├── test_admission_proxy.py  # 长请求准入代理测试
    ├── test_profiles.py         # Profile 加载与隔离测试
    └── test_replica_gateway.py  # 多副本网关测试
```

`.env`、`.secrets.env`、`.venv`、`.tools`、权重与下载缓存均在 `.gitignore` 中。

## 部署顺序

所有命令从项目目录执行：

```bash
cd /home/chr/llm-deployment
```

当前自动化终端可能尚未继承新加入的 `docker` 组。如果 `docker ps` 报套接字权限错误，可先执行：

```bash
sg docker -c 'docker ps'
```

或者在已有 Docker 权限的 shell 中执行后续脚本。

### 1. 安装 NVIDIA Docker runtime

本机已完成这一步：NVIDIA Container Toolkit `1.20.1` 已安装，Docker 已注册名为 `nvidia` 的 runtime，安装过程见 [Toolkit 日志](reports/nvidia-docker-setup-2026-11-15-012352.log)。下列脚本保留用于其他机器或需要重装时使用。

```bash
bash scripts/setup-nvidia-docker.sh
```

脚本需要 sudo 密码，会依次：

1. 记录重启前正在运行的容器。
2. 备份 `/etc/docker/daemon.json`。
3. 安装或升级 `nvidia-container-toolkit`。
4. 执行 `nvidia-ctk runtime configure --runtime=docker`。
5. 重启 Docker。
6. 恢复脚本执行前处于运行状态的容器。
7. 把过程写入 `reports/nvidia-docker-setup-*.log`。

完成后确认：

```bash
docker info --format '{{json .Runtimes}}'
docker ps
nvidia-ctk --version
```

`Runtimes` 中必须出现 `nvidia`。如果 Docker 重启导致容器未恢复，脚本会明确报错，不应继续启动模型。

### 2. 导入固定版本的 vLLM 镜像

```bash
bash scripts/import-image.sh
```

脚本通过 `docker.m.daocloud.io` 加速拉取，但在导入前比较镜像 manifest digest；只有摘要与锁定的官方 linux/amd64 digest 完全一致时才接受镜像。镜像 tar 用于断点式实施，导入后可以清理。

本机 Docker daemon 的旧进程曾加载失效的 registry mirror，直接 `docker pull` 返回过 `403 Forbidden`。安装 Toolkit 的重启会重新加载当前 daemon 配置；如重启后仍失败，可继续使用上述脚本的 digest 校验路径。

### 3. 验证容器 GPU

```bash
bash scripts/check-gpu-container.sh
```

输出必须显示：

- vLLM、PyTorch、CUDA 和 Transformers 版本；
- 容器内可见 GPU 数为 2；
- 两个设备均为 RTX 5090；
- compute capability 为 `(12, 0)`；
- 两张卡上的基础矩阵运算成功。

这一步只检查设备和基础算子，不能替代模型双卡加载测试。

### 4. 下载固定模型

```bash
bash scripts/download-model.sh
```

权重写入：

```text
models/Qwen3.8-27B-FP8/c3a462cc3d38cf351f3b26cbd763469eeb74ef81/
```

脚本通过固定 revision 下载，并检查 `config.json` 和 `model.safetensors.index.json`。Hugging Face token 可从 `.env` 的 `HF_TOKEN` 提供；仓库公开，检查时未要求 token。

### 5. 启动双卡服务

```bash
bash scripts/start.sh
bash scripts/wait-ready.sh 900
```

Qwen3.8 的模型配置原生声明 `max_position_embeddings=262144`，本项目已在 `.env` 中使用：

```text
MAX_MODEL_LEN=262144
MAX_NUM_SEQS=4
MAX_NUM_BATCHED_TOKENS=8192
KV_CACHE_DTYPE=fp8
GPU_MEMORY_UTILIZATION=0.90
```

这个上限包含聊天模板、输入历史和输出；应用应保证 `模板 + 输入 + max_tokens <= 262144`。当前 0.90 配置的 KV 池约 804,510 tokens，名义可容 3 条满 256K 请求；准入代理将长请求同时执行数限制为 2。模型无需额外配置 YaRN。

`start.sh` 会创建两个容器：`llm-deployment-api` 通过 `--runtime=nvidia` 和 `NVIDIA_VISIBLE_DEVICES=0,1` 只看到 GPU 0、1；`llm-admission-proxy` 负责 token 估算、短请求直通和长请求限流。vLLM 不再发布宿主端口，只通过专用 Docker 网络供代理访问。首次启动需要加载约 28.77 GiB 的模型文件、编译内核和建立内存池，健康检查等待上限默认 15 分钟。容器日志：

```bash
docker logs --tail 100 -f llm-admission-proxy
docker logs --tail 200 -f llm-deployment-api
```

准入代理只把 `127.0.0.1:18000` 发布到宿主。vLLM 在 `llm-deployment-net` 内网监听 `llm-deployment-api:8000`。

### 6. 验收

```bash
bash scripts/verify.sh
```

脚本检查 `/health`、准入参数、模型列表、非流式对话、流式结束标记和无 API key 时的 `401`，并把响应写入 `reports/deployment-verification-*.json`。它只做功能冒烟；上下文边界、并发和 30 分钟稳定性按 [SPEC 第 9 节](SPEC.md#9-验收标准)继续执行。

### 7. 上线前质量测试

```bash
bash scripts/quality-test.sh fp8kv
```

`tests/quality/core.json` 包含 40 项通用业务质量检查。脚本会自动校验格式、JSON 字段、关键事实、负向约束、隐私、工具调用和精确输出；Python 答案在无网络、只读、限内存的独立容器中执行单元测试。封闭式任务由断言自动评分，开放答案保留在 JSON 报告供人工复核。核心集当前包含 16K、30K 和超过 256K 的边界案例。

近 256K 检索和超限拒绝可以单独复测：

```bash
sg docker -c 'bash scripts/quality-test.sh context-256k tests/quality/context-256k.json'
```

真实业务接入前，应按 [质量测试说明](tests/quality/README.md)新建脱敏的 `business-pilot.json`：

```bash
sg docker -c 'bash scripts/quality-test.sh business-pilot tests/quality/business-pilot.json'
```

手动调用使用 Python 脚本。它直接读取 `.env` 中的地址和 API key，不需要把密钥写到命令行。默认输出预算是 `10,000` tokens：

```bash
python3 scripts/call.py '用三句话解释连续批处理。'
```

常用参数：

```bash
# 指定系统提示和输出预算
python3 scripts/call.py \
  --system '你是一个准确、简洁的中文助手。' \
  --max-tokens 256 \
  '提取这段文本中的订单号和金额。'

# 流式输出
python3 scripts/call.py --stream '介绍当前模型的显存组成。'

# 开启思考模式
python3 scripts/call.py --thinking --max-tokens 1024 \
  '计算 1280 元优惠 15% 再加 30 元运费后的应付金额。'

# 文档加问题，适合长上下文测试
python3 scripts/call.py --file /path/to/document.txt \
  --max-tokens 512 --timeout 900 \
  '请根据材料说明最终审批编号。'
```

也可以从标准输入读取问题：

```bash
printf '%s\n' '只回复：调用成功' | python3 scripts/call.py --max-tokens 16
```

脚本会在回答后显示 `finish_reason` 和 prompt/completion token 用量。普通调用默认保留 `10,000` 个输出 tokens；近 256K 请求必须使用 `--timeout 900`，并显式缩小 `--max-tokens`，确保模板、输入和输出预算的总和不超过 262,144。

Qwen3.8 默认开启思考。短回答验收时使用 `chat_template_kwargs.enable_thinking=false`；推理质量测试可单独开启。官方非思考模式建议参数为 `temperature=0.7`、`top_p=0.8`、`top_k=20`、`presence_penalty=1.5`。

## 长请求并发限制

正式入口由纯 Python 的 `llm-admission-proxy` 提供。代理对 `/v1/chat/completions` 和 `/v1/completions` 调用 vLLM `/tokenize`，使用“聊天模板后的输入 token + `max_tokens × n`”估算 context：

```text
LONG_REQUEST_THRESHOLD_TOKENS=131072
MAX_CONCURRENT_LONG_REQUESTS=2
LONG_REQUEST_QUEUE_CAPACITY=4
LONG_REQUEST_QUEUE_TIMEOUT_SECONDS=900
```

低于 131,072 token 的请求直接通过，仍由 vLLM 按 `MAX_NUM_SEQS=4` 调度。达到阈值的请求同时运行 2 条，后续请求进入先进先出队列（容量 4）；队列已满返回 HTTP `429 long_request_queue_full`，等待超过 900 秒返回 `429 long_request_wait_timeout`。未声明输出预算的请求按长请求保守处理。

`/v1/messages` 和 `/v1/responses` 保守地全部按单路长请求处理。可能绕过单请求队列的内部批量或特殊生成端点返回 HTTP `501`；项目支持的业务入口为 `/v1/chat/completions` 和 `/v1/completions`。

查看实时状态：

```bash
curl -fsS http://127.0.0.1:18000/admission/stats | jq .
```

修改 `.env` 中的阈值、队列或超时后，只需重建准入代理，不重启 vLLM：

```bash
sg docker -c 'bash scripts/start.sh --proxy-only'
```

运行代理测试：

```bash
python3 -m unittest -v tests/test_admission_proxy.py
```

调整到 128K 后，边界实测为：`120,017` context 请求标为 short，`132,017` context 请求标为 long；两个 `35,026` context 请求可以同时执行，均返回 200，观察到的短请求并发数为 2。详细结果见 [长请求并发验收](reports/admission-control-2026-11-15.md)。

## 空闲释放显卡

本项目使用的 GPU 都是共用设备。每个实例默认在空闲后把显存还给调度方，有请求时自动唤醒，不终止进程：

```text
SLEEP_MODE_ENABLED=true
IDLE_SLEEP_SECONDS=300
SLEEP_LEVEL=1
SLEEP_CHECK_INTERVAL_SECONDS=30
SLEEP_TRANSITION_TIMEOUT_SECONDS=300
WAKE_ON_REQUEST=true
MIN_FREE_MIB_PER_GPU=20000
```

准入代理在连续 `IDLE_SLEEP_SECONDS` 没有推理请求且有零在途请求时调用 vLLM `/sleep?level=1`。level 1 把权重备份到宿主内存并丢弃 KV cache；唤醒时拷回权重并重建 KV，因此不需要重新读盘、重新编译或重新捕获 CUDA graph。

手动控制：

```bash
bash scripts/power.sh status    # 含状态、空闲秒数、累计切换次数与最近耗时
bash scripts/power.sh sleep     # 立即释放显存；有在途请求时返回 409
bash scripts/power.sh wake      # 立即唤醒并等待就绪
```

实测：**休眠约 `0.66–0.70 s`，唤醒约 `0.61–0.66 s`**，每卡显存 `20,557 MiB → 1,657 MiB`（释放约 `18.9 GiB/卡`，每卡可分配空闲 `11,553 MiB → 30,950 MiB`）。首次休眠需要把 29 GiB 权重 pin 到宿主内存，约 `16 s`。休眠状态下发出普通请求，客户端只感知一次约 `0.8 s` 的调用。

休眠期间不会触发唤醒的请求：`GET` 类端点（如 `/v1/models`）和 `/tokenize`、`/detokenize`、`/tokenizer_info`。`WAKE_ON_REQUEST=false` 时推理请求直接返回 `503 engine_asleep`，需要显式 `power.sh wake`。

三项需要知道的限制：

- 每卡仍保留约 `1.6 GiB`（CUDA 上下文和 NCCL 缓冲），sleep 无法归还。
- 唤醒要在基线上重新映射约 `18.9 GiB/卡`；若休眠期间这部分显存被其他任务占走，唤醒会中途 OOM 并把引擎卡在不可恢复状态（只能重启容器）。因此代理在唤醒前用 `nvidia-smi` 预检：空闲显存低于 `MIN_FREE_MIB_PER_GPU`（默认 `20000`）就不唤醒，保持干净休眠并返回 `503 engine_wake_skipped`，等邻居释放后自动恢复。
- KV cache 与前缀缓存随休眠失效，唤醒后首个长请求需要重新预填充。

sleep mode 依赖 vLLM 的 dev 路由（`/sleep`、`/wake_up`），`start.sh` 会注入 `VLLM_SERVER_DEV_MODE=1`。这些路由不校验 API key，因此 vLLM 不发布任何宿主端口，准入代理用 `INTERNAL_ONLY_ENDPOINTS` 拒绝表拦截全部 dev 端点（含编码和路径穿越变形）。完整设计、实测表和安全边界见 [空闲释放显卡报告](reports/idle-gpu-release-2026-11-17.md)。

## 运行与停止

停止并移除本项目容器，同时保留权重和缓存：

```bash
bash scripts/stop.sh
```

重新启动新的容器：

```bash
bash scripts/start.sh
bash scripts/wait-ready.sh
```

仅更新准入代理配置：

```bash
bash scripts/start.sh --proxy-only
```

释放或恢复显卡（不重建容器）：

```bash
bash scripts/power.sh sleep
bash scripts/power.sh wake
```

查看资源：

```bash
nvidia-smi
docker stats llm-deployment-api llm-admission-proxy
docker logs --tail 200 llm-admission-proxy
docker logs --tail 200 llm-deployment-api
```

CPU 亲和区、NUMA 邻居和 GPU UUID 记录见 [模型与镜像选择报告](reports/model-and-image-selection-2026-11-15.md)。

## Docker、NVIDIA runtime 和 CDI

Docker 需要一项机制把 GPU 设备节点和匹配的宿主驱动库注入容器。NVIDIA Container Toolkit 可以注册 `nvidia` runtime，也可以生成 CDI（Container Device Interface）规范。CDI 用 `nvidia.com/gpu=...` 表达设备；runtime 方式则通过 `NVIDIA_VISIBLE_DEVICES` 选择设备。

本项目最初在 GPU 验证阶段使用过 CDI，因为当前 Docker `29.3.0` 在 `sg docker` 调用路径中对 `--gpus device=0,1` 曾报 `cannot set both Count and DeviceIDs`。最终启动脚本已改为 `--runtime=nvidia` 加 `NVIDIA_VISIBLE_DEVICES=0,1`，所以现在不依赖 CDI。这样既明确限制为两张卡，也避开了该 Docker 参数解析问题。

安装或修改 Toolkit 后需要重启 Docker，让 daemon 重新读取 runtime 注册配置；这就是此前必须完成一次 Docker 重启的原因。容器内已验证恰好可见 2 张 RTX 5090，compute capability 为 `(12, 0)`，矩阵运算成功。Docker 仍是当前部署方式：它固定 CUDA、PyTorch、vLLM 和 Python 依赖，模型放在宿主目录并只读挂载。

## 后续推理速度优化

先测量再优化。需要记录并发 1、2、4 下的首 token 延迟 TTFT、每 token 延迟、单请求输出速度、服务总输出吞吐、显存峰值和缓存命中率。一次只改变一组参数，并保持输入/输出 token 长度、采样参数和预热状态一致。

2026-11-15 的本机初始基线使用 `/v1/completions`、随机 512 输入 token、固定生成 128 token、温度 0、每个并发档 8 个请求和 1 个预热请求。下表来自调整显存占用前的 `GPU_MEMORY_UTILIZATION=0.90`：

| 并发 | 成功/失败 | 输出吞吐 tok/s | 平均 TTFT ms | P50 TPOT ms | 平均端到端 ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 / 0 | 68.5 | 106.3 | 13.63 | 1868.5 |
| 2 | 8 / 0 | 122.4 | 158.1 | 15.18 | 2087.6 |
| 4 | 8 / 0 | 221.9 | 316.3 | 15.13 | 2302.4 |

这组小样本说明：并发 4 的总输出吞吐约为并发 1 的 3.2 倍，但平均 TTFT 也约增至 3 倍。低延迟交互优先控制并发 1–2；吞吐型批处理才使用并发 4。原始 JSON 位于 [reports/benchmarks](reports/benchmarks)。复测命令为：

```bash
sg docker -c 'bash scripts/benchmark.sh 1 20 512 128'
sg docker -c 'bash scripts/benchmark.sh 2 40 512 128'
sg docker -c 'bash scripts/benchmark.sh 4 80 512 128'
```

启用 256K 上下文后，`GPU_MEMORY_UTILIZATION=0.65` 使用并发 4、20 请求复测，输出吞吐为 `219.27 tok/s`，平均 TTFT 为 `322.56 ms`，P50 TPOT 为 `15.23 ms`，平均端到端时延为 `2332.94 ms`，无失败请求。此前 32K 配置下的同口径结果为 `222.75 tok/s`，差异约 1.6%，属于小样本运行波动范围。

优先级建议：

1. **双卡通信**：本机日志显示 SM120 的 SymmMem 不可用，GPU P2P 测试失败，vLLM 回退到 PyNCCL；所有 GPU 对在拓扑中均为 `SYS`。先用 NCCL 带宽测试和 CPU/NUMA 亲和优化确认跨卡同步是否限制吞吐。不要先假定四卡 TP 会更快。
2. **调度参数**：调整 `max-num-seqs`、`max-num-batched-tokens` 和分块预填充，按低延迟或高吞吐目标分别选择。当前基线是 4 条序列、4096 批处理 token。
3. **前缀缓存**：重复的系统提示词、文档或代码上下文可复用 KV。项目已启用前缀缓存，应比较真实业务缓存命中率和命中后的 TTFT。
4. **CUDA graphs 与编译**：保持 CUDA graphs 获取稳定解码收益；只有在显存 OOM 时才用 `ENFORCE_EAGER=true` 启动并比较性能损失。
5. **FP8 KV cache**：项目已启用。0.90 和 32K 配置下测得 617,737–665,069 token；当前 0.65、256K 配置下为 271,183 token，可容纳一条满 256K 序列。0.90 下 FP8 与 BF16 KV 的质量通过率和失败集合相同，后续应继续用真实业务样本复测。
6. **内置 MTP 投机解码**：Qwen3.8 checkpoint 带 MTP head，官方 recipe 支持 `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'`。用 draft/accepted token 指标验证收益，不能仅看吞吐上升。
7. **实例形态**：若单实例吞吐不足，在总 GPU 不超过 4 张的前提下，比较两个 TP=2 实例。单卡需要承载约 28.77 GiB 的完整 FP8 权重，留给激活、CUDA graph 和 KV cache 的空间过小，因此不能把当前 TP=2 实例简单改成两个单卡实例。
8. **更大模型**：只有业务质量测试证明 27B 不足、且双卡优化无法满足时才评估 122B NVFP4。更大模型需要独立验证四卡显存、SM120 内核和 PCIe 通信。

`nvidia-smi` 在启动时显示每卡约 `20,503–20,511 MiB` 已用、约 `11,600 MiB` 空闲；完成近 256K 请求后，运行时的临时分配使占用升至约 `20,991–21,029 MiB`，仍有约 `11,000 MiB` 空闲。模型权重本身约 `14.18–14.20 GiB/卡`。vLLM 日志将启动时占用拆为约 `14.18–14.20 GiB` 权重及非 PyTorch 内存、`1.86 GiB` 峰值激活、`0.54 GiB` CUDA graph，以及约 `4.32–4.34 GiB` KV cache。显存预分配用于避免请求运行时反复分配；GPU 利用率为 0% 表示当前没有持续计算负载，并非两张卡被计算任务占满。

当前 0.65 配置提供 271,183 token KV pool，对满 256K 请求的名义并发为 1.03。短请求仍可并发执行；满 256K 请求一次只能安全运行一条。两条或更多满 256K 请求同时执行需要提高显存利用率或评估四卡，必须先重新压测。

速度优化不能绕过质量验收。量化、投机解码或减小上下文都可能提高吞吐，也必须在中文、代码、长文本和业务样本上重新比较。

## GPU 隔离与稳定运行

GPU 0、1、6、7 是本项目的保留设备（27B：6、7；9B 副本：0、1）。Docker 的 `nvidia` runtime 和每个 Profile 的 `NVIDIA_VISIBLE_DEVICES` 只限制容器能看到哪些设备，不提供显存独占或算力隔离。其他任务如果也被调度到这些卡，通常不会强制驱逐本项目已经分配的显存，但会争用 SM、显存带宽、PCIe 和一部分空闲显存；如果本项目以后需要扩展临时显存，剩余空间不足时可能触发 CUDA OOM。其他进程、管理员操作、驱动重置或 Docker 守护进程停止仍可能终止模型容器。

2026-11-15 的实际检查结果见 [GPU 稳定运行评估](reports/stability/gpu-stability-plan-2026-11-15.md)。检查时 GPU 0、1 均为 `Default` 计算模式，且每卡只有本项目的一个 vLLM worker。宿主机 NVIDIA 设备节点允许本地用户访问，Docker 组当前有 5 个账号，因此运维制度、监控和硬件计算模式需要共同保证隔离；容器可见设备配置本身不能做到这一点。

运行稳定性检查：

```bash
sg docker -c 'python3 scripts/gpu-guard.py'
```

脚本检查保留 GPU 上的非本项目 CUDA 进程、每卡剩余显存、温度、`/health`、`/v1/models`、准入代理参数、两个容器状态和重启策略，并写入 `reports/stability/gpu-guard-latest.json`。正常退出码为 `0`，发现问题时退出码为 `1`，可以直接交给以后的 systemd timer、cron 或监控系统。

稳定运行的操作规则：

1. 其他 GPU 任务统一使用 GPU 2–5，不得调度到 GPU 0、1、6、7。
2. 启动或维护共用 Docker 前，先运行 guard，并保留容器 `unless-stopped` 重启策略和现有日志轮转。
3. 定期做 `/health`、`/v1/models` 和一次短对话探测；只看容器 `Up` 不能发现 API 卡死。
4. 长上下文并发已由准入代理限制为同时 1 条；客户端仍应设置超时、重试和输出 token 上限，不得调用被禁用的批量生成入口绕过队列。
5. 如需硬件级排他，可在协调所有 GPU 用户后，由管理员为相应 GPU（0、1、6、7）设置 NVIDIA `EXCLUSIVE_PROCESS` 计算模式；该设置会影响该卡的所有用户，而且重启后可能需要重新设置，不能在共享机器上擅自切换。
6. vLLM 和准入代理当前都已配置 Docker healthcheck，状态为 `healthy`；Docker 即使标记 `unhealthy` 也不会自动重启，因此生产环境还需外部 watchdog 和告警。
7. 单实例进程崩溃后依赖 `unless-stopped` 自动拉起，近 256K 模型冷启动实测约需 3 分钟。若要求故障期间持续响应，可在空闲 GPU（如 2、3）运行热备实例并由健康检查网关切换流量；宿主机级故障仍需第二台主机。
8. RTX 5090 不支持 MIG，因此不能把每张卡再划分成多个独立显存分区。
9. 单机无法承诺绝对不中断；生产稳定性仍需电源、驱动、Docker 和监控告警配合，必要时准备第二套实例或故障转移。

## 当前限制

- 通用质量集已覆盖 16K/30K、近 256K 长输入和超限请求，但尚未加入当前业务的真实工单、商品、政策、术语和表达样本。
- 金额快速模式存在已复现的算术错误；折扣、税额、库存和审批金额必须由确定性程序复算。
- 精确字符串曾缺少句点；下游依赖标点或枚举时应使用 Schema、解析器或服务端校验。
- 两张卡在 0.65、256K 配置下实测约为每卡 20,503–21,029 MiB / 32,607 MiB，另有约 11,000–11,607 MiB 空闲；若以后提高长请求并发或显存利用率，需要重新看 KV cache 和 OOM 日志。
- GPU P2P 不可用，vLLM 的 custom allreduce 回退到 PyNCCL。TP=2 可用，但跨卡通信优化仍是后续吞吐和延迟测试的重点。
- 日志对 FP8 KV cache 的 q/prob scale 使用未校准默认值给出警告；这不影响冒烟，但生产质量验收前必须用业务样本做对比。
- 首期是文本 API；视觉权重的多模态接口未启用。
- `max-num-seqs=4` 是引擎调度上限；当前 KV pool 可容纳一条满 256K 请求，不表示可同时执行 4 条满 256K 请求。
- 长请求门槛按“输入 + 声明的最大输出”估算；小输入但申请很大 `max_tokens` 的请求也会被当作长请求，这是有意的保守策略。
- `/v1/chat/completions` 和 `/v1/completions` 使用精确 tokenize；`/v1/messages`、`/v1/responses` 保守地全部进入单路长请求队列。
- 排队中的客户端主动断开尚未被主动检测；队列上限和超时会限制残留等待，后续 watchdog 仍需处理 API 卡死与自动告警。
- 休眠只能归还约 `18.9 GiB/卡`；CUDA 上下文和 NCCL 缓冲保留约 `1.6 GiB/卡`。唤醒要在基线上重新映射这 `18.9 GiB`，若休眠期间被其他任务占走会中途 OOM 并把引擎卡在不可恢复状态（只能重启容器）；代理用 `MIN_FREE_MIB_PER_GPU` 预检，空闲不足时保持休眠并返回 `503 engine_wake_skipped`，等邻居释放后自动恢复。
- 首次休眠需 pin 约 29 GiB 权重到宿主内存，约 `16 s`；后续休眠和唤醒都是亚秒级。
- `VLLM_SERVER_DEV_MODE=1` 会额外挂载 vLLM 的 dev 路由，代理已逐条拦截；升级 vLLM 后需同步补充 `INTERNAL_ONLY_ENDPOINTS` 并重跑代理测试。

镜像、模型和设计依据的锁定值见 [模型与镜像选择报告](reports/model-and-image-selection-2026-11-15.md)，完整验收和四卡扩展条件见 [SPEC.md](SPEC.md)。
