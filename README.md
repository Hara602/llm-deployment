# 本地大模型部署

本项目使用 Docker 在共享 GPU 主机上提供兼容 OpenAI API 的本地文本推理服务，同时支持 **vLLM** 和 **SGLang** 两种推理引擎，通过 Profile 机制管理多个模型实例。

**当前部署（2026-12-06）：** `RadixArk/Qwen4-35B-A3B-NVFP4` 在 SGLang 上运行 **4 个单卡副本**（GPU 4、5、6、7，TP=1），对外通过定制网关提供单一端点 `http://127.0.0.1:18010/v1`，模型别名统一为 `qwen4-35b-a3b`：

- **副本 A/B/C**（GPU 4/5/6，端口 18003/18004/18005）：启用 **MTP 投机解码**（NEXTN），上下文 171,520 tokens。
- **副本 D**（GPU 7，端口 18006）：**关闭 MTP**，省出约 3.5 GiB draft 权重给 KV 池，上下文 262,144 tokens（256K）。
- **156K 以下**的请求可发往**全部四个副本**（优先健康副本，最少在途 + 轮询）；**156K–256K** 的长请求**只发 D 副本**。
- **超过 256K**（估算输入 + 输出 > 262,144 tokens）的请求由网关直接返回 `400 context_length_exceeded`，不触达任何副本。
- 空闲释放采用**冷启动守护**：副本空闲 30 分钟后整容器停止归还 GPU，请求到达时自动冷启动（引擎自带 sleep 在当前 Qwen4 构建上会崩溃，已禁用）。

历史部署：曾用 vLLM 部署 `Qwen3.8-27B-FP8`（GPU 6,7，TP=2）与 `Qwen3.5-9B` 双副本（GPU 0,1），Profile 与脚本仍保留，可随时切换回去，见[历史部署](#历史部署vllm)。

面向编码代理的仓库约定见 [AGENT.md](AGENT.md)。首期 vLLM 部署的设计规格（SPEC.md）与历史验收报告已从工作区移除，可在 git 历史中查阅。

## 当前部署架构

```text
客户端 ──> 127.0.0.1:18010  定制网关 llm-qwen4-gateway（replica_gateway.py）
              │  按估算 context 路由：<156K → A/B/C/D；156K–256K → 仅 D；>256K → 400
              ├─> llm-qwen4-35b-a3b-a-admission ──> llm-qwen4-35b-a3b-a-api (GPU 4, MTP, 171,520)
              ├─> llm-qwen4-35b-a3b-b-admission ──> llm-qwen4-35b-a3b-b-api (GPU 5, MTP, 171,520)
              ├─> llm-qwen4-35b-a3b-c-admission ──> llm-qwen4-35b-a3b-c-api (GPU 6, MTP, 171,520)
              └─> llm-qwen4-35b-a3b-d-admission ──> llm-qwen4-35b-a3b-d-api (GPU 7, 无 MTP, 262,144)

宿主进程 coldstart_guard.py (:18020)：空闲 30 分钟停容器，请求到达时冷启动
权重内存副本 /dev/shm/llm-models（tmpfs）：冷启动从内存读权重，HDD 保留权威副本
```

每个副本由两个容器组成：**SGLang 引擎**（只在专属 Docker 网络内监听，不发布宿主端口）+ **准入代理**（`admission_proxy.py`，发布 `127.0.0.1:<port>`，负责 API key 校验、长请求限流、内部端点拦截）。网关 join 四个副本的网络，按容器名直连各准入代理。所有服务只绑定 `127.0.0.1`。

### 副本配置

| 副本 | Profile | GPU | 端口 | MTP | 上下文（`MAX_MODEL_LEN`） |
| --- | --- | --- | --- | --- | ---: |
| A | `qwen4-35b-a3b-a` | 4 | 18003 | NEXTN（3 步 / topk 1 / 4 draft tokens） | 171,520 |
| B | `qwen4-35b-a3b-b` | 5 | 18004 | 同 A | 171,520 |
| C | `qwen4-35b-a3b-c` | 6 | 18005 | 同 A | 171,520 |
| D | `qwen4-35b-a3b-d` | 7 | 18006 | 关闭 | 262,144 |

四个副本共用同一权威权重与镜像：

| 项目 | 值 |
| --- | --- |
| 模型 | `RadixArk/Qwen4-35B-A3B-NVFP4`（ModelScope 下载） |
| 模型 revision | `bccb3d957c23761ea00833b7c3912af3de71a805` |
| 权重目录 | `/data/chr/llm-models/Qwen4-35B-A3B-NVFP4/bccb3d957c23761ea00833b7c3912af3de71a805`（约 44 GiB，四副本共享） |
| 权重内存副本 | `/dev/shm/llm-models`（tmpfs，`MODEL_RAM_DIR`；四副本共享同一份，见[模型内存副本](#模型内存副本tmpfs)） |
| 引擎镜像 | `lmsysorg/sglang:qwen4` |
| linux/amd64 镜像摘要 | `sha256:1a2931d9cb1e2815cc08b05b9c92a83a0e319ccf9519514dc31ccb2affc8165f` |
| JIT/编译缓存 | `/data/chr/llm-cache`（可达数 GiB，避开根分区） |
| 显存利用率 | `--mem-fraction-static 0.93` |
| 并发 | `--max-running-requests 2`，`--chunked-prefill-size 4096` |
| 解析器 | `--reasoning-parser qwen4`、`--tool-call-parser qwen4` |
| 其他 | `--ple-offload-embedding`、`--disable-radix-cache`、QSA indexer FP8、线性注意力 flashinfer 后端、decode CUDA graph（max bs 4）、prefill graph 关闭 |

SGLang 参数与 Profile 变量的对应：`MAX_NUM_SEQS → --max-running-requests`、`MAX_NUM_BATCHED_TOKENS → --chunked-prefill-size`、`GPU_MEMORY_UTILIZATION → --mem-fraction-static`、`MAX_MODEL_LEN → --context-length`、`SGLANG_MAX_TOTAL_TOKENS → --max-total-tokens`。MTP 由 `SGLANG_SPECULATIVE_ALGORITHM=NEXTN` 开启；D 副本置空即关闭。其余 `SGLANG_*` 变量见 `profiles/qwen4-35b-a3b-a.env` 与 `scripts/start.sh`。

## 快速开始

前提：NVIDIA Docker runtime 已注册（首次运行 `bash scripts/setup-nvidia-docker.sh`，需要 sudo 并重启 Docker）、镜像与权重已就位（见[首次部署流程](#首次部署流程)）。

```bash
# 1. 初始化密钥（只需一次；生成权限 600 的 .secrets.env）
bash scripts/init-env.sh

# 2. 启动四个副本（权重下载见「首次部署流程」；已有权重可跳过）
for profile in qwen4-35b-a3b-a qwen4-35b-a3b-b qwen4-35b-a3b-c qwen4-35b-a3b-d; do
  bash scripts/profile.sh start "$profile"
done
bash scripts/profile.sh status

# 3. 启动冷启动守护（空闲停止 + 按需拉起；默认管四个 Qwen4 副本）
bash scripts/coldstart.sh start
bash scripts/coldstart.sh install-cron   # 可选：每分钟 watchdog 自动拉起守护

# 4. 启动定制网关（单一端点 + 上下文路由）
GATEWAY_CONTAINER_NAME=llm-qwen4-gateway \
GATEWAY_PROFILE_A=qwen4-35b-a3b-a \
GATEWAY_PROFILE_B=qwen4-35b-a3b-b \
GATEWAY_PROFILE_C=qwen4-35b-a3b-c \
GATEWAY_PROFILE_D=qwen4-35b-a3b-d \
GATEWAY_LONG_CONTEXT_THRESHOLD=156000 \
GATEWAY_MAX_CONTEXT_TOKENS=262144 \
GATEWAY_MAX_INFLIGHT=16 \
GATEWAY_COLDSTART_URL=http://127.0.0.1:18020 \
bash scripts/gateway.sh start

# 5. 验证
bash scripts/gateway.sh status
LLM_PROFILE=qwen4-35b-a3b-a bash scripts/verify.sh
python3 scripts/call.py --profile qwen4-35b-a3b-a "你好"
```

注意：

- `gateway.sh` 的默认 Profile 仍是历史的 9B 双副本，**部署 Qwen4 时必须显式传入上面的环境变量**（`status`/`stop` 也要带 `GATEWAY_CONTAINER_NAME` 等相同变量）。
- 网关启动前四个副本的 Docker 网络必须已存在（副本至少启动过一次）。副本被冷启动守护停止后网络仍保留，网关无需重启。
- `GATEWAY_COLDSTART_URL` 填宿主地址即可，`gateway.sh` 会自动改写为副本网络的 bridge 网关 IP，使容器内的网关能访问宿主上的守护进程。
- 守护进程需要 docker 权限：用 docker 组内的 shell 启动，或 `sg docker -c 'bash scripts/coldstart.sh start'`；cron watchdog 已用 `COLDSTART_HOST=0.0.0.0` 保证容器可达。

## 定制网关：上下文路由

网关（`scripts/replica_gateway.py`）在通用「最少在途 + 轮询」负载均衡之上增加了按上下文长度分池路由：

1. **估算 context**：对 `/v1/chat/completions`、`/v1/completions` 调用任一健康副本的 `/tokenize` 精确计数（输入 token + `max_tokens`/`max_completion_tokens`，未声明输出时按 4096 预留）；`/v1/messages`、`/v1/responses` 或 tokenize 不可用时退化为保守字节启发式（`请求字节数 // 2 + 输出预留`，宁可高估进长池）。
2. **超限拒绝**：估算值 > `GATEWAY_MAX_CONTEXT_TOKENS`（262,144）时直接返回 `400 context_length_exceeded`，附 `estimated_context_tokens`，不占用任何副本。
3. **分池**：估算值 < `GATEWAY_LONG_CONTEXT_THRESHOLD`（156,000）→ 全部四个副本都是候选（容量足够的健康副本优先）；≥ 156,000 → 只发最大容量副本（D，262,144）。池内按最少在途请求 + 轮询选择。
4. **降级与重试**：短请求自动跳过不健康副本，四副本全停时等待冷启动；长请求**不会**因 D 不健康而回退到 A/B/C（容量不够），只等待 D 冷启动。某副本返回 `400 context_length_exceeded`（启发式低估时可能发生）自动改投更大容量的副本（计入 `context_reroutes`）；`502/503/504` 在响应开始前自动换副本重试。
5. **冷启动联动**：目标副本已停止时，网关先调守护的 `/coldstart/ensure` 等待就绪再转发；生成请求前后通知 `/coldstart/begin`、`/coldstart/end`，保证长请求执行期间不会被空闲停止。
6. **流式转发**：按 chunk 原样转发，不缓冲完整回答；`Authorization` 等请求头透传。
7. **过载保护**：全局在途生成请求超过 `GATEWAY_MAX_INFLIGHT`（16）时直接返回 `429 gateway_overloaded` + `Retry-After: 5`，不排队；副本返回 `429 long_request_queue_full` 时自动换同池其他副本重试（计入 `queue_full_reroutes`）。引擎侧另有 `SGLANG_MAX_QUEUED_REQUESTS=8` 排队上限兜底（副本重启后生效）。客户端收到 429/503 应按 `Retry-After` 稍后重试。

状态接口：

```bash
curl -s http://127.0.0.1:18010/gateway/stats | jq .    # 路由计数、各副本健康/在途/容量
curl -s http://127.0.0.1:18010/gateway/health          # 有健康副本 200，否则 503
```

`routing` 计数含义：`short`/`long` 按阈值分池次数、`heuristic_fallback` 字节启发式次数、`context_reroutes` 容量改投次数、`over_limit_rejected` 超限拒绝次数、`overload_rejected` 全局并发闸拒绝次数、`queue_full_reroutes` 队列满换副本次数。顶层 `active_requests`/`max_inflight` 为当前在途与上限。

网关容器复用副本的 SGLang 镜像（只读挂载脚本，非 root、read-only rootfs），不占 GPU。全部副本停止时 `/gateway/health` 为 503、容器标记 `unhealthy`，这是预期状态；新请求会触发冷启动。

## 冷启动守护：空闲释放 GPU

当前 Qwen4 + MTP 构建上，SGLang 的 `release_memory_occupation` 会触发 CUDA illegal memory access 使调度器崩溃（2026-12-05 验证），因此四个 Profile 均设 `SLEEP_MODE_ENABLED=false`，改用**整容器停止 / 冷启动**归还 GPU：

- 守护进程 `scripts/coldstart_guard.py`（宿主运行，默认 `:18020`）每 30 秒检查一次；副本空闲 `COLDSTART_IDLE_SECONDS`（默认 1800 秒）且无在途生成请求时执行 `stop.sh`，GPU 完全释放。
- 请求到达已停止的副本时，网关调 `/coldstart/ensure`；守护执行 `start.sh` + `wait-ready.sh`（就绪超时默认 900 秒），期间网关阻塞等待，客户端表现为一次较慢的请求。冷启动需要加载权重和重建 CUDA graph，耗时以实测为准。
- 启动失败进入 5 分钟退避（`--start-failure-backoff-seconds`），期间返回 503；失败原因见 `cache/coldstart-guard.log`。
- 守护重启或副本被外部 `profile.sh start` 拉起时会自动收养已运行的容器，状态不会失联。
- **内存副本锁页（防换出）**：默认启用 `--ram-mlock`（可通过 `COLDSTART_RAM_MLOCK=false` 关闭），对配置了 `MODEL_RAM_DIR` 的模型快照执行 `MAP_SHARED` + `mlock()`（同路径多副本去重只锁一次），保证权重页常驻物理内存而不被换出到 swap；状态见 `/coldstart/stats` 的 `ram_lock` 字段。
- `scripts/coldstart.sh install-cron` 安装每分钟一次的 watchdog，守护进程意外退出时自动重启。

常用命令与接口：

```bash
bash scripts/coldstart.sh status     # 进程状态 + 各副本 state/idle/启动停止次数 + ram_lock 状态
bash scripts/coldstart.sh logs       # 跟踪 cache/coldstart-guard.log
bash scripts/coldstart.sh restart
bash scripts/coldstart.sh remove-cron

curl -s http://127.0.0.1:18020/coldstart/stats | jq .
# 手动控制单个副本（profile 为 Profile 名）：
curl -s -X POST -d '{"profile":"qwen4-35b-a3b-d"}' http://127.0.0.1:18020/coldstart/ensure
curl -s -X POST -d '{"profile":"qwen4-35b-a3b-d"}' http://127.0.0.1:18020/coldstart/stop
# 手动触发或释放内存副本 mlock 锁页：
curl -s -X POST -d '{}' http://127.0.0.1:18020/coldstart/ram/lock
curl -s -X POST -d '{}' http://127.0.0.1:18020/coldstart/ram/unlock
```

可调环境变量：`COLDSTART_PROFILES`、`COLDSTART_IDLE_SECONDS`、`COLDSTART_CHECK_INTERVAL_SECONDS`、`COLDSTART_READY_TIMEOUT_SECONDS`、`COLDSTART_RAM_MLOCK`、`COLDSTART_HOST`、`COLDSTART_PORT`。

## 模型内存副本（tmpfs）

权重权威副本在 HDD（`/data`），每次冷启动从盘上重读约 44 GiB 很慢。为此在**宿主机 tmpfs 上隔离一片内存**长期保存权重工作副本，四副本冷启动直接从内存加载：

- Profile 设 `MODEL_RAM_DIR=/dev/shm/llm-models`（tmpfs 目录，默认上限为物理内存一半，本机 252 GiB）。目录结构与 `MODEL_ROOT` 相同：`<MODEL_ID 最后一段>/<MODEL_REVISION>`。
- `scripts/model-ram.sh sync` 把磁盘快照复制进内存区：先复制到 staging 目录、逐文件校验大小后再原子改名生效，**半成品永远不会被引擎挂载**；带文件锁，多副本并发冷启动只拷一次；幂等，已就位时秒回。
- `start.sh`（含冷启动守护拉起）在启动引擎前自动 `sync`；`common.sh` 检测到内存副本就位（存在 `download-complete.json`）就把只读挂载切到内存副本，否则告警并回退磁盘路径。下载仍写磁盘权威副本，`download-model.sh` 完成后自动刷新内存副本。
- **重启后 tmpfs 清空**：第一次冷启动会自动从 HDD 重新填充（一次性慢），之后恢复内存速度。也可开机后手动 `sync` 预热。
- tmpfs 页不会被普通内存压力当作缓存回收，但在系统全局内存吃紧时**可能被换出到 swap**；`coldstart-guard` 运行时会自动对其执行 `mlock()` 锁页防止换出（需保证进程 `RLIMIT_MEMLOCK` 大于权重体积）。`status` 的 `resident_ratio` 低于 1 时说明部分页不在内存。
- 删除内存副本不影响磁盘权威副本；引擎容器运行期间 `drop` 会被拒绝；`drop` 执行前会先通知 `coldstart-guard` 解锁 `mlock()` 以便立即释放物理内存，并在 `sync` 完成后自动通知重新锁页。

```bash
LLM_PROFILE=qwen4-35b-a3b-a bash scripts/model-ram.sh sync     # 填充/刷新（幂等，四副本共享一份）
LLM_PROFILE=qwen4-35b-a3b-a bash scripts/model-ram.sh status   # JSON：是否就位、与磁盘一致性、内存驻留率
LLM_PROFILE=qwen4-35b-a3b-a bash scripts/model-ram.sh drop     # 释放内存副本（需先停实例）
```

内存预算：Qwen4 权重约 43.7 GiB；`/dev/shm` 还有其他用户占用（当前约 28 GiB），填充前脚本会检查 tmpfs 剩余空间（需求 + 5% 余量）。

## 长请求准入代理

每个副本前置的 `admission_proxy.py` 独立限流（与网关路由是两层不同的限制）：

```text
LONG_REQUEST_THRESHOLD_TOKENS=131072   # 输入 + 声明输出达到该值即为长请求
MAX_CONCURRENT_LONG_REQUESTS=1        # 每副本同时运行 1 条长请求
LONG_REQUEST_QUEUE_CAPACITY=2         # 额外排队 2 条
LONG_REQUEST_QUEUE_TIMEOUT_SECONDS=900
```

- `/v1/chat/completions`、`/v1/completions` 用 `/tokenize` 精确估算；`/v1/messages`、`/v1/responses` 保守地全部进入长请求队列。
- 队列满返回 `429 long_request_queue_full`，等待超时返回 `429 long_request_wait_timeout`。
- 引擎内部管理端点（`/update_weights*`、`/release_memory_occupation`、`/sleep` 等 `INTERNAL_ONLY_ENDPOINTS`）与批量生成入口（`/generate` 等）一律拦截；升级引擎镜像后必须同步维护该表并重跑 `tests/test_admission_proxy.py`。
- 实时状态：`curl -s http://127.0.0.1:18003/admission/stats | jq .`（其余副本换端口）。
- 修改阈值/队列参数后只需重建代理，不重启引擎：`LLM_PROFILE=<name> sg docker -c 'bash scripts/start.sh --proxy-only'`。

## Profile 配置说明

配置加载优先级：`LLM_PROFILE` → `LLM_ENV_FILE` → `.env`（legacy）；随后 `.secrets.env` 中的**非空**值覆盖同名变量。Profile 文件不保存密钥；`.env`、`.secrets.env` 权限 600 且已 gitignore。

Profile 名仅允许小写字母、数字、点、下划线、连字符，文件位于 `profiles/<name>.env`。关键字段：

- 引擎选择：`ENGINE=vllm|sglang`；对应 `VLLM_IMAGE*` 或 `SGLANG_IMAGE*`（tag + digest + mirror）。
- 模型：`MODEL_SOURCE=huggingface|modelscope`、`MODEL_ID`、`MODEL_REVISION`（锁定 commit）；`MODEL_ROOT`/`CACHE_ROOT` 可指到大分区。
- 内存副本：`MODEL_RAM_DIR` 指向 tmpfs 目录（可选；见[模型内存副本](#模型内存副本tmpfs)），磁盘 `MODEL_ROOT` 仍是权威下载源。
- 资源：`GPU_IDS`（数量必须等于 `TP_SIZE`）、`MAX_MODEL_LEN`、`MAX_NUM_SEQS`、`GPU_MEMORY_UTILIZATION`。
- 实例隔离：`INSTANCE_NAME`、`LLM_API_PORT`、`LLM_CONTAINER_NAME`、`ADMISSION_CONTAINER_NAME`、`DOCKER_NETWORK_NAME` 不得与其他实例冲突。
- 准入与休眠：`LONG_REQUEST_*`、`SLEEP_MODE_ENABLED`、`IDLE_SLEEP_SECONDS` 等。
- 模型专属解析器与引擎附加参数：`REASONING_PARSER`、`TOOL_CALL_PARSER`、`VLLM_EXTRA_ARGS` / `SGLANG_EXTRA_ARGS`。

### 常用命令

```bash
bash scripts/profile.sh list                  # Profile 一览（模型、GPU、端口）
bash scripts/profile.sh status                # 所有实例容器与 API 状态
bash scripts/profile.sh show qwen4-35b-a3b-d  # 查看某 Profile 配置
bash scripts/profile.sh start qwen4-35b-a3b-a   # 启动（等价 LLM_PROFILE=... bash scripts/start.sh）
bash scripts/profile.sh stop qwen4-35b-a3b-a    # 停止并删容器（保留权重与缓存；网络若仍被网关占用则保留）
LLM_PROFILE=qwen4-35b-a3b-a bash scripts/wait-ready.sh    # 等待就绪（默认 900s）
LLM_PROFILE=qwen4-35b-a3b-a bash scripts/verify.sh        # 冒烟：/health、/v1/models、准入参数、短对话
python3 scripts/gpu-guard.py --profile qwen4-35b-a3b-a --json   # GPU 隔离与服务巡检
```

`power.sh`（sleep/wake）只适用于开启 sleep mode 的 Profile；当前 Qwen4 四副本请用冷启动守护管理启停。

### 添加新模型

1. 复制现有 Profile：`cp profiles/qwen4-35b-a3b-a.env profiles/my-model.env`
2. 修改 `INSTANCE_NAME`、`ENGINE` 与镜像、`MODEL_ID`、`MODEL_REVISION`、`GPU_IDS`、`LLM_API_PORT`、容器名和网络名。
3. 下载模型：`LLM_PROFILE=my-model bash scripts/download-model.sh`
4. 启动服务：`LLM_PROFILE=my-model bash scripts/start.sh`

新副本要加入网关时，通过 `GATEWAY_PROFILE_A..D` 传入（最多 4 个上游）；上下文路由需要各 Profile 的 `MAX_MODEL_LEN` 正确声明容量。

## 调用与测试

### 手动调用

`call.py` 读取 Profile 与 `.secrets.env`，密钥不出现在命令行。`--profile` 直连该副本端口；走网关时用 curl：

```bash
python3 scripts/call.py --profile qwen4-35b-a3b-a "用三句话解释连续批处理。"
python3 scripts/call.py --profile qwen4-35b-a3b-a --stream --thinking --max-tokens 1024 "9.11 和 9.9 哪个大？"
python3 scripts/call.py --profile qwen4-35b-a3b-d --file doc.txt --max-tokens 512 --timeout 900 "根据材料给出审批编号。"

# 统一网关入口（推荐业务使用）
source .secrets.env
curl -s http://127.0.0.1:18010/v1/chat/completions \
  -H "Authorization: Bearer $LLM_API_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"你好"}],"max_tokens":64}'
```

默认输出预算 10,000 tokens、思考模式关闭（`--thinking` 开启）、温度 0。长上下文请求务必显式设置 `--max-tokens` 与 `--timeout`，保证输入 + 输出估算不超过 262,144，否则网关直接 400。

### 质量门禁

```bash
LLM_PROFILE=qwen4-35b-a3b-a bash scripts/quality-test.sh qwen4-core
# 256K 检索与超限拒绝单独跑（打到 D 副本）：
LLM_PROFILE=qwen4-35b-a3b-d bash scripts/quality-test.sh qwen4-256k tests/quality/context-256k.json
```

`tests/quality/core.json` 为 40 项通用业务门禁（格式、JSON、关键事实、负向约束、隐私、代码题容器内跑单元测试），`context-256k.json` 验证近 262,144 token 检索与超限拒绝。报告写入 `reports/quality-tests/`；真实业务接入前按 [质量测试说明](tests/quality/README.md) 新建脱敏 `business-pilot.json`。

### 基准压测

```bash
LLM_PROFILE=qwen4-35b-a3b-a sg docker -c 'bash scripts/benchmark.sh 1 20 512 128'
# 参数：并发 请求数 输入长度 输出长度；SGLang 走 sglang.benchmark.serving，vLLM 走 vllm bench serve
```

结果 JSONL 落在 `$CACHE_ROOT/benchmarks/`。一次只改一组参数，固定输入/输出长度与采样参数，先测量再优化。

### 测试归档（runs/）

每次对部署实例执行测试（质量门禁、冒烟、压测、冷启动验收等），在 `runs/` 下新建 `YYYYMMDD_HHMMSS-中文测试名称/` 文件夹，内含说明本次测试内容的 `case.md` 与全部结果文件。完整约定与示例见 [AGENT.md](AGENT.md)。`runs/` 已 gitignore。

### 单元测试

不依赖 GPU 和真实容器，改代理/网关/Profile 后必跑：

```bash
python3 -m unittest -v tests/test_admission_proxy.py    # 准入代理（含 vLLM/SGLang sleep 状态机）
python3 -m unittest -v tests/test_replica_gateway.py    # 网关（含上下文路由、冷启动联动）
python3 -m unittest -v tests/test_profiles.py           # Profile 完整性与加载隔离
```

`scripts/test-auto-wake.py` 是针对开启 sleep mode 实例的端到端唤醒测试，当前 Qwen4 副本不适用。

## 首次部署流程

已部署过的机器直接从[快速开始](#快速开始)第 2 步继续。全新环境按序执行：

```bash
# 1. NVIDIA Docker runtime（需要 sudo；会重启 Docker，先确认共享机器的维护窗口）
bash scripts/setup-nvidia-docker.sh

# 2. 初始化密钥
bash scripts/init-env.sh

# 3. 导入锁定 digest 的引擎镜像（crane 拉取 linux/amd64 tar 后 docker load，校验官方摘要）
LLM_PROFILE=qwen4-35b-a3b-a bash scripts/import-image.sh

# 4. 验证容器 GPU（可见卡数、SM120、矩阵运算）
LLM_PROFILE=qwen4-35b-a3b-a bash scripts/check-gpu-container.sh

# 5. 下载权重（ModelScope；四个 Profile 指向同一目录，下载一次即可）
LLM_PROFILE=qwen4-35b-a3b-a bash scripts/download-model.sh

# 6. 启动副本 + 守护 + 网关（见「快速开始」）
```

说明：

- 镜像导入用 `.tools/crane`（首次自动下载并校验 checksum）；`SGLANG_IMAGE_MIRROR=docker.io` 直连官方源，vLLM 历史配置走 `docker.m.daocloud.io` 镜像源。
- ModelScope 下载在容器内进行，`modelscope` SDK 安装到 `$CACHE_ROOT/modelscope-pkg` 复用；公开模型无需 token，限流或私有仓库时在 `.secrets.env` 配 `MODELSCOPE_API_TOKEN`。
- `download-model.sh` 结束前校验 `config.json` 与权重文件齐全并写完成标记；手工下载（`modelscope download --model ... --local_dir ...`）也可，目录约定为 `$MODEL_ROOT/<MODEL_ID 最后一段>/<MODEL_REVISION>`。
- GPU 通过 `--runtime=nvidia` + `NVIDIA_VISIBLE_DEVICES` 显式指定，不使用 CDI（当前 Docker 版本 `--gpus device=` 在 `sg docker` 路径下有参数解析问题）。

## 当前机器与资源边界

- 共享主机：Ubuntu 22.04，8 张 RTX 5090（索引 0–7，每卡 32,607 MiB），Docker 29.3.0，NVIDIA 驱动 580 系列。机器上还有其他用户的容器与 GPU 任务。
- **本项目当前保留 GPU 4、5、6、7**（Qwen4 四副本）；其他任务请使用空闲卡，启动/唤醒前先 `nvidia-smi` 确认目标卡空闲。历史 vLLM 拓扑保留的是 GPU 0、1、6、7，切换部署时注意 6、7 冲突。
- 项目最多同时占用 4 张卡。RTX 5090 无 NVLink（拓扑 `SYS`）、不支持 MIG；容器可见设备限制不提供显存独占，隔离靠运维约定 + `gpu-guard.py` 巡检。
- 根分区较小：Qwen4 权重与 JIT 缓存放 `/data/chr/llm-models`、`/data/chr/llm-cache`；历史 vLLM 权重在项目内 `models/`。
- 稳定性巡检：`python3 scripts/gpu-guard.py --profile <name> --json` 检查保留卡上的外来 CUDA 进程、剩余显存、温度、`/health`、`/v1/models`、准入参数与容器重启策略，报告写 `reports/stability/gpu-guard-latest.json`，退出码可直接接监控。
- 容器统一 `unless-stopped` 重启策略 + 日志轮转（10m×3）；Docker 标记 `unhealthy` 不会自动重启容器，生产告警仍需外部 watchdog。

## 目录

```text
llm-deployment/
├── README.md / AGENT.md
├── .env.example                 # legacy 单实例模板（vLLM 27B）
├── .env / .secrets.env          # 权限 600，gitignore；密钥只在 .secrets.env
├── profiles/
│   ├── qwen4-35b-a3b-a.env      # 当前部署：SGLang 副本 A（GPU 4，MTP）
│   ├── qwen4-35b-a3b-b.env      # 副本 B（GPU 5，MTP）
│   ├── qwen4-35b-a3b-c.env      # 副本 C（GPU 6，MTP）
│   ├── qwen4-35b-a3b-d.env      # 副本 D（GPU 7，无 MTP，256K）
│   ├── qwen3.8-27b.env          # 历史：vLLM 27B（GPU 6,7）
│   ├── qwen3.5-9b-a.env         # 历史：vLLM 9B 副本 A（GPU 0）
│   └── qwen3.5-9b-b.env         # 历史：vLLM 9B 副本 B（GPU 1）
├── scripts/
│   ├── common.sh                # 配置加载、引擎分支、docker 权限回退
│   ├── init-env.sh / setup-nvidia-docker.sh / import-image.sh
│   ├── download-model.sh / check-gpu-container.sh
│   ├── model-ram.sh / model_ram.py  # 权重内存副本（tmpfs）填充/状态/清理
│   ├── profile.sh               # 多实例管理入口
│   ├── start.sh / stop.sh / wait-ready.sh / verify.sh
│   ├── admission_proxy.py       # 每副本准入代理（双引擎）
│   ├── replica_gateway.py       # 定制网关（上下文路由 + 冷启动联动）
│   ├── gateway.sh               # 网关容器管理
│   ├── coldstart_guard.py       # 空闲停止 / 按需冷启动守护
│   ├── coldstart.sh             # 守护管理 + cron watchdog
│   ├── power.sh                 # sleep/wake（仅 sleep mode 实例）
│   ├── call.py / quality-test.{sh,py} / benchmark.sh
│   ├── gpu-guard.py             # GPU 隔离与服务巡检
│   └── test-auto-wake.py        # sleep 实例端到端唤醒测试
├── tests/
│   ├── test_admission_proxy.py / test_replica_gateway.py / test_profiles.py
│   ├── test_model_ram.py        # 内存副本复制/锁页/挂载选择单测
│   ├── test_coldstart_guard.py  # 冷启动守护与 mlock 锁页集成单测
│   └── quality/                 # core.json（40 项）、context-256k.json、说明
├── runs/                        # 每次部署测试的归档（gitignore，见 AGENT.md）
├── reports/                     # 验收、基准、巡检输出
├── models/ / cache/             # 历史 vLLM 权重与缓存（gitignore）
└── .venv/ / .tools/             # 本地 Python 3.12 虚拟环境、crane（gitignore）

# 项目外的数据目录（/data 大分区，根分区放不下）：
/data/chr/llm-models/            # 当前模型文件（MODEL_ROOT）
└── Qwen4-35B-A3B-NVFP4/
    └── bccb3d957c23761ea00833b7c3912af3de71a805/   # 锁定 revision 的权重，约 44 GiB
/data/chr/llm-cache/             # 当前 JIT/编译/下载缓存（CACHE_ROOT）

# 内存中的权重工作副本（tmpfs，重启即清空，由 scripts/model-ram.sh 管理）：
/dev/shm/llm-models/             # MODEL_RAM_DIR
└── Qwen4-35B-A3B-NVFP4/
    └── bccb3d957c23761ea00833b7c3912af3de71a805/
```

模型文件位置由 Profile 的 `MODEL_ROOT` 决定（默认项目内 `models/`）：当前四个 Qwen4 Profile 均指向 `/data/chr/llm-models`，目录约定为 `$MODEL_ROOT/<MODEL_ID 最后一段>/<MODEL_REVISION>`；容器内只读挂载为 `/models`。设置了 `MODEL_RAM_DIR` 且内存副本就位时，挂载自动切换到内存副本（见[模型内存副本](#模型内存副本tmpfs)）。历史 vLLM 模型仍在项目内 `models/`。

## 历史部署（vLLM）

项目同时保留完整的 vLLM 路线，切换时注意 GPU 与端口互斥（27B 与 Qwen4 C/D 共用 GPU 6、7，不能同时运行）：

- **Qwen3.8-27B-FP8**：GPU 6,7，TP=2，端口 18000，FP8 KV cache，256K 上下文，sleep mode 空闲释放（休眠/唤醒亚秒级，唤醒有显存预检防 OOM）。legacy 方式由 `.env` 启动（容器 `llm-deployment-api` / `llm-admission-proxy`，`bash scripts/start.sh` / `stop.sh`）；`profiles/qwen3.8-27b.env` 为等价 Profile。
- **Qwen3.5-9B 双副本**：GPU 0/1，端口 18001/18002，BF16 KV，256K 上下文，sleep mode；`bash scripts/gateway.sh start`（默认环境变量即 9B 双副本）提供 `:18010` 轮询网关。与 Qwen4 网关同端口，二者只能运行一个。
- 历史验收数据（2026-11）：27B 质量门禁 38/40、KV 扩容后 804,510 tokens、256K 检索通过；9B 双副本经网关完成 257,959 token 输入（42.6 s）。详见 git 历史中的 SPEC.md 与当期报告。
- vLLM sleep mode 依赖 `VLLM_SERVER_DEV_MODE=1` 的 dev 路由（不校验 API key），因此引擎不发布宿主端口、准入代理按 `INTERNAL_ONLY_ENDPOINTS` 全量拦截；升级 vLLM 后必须同步维护该表并重跑代理测试。
- vLLM 唤醒需重新映射约 18.9 GiB/卡显存，空闲不足会中途 OOM 且引擎不可恢复（只能重启容器）；代理用 `MIN_FREE_MIB_PER_GPU` 预检，不足时保持休眠并返回 `503 engine_wake_skipped`。

## 当前限制与已知问题

- **SGLang sleep 崩溃**：Qwen4+MTP 构建的 `release_memory_occupation` 触发 CUDA illegal memory access（2026-12-05 验证），四副本 sleep 均禁用，空闲释放依赖冷启动守护；上游修复后再评估恢复。
- **冷启动延迟**：空闲停止后的第一条请求要等完整冷启动（权重加载 + CUDA graph），客户端需设置足够超时（网关侧默认等待 900 秒）。权重读取已通过 tmpfs 内存副本提速（见[模型内存副本](#模型内存副本tmpfs)），但 CUDA graph 重建等引擎初始化耗时不变；重启后首次冷启动仍需从 HDD 回填内存副本。
- **启发式估算偏保守**：tokenize 不可用或 `/v1/messages`、`/v1/responses` 请求按字节启发式估算，可能把短请求误判进 D 池，或把超限请求提前拒绝；小输入 + 大 `max_tokens` 也会被当作长请求，这是有意的保守策略。
- **每副本长请求并发 1**：128K 以上请求每副本同时 1 条、排队 2 条；D 副本只有一张卡，多条 156K–256K 请求会排队。`MAX_NUM_SEQS=2` 是引擎调度上限，不代表 KV 池能同时容纳两条满上下文请求。
- **金额等确定性计算不可信任模型输出**：历史质量门禁已复现算术错误，折扣、税额、库存、审批金额必须由程序复算；精确字符串场景用 Schema/解析器校验。
- **质量集尚未覆盖当前业务真实样本**：上线前需按 `tests/quality/README.md` 建脱敏业务集重跑。
- **共享机器无法承诺绝对不中断**：驱动重置、Docker 守护停止、其他用户误占卡都可能终止副本；`unless-stopped` + cron watchdog 只覆盖进程级故障。
- 只看容器 `Up` 不能发现 API 卡死，巡检必须打 `/health`、`/v1/models` 和一次短对话。
- 首期是文本 API；多模态接口未启用。

## 为什么使用 Docker

Docker 把推理引擎、PyTorch、CUDA 用户态库、Python 与 Transformers 固定在同一个镜像里，镜像 digest 与模型 revision 一起锁定后可复现运行环境；失败时删除重建容器即可回到已知版本。权重放宿主目录只读挂载，不随容器删除。宿主只负责 NVIDIA 驱动与 Docker GPU runtime；引擎负责连续批处理、分页 KV、分块预填充与 OpenAI 兼容接口。
