# AGENT.md

面向在本仓库工作的编码代理 / 协作者的操作指南。人类向文档见 [README.md](README.md)（运维手册）；本文件只保留代理需要的约定和命令。历史设计规格 SPEC.md 与验收报告已从工作区移除，可在 git 历史中查阅。

## 项目概览

用 Docker 在共享的多卡 RTX 5090 主机上部署本地大模型，对外提供 OpenAI 兼容 API：

- **当前部署（2027-01-01）** 使用 SGLang 运行一个 `Qwen/Qwen4-35B-A3B-FP8` 实例。Profile 和模型名均为 `qwen4-fp8-512k`，GPU 1、2，TP=2，NEXTN，FP4 KV，窗口 524,288 tokens，NEXTN 预留 4 个位置，输入加最大输出上限 524,284，并发 1，直连端口 18007。按 README 用魔搭手动下载并直接读取磁盘权重。聊天接口已验证兼容旧名 `qwen4-35b-a3b`。
- 网关 `llm-qwen4-gateway`（18010）仅连接 FP8 实例。显式设置 `GATEWAY_PROFILE_A=qwen4-fp8-512k`、`GATEWAY_PROFILE_B=''`，取消 C、D。阈值 0 关闭网关分池，配置上限 524,288，由准入代理及引擎检查。网关最多 16 个在途生成请求。准入代理对 SSE 使用 `read1()` 并及时刷新。
- 冷启动守护（18020）默认仅管理 `qwen4-fp8-512k`，空闲 30 分钟后停止容器，网关按需唤醒。切换部署时同步调整网关和守护。
- **历史部署（SGLang NVFP4）** 的 B（GPU 2，18004，NEXTN，171,520）和 D（GPU 1，18006，无 MTP，262,144）与当前实例互斥。原网关以 156,000 tokens 分池，长请求只交给 D。A 和 C 备用。
- **历史部署（vLLM）** 的 `Qwen3.8-27B-FP8` 使用 GPU 6、7，端口 18000。`Qwen3.5-9B` 双副本使用 GPU 0、1，端口 18001、18002，与当前部署共用 GPU 1 和网关端口 18010。

具体某实例占用哪些 GPU、用哪个引擎，以 `profiles/*.env` 中的 `GPU_IDS`、`ENGINE` 为准，不要凭记忆假设。

## 目录速查

- `profiles/` — 各实例配置（**不含密钥**）；`.env` 为 legacy 27B 配置，`.env.example` 是模板。
- `scripts/` — 全部运维脚本与代理 / 网关 / 守护的 Python 实现。
- `tests/` — `unittest` 单测；`tests/quality/` 是业务质量门禁集（`core.json` 40 项，`context-256k.json` 单独跑长上下文）。
- `models/`、`cache/` — 权重与下载 / 编译缓存（gitignore）。Qwen4 的权重和缓存在 `/data/chr/llm-models`、`/data/chr/llm-cache`（根分区小，勿往根分区放大文件）。
- Qwen4 权重另有 tmpfs 内存副本 `/dev/shm/llm-models`（Profile 的 `MODEL_RAM_DIR`），由 `scripts/model-ram.sh` 管理；磁盘副本是权威源，重启后内存副本需重新 `sync`（start.sh 会自动做）。`coldstart-guard` 默认对已就位的内存副本执行 `mlock()` 锁页防换出（`COLDSTART_RAM_MLOCK=true`）。
- `reports/` — 验收、基准、质量测试输出目录。
- `runs/` — **每次运行部署测试的归档目录**，约定见下文「测试运行归档」。

## 环境与依赖

- Shell 命令用登录语义执行（`bash -lc` 或工具的 `login=true`），否则 Maven / Java / Android SDK 等环境不生效。
- Docker 需要 docker 组权限；脚本内统一走 `scripts/common.sh` 的 `container_docker`（自动回退 `sg docker -c '...'`）。手工执行 docker 命令时同理。
- Python 脚本与测试**只用标准库**（`python3`，仓库 `.venv` 为 3.12），不要引入第三方依赖；测试框架是 `unittest`，不是 pytest。
- 安装任何工具前先 `command -v <tool>` 确认是否已存在，不要重复装工具链。

## 配置与密钥

- 配置加载优先级：`LLM_PROFILE` → `LLM_ENV_FILE` → `.env`（legacy）；随后 `.secrets.env` 中的**非空**值覆盖同名变量。
- `.env`、`.secrets.env` 权限 600、已 gitignore；**绝不**把 API key / token 写进 Profile、代码、报告或提交记录，也不要在输出中打印其内容。
- Profile 名仅允许小写字母、数字、点、下划线、连字符，文件必须是 `profiles/<name>.env`。
- 新增模型：复制现有 Profile，改 `INSTANCE_NAME`、`MODEL_ID`、`MODEL_REVISION`、`GPU_IDS`、`LLM_API_PORT`、容器名、网络名（端口 / 容器 / 网络不得与现有实例冲突），并保证 `tests/test_profiles.py` 的 `REQUIRED_KEYS` 齐全。
- 模型 revision 与镜像 digest 必须锁定（commit hash / sha256），不要改成浮动 tag。

## 常用命令

```bash
bash scripts/profile.sh list                 # Profile 一览
bash scripts/profile.sh status               # 所有实例容器与端口状态
bash scripts/profile.sh start <profile>      # 启动（先下载模型）
bash scripts/profile.sh stop <profile>
LLM_PROFILE=<profile> bash scripts/download-model.sh
LLM_PROFILE=<profile> bash scripts/model-ram.sh sync|status|drop  # 权重内存副本（tmpfs）
LLM_PROFILE=<profile> bash scripts/power.sh status|sleep|wake
LLM_PROFILE=<profile> bash scripts/verify.sh # 冒烟验证
python3 scripts/call.py --profile <profile> "你好"
sg docker -c 'bash scripts/start.sh --proxy-only'   # 只重建准入代理，不重启引擎
bash scripts/gateway.sh start|status|stop    # 统一网关 :18010（Qwen4 需传 GATEWAY_PROFILE_A、GATEWAY_PROFILE_B 等变量，见 README）
bash scripts/coldstart.sh start|status|stop  # Qwen4 冷启动守护 :18020
python3 scripts/gpu-guard.py --profile <profile> --json  # GPU/服务稳定性巡检
bash scripts/benchmark.sh [并发] [条数] [输入长度] [输出长度]
```

legacy 27B 仍用 `bash scripts/start.sh` / `bash scripts/stop.sh`（读 `.env`）。

## 测试与验收

改动后先跑最相关的单测，再按需扩大：

```bash
python3 -m unittest -v tests/test_admission_proxy.py
python3 -m unittest -v tests/test_replica_gateway.py
python3 -m unittest -v tests/test_profiles.py
```

- 改准入代理 / 网关 / Profile 逻辑必须跑对应单测；这些测试不依赖 GPU 和真实容器。
- 改 `common.sh` 挂载选择 / `model_ram.py` / `model-ram.sh` / `coldstart_guard.py` 跑 `python3 -m unittest -v tests/test_model_ram.py tests/test_coldstart_guard.py`。
- 涉及推理质量的改动用 `bash scripts/quality-test.sh [label] [cases]`（默认 `tests/quality/core.json`）；近 256K 长上下文用 `tests/quality/context-256k.json` 单独验证，不要混进短请求回归。
- 质量集判分口径（如 `max_tokens` 预算）变化时要在报告里说明并重跑全集。

## 测试运行归档（runs/）

每次对模型部署执行测试（质量门禁、冒烟验证、基准压测、sleep/wake、长上下文验收等），都必须在 `runs/` 下**新建一个独立文件夹**归档本次运行：

- 文件夹命名：`年月日_HHMMSS-中文测试名称`，即 `YYYYMMDD_HHMMSS-<中文名称>`，例如 `20261206_231500-27B质量门禁回归`。时间取测试开始时刻（`date +%Y%m%d_%H%M%S`）。
- 每个文件夹必须有一个 `case.md`，说明本次测试内容：测试目的、被测实例（Profile / 引擎 / GPU / 端口）、用例集或请求参数、执行的完整命令、环境要点（镜像 digest、模型 revision、关键配置）、结论与未通过项。
- 测试结果（JSON 报告、日志、原始输出）保存在同一文件夹内；不要只留在 `reports/` 或 `cache/`。
- 一次运行一个文件夹，不复用、不覆盖旧目录；重跑就再建一个新目录。

示例流程（质量门禁）：

```bash
run_dir="runs/$(date +%Y%m%d_%H%M%S)-27B质量门禁回归"
mkdir -p "$run_dir"
# 先写 case.md（目的、实例、用例集、命令、结论待补）
python3 scripts/quality-test.py \
  --cases tests/quality/core.json --label 27b-regression \
  --output-dir "$run_dir"
# 跑完把通过率与失败项补进 case.md
```

其他脚本的输出要主动收进该目录：`verify.sh`、`call.py`、`power.sh` 等用 `tee "$run_dir/xxx.log"` 留存输出；`benchmark.sh` 的 JSONL 落在 `$CACHE_MOUNT/benchmarks/`（容器内 `/cache/benchmarks`），跑完复制进 run 目录；`gpu-guard.py` 用 `--json` 重定向或复制 `reports/stability/gpu-guard-latest.json`。

纯本地单测（`python3 -m unittest tests/...`，不触达部署实例）不强制归档；只要请求打到运行中的模型服务，就按上述约定归档。

## GPU 与运行安全

- 显卡是共享资源：启动 / 唤醒任何实例前先 `nvidia-smi` 确认目标卡空闲；共用 GPU 的实例必须先 sleep 一个再唤醒另一个。
- 不要停止、重启或清理不属于本次任务的容器 / 进程；不要改 NVIDIA 计算模式等全局设置。
- vLLM sleep 唤醒需要重新映射显存，空闲不足会 OOM 且引擎不可恢复（只能重启容器）；代理靠 `MIN_FREE_MIB_PER_GPU` 预检拦截，勿绕过。
- SGLang Qwen4 的 sleep 已因 `release_memory_occupation` 崩溃而禁用（`SLEEP_MODE_ENABLED=false`），空闲释放靠冷启动守护，不要擅自打开。
- 服务只绑定 `127.0.0.1`；vLLM 容器不发布宿主端口，一切流量走准入代理。`VLLM_SERVER_DEV_MODE=1` 挂载的 dev 路由必须全部被 `INTERNAL_ONLY_ENDPOINTS` 拦截——升级 vLLM 后要同步维护该表并重跑代理测试。
- 长请求（输入 + 声明输出 ≥ `LONG_REQUEST_THRESHOLD_TOKENS`）走独立队列限流；不要通过被禁用的批量入口绕过。

## 代码约定

- Bash 脚本：`set -Eeuo pipefail`，开头 `source scripts/common.sh` 取配置与 `container_docker`；沿用现有函数与输出风格。
- Python：标准库、`from __future__ import annotations`、argparse CLI；代理 / 网关改动保持流式转发不缓冲、请求头透传的既有行为。
- 改动保持最小、聚焦；文档（README / AGENT.md）与行为变更同步更新，实测结论写入 `reports/` 并注明日期，区分“已实测”与“待验证”。
- 提交信息沿用现有风格（`feat:` / `fix:` + 中文描述）；未经要求不 commit、不建分支。

## 已知坑

- 只看容器 `Up` 不代表 API 可用，验证要打 `/health`、`/v1/models` 和一次短对话。
- 金额 / 折扣等确定性计算不要信任模型输出，需程序复算（质量门禁已知问题）。
- 网关启动前副本网络必须已存在；停副本前先停网关，否则网络清理会被跳过。
- tmpfs 内存副本重启即清空；`MODEL_RAM_DIR` 就位判定靠 `download-complete.json`，勿手工往内存副本目录塞半份权重。共享主机 swap 压力大时 tmpfs 页可能被换出，用 `model-ram.sh status` 的 `resident_ratio` 检查。
- `MAX_NUM_SEQS` 是调度上限，不代表 KV pool 能同时容纳多条满上下文请求。
- FP8 KV cache 的 scale 未校准有告警；生产验收前需用业务样本对比。
