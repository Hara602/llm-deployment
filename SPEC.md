# 本地大模型部署规格

版本：1.3  
日期：2026-11-15  
状态：首期双卡服务已部署并运行，支持模型原生的 262,144 token（256K）上下文；GPU 隔离、CUDA/SM120、模型加载、NCCL TP=2、接口冒烟、显存利用率优化、近 256K 检索、40 项通用质量门禁和长请求并发准入均已完成，质量结果为 38/40（95%）。128K 以上 context 同时只运行 1 条，另允许 2 条排队。真实业务样本、并发 100 请求和 30 分钟稳定性仍待验收。  
项目目录：`/home/chr/llm-deployment`

2026-11-26 运行拓扑调整：27B 实例迁移到 GPU 6、7（TP=2）；两个 Qwen3.5-9B 副本分别使用 GPU 0、1（TP=1），由 `scripts/gateway.sh` 在 `127.0.0.1:18010` 提供统一端点。项目合计仍使用 4 张 GPU。

## 1. 目标与首期交付

本项目最多可调度 4 张 RTX 5090，默认先用其中 2 张部署一个可重复启动、可调用、可评测的本地模型服务。双卡满足需求后保持双卡运行，其余 2 张不作常驻占用。首期通过 HTTP API 提供中文对话、文本分析和基础代码生成，供命令行、应用程序或后续聊天界面接入。

首期采用以下设计值；2026-11-15 已在 GPU 0、1 上按这些值完成当前文本服务的首期部署。

| 项目 | 首期设计 |
| --- | --- |
| 模型 | `Qwen/Qwen3.8-27B-FP8`，revision `c3a462cc3d38cf351f3b26cbd763469eeb74ef81` |
| 推理精度 | 官方 block-scaled FP8 权重；FP8 KV cache |
| 部署方式 | Docker 双容器：Python 准入代理 + vLLM |
| GPU | 默认显式指定 2 张，TP=2、PP=1；按需扩展，最多 4 张 |
| 上下文上限 | 262,144 tokens，包含输入、历史消息、模板和输出 |
| 引擎最大同时执行序列数 | 4；128K 以上 context 由准入代理限制为同时 1 条 |
| API | 兼容 OpenAI Chat Completions；服务别名 `local-llm` |
| 网络 | 宿主仅绑定 `127.0.0.1:18000` 到准入代理；vLLM 只连接专用 Docker 内网 |
| 访问控制 | API key；真实密钥保存在本地，文档仅给出变量名 |
| 运行记录 | 配置、镜像摘要、权重 revision、启动日志和评测结果 |

首期不包含训练、微调、知识库检索、联网搜索、自动执行工具、图片或视频接口、Web UI。模型自身的多模态能力与本项目首期提供的文本服务范围分别记录。

## 2. 已知环境与待检查项

以下综合 2026-11-14 至 2026-11-15 的检查结果。空闲资源会变化，启动前需要重新检查。

| 项目 | 已知状态 |
| --- | --- |
| 系统 | Ubuntu 22.04.5 LTS，Linux `6.8.0-94-generic`，x86_64 |
| 本机 GPU 总数 | 8 张 NVIDIA GeForce RTX 5090，索引 0–7 |
| 单卡驱动报告显存 | 32,607 MiB，约 31.84 GiB |
| 本项目默认 GPU 占用 | 2 张，驱动报告显存合计约 63.69 GiB |
| 本项目可调度 GPU 上限 | 4 张，驱动报告显存合计约 127.37 GiB |
| NVIDIA 驱动 | `580.126.20`；沙箱外 `nvidia-smi` 查询成功 |
| CPU | 256 个逻辑 CPU |
| 主机内存 | 约 503.6 GiB |
| 项目所在文件系统可用空间 | 部署后约 362 GiB |
| Docker 客户端 | `29.3.0` |
| Docker Compose | `v5.1.0` |
| Docker / containerd 服务 | 均为 `active / running`，开机启用 |
| 系统 Python | `3.10.12`；首期推理依赖由容器提供 |
| Docker 守护进程访问 | 账号 `chr` 已加入 `docker` 组，服务端 `29.3.0` 可访问 |
| 现有容器和镜像 | 现有 7 个容器，其中 6 个运行、1 个停止；25 个镜像标签 |
| Docker 数据目录 | `/data/docker`，所在文件系统剩余约 3593.6 GiB |
| Docker 运行时 | 默认 `runc`；已注册 `nvidia`，服务容器通过该 runtime 启动 |
| Docker live restore | 未启用；两个运行中容器的重启策略为 `no` |
| NVIDIA Container Toolkit | `1.20.1` 已安装并完成 Docker runtime 注册；CDI spec 同时存在，但服务不使用 CDI |
| 项目宿主端口 | `8000` 已被占用，默认改为检查时空闲的 `18000` |
| GPU 负载与选卡 | 服务只使用 GPU 0、1；GPU 2–7 无本项目显存占用，UUID 和拓扑记录在 `reports/model-and-image-selection-2026-11-15.md` |
| 容器内 CUDA / PyTorch / vLLM | CUDA 13.0、PyTorch `2.13.0+cu130`、vLLM `0.1.dev19754+g3a0914114`；两张卡的 SM120 矩阵运算通过 |

沙箱内 `nvidia-smi` 曾无法访问驱动，沙箱外检查成功。因此不能将沙箱内的错误认定为宿主机驱动故障。

首次检查确认账号没有套接字权限；用户加入 `docker` 组后，复查已成功读取容器、镜像、运行时清单和数据目录。组变更前启动的检查进程通过 `sg docker` 获得新组身份。宿主 Docker 可访问不能替代 GPU 容器验证；完整结果见 [Docker 环境检查报告](reports/docker-environment-2026-11-14.md)。

默认部署配置只授予选定的 2 张 GPU。README 中的 `0,1` 仅用于说明命令，实施时在可调度范围内根据占用和拓扑选择，随后记录 GPU UUID。扩展时本项目合计最多使用 4 张；不得默认使用本机全部 8 张卡，也不得停止不属于本项目的进程。

## 3. 模型选型

### 3.1 首期基线：Qwen3.8-27B FP8

选择官方 `Qwen/Qwen3.8-27B-FP8` 作为首期基线。它是 block-scaled FP8 checkpoint，官方 vLLM recipe 的 `2×RTX 5090` 路线采用 FP8 权重与 FP8 KV cache，并在 SM120 上验证了对应算子路径。模型支持文本、图像和视频输入；本项目首期通过 `--language-model-only` 只启用文本推理。[R1][R3][R13]

本机下载的 FP8 模型顶层文件合计 `30,890,041,705` bytes，约 28.77 GiB / 30.89 GB；BF16 仓库约 55.6 GB。选择 FP8 使双卡释放更多显存给 KV cache、CUDA graphs 和运行缓冲，同时沿用官方针对 5090 双卡的推荐精度。显存仍受上下文、并发、激活、CUDA graphs、运行缓冲和并行方式影响。[R2][R4][R13]

TP=2 是双卡单实例的验证配置。当前使用 FP8、FP8 KV cache 和模型原生的 256K 总上下文；短请求可以并发，满 256K 请求受 KV pool 容量限制。配置选择遵循以下顺序：

- 双卡 FP8、TP=2：首期默认；通过功能、业务质量、上下文和稳定性验收后保持双卡。
- 双卡 BF16、TP=2：作为质量对照按需验证。BF16 权重约 51.7 GiB，会显著减少可用 KV 空间，不作为默认生产配置。
- 四卡单实例或两个双卡实例：仅在第 5 节的扩展条件满足时评估，不作为默认基线或必做对照。

本机 `nvidia-smi topo -m` 对所有 GPU 对显示 `SYS`，没有 NVLink 直连标记；TP=2 的实际通信开销需通过启动日志和请求延迟实测。最终方案依据本机拓扑和实测决定。[R5]

实际启动结果：TP=2 和 NCCL `2.30.7` 工作正常；每卡模型加载约占 14.18–14.20 GiB。模型配置原生声明 `max_position_embeddings=262144`，当前将 `max-model-len` 设为同值，无需额外 YaRN。`GPU_MEMORY_UTILIZATION=0.65` 下，KV pool 为 271,183 token，对满 262,144 token 请求的名义并发为 1.03。启动时每卡占用约 20,503–20,511 MiB、保留约 11.6 GiB；近 256K 请求运行后临时占用升至约 21,000 MiB，仍保留约 11 GiB。SM120 的 SymmMem 和 GPU P2P 测试不可用，vLLM 的 custom allreduce 回退到 PyNCCL；这是后续通信优化与四卡评估的关键事实。

### 3.2 后续候选：Qwen3.5-122B-A10B-NVFP4

候选仓库为 `nvidia/Qwen3.5-122B-A10B-NVFP4`，用于与首期模型比较业务质量。它是总参数约 122B、每 token 激活约 10B 的 MoE 模型；激活参数量不能作为完整权重显存的估算依据。[R6]

核查时仓库文件总量约 83.5 GB。实际部署需考虑分片均衡、量化元数据、非量化层、缓存及临时缓冲；不能仅按 `122B × 4bit` 推断可用上下文和并发。[R7]

该模型卡的测试硬件为 B200，给出的量化参数包括 `modelopt_fp4`。这不能作为“四张 5090 已验证可运行”的证据。候选进入实施前需要确认当前镜像在 5090 / SM120 上支持对应 MoE、NVFP4 和通信路径。[R6]

首期不同时下载或常驻两个大模型。该候选属于四卡扩展路线，不作为首期双卡默认模型；只有基线完成、业务质量确有需要且磁盘预算复核后再引入。

## 4. 部署架构

```mermaid
flowchart LR
    C["本机客户端"] -->|"HTTP + API key"| P["127.0.0.1:18000"]
    P --> A["Docker / admission proxy\n128K+ 长请求并发 1\n队列 2"]
    A --> V["Docker / vLLM\nlocal-llm"]
    V --> G["显式分配的 2 张 RTX 5090\n默认 TP=2，最多按需扩至 4 张"]
    W["项目 models/\n固定 revision，只读挂载"] --> V
    V --> K["项目 cache/\n下载与编译缓存"]
    V --> O["Docker 日志 / 项目 reports/"]
```

选择 Docker 是为了将推理依赖与系统 Python 分开管理。服务使用 vLLM 官方镜像和兼容 OpenAI 的接口，当前由脚本化 Docker CLI 管理。GPU 通过已注册的 `nvidia` runtime 和 `NVIDIA_VISIBLE_DEVICES=0,1` 注入。此前 Docker `29.3.0` 在自动化调用路径中处理 `--gpus device=0,1` 时出现过 `cannot set both Count and DeviceIDs`，因此最终不使用该参数，也不依赖 CDI。NVIDIA 容器 GPU 接入仍是前提。[R4][R8]

准入代理和 vLLM 共同连接 `llm-deployment-net`。vLLM 监听容器名 `llm-deployment-api:8000`，不发布宿主端口；准入代理对外发布 `127.0.0.1:18000`。宿主 `8000` 已有监听，项目使用另一个检查时空闲的端口，不变更现有进程。后续需要内网访问时，再修改准入代理的宿主绑定地址并验证访问控制。

## 5. GPU 与内存规划

实施前记录 `nvidia-smi`、GPU UUID、现有进程和 `nvidia-smi topo -m` 的结果。在有条件时补充 CUDA / NCCL 通信测试；拓扑表不能替代实际的传输带宽测试。

容器默认只传入选定的 2 张 GPU，其余可调度 GPU 不传入、不加载权重，也不自动启动第二个实例。容器内设备会重新编号，模型进程不得把宿主机索引与容器内索引混用。选卡结果记录到部署报告，以 UUID 作为稳定身份。

首期设置：

| 参数 | 初始值 | 调整依据 |
| --- | --- | --- |
| `tensor-parallel-size` | `2` | 双卡优先；满足扩展条件后才评估四卡 |
| `pipeline-parallel-size` | `1` | PP 对照需要验证当前模型实现支持 |
| `dtype` | `auto` | 读取 FP8 checkpoint 的量化配置 |
| `gpu-memory-utilization` | `0.65` | 覆盖 1 条满 256K 序列、保留短请求并发空间，并给其他进程留约 11 GiB/卡 |
| `max-model-len` | `262144` | 模型原生的总序列长度上限 |
| `max-num-seqs` | `4` | 引擎执行序列上限 |
| `max-num-batched-tokens` | `4096` | 初始调度预算；长输入需验证分块预填充 |
| `kv-cache-dtype` | `fp8` | 官方 5090 双卡 recipe；减少 KV cache 显存占用 |
| 推理解析器 | `qwen3` | 按官方 recipe 配置，验收实际响应字段 |
| 多模态 | `language-model-only` | 首期只提供文本接口 |
| 实测 KV cache | `271,183` tokens | 0.65 当前配置；256K 请求的名义并发为 1.03 |
| 实测每卡显存 | 约 `20,503–21,029 MiB` | 启动时较低，长上下文运行后临时分配略增；剩余约 11.0–11.6 GiB |
| 引擎初始化 | `0.90` 基线为冷启动 `117.47 s`；缓存复用 `10.64 s` | 冷启动编译 `108.06 s`；缓存复用编译 `2.65 s` |

模型长度上限与批次 token 预算是不同参数。部署时验证选定版本的分块预填充行为，确保长请求能分块处理；不能把批次预算当作输入长度上限。[R3][R9]

显存不足时先依据日志区分权重加载、缓存分配和 CUDA graph 捕获阶段，再调整并发、上下文或图捕获策略。不得把降低 `gpu-memory-utilization` 当成所有 OOM 的通用修复。

双卡是否足够，以第 9 节的功能、质量、上下文和稳定性验收为准。当前目标包含一条满 256K 序列和最多 4 条普通短序列的调度上限；`max-num-seqs=4` 不表示 4 条满 256K 序列可同时执行。若业务要求多条满 256K 请求并发，需要提高显存利用率或评估四卡，并重新验收。

### 5.1 空闲释放与快速唤醒

GPU 0、1 是共用设备，长期空转占用会挤占他人可用显存。项目使用 vLLM sleep mode（level 1）释放显存，由准入代理按空闲时间和请求到达自动切换，不终止进程：

| 项目 | 设计 | 实测 |
| --- | --- | --- |
| 触发方式 | 连续 `IDLE_SLEEP_SECONDS` 无推理请求且无在途请求 | 默认 300 秒 |
| 释放机制 | `/sleep?level=1&mode=wait`：权重备份到宿主内存，KV cache 丢弃 | 每卡 `20,557 → 1,657 MiB` |
| 恢复机制 | 请求到达时 `wake_up`，拷回权重、重建 KV、重初始化 FP8 KV scale | `0.61–0.66 s` |
| 唤醒预检 | 唤醒前 `nvidia-smi` 查空闲显存，低于 `MIN_FREE_MIB_PER_GPU` 就不唤醒 | 不足时 `503 engine_wake_skipped`，邻居释放后自动恢复 |
| 唤醒失败 | OOM 会把引擎卡在不可恢复态，代理熔断锁 `failed` 并告警 | 需重启后端容器 |
| 休眠耗时 | 首次需 pin 约 29 GiB 宿主内存 | 首次 `16 s`，后续 `0.66–0.70 s` |
| 端到端影响 | 客户端无感，仅首次请求多等一次唤醒 | 休眠状态调用 `0.86 s` |
| 质量 | 唤醒后重跑 40 项核心集与 256K 检索 | `38/40`（同基线），`2/2` |

只使用 level 1。level 0 不释放显存；level 2 丢弃权重，`wake_up` 无法恢复。`SLEEP_LEVEL` 由 `start.sh` 和代理双重校验，非 1 直接拒绝启动。

sleep mode 依赖 vLLM 的 dev 路由，`start.sh` 注入 `VLLM_SERVER_DEV_MODE=1`。这些路由不校验 API key，且同批挂载了 `/collective_rpc`、`/update_weights` 等控制端点，因此必须同时满足：vLLM 不发布宿主端口；准入代理用 `INTERNAL_ONLY_ENDPOINTS` 拒绝表按规范化路径拦截全部 dev 路由。升级 vLLM 后要同步维护该表并重跑 `tests/test_admission_proxy.py`。

已知边界：每卡保留约 `1.6 GiB` CUDA 上下文与 NCCL 缓冲，无法归还。唤醒要在基线上重新映射约 `18.9 GiB/卡`，若休眠期间这部分被邻居占用，`wake_up` 会中途 OOM 并把引擎卡在不可恢复状态（实测：空闲 17.6 GiB 时唤醒即卡死，残留约 31.9 GiB/卡，`/sleep` 也返回 500，只能重启容器）。因此代理用 `MIN_FREE_MIB_PER_GPU`（默认 20000）做唤醒前预检：空闲不足就不唤醒，保持干净休眠并返回 `503 engine_wake_skipped`，等邻居释放后自动恢复；万一仍 OOM 则熔断锁为 `failed` 态并告警。KV 与前缀缓存随休眠失效，唤醒后首个长请求需重新预填充。共用的前提仍是 GPU 0、1 的显存约定优先给本项目唤醒使用。完整实测见 [空闲释放显卡报告](reports/idle-gpu-release-2026-11-17.md)。

只有出现以下情况之一时，才评估扩展至 4 张卡：

- 双卡的缓存或运行显存无法满足实际要求，且可接受的 FP8 或其他缓存策略仍未解决。
- 业务质量需要更大的模型，所选模型的完整 GPU 部署超出双卡容量。
- 双卡未达到已经明确的延迟或吞吐目标，调优后仍不满足；根据瓶颈选择四卡单实例或两个双卡实例。

首轮双卡小样本基线已经形成，但业务延迟目标仍需结合真实输入输出长度确定，不因此默认启用四卡。扩展前记录双卡未通过的指标、瓶颈和预期收益；扩展后重新验收并记录实际卡数。双卡已经满足需求时，不为用满预算而增加 GPU。

## 6. 版本、模型与磁盘管理

### 6.1 版本锁定

| 项目 | 规则 |
| --- | --- |
| 候选镜像 | `vllm/vllm-openai:qwen38` |
| linux/amd64 manifest | `sha256:d392f621bb3e372ecc09f0b0cb88099afe9fa05d37a0450de45eeb8c12b6787e` |
| 模型权重 | `Qwen/Qwen3.8-27B-FP8@c3a462cc3d38cf351f3b26cbd763469eeb74ef81`，下载目录与之对应 |
| 容器依赖 | vLLM `0.1.dev19754+g3a0914114`、PyTorch `2.13.0+cu130`、CUDA `13.0`、Transformers `5.15.0` |
| 5090 支持 | 容器默认可见正确的 2 张 GPU，完成 SM120 算子和双卡推理验证；扩展后另验四卡 |
| 驱动匹配 | 根据选定镜像 CUDA 要求验证现有驱动；不预设需要升级 |

Qwen3.8 官方 recipe 给出了 Transformers `>=5.8.0` 的依赖要求，并包含 RTX 5090 的部署说明。这些是镜像选择依据；本项目仍须实测，不能把其他机器的结果写为本机结果。[R3]

`qwen38`、`latest` 和 `nightly` 都不能代替最终镜像摘要。镜像摘要和模型 SHA 已写入 `.env.example`；本机实施值保存在权限 `600` 的 `.env`。

### 6.2 项目文件规划

当前包含文档、环境报告、镜像/模型选择报告、部署与质量报告、性能结果，以及镜像导入、模型下载、启动、等待、停止、空闲释放、接口验收、基准测试和质量门禁脚本。真实业务测试集放在 `tests/quality/`。当前脚本化 Docker CLI 已通过重建和验收；多模型实例通过 `profiles/<name>.env` 管理（`LLM_PROFILE` 选择，`scripts/profile.sh` 汇总状态与操作），Compose 仍不是运行前提：

```text
llm-deployment/
├── README.md
├── SPEC.md
├── .env.example                 # 配置字段，无真实密钥
├── .env                         # 本地配置，权限 600，不提交
├── .secrets.env                 # 共享密钥，权限 600，不提交
├── .gitignore                   # 排除密钥、权重、缓存和日志
├── profiles/                    # 多模型实例配置（不含密钥）
├── models/                      # 固定 revision 的模型文件
├── cache/                       # 下载缓存和编译缓存
├── scripts/                     # Toolkit、模型、启动、性能、质量和验收入口
├── tests/quality/               # 40 项通用质量集和真实业务集说明
└── reports/                     # 部署、验证、性能和选择记录
    ├── container-attribution-2026-11-14.md
    ├── container-attribution-evidence-2026-11-14.json
    ├── container-deletion-manifest-2026-11-14.json
    ├── container-deletion-result-2026-11-14.json
    ├── docker-environment-2026-11-14.md
    ├── model-and-image-selection-2026-11-15.md
    ├── deployment-report-2026-11-15.md
    ├── quality-report-2026-11-15.md
    └── benchmarks/
```

所有项目生成文件默认放在本目录。Docker 镜像由宿主 Docker 服务管理，存储位置和空间需另外检查；容器可写层中的少量临时文件同样由 Docker 管理。

FP8 模型文件约 28.77 GiB，但首次部署仍建议项目文件系统至少有 80 GiB 可用空间，为临时镜像 tar、模型、Hugging Face 缓存和编译缓存留余量；Docker 数据目录另有约 3.6 TiB 可用。下载不并存多份相同 revision 的完整副本。[R10]

## 7. 实施顺序

| 阶段 | 工作 | 通过条件 |
| --- | --- | --- |
| P0：文档 | 输出本规格和 README | 部署选择、假设和待检查项明确 |
| P1：宿主预检 | 检查 Docker、Toolkit、GPU 负载、拓扑、端口和磁盘 | 在最多 4 张可调度卡中选定 2 张，容器仅可见所选设备 |
| P2：镜像验证 | 拉取候选镜像，检查依赖、CUDA 和 SM120 | 基础张量运算成功；记录镜像摘要 |
| P3：权重准备 | 固定模型 revision，下载到 `models/` | 下载完成，配置、tokenizer 和权重分片完整 |
| P4：启动基线 | 使用双卡参数启动服务 | 健康检查成功，模型可调用 |
| P5：功能与负载 | 执行第 9 节验收 | 生成测试报告，问题有明确记录 |
| P6：固化配置 | 输出 Compose、配置模板和操作脚本 | 可使用相同版本重新启动并通过冒烟验证 |
| P7：按需优化与扩展 | 优先双卡量化和推理调优；满足扩展条件后再评估四卡或 122B 候选 | 在满足业务质量、延迟和吞吐要求的方案中优先使用更少 GPU |

P0–P4 已完成。P5 已完成接口冒烟、16K/30K 长输入、超限请求、40 项通用质量门禁和并发 1/2/4 的小样本性能基线；至少 100 请求/并发档、真实业务样本和 30 分钟稳定性仍待完成。P6 已通过脚本重建和服务验收；P7 尚未开始，保持双卡运行。

## 8. API 与使用约定

| 项目 | 约定 |
| --- | --- |
| 基础地址 | `http://127.0.0.1:18000/v1` |
| 模型别名 | `local-llm` |
| 健康检查 | `GET /health` |
| 准入状态 | `GET /admission/stats` |
| 模型列表 | `GET /v1/models` |
| 对话 | `POST /v1/chat/completions` |
| 补全 | `POST /v1/completions` |
| 流式响应 | `stream: true`，验收事件和结束标记 |
| 鉴权 | `/v1/*` 使用 `Authorization: Bearer ...`；单独验证健康接口行为 |
| 首次冒烟输出预算 | `max_tokens: 512` |
| 思考模式 | 首次冒烟关闭，后续单独验证开启模式 |

vLLM 提供上述兼容接口，但不据此承诺实现 OpenAI 的全部接口或参数。[R11]

准入代理把达到 `LONG_REQUEST_THRESHOLD_TOKENS` 的 context 定义为长请求，默认阈值为 131,072。context 由聊天模板后的输入 token 加请求声明的最大输出 token 估算。长请求同时最多运行 1 条，额外请求进入容量为 2 的先进先出队列，队列满或等待超过 900 秒返回 HTTP 429。短请求不占用长请求槽。

`/v1/messages` 和 `/v1/responses` 保守地全部按单路长请求处理。可能绕过单请求队列的 `/v1/chat/completions/batch`、`/invocations`、`/generative_scoring` 和 `/inference/v1/generate` 返回 HTTP 501。项目对外的受支持生成入口是 `/v1/chat/completions` 和 `/v1/completions`。

Qwen3.8 默认启用思考，官方给出的关闭方式为 `chat_template_kwargs.enable_thinking=false`。冒烟测试使用该设置，避免短输出预算在形成最终答案前用尽；思考模式测试另设输出预算，并记录解析后的实际字段。[R1]

相同请求的总长度受 `max-model-len` 限制。应用需给输出预留空间，不自动截断用户输入；超限时验收清晰的客户端错误。

## 9. 验收标准

### 9.1 必须通过

| 验收项 | 方法与要求 |
| --- | --- |
| GPU 范围 | 默认容器仅可见选定 2 张卡，本项目进程不出现在其他 GPU 上；如扩展，记录原因且合计不超过 4 张 |
| 版本记录 | 能追溯镜像摘要、模型 SHA、GPU UUID 和启动参数 |
| 服务就绪 | 模型完成加载后，健康检查连续 3 次成功 |
| 模型列表 | 返回 `local-llm`，与调用请求一致 |
| 长请求准入 | 128K+ context 同时只运行 1 条；第三、第四个长请求按配置排队或返回 429；短请求不被长请求队列阻塞 |
| 状态可观测 | `/admission/stats` 返回当前长请求数、排队数、队列拒绝数和超时数 |
| 鉴权 | 正确 key 可访问；缺失或错误 key 的受保护接口请求被拒绝 |
| 文本冒烟 | 20 条中文、5 条英文、5 条基础代码提示词均返回非空最终答案 |
| 流式响应 | 返回可解析事件，正常结束，无中途断流 |
| 思考开关 | 关闭时可得到最终答案；开启时验证当前实现的响应字段和输出预算 |
| 长输入 | 使用模型 tokenizer 构造 16K、30K 和近 256K token 输入，各预留输出预算，完成检索 |
| 超限输入 | 明确超出 262,144 总 token 预算的请求得到可解释的 4xx，服务继续正常工作 |
| 并发稳定性 | 并发 1、2、4，各完成至少 100 个合法请求，正常请求无服务端失败 |
| 持续运行 | 并发 4、约 2K 输入 / 最多 512 输出，连续 30 分钟，无 OOM 或驱动错误 |
| 可恢复性 | 停止并重启本项目容器后，重新通过健康和对话冒烟验证 |

文本冒烟是服务可用性验收。业务质量另行评估，不能以“有输出”认定回答正确。准备至少 30 条真实业务问题，覆盖准确性、约束遵守和必要的代码可运行性，记录人工评语；没有业务样本时保持“质量待评估”状态。

### 9.2 性能报告

性能报告记录实际使用的 GPU 数、UUID，以及并发 1、2、4 下的首 token 延迟 TTFT、完整响应时延、单请求生成速度、总输出吞吐和显存峰值。长输入增加预填充耗时观察。首期只要求双卡测试；四卡对照由扩展条件触发。

每组测试记录输入 / 输出 token 数、是否流式、思考开关、采样参数、预热状态和缓存命中情况。区分每请求速度与服务总吞吐，不把输入 token 计入生成速度。

2026-11-15 首轮基线使用随机 512 输入、固定 128 输出、温度 0、每档 8 个请求和 1 个预热请求。下表是 `GPU_MEMORY_UTILIZATION=0.90` 的初始结果：

| 并发 | 成功/失败 | 输出吞吐 tok/s | 平均 TTFT ms | P50 TPOT ms | 平均端到端 ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 / 0 | 68.5 | 106.3 | 13.63 | 1868.5 |
| 2 | 8 / 0 | 122.4 | 158.1 | 15.18 | 2087.6 |
| 4 | 8 / 0 | 221.9 | 316.3 | 15.13 | 2302.4 |

启用 256K 后，用并发 4、20 请求的 512 输入/128 输出口径复测得到输出吞吐 `219.27 tok/s`、平均 TTFT `322.56 ms`、P50 TPOT `15.23 ms`、平均端到端时延 `2332.94 ms`，无失败请求。32K 配置下同一短请求口径为 `222.75 tok/s`，差异约 1.6%，属于小样本运行波动。近 256K 检索单独测试为 261,919 prompt tokens、8 output tokens、约 89.64 秒。完整口径与原始 JSON 见 [256K 验证报告](reports/context-256k-validation-2026-11-15.md) 和 [部署报告](reports/deployment-report-2026-11-15.md)。

### 9.3 通用质量门禁

`tests/quality/core.json` 包含 40 项通用业务质量案例，覆盖中文与英文指令、抽取、摘要、事实约束、隐私、Prompt injection、金额和政策判断、JSON Schema、工具调用、Python/SQL、长上下文和思考模式。

| 配置 | 结果 | 已知失败 |
| --- | ---: | --- |
| FP8 KV，0.90，第一次 | 38/40，95% | 金额算错；英文精确句点未遵守 |
| FP8 KV，0.90，完全重复 | 38/40，95% | 相同 |
| BF16 KV，0.90 | 38/40，95% | 相同 |
| FP8 KV，0.65，原 360 token 歧义预算 | 37/40，92.5%，运行两次 | 另有一项回答正确但未在预算内结束 |
| FP8 KV，0.65，歧义预算修正为 512 token | 38/40，95% | 与 0.90 相同的两个失败 |
| FP8 KV，0.65，256K 上限 | 38/40，95% | 与 0.90 相同的两个失败 |

歧义案例实际提出了正确澄清问题，0.65 下模型采用了更长的表达，旧的 360 token 预算在第 367 个生成 token 前截断。将这一项的预算调整为 512 后自然结束并通过；测试集和报告保留这一口径变化。16K 和 30K token 检索正确；近 256K 用例以 261,919 prompt tokens 和 8 output tokens 正确检索隐藏信息；超过 262,144 总预算的请求返回 HTTP 400；5 个 Python 沙箱单测全部通过，工具调用和 JSON Schema 全部通过。

当前结论是“通用业务可用基础已建立”，不是“真实业务质量已验收”。上线前仍需加入脱敏业务样本和人工评分。金额类结果必须由确定性程序复算，精确标点和枚举必须有 Schema 或服务端校验。完整结果见 [质量报告](reports/quality-report-2026-11-15.md)。

## 10. 运维与回退

容器名称固定为 `llm-deployment-api` 和 `llm-admission-proxy`，两个容器都设置 `unless-stopped`、健康检查和日志轮转。健康探测允许模型加载和编译时间，不因首次启动较慢反复重启。

准入参数保存在 `.env` 并注入代理容器。修改阈值、队列或超时后，使用 `scripts/start.sh --proxy-only` 重建代理；该操作不卸载模型，也不重启 vLLM。Docker 容器环境变量不会随 `docker restart` 更新，因此不能用单纯 restart 应用配置变更。

宿主已有 5 个运行中容器，Docker `LiveRestoreEnabled=false`，其中两个容器的重启策略为 `no`。NVIDIA 运行时配置涉及 Docker 重启时，应安排维护窗口和现有服务恢复，不能直接重启共享 Docker 服务。[R12]

模型目录只读挂载，缓存目录可写。API key 通过 `VLLM_API_KEY` 环境变量传入，避免当前 vLLM 把 CLI `--api-key` 明文写入 `non-default args` 日志；部署时已轮换一次 key，旧容器日志已随容器删除。部署报告保存启动参数时仍需对密钥脱敏。

共用的 GPU 0、1 默认在空闲后释放显存（sleep mode level 1），由准入代理自动休眠与唤醒。运维入口为 `scripts/power.sh status|sleep|wake`，对应代理的 `/admission/stats`、`/admission/sleep`、`/admission/wake`。紧急让卡时可直接 `power.sh sleep`；它在有在途请求时返回 `409`，不会截断正在生成的请求。

每次改变模型、镜像、量化格式或并行方式，保存前一版本的配置和报告。出现启动失败或质量回退时：

1. 保存当前错误日志和版本信息。
2. 停止本项目容器，释放本项目 GPU 资源。
3. 使用前一组镜像摘要、模型 revision 和参数重新启动。
4. 运行健康检查和对话冒烟，确认恢复。

首期已验证的运行版本是当前镜像摘要、模型 revision、双卡 `.env` 和 `scripts/start.sh`。配置变化后若失败，先停止本项目容器，再用这些锁定值和 `scripts/start.sh` 重建；模型和编译缓存保留。

停止或删除本项目容器不删除模型权重。权重、缓存和 Docker 镜像的清理单独处理，避免影响宿主机其他工作负载。

## 11. 尚待实施验证的事项

| 事项 | 当前处理方式 |
| --- | --- |
| 真实业务和人数 | 通用 40 项质量门禁已完成；仍需 30–100 条脱敏业务样本、业务人工评分和真实并发目标 |
| 双卡的具体选择 | 已选 GPU 0、1；GPU 2–7 未分配给容器 |
| Docker 与 Toolkit | 已完成 Toolkit `1.20.1`、`nvidia` runtime、双卡 SM120 和 TP=2 验证；服务不使用 CDI |
| 项目端口 | 宿主 `127.0.0.1:18000` 指向准入代理；vLLM 仅在 Docker 内网监听 `8000` |
| 事务 | 当前处理方式 |
| --- | --- |
| 长请求并发 | 已实现 128K+ context 单路执行、2 个排队位置和 900 秒等待上限；128K 边界和短请求并发测试通过 |
| 空闲释放 | 已实现 sleep mode level 1：空闲 300 秒自动释放，请求自动唤醒；休眠 `0.7 s`、唤醒 `0.65 s`，唤醒后质量与 256K 检索通过 |
| 镜像与依赖版本 | 镜像标签、linux/amd64 digest 和容器内依赖版本均已固定记录 |
| 权重 revision | 已固定为 `c3a462cc3d38cf351f3b26cbd763469eeb74ef81` |
| 双卡 FP8 的缓存余量 | 当前 0.65、256K 配置测得 271,183 token KV pool 和每卡约 20.5 GiB 占用；满 256K 并发为 1.03 |
| 显存利用率调优 | 已完成 0.90 到 0.65 的调整；质量、四并发、健康和鉴权复测通过，每卡保留约 11.0–11.6 GiB 空闲 |
| TP 与 PP 的实际表现 | TP=2、PP=1 已成功；P2P/SymmMem 不可用并回退 PyNCCL，四卡收益尚未验证 |
| 122B NVFP4 在本机的支持 | 作为按需四卡候选独立验证，不影响首期双卡基线的交付 |
| Web UI、RAG、内网访问 | 作为后续扩展，有需求后再制定相应配置 |

## 12. 官方资料

资料核查日期：2026-11-14。以下资料用于支持模型事实和框架用法，不能代替本机测试报告；动态页面后续可能变化。

| 编号 | 来源与用途 | 地址 |
| --- | --- | --- |
| R1 | Qwen 官方模型卡：模型、思考开关和使用方式 | `https://huggingface.co/Qwen/Qwen3.8-27B` |
| R2 | 官方 FP8 模型文件：首期下载容量 | `https://huggingface.co/Qwen/Qwen3.8-27B-FP8/tree/main` |
| R3 | vLLM Qwen3.8 recipe：候选镜像、依赖和 5090 配置 | `https://recipes.vllm.ai/Qwen/Qwen3.8-27B` |
| R4 | vLLM Docker：容器运行、缓存和依赖 | `https://docs.vllm.ai/en/latest/deployment/docker/` |
| R5 | vLLM 并行与扩展：TP / PP 的选择 | `https://docs.vllm.ai/en/latest/serving/parallelism_scaling/` |
| R6 | NVIDIA 122B NVFP4 模型卡：架构、量化及测试硬件 | `https://huggingface.co/nvidia/Qwen3.5-122B-A10B-NVFP4` |
| R7 | NVIDIA 122B NVFP4 文件：候选下载容量 | `https://huggingface.co/nvidia/Qwen3.5-122B-A10B-NVFP4/tree/main` |
| R8 | NVIDIA Container Toolkit：安装与容器运行时配置 | `https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html` |
| R9 | vLLM 引擎参数：上下文、缓存和调度参数 | `https://docs.vllm.ai/en/latest/cli/serve/` |
| R10 | Hugging Face 下载工具：revision 与本地文件管理 | `https://huggingface.co/docs/huggingface_hub/guides/download` |
| R11 | vLLM API：兼容 OpenAI 的服务接口 | `https://docs.vllm.ai/en/latest/serving/openai_compatible_server/` |
| R12 | Docker live restore：守护进程停止时的容器行为 | `https://docs.docker.com/engine/daemon/live-restore/` |
| R13 | Qwen3.8-27B FP8 官方模型仓库：量化 checkpoint 和 revision | `https://huggingface.co/Qwen/Qwen3.8-27B-FP8` |
