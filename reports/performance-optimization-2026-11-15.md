# 双 RTX 5090 部署 Qwen3.8-27B 性能优化方案

日期：2026-11-15，Asia/Shanghai  
对象：本项目的 `Qwen/Qwen3.8-27B-FP8`、两张 32 GB RTX 5090、Docker + vLLM 文本推理服务  
检查方式：阅读配置、脚本、模型配置和既有测试原始 JSON；只读复核 GPU、运行容器、引擎日志、已安装源码及 `/health`、`/metrics`。  
实施状态：本轮交付优化文档，未修改运行参数、重启服务或执行新的负载测试。下文所有优化配置均为待验证候选，没有宣称已经获得提速。

## 1. 判断与实施优先级

**当前项目可以继续优化。建议保持双卡，以完善基准、长短请求调度、批处理和 NUMA 绑定为第一阶段，以内置 MTP 为第二阶段；只有实测证明跨卡开销明显时，再比较 PP 或 NVFP4 单卡双实例。**

项目已经采用 FP8 权重、FP8 KV、连续批处理所需的 vLLM 服务、Chunked Prefill、Prefix Caching、CUDA graphs 和持久化编译缓存。这些应作为对照基线保留。优化需要分别回答三个问题：首个 token 能否更快、每个请求生成能否更快、在可接受延迟下能否完成更多请求。显存占用更高不等于这三个指标都会改善。

| 优先级 | 建议 | 对应问题 | 当前判断 |
| --- | --- | --- | --- |
| P0 | 固定运行版本和测试口径，补齐当前配置的并发 1/2/4 基线 | 旧结果样本少、部分来自不同显存配置 | 必做；先确保后续改动可比较 |
| P1 | 长短请求分级准入，复用稳定前缀，按任务控制思考与输出长度 | 256K 请求影响短请求排队；重复输入被重新计算 | 优先实施应用侧策略 |
| P1 | 分阶段测试批次预算和执行序列数 | 当前只允许 4 条执行序列，批次预算为 4096 | 有调优空间，收益取决于负载 |
| P1 | 验证每个 GPU worker 的 NUMA 绑定 | P2P 不可用，主机内存和 CPU 位置可能影响通信 | 当前镜像支持相关参数，值得对照 |
| P2 | 在相同 FP8 权重下测试 MTP，草稿 token 数 1/2/3 | 低并发、长输出的解码速度 | 权重和引擎具备入口；尚未在本机运行验证 |
| P2 | 按 KV 压力逐步提高显存预算 | 长请求并发或缓存频繁被驱逐 | 容量优化，不能当作必然的短请求提速 |
| P3 | 比较 TP=2 与 TP=1、PP=2 | 无 P2P 的跨卡同步开销 | 当前模型源码声明支持 PP，但需修改脚本并实测 |
| P3 | 比较 NVFP4 TP=2 与两个 NVFP4 TP=1 实例 | 降低权重带宽和跨卡通信成本 | 需重新验收量化质量、显存和长上下文 |

本方案只使用 GPU 0、1。更换并行方式时也在这两张卡上依次进行，沿用项目的资源边界。

## 2. 当前项目的事实基线

### 2.1 配置与运行状态

| 项目 | 本次核查结果 |
| --- | --- |
| 模型 | `Qwen/Qwen3.8-27B-FP8` |
| 模型 revision | `c3a462cc3d38cf351f3b26cbd763469eeb74ef81` |
| 架构 | `Qwen3_5ForConditionalGeneration`；名称属于 Qwen3.8，内部沿用 Qwen3.5 架构实现 |
| Attention 结构 | 64 层：48 层 linear attention / GDN、16 层 full attention |
| 原生上下文 | 262,144 token；当前无需额外修改 RoPE |
| 量化 | block-scaled FP8，E4M3，动态激活，权重 block 为 `128×128` |
| MTP | 配置声明 1 层，权重索引包含 22 个 MTP 张量条目；引擎当前 `speculative_config=None` |
| 镜像标签 | `vllm/vllm-openai:qwen38` |
| 记录的 linux/amd64 manifest digest | `sha256:d392f621bb3e372ecc09f0b0cb88099afe9fa05d37a0450de45eeb8c12b6787e` |
| 运行容器实际 image ID | `sha256:08907901e3d9e731e54b0b8fe868bd75645e66a0586c182a3757c13f1ece067a`，与工件校验记录一致 |
| 实装版本 | vLLM `0.1.dev19754+g3a0914114`、PyTorch `2.13.0+cu130`、Transformers `5.15.0`、FlashInfer `0.6.17` |
| GPU | 宿主 0、1，各 `32607 MiB`，SM120；驱动 `580.126.20` |
| 并行 | TP=2、PP=1 |
| 显存预算 | `GPU_MEMORY_UTILIZATION=0.65` |
| 调度 | `MAX_MODEL_LEN=262144`、`MAX_NUM_SEQS=4`、`MAX_NUM_BATCHED_TOKENS=4096` |
| 已启用 | Chunked Prefill、Prefix Caching、CUDA graphs、文本模式 |
| 当前就绪状态 | 容器运行，`OOMKilled=false`，容器内 `/health` 返回 200 |

以上来自 `.env` 非敏感字段、容器实际参数、本地模型配置和容器包元数据。vLLM 的包版本是开发构建标识，应结合 source commit 和镜像摘要判断兼容性，不能仅按 README 中的“0.26 系列”推断可用功能。

### 2.2 本轮硬件与内核复核

2026-11-15 凌晨的只读快照：

| 项目 | GPU 0 | GPU 1 |
| --- | ---: | ---: |
| 驱动报告已用显存 | 21,029 MiB | 20,991 MiB |
| 驱动报告空闲显存 | 11,081 MiB | 11,119 MiB |
| GPU 利用率 | 0% | 0% |
| 温度 | 33°C | 32°C |
| 功率上限 | 575 W | 575 W |
| 空闲时 PCIe 链路 | Gen1 ×16 | Gen1 ×16 |
| 设备报告最大 PCIe 链路 | Gen5 ×16 | Gen5 ×16 |
| NUMA 节点 | 3 | 2 |
| CPU 亲和范围 | `48-63,176-191` | `32-47,160-175` |

显存是整张卡的瞬时读数，不能直接作为本项目单进程的峰值占用。旧报告约 20,511 MiB 的数字属于更早快照。空闲时链路降到 Gen1 与低时钟同时出现，不能据此判定插槽被限制为 PCIe Gen1；应在通信测试期间再测链路速率和吞吐。

两卡之间拓扑为 `SYS`，引擎确认 GPU P2P 测试未通过、custom allreduce 禁用、SymmMem 不支持 SM120，最终使用 PyNCCL。**这些事实提示需要检查通信开销，但尚不能量化“通信占总耗时多少”。** 本轮没有执行 NCCL 性能测试或 profiler。

`lscpu -e=CPU,SOCKET,NODE` 确认节点 2、3 都属于 CPU socket 0。因此不能仅凭 `SYS` 把当前两卡描述为跨两个物理 CPU 插槽；本机为双路 EPYC 9554、8 个 NUMA 节点。

当前实际内核为：

- FP8 Linear：`CutlassFp8BlockScaledMMKernel`。
- Full attention：`FLASHINFER`，日志显示 prefill/decode query 为 BF16、KV 为 FP8。
- GDN prefill：Triton / FLA；GDN decode：Triton。
- Prefix Caching 对应的 Mamba cache mode：`align`。

### 2.3 已有性能结果与局限

原始文件位于 [benchmarks/](benchmarks/)，统一采用随机 512 输入、固定 128 输出、`temperature=0`、`ignore-eos`、一次预热，接口为 `/v1/completions`。

| 服务配置 | 客户端并发 | 请求数 | 总输出 tok/s | 平均 TTFT ms | P99 TTFT ms | P50 TPOT ms | 平均端到端 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.90、32K，历史基线 | 1 | 8 | 68.49 | 106.32 | 146.94 | 13.63 | 1868.47 |
| 0.90、32K，历史基线 | 2 | 8 | 122.40 | 158.08 | 212.26 | 15.18 | 2087.59 |
| 0.90、32K，历史基线 | 4 | 8 | 221.94 | 316.32 | 398.06 | 15.13 | 2302.40 |
| 0.65、32K | 4 | 20 | 222.75 | 310.98 | 390.62 | 15.13 | 2296.44 |
| 0.65、32K，另一轮短测 | 4 | 8 | 210.19 | 312.96 | 387.98 | 17.18 | 2431.37 |
| **0.65、256K，当前配置** | **4** | **20** | **219.27** | **322.56** | **458.63** | **15.23** | **2332.94** |

所有这些短测均无失败请求。当前配置这一组只运行约 11.68 秒；全部历史单组测试约 4.6–15.0 秒。应注意：

1. `219.27 tok/s` 是服务总输出吞吐，不能描述为单个用户的生成速度，也不能把输入 token 加入其中。
2. 当前 0.65、256K 配置缺少同口径的并发 1、2 性能结果，不能直接把历史 0.90 的结果写成当前结果。
3. 8–20 个请求不足以可靠评估 P99，也不足以判定 222.75 与 219.27 的约 1.6% 差异是否显著。
4. `/v1/completions` 的随机 token 压测没有覆盖 Chat template、思考解析、工具参数、真实中文和业务输出分布。
5. 近上限检索的 261,919 输入、8 输出、89.64 秒来自非流式质量测试，是端到端时间，不能标为精确 TTFT 或纯 prefill 时间。

质量基线为 40 项中通过 38 项，既有失败是金额计算和精确英文句点；FP8/BF16 KV 的既有对照未观察到通过率差异。该对照没有比较 FP8 与 BF16 **权重**，也没有证明所有真实业务上的量化误差都相同。详见 [质量报告](quality-report-2026-11-15.md)。

## 3. 第一阶段：先完成可比较的压测

### 3.1 补齐基线

在约定的测试时段，保持当前参数，用现有脚本补充以下测试。本轮没有执行这些负载命令：

```bash
cd /home/chr/llm-deployment

sg docker -c 'bash scripts/benchmark.sh 1 100 512 128'
sg docker -c 'bash scripts/benchmark.sh 2 100 512 128'
sg docker -c 'bash scripts/benchmark.sh 4 100 512 128'
```

现有脚本将新结果写入宿主 `cache/benchmarks/`，不会自动同步到 `reports/benchmarks/`，测试后应连同配置快照一起归档。每个主要对照条件重复至少 3 轮，交替测试基线与候选，避免把温度、共享机器负载和缓存状态变化误判为优化效果。评估 P99 时再增加样本，建议累计至少 1,000 请求，并说明尾部统计的样本量。

### 3.2 扩充场景，而非只看 512/128

| 场景 | 输入 / 输出 token | 客户端并发 | 主要观察 |
| --- | --- | --- | --- |
| 短问答 | 512 / 128 | 1、2、4、8 | TTFT、排队、基础吞吐 |
| 中文日常对话 | 2K / 512 | 1、2、4、8 | Chat 接口的实际端到端延迟 |
| 代码、长回答 | 2K / 2K | 1、2、4 | TPOT、ITL、MTP 收益 |
| 文档问答 | 8K / 256、32K / 256 | 1、2、4 | prefill、batch token 预算 |
| 共享长文档 | 相同 8K/32K 前缀、不同问题 | 1、4 | 冷缓存与热缓存分别统计 |
| 长短混合 | 约 90% 短请求、10% 64K 以上请求 | 4、8 | 短请求尾延迟、长请求是否饥饿 |
| 长上下文边界 | 128K、近 256K，预留模板和输出 | 先 1 | KV 容量、检索正确性、超时 |

表中的并发是客户端发起数；当前引擎最多同时执行 4 条，客户端并发 8 主要用于观察排队，不能视为引擎已经运行 8 条序列。`2K` 等值是测试目标，Chat 请求需以实际模板化后的 token 数为准。

建议扩展 `scripts/benchmark.sh`：

- 支持 `/v1/chat/completions` 和脱敏真实数据，明确传入思考开关、采样参数和输出预算。
- 将当前一次预热扩为可配置值，先用 5–10 次验证延迟已稳定；编译预热和前缀缓存预热分别记录。
- 显式记录 dataset、seed、输入输出长度、request rate、流式状态、服务参数、镜像 image ID 和模型 revision。
- 同时保存 P50/P95/P99 的 TTFT、TPOT、ITL、端到端时延、错误率与实际输出 token 数。
- 在 `request-rate=inf` 的饱和测试之外增加固定到达速率测试，观察 0.5、1、1.5、2 requests/s 等负载下的排队和超时，再按实测容量调整。
- 将“固定长度、忽略 EOS”的引擎基准与“自然结束、按真实回答长度”的业务基准分别出报表。

官方 benchmark CLI 支持 seed、随机共享前缀和不同数据集等控制项。[S7] 具体选项需以本镜像 `vllm bench serve --help` 为准。

同一 seed 会让重复基准复用数据；长输入若命中上轮 Prefix Cache，会把热缓存收益混入冷 prefill。冷测应使用明确的缓存初始状态，热测再复用相同前缀。缓存清理只在隔离测试期间进行，不能在正常业务期间为了压测清空服务缓存。

## 4. 第一阶段：调度、批处理与显存

### 4.1 按目标测试参数组合

下表是对照起点。短上下文方案只有在业务接受该长度限制时才可部署；若 256K 是硬性要求，保持当前上限，通过准入策略控制普通请求的长度。

| 方案 | 上下文上限 | 显存利用率 | 执行序列数 | 批次 token 预算 | 用途 |
| --- | ---: | ---: | ---: | ---: | --- |
| A：当前对照 | 262144 | 0.65 | 4 | 4096 | 所有试验的可恢复基线 |
| B：短交互候选 | 32768 | 0.65 | 4 | 2048、4096 | 观察混合负载下 ITL 和尾延迟 |
| C：短请求吞吐候选 | 32768 或 65536 | 先 0.65 | 先 8，再 16 | 先 4096，再 8192 | 请求充足时提高批处理效率 |
| D：保留 256K 的候选 | 262144 | 先复核资源，再试 0.70、0.75、0.80 | 先 4 | 先 4096，再 8192 | 为长请求或较大 prefill 留容量 |

每轮先固定其余参数，只改变一个变量；找到可用范围后再组合。`16384` 批次预算只作为 8192 已有收益、显存充足时的进一步候选，不作为默认推荐。

Chunked Prefill 下，较小 token 预算通常有利于 decode 的 ITL，较大预算允许更多 prefill 工作，可能改善长输入 TTFT，也可能让其他请求每步等待更久。[S2] 32 GB 的 5090 与数据中心 GPU 的显存和内核行为不同，应依据本机测量选择。

### 4.2 当前 256K 容量余量很小

启动日志报告：

```text
GPU KV cache size: 271,183 tokens
Maximum concurrency for 262,144 tokens per request: 1.03x
Available KV cache memory: about 4.32–4.34 GiB per GPU
CUDA graph pool: about 0.54 GiB per GPU
Attention block size: 1568 tokens
```

`271183` 是这个 TP 实例的逻辑 token 容量，不能因为有两张卡就翻倍为 `542366`。相对于一条满 256K 序列，名义余量只有 `271183 - 262144 = 9039` token，约 3.45%。实际调度还受分块、混合状态、输出增长和其他活跃请求影响。

**因此，保持 256K 和 0.65 不变时，直接增大 batch token 预算、序列数或加入 MTP，可能因激活、图捕获或草稿开销挤占 KV 池，导致启动失败或无法维持原有长请求容量。** 每次重建必须重新读取 KV pool 和最大长度校验结果。

本模型只有 16 层 full attention。按配置计算，其 TP=2、FP8 的传统 attention KV 主体约为：

```text
每卡每 token：
16 层 × 2（K 和 V）× (4 个 KV heads / TP=2) × 256 head_dim × 1 byte
= 16 KiB

一条 262144 token 序列的该部分约为 4 GiB / 卡。
```

这只是 attention KV 主体的估算，实际还包含 GDN 状态、page 对齐和引擎内存规划；最终应以日志和负载峰值为准。既不能按“64 层都保存传统 KV”计算，也不能认为 linear attention 让整个 256K 缓存成本变成常数。Hybrid KV manager 有独立的状态与页面约束。[S9]

### 4.3 什么时候值得提高显存利用率

出现以下证据再增加预算：KV 使用率持续高位、`num_preemptions_total` 增长、长请求因容量排队，或稳定前缀频繁被驱逐。

0.65 可逐档比较 0.70、0.75、0.80。两卡均明确留给模型、业务确有容量需求时，再评估 0.85。每一档都要重新验证冷启动、图捕获、长上下文和负载峰值；共享任务需要的余量应先保留。

提高预算主要增加缓存容量。既有短请求对照中，0.90 的四并发吞吐约 221.94 tok/s，0.65 的一次结果为 222.75 tok/s，没有证据支持“占满显存就能加快短请求”。`gpu-memory-utilization` 也不是对其他进程的硬隔离。

若要求两条满 256K 同时执行，逻辑 KV pool 至少需要覆盖 `524288` token，并为实际分块和运行保留余量；不能只把 `MAX_NUM_SEQS` 调成 8。不要承诺某个利用率数值一定能达成该容量。当前镜像另支持 `--kv-cache-memory-bytes`，但显式预算同样必须容纳权重、激活和 CUDA graphs，适合在最终内存模型明确后使用。

### 4.4 长短请求分级准入

优先在调用方或轻量网关中增加两类队列：普通请求默认控制在 32K 或 64K 的业务预算内；超长请求使用单独配额，当前最多放行一条接近 256K 的请求。它们可以仍然使用同一个双卡模型实例，无需复制模型。

调度时根据模板化后的输入长度与允许输出长度估算预算；当长请求接近耗尽 KV 池时，为短请求保留配额，必要时延后长请求。短请求优先应配合长请求等待上限，避免长任务一直得不到执行。网关只能控制新请求准入，不能抢占已经进入引擎的长 prefill；真正的效果仍需用长短混合场景验证。

对仅需定位少量信息的超长文档，可评估检索、分块或摘要，比较答案完整性与端到端耗时。保留原生 256K 能力不意味着每次业务调用都应填满上下文。

## 5. 第一阶段：前缀复用与输出策略

### 5.1 让已经开启的 Prefix Cache 真正命中

启动参数已开启 Prefix Caching，应继续优化请求组织：

1. 先放稳定的 system prompt、工具定义和公共文档，最后放当前问题、时间戳和请求 ID。
2. 同一类工具 Schema 固定字段与工具顺序，公共文档使用固定版本和模板，避免无意义的前缀变化。
3. 多轮会话保留前面消息的内容与顺序；在超出预算时采用一致的历史压缩策略。
4. 分别测量首次访问与相同前缀复用，报告 token 命中率和 TTFT，避免仅报告第二次的最快结果。

APC 主要省去重复 prefill，对后续新增 token 的 decode 本身没有直接提速。[S3] 本机历史长输入测试曾出现复用后时延下降，可作为值得测试的线索，不能外推为所有请求固定倍数的收益。

当前混合架构使用 `mamba_cache_mode=align`，日志 block size 为 1568 token。缓存复用还受 GDN 状态和 block 边界限制，短 system prompt 相同也不保证获得明显命中收益。[S9] 保持已验证的 cache mode；最新文档中的细粒度共享前缀选项，应先确认当前构建是否具备并验证兼容性。

### 5.2 按任务控制思考和输出

普通抽取、分类和简短问答继续使用：

```json
{
  "chat_template_kwargs": {"enable_thinking": false},
  "max_tokens": 512
}
```

`512` 是普通任务的示例预算，需要按真实任务设置。推理、代码和复杂决策另设更大预算并记录 reasoning token；不能为了让基准更快而统一截断回答。复杂金额业务仍由确定性程序计算，已有失败不能通过性能调参解决。

评估一次调用的总时间时，同时记录输入、reasoning 和最终回答的 token 数。通过更短回答减少总耗时，应描述为输出策略优化，避免写成引擎每 token 生成速度提升。

对结构化字段使用适当的 Schema 和校验，减少无效输出与重试；格式约束也有处理成本，应以任务成功率和完整调用耗时共同衡量。

## 6. 第一阶段：NUMA 与通信验证

### 6.1 先做 worker 的 NUMA 绑定对照

容器当前没有显式 CPU / memory cpuset。已安装源码确认支持 `--numa-bind`、`--numa-bind-nodes` 和 `--numa-bind-cpus`，容器内已有 `/usr/bin/numactl`。

实验候选是在现有 vLLM 参数后增加：

```text
--numa-bind
--numa-bind-nodes 3 2
```

这里的顺序对应当前 `NVIDIA_VISIBLE_DEVICES=0,1`，分别是 GPU 0 的节点 3、GPU 1 的节点 2；改变可见 GPU 顺序后需要重新核对。先与完全不绑定的基线比较，观察 P99、主机调度、通信延迟及吞吐，再决定是否细分到物理核心。

vLLM 的 GPU NUMA 绑定会同时影响 worker 的 CPU 执行与内存分配。[S2] 不应把整个双卡实例全部绑定到一个节点，也不能用 CPU 推理后端的 `VLLM_CPU_OMP_THREADS_BIND` 代替 GPU worker 绑定。节点 2 的内存比节点 3 少，测试中还应确认 memory policy 没有造成局部内存紧张。

容器中 `set_mempolicy` 等操作若报权限错误，再针对错误验证所需权限。无需为此复制 recipe 中的 `--privileged`；涉及新增容器 capability 时应限定到实际需要的范围。[S2]

### 6.2 测量通信，保留已验证的回退路径

在模型性能试验之外安排 NCCL 对照，固定两张可见设备，使用与服务兼容的 CUDA / NCCL，记录小消息延迟与大消息带宽。NVIDIA 的 `nccl-tests` 可检查 collective 的正确性及性能。[S10] 若测试二进制已构建，示例为：

```bash
CUDA_VISIBLE_DEVICES=0,1 ./build/all_reduce_perf -b 8 -e 64M -f 2 -g 2
```

以上工具目前不属于项目交付脚本，本轮也未构建或运行。测试时记录 PCIe 实际链路、CPU NUMA 分配、GPU 时钟和同时运行的业务；NCCL 压测不要与正式模型压测并行，以免相互干扰。

随后用 profiler 判断模型阶段中 all-reduce 的耗时比例。不要通过设置 `NCCL_P2P_DISABLE=0` 或跳过 P2P 检查来假定硬件已经支持直连；当前 PyNCCL 是已验证可用路径。`--disable-custom-all-reduce` 在这里主要减少无效探测与告警，不能据此宣称消除了通信开销。

## 7. 第二阶段：内置 MTP 投机解码

### 7.1 为什么值得测试

模型已带 MTP 权重，当前镜像的 `config/speculative.py` 也包含 Qwen3.5 系列的 MTP 配置转换；启动日志明确显示尚未启用。官方 Qwen3.8 recipe 给出了该家族的 MTP 用法。[S1][S4]

建议先在 32K 的隔离配置或有足够 KV 余量的配置下依次测试以下 vLLM 参数；它们是三个独立试验：

```text
--speculative-config '{"method":"mtp","num_speculative_tokens":1}'
--speculative-config '{"method":"mtp","num_speculative_tokens":2}'
--speculative-config '{"method":"mtp","num_speculative_tokens":3}'
```

从 1 个草稿 token 开始，确认 MTP 分支实际加载、请求完成、接受计数增长，再增加深度。权重存在和参数可解析不等于 FP8、SM120、hybrid cache、CUDA graphs 的组合已经在本机验证成功。

### 7.2 怎样判断有效

重点测试并发 1/2、输出 512–2048 token 的真实中文、代码和推理任务，同时观察并发 4/8。投机解码旨在减少部分解码步骤，但草稿和验证也消耗算力，其收益依赖负载与接受率。[S4] 当前无 P2P，也不能简单推断草稿越多越快。

每轮保存：

- 实际接受 token 数、草稿 token 数及两者在该轮的增量比值。
- TTFT、TPOT、ITL、总输出吞吐、实际输出长度。
- 每卡显存峰值、重新分配后的 KV pool、256K 是否仍可用。
- 40 项核心门禁，以及多轮、工具调用和结构化输出的回归结果。

候选通常可从 `vllm:spec_decode_num_accepted_tokens_total` 与 `vllm:spec_decode_num_draft_tokens_total` 获取接受情况；启用后以实际 `/metrics` 名称为准。[S1] 不使用包含前一轮的累计计数直接比较接受率，也不只凭日志出现“MTP”判断生效。

如果 MTP 的速度收益不足、P99 明显恶化或压缩了必要的长上下文容量，保留非 MTP 配置。不能把其他硬件的 MTP 接受率或倍数写成本机预期保证。

## 8. 第三阶段：并行和权重格式的对照

### 8.1 同一 FP8 checkpoint：TP=2 对比 PP=2

当前 TP 每层需要跨卡协作，PP 则按层划分。vLLM 官方资料建议在缺少 NVLink 的硬件上考虑 PP，以减少通信压力。[S6] PP 也可能带来阶段空泡、负载不均和单请求延迟增加，因此应作为实验候选。

当前 `qwen3_5.py` 模型类声明 `SupportsPP`，但本机尚未验证 FP8 + PP + hybrid cache 的组合。试验先关闭 MTP，使用：

```text
--tensor-parallel-size 1
--pipeline-parallel-size 2
```

测试短请求并发 1/2/4/8，以及长输入；确认权重阶段划分、工具调用、缓存行为和质量回归。记录所有实际有效参数，避免仅比较一次总吞吐。

**现有脚本不能直接运行该方案。** `start.sh` 把 PP 写死为 1，`common.sh` 又要求 GPU 数等于 TP。实施前需增加 `PP_SIZE`，在单实例场景校验 `GPU 数 = TP_SIZE × PP_SIZE`，再验证启动与停止脚本。仅改 `.env` 的 `TP_SIZE=1` 会被现有检查拒绝。

### 8.2 NVFP4：双卡共享模型，或单卡各一份

若低并发 decode 或跨卡通信被测明确认为主要瓶颈，再选择固定 revision 的 NVFP4 checkpoint，比较：

| 方案 | 卡数 | 可验证的潜在收益 | 主要代价 |
| --- | ---: | --- | --- |
| 当前 FP8、TP=2 | 2 | 已验证的质量与长上下文基线 | 保留跨卡通信 |
| NVFP4、TP=2 | 2 | 权重内存与带宽减少 | 量化质量和 MTP 表现需复测 |
| 两个 NVFP4、TP=1 实例 | 2，共两份模型 | 每个请求无需跨卡 TP；可分别接收请求 | 模型和缓存重复，需路由、独立端口与缓存亲和 |
| 当前 FP8、TP=1、PP=2 | 2 | 保留同一权重格式，减少部分通信 | PP 阶段空泡和兼容性 |

官方 recipe 已给出 SM120 上 NVFP4 CUTLASS 路径的验证信息，但不同 checkpoint 的混合精度、显存占用和 MTP 接受情况并不相同。[S1] 不能只根据“27B × 4 bit”估算实际驻留内存，也不能直接承诺单卡支持当前 256K、CUDA graphs 和并发目标。

单卡试验应先从较短上下文和低并发开始；若需要关闭 CUDA graphs 才能放下，应把该代价计入对照。双实例吞吐相加之前，还要测真实路由负载，使用会话或文档亲和提高各自 Prefix Cache 命中率。

不建议把当前 FP8 配置直接拆成两个单卡实例并保留 256K：每卡需要完整文本权重和未分片的长上下文缓存，现有 TP=2 的显存规划不再成立。短上下文单卡 FP8 是否可行也需要独立验证。

### 8.3 暂不采用的“通用加速参数”

当前镜像有两项具体限制：

- **不要强开 DeepGemm。** 引擎针对 Blackwell 的 `qwen3_5_text` 自动禁用它，日志原因是 E8M0 scale 路径可能引入准确率退化，当前 CUTLASS 回退与官方 recipe 一致。[S1]
- **不要设置 `VLLM_QWEN3_5_GDN_DECODE_KERNEL=fused`。** 本次读取已安装 `qwen_gdn_linear_attn.py`，其 `_validate_fused_gdn_decode_kernel()` 明确要求 SM100，当前 5090 为 SM120。仅因为同属 Blackwell 就强开该路径会触发兼容性检查。

同样，不把 A100/H100/B200 的 FlashAttention、融合算子或时钟参数直接套用到 5090。引擎升级应选择能够说明具体修复或新支持的固定构建，单独完成回归；“更新版本”本身不是性能收益证据。

## 9. KV 量化质量与监控

### 9.1 保留 FP8 KV，校准作为质量对照

当前 FP8 KV 的核心门禁与既有 BF16 KV 对照一致，现阶段保留 FP8 KV 合理。日志仍提示 q/prob scale 未校准、KV scale 为 1.0，故应增加真实业务、多位置长文档检索、多轮和数值敏感样本。

官方文档提供基于数据集的 KV scale 校准路径。[S5] 如果样本揭示问题，先验证当前架构、量化工具、FlashInfer 路径和 checkpoint 格式是否支持，再生成单独的校准工件；不要直接覆盖已锁定模型。

本机源码检查未发现旧式 `calculate_kv_scales` 配置入口，不能照搬旧教程仅增加 `--calculate-kv-scales`。校准的首要目标是控制精度损失，不能默认记为吞吐优化。任何 BF16 KV 对照都应注明它可能无法保留同样的 256K 容量。

### 9.2 采集当前已经存在的指标

本轮在运行服务的 `/metrics` 确认以下名称可用：

| 指标 | 用途 |
| --- | --- |
| `vllm:num_requests_running`、`vllm:num_requests_waiting` | 分辨执行限制与排队 |
| `vllm:request_queue_time_seconds` | 观察准入和调度等待 |
| `vllm:time_to_first_token_seconds` | TTFT 分布 |
| `vllm:request_time_per_output_token_seconds`、`vllm:inter_token_latency_seconds` | 每请求 TPOT 与 token 间隔 |
| `vllm:e2e_request_latency_seconds` | 完整响应时延 |
| `vllm:kv_cache_usage_perc`、`vllm:num_preemptions_total` | KV 压力及抢占 |
| `vllm:prefix_cache_hits_total`、`vllm:prefix_cache_queries_total` | 按 token 统计的前缀命中 |
| `vllm:generation_tokens_total`、`vllm:request_success_total` | 生成吞吐和请求完成量 |

`kv_cache_usage_perc` 的指标说明为 **1 表示 100%**。Prefix Cache 命中率应使用测试窗口内 `Δhits / Δqueries`，并在分母为 0 时记为不适用；它是 token 命中率，不是请求命中率。延迟指标为 histogram，P99 应从 bucket 分布计算，不能用 sum/count 的平均值代替。指标解释与官方监控资料相符。[S8]

同时采集每卡显存峰值、GPU 利用率、功率、温度、时钟、PCIe 速率和其他任务干扰。只有高负载下存在持续限频，才进入散热或功率策略对照；本轮空闲快照不支持“已发生散热瓶颈”的判断。

## 10. 为实施优化需要补齐的项目能力

这些是后续代码修改清单，本轮没有实施：

| 文件 | 当前限制 | 建议改动 |
| --- | --- | --- |
| `scripts/common.sh` | 固定读取 `.env`；环境变量临时覆盖会被其赋值覆盖 | 增加明确的配置文件选择机制，保留默认行为，并验证权限与必填项 |
| `scripts/start.sh` | PP=1 写死；没有 MTP、NUMA 的配置入口 | 增加 `PP_SIZE`、受控的 speculative JSON、NUMA 参数；构建参数数组传递 |
| `scripts/common.sh` | GPU 数只与 TP 比较 | 单实例 TP/PP 试验时按 `TP×PP` 校验，保持显式选卡 |
| `scripts/start.sh`、`scripts/import-image.sh` | 启动使用标签；本地镜像存在时 import 直接跳过校验 | 启动前验证实际 image ID / 摘要；确认本地 RepoDigest 后再采用 digest 引用 |
| `scripts/benchmark.sh` | 固定 Completions、随机数据、无限到达速率、一次预热 | 增加 Chat、业务数据、rate、seed、预热与 P95；保存完整运行配置 |
| `scripts/benchmark.sh` | 结果只写 cache | 显式归档到 reports，并为每轮增加候选方案标签 |
| `SPEC.md` | 前部仍写 32K，后部与 `.env` 已为 256K | 区分历史设计与当前部署状态；同步并发和缓存边界 |
| `README.md` | 用系列版本概括开发镜像 | 保留运行 commit / image ID 的准确入口，避免按版本号猜测兼容性 |

尤其注意：现有 `VLLM_IMAGE_DIGEST` 是配置记录，`start.sh` 并未使用它约束运行镜像；不能认为写入该变量就已强制锁定启动。当前实际 image ID 与既有记录一致，但后续标签变化会破坏可重复性。manifest digest 和本地 image ID 含义不同，不能直接比较两者是否相等。

NUMA、MTP 等新增配置需要修改脚本后才会传到容器。在现有 `.env` 中新增一个未被脚本读取的变量，或只在宿主导出 vLLM 专用环境变量，都不会自动修改 `docker run` 内部行为。

## 11. 验收、发布与回退

### 11.1 实施顺序

1. 归档当前非敏感配置、实际 image ID、模型 revision、启动参数和测试集版本；先补齐当前并发 1/2/4 的基线。
2. 测量真实输入输出分布，实施前缀稳定化、任务输出策略与长请求准入；保持引擎参数作为对照。
3. 先比较 NUMA 绑定与批次预算，再测试执行序列数；每次核查启动后的 KV pool。
4. 单独测试 MTP 1/2/3；有收益后再组合已经通过的调度配置。
5. 仅在 profiling 或对照支持时进入 PP、NVFP4 或双实例试验。
6. 对最终候选完成核心质量、长上下文、业务样本和持续运行，再发布最终配置与实测报告。

两张卡上的大模型候选应依次运行；当前服务和完整候选同时驻留可能争抢显存及算力，影响业务和结论。引擎参数变化在维护时段重建本项目容器，短上下文候选测试结束后恢复 256K 基线。

### 11.2 建议的通过条件

以下是用于筛选方案的工程门槛，属于建议目标，不是已达成的 SLA：

| 维度 | 建议条件 |
| --- | --- |
| 服务正确性 | 鉴权、流式、工具调用、结构化输出通过，合法请求无新增服务端错误 |
| 核心质量 | 沿用同一版本 40 项测试；通过率不低于当前 38/40，且没有新增失败项 |
| 真实业务 | 增加至少 30–100 条脱敏样本，按任务关键事实与人工评分验收 |
| 性能 | 主目标在重复测试中有稳定收益；可先以吞吐提高 10% 或 TTFT/TPOT 降低 10% 为筛选线 |
| 尾延迟 | 单独评估 P95/P99；预先约定可接受退化，不能只用平均值通过 |
| 长上下文 | 最终方案若承诺 256K，重新通过近上限检索、超限 4xx 和与短请求混合测试 |
| 容量 | 报告实际 KV pool、活跃长度和显存峰值，避免仅用执行序列数承诺满长并发 |
| 持续运行 | 按既有 SPEC 完成并发 4、约 2K 输入 / 最多 512 输出、至少 30 分钟，检查 OOM、抢占、重启和驱动错误 |

MTP、量化、并行方式或后端改变后，`temperature=0` 也不能保证跨配置逐 token 一致。用正确性和业务约束判断质量，同时保留失败 ID 与完整答案。缩短上下文或输出上限获得的速度收益，必须写明能力变化。

### 11.3 回退

任何候选出现启动失败、长上下文容量丢失、质量新增失败或尾延迟超过约定时，恢复下列基线及原来的启动脚本：

```text
MODEL_ID=Qwen/Qwen3.8-27B-FP8
MODEL_REVISION=c3a462cc3d38cf351f3b26cbd763469eeb74ef81
GPU_IDS=0,1
TP_SIZE=2
pipeline-parallel-size=1
GPU_MEMORY_UTILIZATION=0.65
MAX_MODEL_LEN=262144
MAX_NUM_SEQS=4
MAX_NUM_BATCHED_TOKENS=4096
KV_CACHE_DTYPE=fp8
ENFORCE_EAGER=false
speculative_config=None
```

上面的 `pipeline-parallel-size` 与 `speculative_config` 是引擎状态说明，并非当前 `.env` 可直接读取的字段。恢复镜像时核对第 2 节记录的 image ID / 工件摘要，去掉试验增加的 MTP、NUMA 等参数，再使用原有 `scripts/start.sh`、`scripts/wait-ready.sh` 和 `scripts/verify.sh` 完成恢复验收。

保存配置和源码备份时，含密钥的 `.env` 备份仍需权限 `600` 并排除提交；公开报告只保存白名单参数。恢复只操作本项目容器，保留固定 revision 权重和持久化编译缓存。

## 12. 证据与官方参考资料

本地证据：

- [部署报告](deployment-report-2026-11-15.md)：启动、资源、通信回退和历史性能。
- [256K 验证](context-256k-validation-2026-11-15.md)：长请求、容量和超限行为。
- [质量报告](quality-report-2026-11-15.md)：38/40、KV 精度对照和已知失败。
- [工件校验](artifact-validation-2026-11-15.md)：模型 revision、image ID 和依赖。
- [性能原始 JSON](benchmarks/)：第 2.3 节数据直接取自原始文件。
- [启动脚本](../scripts/start.sh)、[公共配置加载](../scripts/common.sh)、[基准脚本](../scripts/benchmark.sh)、[镜像导入](../scripts/import-image.sh)。
- 本地模型 `models/Qwen3.8-27B-FP8/c3a462cc3d38cf351f3b26cbd763469eeb74ef81/config.json` 与 `model.safetensors.index.json`。
- 运行容器已安装源码：`vllm/config/speculative.py`、`vllm/config/parallel.py`、`vllm/engine/arg_utils.py`、`vllm/model_executor/models/qwen3_5.py`、`vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`。

官方资料于 2026-11-15 核查。在线 `stable` 文档和 recipe 会变化，功能是否可用以锁定镜像的源码、CLI 和本机试验为准；外部测量结果不作为本机成绩。

| 编号 | 来源与用途 | 地址 |
| --- | --- | --- |
| S1 | vLLM Qwen3.8-27B recipe：5090、FP8、NVFP4、MTP 与 DeepGemm 约束 | `https://recipes.vllm.ai/Qwen/Qwen3.8-27B` |
| S2 | vLLM Optimization and Tuning：批次预算、Chunked Prefill 和 GPU NUMA 绑定 | `https://docs.vllm.ai/en/stable/configuration/optimization/` |
| S3 | vLLM Automatic Prefix Caching：复用原理与 prefill/decode 边界 | `https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/` |
| S4 | vLLM Speculative Decoding 与 MTP：配置和适用负载 | `https://docs.vllm.ai/en/stable/features/speculative_decoding/`；`https://docs.vllm.ai/en/stable/features/speculative_decoding/mtp/` |
| S5 | vLLM Quantized KV Cache：FP8 scale 与数据集校准 | `https://docs.vllm.ai/en/stable/features/quantization/quantized_kvcache/` |
| S6 | vLLM Parallelism and Scaling：TP/PP 与无 NVLink 场景 | `https://docs.vllm.ai/en/stable/serving/parallelism_scaling/` |
| S7 | vLLM bench serve：数据、seed、请求与统计选项 | `https://docs.vllm.ai/en/stable/cli/bench/serve/` |
| S8 | vLLM Production Metrics：服务监控与延迟分布 | `https://docs.vllm.ai/en/stable/usage/metrics/` |
| S9 | vLLM Hybrid KV Cache Manager：混合状态、page 对齐与 prefix cache | `https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/` |
| S10 | NVIDIA nccl-tests：collective 正确性与性能测试 | `https://github.com/NVIDIA/nccl-tests` |
