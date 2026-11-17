# 双卡 vLLM 部署与验收报告

日期：2026-11-15  
状态：服务已在 `GPU_MEMORY_UTILIZATION=0.65`、`262144` token 上下文上限下运行，并通过功能、鉴权、通用质量、近 256K 检索和四并发门禁；真实业务样本、满量并发和持续运行验收尚未完成。质量结果为 38/40（95%），详见 [256K 验证报告](context-256k-validation-2026-11-15.md) 和 [质量报告](quality-report-2026-11-15.md)。

## 1. 运行结论

| 项目 | 实际值 |
| --- | --- |
| 模型 | `Qwen/Qwen3.8-27B-FP8` |
| Revision | `c3a462cc3d38cf351f3b26cbd763469eeb74ef81` |
| 镜像 | `vllm/vllm-openai:qwen38` |
| linux/amd64 manifest digest | `sha256:d392f621bb3e372ecc09f0b0cb88099afe9fa05d37a0450de45eeb8c12b6787e` |
| 容器 | `llm-deployment-api`，`Up`，重启策略 `unless-stopped` |
| 容器短 ID | `3fd89a882fa4`（256K 配置下的当前容器） |
| GPU | 宿主 GPU 0、1，容器内恰好可见 2 张 RTX 5090 |
| 并行方式 | TP=2，PP=1，NCCL `2.30.7` |
| 模型别名 | `local-llm` |
| API | `http://127.0.0.1:18000/v1` |
| 健康检查 | `http://127.0.0.1:18000/health` |
| 鉴权 | Bearer API key，通过 `VLLM_API_KEY` 环境变量传入 |

服务通过 Docker `nvidia` runtime 启动，不使用 CDI。宿主只发布 `127.0.0.1:18000`，容器内部监听 `8000`。GPU 2–7 没有本项目的显存或计算占用。

## 2. GPU 注入方式和 CDI 结论

最初 GPU 验证阶段曾使用 CDI，原因是 Docker `29.3.0` 在自动化 `sg docker` 调用路径中对 `--gpus device=0,1` 出现过：

```text
cannot set both Count and DeviceIDs on device request
```

最小独立测试中，按 Docker 规范保留内层引号的 `--gpus '"device=0,1"'` 可以工作，但项目脚本经过 `sg` 和参数数组转发后仍不稳定。最终配置改为：

```text
--runtime=nvidia
--env NVIDIA_VISIBLE_DEVICES=0,1
--env NVIDIA_DRIVER_CAPABILITIES=compute,utility
```

容器内检查结果：

```text
vLLM: 0.1.dev19754+g3a0914114
PyTorch: 2.13.0+cu130 CUDA: 13.0
Transformers: 5.15.0
visible GPUs: 2
0 NVIDIA GeForce RTX 5090 (12, 0)
1 NVIDIA GeForce RTX 5090 (12, 0)
```

两张卡上的 CUDA 矩阵运算均成功。Toolkit 生成的 CDI spec 仍保留在 `/var/run/cdi/nvidia.yaml`，但当前模型服务没有使用它。容器 `HostConfig.Runtime` 为 `nvidia`，可见设备环境变量为 `NVIDIA_VISIBLE_DEVICES=0,1`。

## 3. 启动参数与资源

主要启动参数：

| 参数 | 值 |
| --- | --- |
| `tensor-parallel-size` | 2 |
| `pipeline-parallel-size` | 1 |
| `dtype` | auto（实际 bfloat16 运行时与 FP8 block-scaled 权重） |
| `kv-cache-dtype` | fp8 |
| `gpu-memory-utilization` | 0.65 |
| `max-model-len` | 262144 |
| `max-num-seqs` | 4 |
| `max-num-batched-tokens` | 4096 |
| Prefix caching | enabled |
| Chunked prefill | enabled |
| Language model only | enabled |
| Reasoning parser | `qwen3` |
| Tool parser | `qwen3_coder` |
| CUDA graphs | enabled |

实际资源与启动耗时：

| 指标 | 结果 |
| --- | ---: |
| 每卡模型权重及非 PyTorch 内存 | 14.18–14.20 GiB |
| 每卡总显存：启动时 | 约 20,503–20,511 MiB / 32,607 MiB |
| 每卡总显存：近 256K 测试后 | 约 20,991–21,029 MiB / 32,607 MiB |
| 每卡空闲显存 | 约 11,081–11,607 MiB |
| 未分配 GPU 2–7 显存 | 约 2 MiB / 卡 |
| KV cache token pool | 271,183 tokens |
| 256K 请求的名义并发 | 1.03 |
| 每卡 KV cache | 约 4.32–4.34 GiB |
| 每卡启动峰值激活 | 1.86 GiB |
| CUDA graph pool | 约 0.54 GiB / 卡 |
| 引擎初始化 | 0.90 基线记录为 117.47 s 冷启动；10.64 s 缓存复用 |
| 其中 `torch.compile` | 0.90 基线记录为 108.06 s 冷启动；2.65 s 缓存复用 |

当前名义并发 1.03 是按每个请求占满 262,144 token 计算。短请求仍可并发执行，但满 256K 请求一次只能安全运行一条；`max-num-seqs=4` 不是四条满 256K 请求的容量承诺。

## 4. 功能与鉴权验收

`scripts/verify.sh` 在 256K 最终配置下运行通过，最新结果保存在 [deployment-verification-2026-11-15-025551.json](deployment-verification-2026-11-15-025551.json)。

| 验收项 | 结果 |
| --- | --- |
| `/health` | HTTP 200 |
| `/v1/models` | 返回 `local-llm` |
| 非流式对话 | 返回“你好” |
| SSE 流式 | 收到多个 `data:` 事件和 `[DONE]` |
| `enable_thinking=false` | 专项检查中 reasoning 字符数为 0，返回最终内容 `OK` |
| 无 API key 访问受保护接口 | HTTP 401 |

密钥处理：首次启动的 `--api-key` 会出现在 vLLM 的 `non-default args` 日志中。最终配置改用 `VLLM_API_KEY` 环境变量，并轮换生成新 key；旧容器及其日志已删除。当前 key 只保存在权限 `600` 的 `.env` 和容器环境配置中，不出现在启动参数或普通服务日志中。

0.90 阶段曾执行一次完整停止、删除和重建：健康检查在 87 秒内通过，四个冒烟项再次全部通过；编译缓存复用使引擎初始化从 117.47 秒降至 10.64 秒。这验证了脚本化重建和缓存持久化路径。随后先切换到 0.65 显存配置，再启用原生 256K 上下文；当前容器正常启动并再次通过上述验收。

## 5. 性能基线

测试口径：vLLM `bench serve`，`/v1/completions`，随机 512 输入 token，固定生成 128 token，温度 0，忽略 EOS，1 个预热请求。下表的并发 1、2、4 来自 `GPU_MEMORY_UTILIZATION=0.90` 的初始基线，每档 8 个请求，所有档位失败数均为 0。

| 并发 | 输出吞吐 tok/s | 平均 TTFT ms | P99 TTFT ms | P50 TPOT ms | 平均端到端 ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 68.5 | 106.3 | 146.9 | 13.63 | 1868.5 |
| 2 | 122.4 | 158.1 | 212.3 | 15.18 | 2087.6 |
| 4 | 221.9 | 316.3 | 398.1 | 15.13 | 2302.4 |

0.90 下并发 4 相比并发 1 提升约 3.2 倍服务总输出吞吐，但平均 TTFT 约增至 3 倍。低延迟交互适合控制并发 1–2，吞吐型批处理再使用更高并发。

切换至 0.65 后复测：

| 配置 | 并发 / 请求数 | 成功/失败 | 输出吞吐 tok/s | 平均 TTFT ms | P99 TTFT ms | P50 TPOT ms | 平均端到端 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.65 FP8 KV | 4 / 20 | 20 / 0 | 222.75 | 310.98 | 390.62 | 15.13 | 2296.44 |
| 0.65 FP8 KV | 4 / 8 | 8 / 0 | 210.19 | 312.96 | 387.98 | 17.18 | 2431.37 |
| 0.65 FP8 KV，256K 上限 | 4 / 20 | 20 / 0 | 219.27 | 322.56 | 458.63 | 15.23 | 2332.94 |

启用 256K 后的 20 请求复测为 `219.27 tok/s`，相比 32K 配置的 `222.75 tok/s` 低约 1.6%，属于运行间波动范围。8 请求短测为 `210.19 tok/s`，同样说明小样本差异不可单独作为回退证据。原始结果在 `reports/benchmarks/`。当前配置给其他任务每卡保留约 11.3 GiB 显存，并提供一条满 256K 序列的 KV 容量。

复测入口：

```bash
sg docker -c 'bash scripts/benchmark.sh 1 20 512 128'
sg docker -c 'bash scripts/benchmark.sh 2 40 512 128'
sg docker -c 'bash scripts/benchmark.sh 4 80 512 128'
```

这组结果只用于容量基线，不代表中文业务准确率、真实输入分布或 SLA。

## 6. 启动日志中的已知警告

| 现象 | 处理结论 |
| --- | --- |
| SymmMem 不支持 compute capability 12.0 | vLLM 回退到其他通信后端 |
| GPU P2P 测试失败 | custom allreduce 禁用，当前使用 PyNCCL |
| DeepGemm 在 Blackwell 的 Qwen3.5 路径被自动禁用 | 使用 CUTLASS FP8 block-scaled kernel |
| checkpoint 未提供 q/prob scaling factor，KV cache 使用默认 1.0 | 0.90 下 FP8/BF16 KV 的通过率和失败集合相同；真实业务上线前继续复测 |
| Transformers 对 Qwen3-VL 视频参数 docstring 的内部报错 | 首期 `language-model-only`，未影响文本加载和推理；升级镜像时复查 |

前四项说明服务可运行，但跨卡通信和量化质量仍是后续优化与验收重点。

## 7. 后续优化顺序

1. 记录真实业务输入输出长度分布、并发目标和延迟目标，再用 `scripts/benchmark.sh` 建立可比基线。
2. 做 NCCL 带宽、GPU/CPU 亲和和 `nvidia-smi topo -m` 复核。当前没有 P2P，四卡 TP 的同步成本需要通过数据证明值得。
3. 分别测试 `max-num-seqs`、`max-num-batched-tokens` 对 TTFT 与总吞吐的影响；一次只改一组。
4. 用真实重复前缀测量 prefix cache 命中率和命中后的 TTFT。
5. 验证 Qwen3.8 的 MTP 投机解码，并记录 draft token、接受率和质量回归。
6. 若吞吐不足，在合计不超过 4 张卡的前提下比较两个 TP=2 实例；当前每卡权重仍约 14.17 GiB，不能直接拆成两个单卡实例。
7. 只有业务质量证明 27B 不足时才评估更大的 NVFP4 模型，并重新验证 SM120、显存和通信路径。

## 8. 尚未完成的验收

- 并发 1、2、4 各至少 100 个请求的稳定性。
- 并发 4 连续 30 分钟运行。
- 至少 30 条真实业务问题的准确性和约束遵守评估。
- 真实业务负载下 FP8 KV 与 BF16 KV 的进一步质量对照。

40 项通用质量、16K/30K/近 256K 长输入、超 256K 输入的 4xx 行为、代码沙箱、工具调用、健康检查、鉴权和流式接口均已完成。在这些剩余项目完成前，当前状态应描述为“双卡服务可用，通用质量与性能基线已建立”，不应直接宣称满足生产 SLA。
