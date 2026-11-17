# 256K 上下文配置与验证

日期：2026-11-15  
状态：`Qwen3.8-27B-FP8` 已在两张 RTX 5090 上以 `262144` token 总上下文上限启动；近上限检索和超限拒绝均通过。

## 1. 配置

| 参数 | 当前值 |
| --- | --- |
| `MAX_MODEL_LEN` / `--max-model-len` | `262144` |
| 模型原生 `max_position_embeddings` | `262144` |
| RoPE 配置 | `rope_type=default`、`rope_theta=10000000`、`partial_rotary_factor=0.25` |
| GPU | 宿主 GPU 0、1，TP=2 |
| KV cache | FP8 |
| `GPU_MEMORY_UTILIZATION` | `0.65` |
| `MAX_NUM_SEQS` | `4`；短请求可并发，满 256K 请求受 KV 容量串行化 |
| `MAX_NUM_BATCHED_TOKENS` | `4096`，启用了 Chunked Prefill 和 Prefix Caching |

模型配置原生声明 `262144` 的上下文，不需要额外开启 YaRN、动态 NTK 或修改 RoPE。应用侧仍需保证：

```text
chat template tokens + 输入 tokens + max_tokens <= 262144
```

因此客户端不能发送“262144 个输入 token，再请求若干输出 token”的请求，必须给模板和输出预留 token。

## 2. 显存与并发边界

启动日志：

| 指标 | 实测 |
| --- | ---: |
| KV cache token pool | 271,183 tokens |
| 对 262,144 token 请求的名义并发 | 1.03x |
| 每卡 KV cache | 约 4.32–4.34 GiB |
| 每卡启动峰值激活 | 1.86 GiB |
| 每卡 CUDA graph pool | 0.54 GiB |
| 每卡模型权重及非 PyTorch 内存 | 约 14.18–14.20 GiB |
| 启动时每卡已用显存 | 约 20,503–20,511 MiB / 32,607 MiB |
| 近 256K 请求后每卡已用显存 | 约 20,991–21,029 MiB / 32,607 MiB |
| 观测到的每卡剩余显存 | 约 11,081–11,607 MiB |

当前 KV pool 足以放下一条满 256K 序列，并额外留下约 9,000 token。`max-num-seqs=4` 仍然允许较短的普通请求并发；一旦长序列占用大部分 KV cache，后续长请求会排队，无法保证两条满 256K 请求同时运行。

若业务要求两条或更多满 256K 请求同时执行，需要提高显存利用率或评估四卡 TP，并重新验证吞吐、通信和质量。不能只把 `max-num-seqs` 设为 4 就宣称拥有 4 条满 256K 的并发容量。

## 3. 实测结果

近上限检索：

| 项目 | 结果 |
| --- | ---: |
| Prompt tokens | 261,919 |
| 输出 tokens | 8 |
| `finish_reason` | `stop` |
| 端到端耗时 | 89.64 s |
| 隐藏校验码检索 | 正确 |

超限请求：

```text
prompt >= 262129 tokens
max_tokens = 16
total >= 262145 tokens
```

服务返回 HTTP 400，并明确报告最大上下文为 `262144`。40 项核心质量集在 256K 配置下仍为 38/40，失败项仍是已知的金额计算和英文精确标点。四并发、512 输入、128 输出、20 请求的短请求基准为 219.27 output tok/s，无失败请求。

原始结果：

- `reports/quality-tests/2026-11-15-025525-context-256k.json`
- `reports/quality-tests/2026-11-15-030250-fp8kv-256k-core-final.json`
- `reports/deployment-verification-2026-11-15-025551.json`
- `reports/benchmarks/context-256k-c4-20-infqps-concurrency4-local-llm-20261114-185729.json`

## 4. 使用建议

256K prompt 的首次预填充明显慢于 16K/30K 请求，本机近上限测试端到端约 90 秒。适合文档分析、离线批处理和长上下文问答，不宜作为低延迟交互的默认输入长度。

应用应先统计 token 数再提交请求；对超长文档可以分块、摘要或使用 Retrieval-Augmented Generation。重复的系统提示和文档前缀可以复用 Prefix Cache，但改变文档前缀会失去缓存收益。
