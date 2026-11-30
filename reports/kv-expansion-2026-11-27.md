# 27B KV 扩容与长请求并发提升验收

日期：2026-11-27
背景：GPU 6、7 改为独占，长请求 429（队列满/排队超时）频发。旧配置 0.65 下 KV 池仅 271,183 tokens，长请求单路执行。

## 配置变更（`.env` 与 `profiles/qwen3.8-27b.env` 同步）

| 参数 | 旧值 | 新值 |
| --- | ---: | ---: |
| `GPU_MEMORY_UTILIZATION` | 0.65 | 0.90 |
| `MAX_CONCURRENT_LONG_REQUESTS` | 1 | 2 |
| `LONG_REQUEST_QUEUE_CAPACITY` | 2 | 4 |
| `MIN_FREE_MIB_PER_GPU` | 20000 | 29000 |

其余参数不变（256K、FP8 KV、`MAX_NUM_SEQS=4`、`MAX_NUM_BATCHED_TOKENS=8192`、TP=2）。旧 `.env` 备份：`cache/env-before-kv-expand-20261127-202500.bak`（权限 600，不入 git）。

## 启动实测

- 每卡 KV 显存：12.79 GiB（旧约 4.3 GiB）。
- **KV 池：804,510 tokens**（旧 271,183，约 2.97 倍）；引擎报告满 256K 名义并发 **3.07x**（旧 1.03x）。
- 每卡唤醒占用约 29,238 MiB（32,607 MiB 卡上余约 2.9 GiB）；权重 + 非 torch 14.21 GiB、峰值激活 1.22 GiB、CUDA graphs 0.54 GiB。
- 重建耗时约 90 秒（缓存命中）。

## 验收结果

| 项目 | 结果 |
| --- | --- |
| `verify.sh` 冒烟（模型/鉴权/对话/流式/401） | 通过，`reports/deployment-verification-local-llm-2026-11-27-210021.json`、`-213206.json` |
| 短请求基线 c4 / 20 请求 / 512→128 | 20/0 成功，222.24 tok/s，TTFT 301 ms，与旧 0.65 基线（222.75）持平 |
| 256K 检索 + 超限拒绝（2 例） | 2/2 通过，needle 65.7 s / 8 输出 tokens，`reports/quality-tests/2026-11-27-212106-context-256k.json` |
| 4 条 140K 预算长请求同时提交 | 4/4 HTTP 200、零拒绝（旧配置下第 4 条必 429） |
| 2 条 250K 预算长请求同时提交 | 双双 `queue_ms=0`、同时进入 long 通道，`reports/kv-expand-two-256k-budget-2026-11-27.json` |
| 2 条长请求真实持续生成 | `running=2`、`active_long=2` 稳定并行，聚合解码约 127 tok/s，零抢占（`num_preemptions_total=0`） |
| sleep/wake（阈值 29000） | 首次 sleep 12.9 s（pin 权重），wake 427 ms，预检空闲 30,390 MiB ≥ 29,000 通过，无失败 |

## 已知事项与教训

1. **测试设计教训**：`min_tokens=6000, ignore_eos` 的强制生成单条需 ~95 s 以上，两条排队即超 900 s 队列上限，人为制造了 2 次 `long_request_wait_timeout`（计入当前计数器）；两条 1500-token 版本也因客户端 600 s 超时中断。这些超时是测试参数所致，非服务缺陷。已用 `POST /abort_requests`（仅 Docker 内网）清理无主请求。
2. **客户端断开不会取消上游生成**（既有已知问题）：本次实测再次确认，值得后续在代理里实现断开传播。
3. GPU 6、7 现按 0.90 独占运行，其他任务不得再上这两张卡；每卡仅余约 2.9 GiB。
4. 长请求 429 预期大幅减少但未消灭：同时 >2 条长请求仍排队，>6 条在途仍会拒绝。客户端仍应遵守 `Retry-After` 退避。
5. 40 项通用质量门禁未重跑（KV dtype 未变，仅池扩大；256K 检索已过）。上线前建议按 SPEC 重跑全量质量集与 30 分钟稳定性。

## 回退

用 `cache/env-before-kv-expand-20261127-202500.bak` 覆盖 `.env`（及 profile 对应四个参数），`bash scripts/stop.sh && bash scripts/start.sh` 即回到 0.65 单路长请求配置。
