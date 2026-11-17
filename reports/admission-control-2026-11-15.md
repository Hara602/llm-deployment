# 长请求并发准入控制验收

日期：2026-11-15  
服务：`llm-admission-proxy` → `llm-deployment-api` → vLLM  
正式入口：`http://127.0.0.1:18000/v1`

## 实现结果

已在 vLLM 前增加纯 Python 准入代理。后端 vLLM 只连接专用 Docker 内网，不再直接发布宿主端口；宿主公开入口仍为原来的 `127.0.0.1:18000`，现有调用地址不变。

| 参数 | 当前值 |
| --- | ---: |
| 长请求阈值 | 131,072 context tokens（128K） |
| 同时运行长请求数 | 1 |
| 长请求等待队列 | 2 |
| 队列最长等待 | 900 秒 |
| 最大请求体 | 16 MiB |
| 后端响应超时 | 1,200 秒 |

“context token”按聊天模板后的输入 token 加请求声明的输出 token 计算。请求同时设置 `n` 时，输出预算按 `max_tokens × n` 保守估算。未声明最大输出 token 的生成请求按长请求处理。

## 调度行为

- 估算 context 小于 131,072 token：按短请求直接转发，vLLM 继续使用 `MAX_NUM_SEQS=4` 调度。
- 估算 context 达到 131,072 token：只允许一个长请求进入 vLLM。
- 已有长请求运行时，新长请求进入先进先出队列。
- 两个等待位置均被占用时，新长请求立即返回 HTTP `429`，错误码为 `long_request_queue_full`。
- 排队超过 900 秒时返回 HTTP `429`，错误码为 `long_request_wait_timeout`。
- 响应头包含 `X-Admission-Mode`、`X-Estimated-Context-Tokens`、排队时间和请求 ID，便于追踪。
- `/v1/messages` 和 `/v1/responses` 无法精确复用当前聊天 tokenizer 估算路径，保守地全部按单路长请求处理。
- 会绕过单请求队列的内部批量或特殊生成端点被拒绝为 HTTP `501`；对外继续使用 `/v1/chat/completions` 或 `/v1/completions`。

## 128K 边界验收

使用小请求配合不同输出预算，验证代理按总 context 而不是只按输入长度分类：

| 请求 | 估算 context | HTTP | 模式 |
| --- | ---: | ---: | --- |
| 输出预算 120,000 | 120,017 | 200 | short |
| 输出预算 132,000 | 132,017 | 200 | long |

两个 `35,026` context tokens 的请求同时执行，均返回 HTTP 200，代理状态观察到 `active_short_requests=2`，单次耗时约 6.59 秒。这两个请求在旧 32K 阈值下会被串行化，128K 配置下已恢复并发。

## 128K+ 真实并发验收

使用 3 个估算为 `132,035` context tokens 的长请求：

| 请求 | HTTP | 模式 | 排队时间 | 总耗时 |
| --- | ---: | --- | ---: | ---: |
| 1 | 200 | long | 0 ms | 15.506 s |
| 2 | 200 | long | 15,460.9 ms | 30.737 s |
| 3 | 200 | long | 30,693.1 ms | 45.806 s |
| 第 4 个长请求 | 429 | long | 立即拒绝 | 0.007 s |
| 同期 33-token 短请求 | 200 | short | 无 | 0.139 s |

第 4 个长请求返回：

```text
long_request_queue_full
```

测试结束时 `active_long_requests=0`、`waiting_long_requests=0`，三个合法长请求均完成，短请求没有被长请求通道阻塞。

## 自动化验证

单元与代理端到端测试：

```bash
python3 -m unittest -v tests/test_admission_proxy.py
```

5 项测试全部通过，覆盖长请求互斥、短请求并行、队列满、排队超时、队列转交、健康检查和内部批量端点拒绝。

服务验证：

```bash
sg docker -c 'bash scripts/verify.sh'
sg docker -c 'python3 scripts/gpu-guard.py'
```

两项检查均通过。vLLM 与准入代理都处于 `running (healthy)`，重启策略为 `unless-stopped`。运行状态：

```bash
curl -fsS http://127.0.0.1:18000/admission/stats | jq .
```

## 运维说明

准入代理容器为 `llm-admission-proxy`，vLLM 容器为 `llm-deployment-api`。启动和停止脚本会同时管理两个容器。vLLM 容器只连接 `llm-deployment-net` 专用 Docker 网络，不发布宿主端口；准入代理发布 `127.0.0.1:18000`。

精确 token 估算对每个 `/v1/chat/completions` 和 `/v1/completions` 请求额外调用一次 vLLM `/tokenize`。这是本地接口，实测为亚秒级；它让长输入、短输入配大输出和模板开销都能按实际 token 数判断，而不是按字符数猜测。

当前队列容量固定且有限，队列超时会拒绝请求。排队客户端主动断开后的取消感知尚未实现，因此一个已断开的长请求可能在获得槽位后才由下游发现断流；队列上限 2 和 900 秒超时限制了这一风险。后续 watchdog、硬件排他和高可用仍需按稳定运行方案继续实施。
