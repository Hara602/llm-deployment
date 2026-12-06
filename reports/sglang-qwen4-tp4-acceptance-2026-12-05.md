# Qwen4-35B-A3B SGLang 部署验收（2026-12-05）

**最终形态：4 个独立单卡实例（GPU 4/5/6/7 各一个，TP=1），统一网关入口
`http://127.0.0.1:18010/v1`，单实例上下文上限 171,520 tokens（实测）。**
配套：部署方案 `sglang-qwen4-deployment-plan-2026-12-04.md`、
代码改动 `sglang-qwen4-code-change-plan-2026-12-04.md`。

## 0. 形态变更说明（重要）

本文档 §1–§2 记录的 TP=4 合并部署（256K 通过）是中间状态。用户澄清需求为
**"单卡跑，4 卡跑 4 个实例"**，已于同日改为 4 副本形态：

| 副本 | profile | GPU | 直连端口 |
| --- | --- | --- | --- |
| A | `qwen4-35b-a3b` | 4 | 18003 |
| B | `qwen4-35b-a3b-b` | 5 | 18004 |
| C | `qwen4-35b-a3b-c` | 6 | 18005 |
| D | `qwen4-35b-a3b-d` | 7 | 18006 |

- 统一入口：`llm-qwen4-gateway` 容器，`127.0.0.1:18010`，least-inflight 轮询，
  4 上游 healthy（`gateway.sh` 已泛化支持 C/D 副本，`GATEWAY_PROFILE_C/D`）。
- 4 副本共享别名 `qwen4-35b-a3b`，权重/revision 相同。
- **单卡 256K 不可行（实测修正方案 §2.1 外推）**：KV 池实际只能分到
  **171,520 tokens**（请求 262,144 被静默截断）。原因：单卡权重不分片
  （~25 GiB GPU 侧）+ PLE/激活/CUDA graph 开销后，0.93×32 GiB 静态预算余量
  只够 ~1.1 GiB KV。方案估算偏乐观。**要 256K 必须 TP≥2**（TP=4 已验证可行，
  见 §1–§2 历史记录；TP=2 未测）。
- 处置：`MAX_MODEL_LEN=SGLANG_MAX_TOTAL_TOKENS=171520`（4 个 profile 一致），
  代理超限拒绝同步生效（180K → 400，4 副本均验证）。
- 单卡实测：168,070 token 大海捞针 PASS（12.7s，63% 深度）；经网关 168K PASS（10.5s）。
- 4 副本并发冒烟：8 请求经网关分发 2/2/1/3，全部 200；各副本 verify.sh 通过。
- 每卡显存 ~29.9 GiB / 32 GiB（mem-fraction 0.93）；宿主 RAM used ~68 GiB。
- sleep 仍关闭（上游 bug，见 §3.1）；4 卡常驻占满，让卡需 stop 对应副本。
- 测试：46 个单测全绿（2 skip 预期）。

### 0.1 副本 D 关 MTP 实验（2026-12-05，成功）

单卡 256K 的缺口来自 MTP draft 权重（3.51 GiB，方案漏算）。在副本 D
（GPU 7，:18006）置 `SGLANG_SPECULATIVE_ALGORITHM=`（空值禁用，common.sh
默认值写法同步改为 `=` 以允许显式置空）后实测：

| 项 | A/B/C（开 MTP） | D（关 MTP） |
| --- | --- | --- |
| KV 池 / 上下文上限 | 171,520 | **262,144（完整 256K）** |
| 261K 大海捞针 | 超限拒绝 | **PASS**（261,058 prompt，15.4s，63% 深度） |
| decode 速度（600 token 实测） | 346 tok/s | 172 tok/s（~2× 差距） |
| 显存占用 | ~29.9 GiB | ~31.0 GiB（池更大，avail 4.94 GiB） |

- 网关 4 上游不变；**超过 171K 的请求会被 A/B/C 的代理 400 拒绝**，
  当前网关无上下文感知路由，长文档请求需直连 `:18006`（或后续给网关加
  按 tokenize 长度分流）。
- 取舍建议：短请求/多轮对话走网关（MTP 快 2×）；>171K 长文档直连 D。
- 若要把 4 副本全改关 MTP（全部 256K、decode 减半），改 4 个 profile 的
  `SGLANG_SPECULATIVE_ALGORITHM=` + `MAX_MODEL_LEN/SGLANG_MAX_TOTAL_TOKENS=262144`
  重启即可，待用户决定。

运维（4 副本）：

```bash
# 单副本
LLM_PROFILE=qwen4-35b-a3b-b bash scripts/stop.sh
LLM_PROFILE=qwen4-35b-a3b-b REQUIRE_API_KEY=1 bash scripts/start.sh
# 网关
GATEWAY_CONTAINER_NAME=llm-qwen4-gateway GATEWAY_PORT=18010 \
GATEWAY_PROFILE_A=qwen4-35b-a3b GATEWAY_PROFILE_B=qwen4-35b-a3b-b \
GATEWAY_PROFILE_C=qwen4-35b-a3b-c GATEWAY_PROFILE_D=qwen4-35b-a3b-d \
bash scripts/gateway.sh start   # 或 stop / status
```

### 0.2 冷启动守护（2026-12-06，替代坏掉的引擎 sleep）

引擎 sleep 接口崩溃（§3.1），改为**外部守护进程管容器生命周期**：空闲自动
`stop.sh` 释放整卡，请求到达时网关通知守护 `start.sh` 冷启动，就绪后转发。

新增/改动：
- `scripts/coldstart_guard.py`：守护进程（宿主 python3，:18020）。每副本状态机
  stopped/starting/running/failed；`/coldstart/ensure`（阻塞至就绪）、
  `/coldstart/begin|end`（生成请求计数，防长请求期间被空闲停）、
  `/coldstart/touch|stop|stats`。空闲阈值默认 **1800s**，启动失败退避 300s。
- `scripts/coldstart.sh`：start/stop/restart/status/logs（setsid 脱离会话，
  pid/log 在 `cache/`）。
- `scripts/replica_gateway.py`：`--coldstart-url` + `--upstream-profile`；
  生成请求选中不健康上游时先调 ensure 冷启动再重试；begin/end 计数；
  非生成请求不触发冷启动。
- `scripts/gateway.sh`：`GATEWAY_COLDSTART_URL` 透传。

实测（2026-12-06）：
- 单副本 stop → GPU 6 显存 29.8 GiB → **2 MiB**；ensure 冷启动 **666s** 后就绪
  （本次磁盘缓存冷、权重加载 114s+；热缓存时约 2–5 min）。
- 部分副本停止时，请求 0.6s 路由到健康副本，不触发冷启动。
- **全部停止**时请求经网关自动冷启动一个副本，**121s** 返回正确答案。
- 47 个单测全绿（含网关既有 8 个用例零回归）。

运维：

```bash
bash scripts/coldstart.sh start      # 默认 idle 1800s，4 副本
COLDSTART_IDLE_SECONDS=600 bash scripts/coldstart.sh restart
bash scripts/coldstart.sh status     # 各副本 state/start_count/stop_count
# 网关需带 GATEWAY_COLDSTART_URL=http://172.19.0.1:18020（docker 网桥宿主地址）
```

注意：
- 守护进程监听 0.0.0.0:18020（网关容器经网桥访问）；控制端点无鉴权，
  与现有 admission 控制端点同策略，仅限本机/内网。
- 冷启动期间客户端需容忍分钟级延迟（网关 ensure 超时 900s）；
  有健康副本时不会冷启动，体验不变。
- 守护进程重启后状态从 docker 实际容器状态同步，不会误停正在服务的副本。

### 0.3 上下文感知路由 + 健壮性加固（2026-12-06）

**按 token 数分流**（用户需求：<156K 走 MTP 副本，≥156K 走无 MTP 的 D）：
- 网关新增 `--long-context-threshold 156000` + 每上游 `--upstream-max-model-len`
  （gateway.sh 从 profile 的 `MAX_MODEL_LEN` 自动读取，`GATEWAY_LONG_CONTEXT_THRESHOLD` 开关）。
- 生成请求先经任一健康副本 `/tokenize` 精确计数（prompt+max_tokens），
  按阈值选池：短→171520 池（A/B/C），长→262144 池（D）；池内仍 least-inflight。
- tokenize 不可用（如全停）时回退保守启发式（body 字节//2 + 输出预留），
  宁可误判为长也不误判为短。
- **400 context_length_exceeded 自动改道**：MTP 副本拒绝的边界请求自动重试 D。
- 长请求目标池全停时阻塞等冷启动（不会误路由到短池被拒）；短请求全停时
  冷启动任一 MTP 副本。
- `/gateway/stats` 新增 `routing` 计数（short/long/heuristic_fallback/context_reroutes）
  与每上游 `max_model_len`。
- **部署级硬上限**（2026-12-06 追加）：`GATEWAY_MAX_CONTEXT_TOKENS=262144`，
  估算超过 256K 的请求在网关直接 400 `context_length_exceeded`（附
  `estimated_context_tokens`），不触发任何冷启动/转发；计数
  `routing.over_limit_rejected`。实测 270K 请求 0.23s 拒绝，短请求不受影响。

**健壮性加固**：
- 守护进程看门狗：`coldstart.sh watchdog` + cron 每分钟自检拉起
  （`install-cron`/`remove-cron`），守护进程被会话清理杀死后 1 分钟内自愈。
- gateway.sh 自动把 coldstart URL 的宿主地址解析为当前 docker 网桥网关
  （网络重建后 IP 变化不再失联）。
- 守护进程 setsid 脱离会话启动，pid/log 落 `cache/`。

实测（2026-12-06）：
- 200,125 token 请求经网关 → 自动冷启动 D → 160s 返回正确 needle 答案，
  routing.long=1，A/B/C 未被误触发。
- 短请求 4 连发全部 0.2s 级，只落 A/B（D 零短请求）。
- 全停状态短请求 → 冷启动 A，137s 成功。
- 53 个单测全绿（新增 6 个路由用例；一次偶发失败复跑通过，为计时敏感用例）。

启动命令（完整形态）：

```bash
bash scripts/coldstart.sh install-cron   # 看门狗（一次性）
COLDSTART_HOST=0.0.0.0 bash scripts/coldstart.sh start
GATEWAY_CONTAINER_NAME=llm-qwen4-gateway GATEWAY_PORT=18010 \
GATEWAY_PROFILE_A=qwen4-35b-a3b GATEWAY_PROFILE_B=qwen4-35b-a3b-b \
GATEWAY_PROFILE_C=qwen4-35b-a3b-c GATEWAY_PROFILE_D=qwen4-35b-a3b-d \
GATEWAY_COLDSTART_URL=http://172.19.0.1:18020 \
GATEWAY_LONG_CONTEXT_THRESHOLD=156000 \
GATEWAY_MAX_CONTEXT_TOKENS=262144 \
bash scripts/gateway.sh start
```

## 1. TP=4 中间形态配置（历史记录，已被 §0 取代）

用户决策（2026-12-05）：改用 **GPU 4,5,6,7，TP=4**（部署时 8 卡上项目实例均已停，
无需停 27B/9B）。`profiles/qwen4-35b-a3b.env` 相应调整：

| 项 | 单卡方案 | TP=4 实际 | 理由 |
| --- | --- | --- | --- |
| GPU_IDS / TP_SIZE | 1 / 1 | 4,5,6,7 / 4 | 用户指定 |
| MAX_NUM_SEQS（--max-running-requests） | 2 | 4 | KV 分片后余量大 |
| MAX_NUM_BATCHED_TOKENS（--chunked-prefill-size） | 4096 | 8192 | 预填充更快，实测显存充裕 |
| MAX_CONCURRENT_LONG_REQUESTS / 队列 | 1 / 2 | 2 / 4 | 2×200K 并发实测通过 |
| SGLANG_CUDA_GRAPH_MAX_BS_DECODE | 4 | 8 | 与并发匹配 |
| SLEEP_MODE_ENABLED | true | **false（回退）** | 上游 bug，见 §3 |
| MIN_FREE_MIB_PER_GPU | 29000 | 0 | sleep 关闭后无唤醒预检 |

其余参数逐字保留官方 RTX 5090 NVFP4+MTP recipe（256K 四项调整见方案 §2）。
镜像 `lmsysorg/sglang:qwen4`（digest `1a2931d9…` 校验一致）、
模型魔搭 revision `bccb3d95…`（46.9 GB / 11 分片核对完整）。

## 2. 验收结果

| 项 | 结果 | 数据 |
| --- | --- | --- |
| 启动 | ✅ | 首次 ~14 min（权重加载 + FlashInfer autotune）；二次 ~5 min（缓存复用）。缓存落 `/data/chr/llm-cache`（`CACHE_ROOT`） |
| KV 池 | ✅ | `max_total_num_tokens=262144`，FP4 KV（`fp4_e4m3_block16`），page 64 |
| 显存 | ✅ | 每卡仅 ~11 GiB / 32 GiB（TP=4 权重分片 + PLE offload），余 ~19.5 GiB/卡 |
| 256K 大海捞针 | ✅ | 250,153 tokens 49.1s 首次 / 261,138 tokens 16.5s，63% 深度 needle 命中，答案正确 |
| 实际上限 | ⚠️ | prompt+输出+MTP 预留 ≤262,144；261,131+64 通过，262,073+32 被 retract（0 输出）。**建议业务 prompt ≤261,000** |
| 超限拒绝 | ✅ | 270K prompt → 代理 400 `context_length_exceeded`（`MAX_MODEL_LEN` 截断生效，SGLang tokenizer 报 1,048,576 被正确钳制） |
| 长请求并发 | ✅ | 2×200,312 tokens 同时提交，双双 PASS（12.5s / 24.6s，第二条排队） |
| 工具调用 | ✅ | `qwen4` parser 输出规范 `tool_calls`（get_weather/杭州） |
| 思考模式 | ✅ | `reasoning_content` 113 字符 + 正确答案（9.9>9.11）；`enable_thinking=false` 可关 |
| 吞吐基准 | ✅ | c4/1K-in/128-out：输出 139 tok/s，TTFT 中位 325ms，**MTP accept length 2.51** |
| 预填充速度 | ✅ | ~15,300 tok/s（分块 8192），256K TTFT ≈ 16s |
| 端点封锁 | ✅ | `/generate` 501；`/flush_cache`、`/release_memory_occupation` 404（代理拦截） |
| gpu-guard | ✅ | issues=[]（白名单已含 `sglang::scheduler_TP*` 与主进程 `/opt/sglang/bin/python`） |
| verify.sh | ✅ | 3 次通过，报告在 `reports/deployment-verification-qwen4-35b-a3b-*.json` |
| 单元测试 | ✅ | 45 个全绿（2 skip 为无 legacy .env 的预期跳过） |

## 3. 发现的问题与处置

1. **sleep 崩溃（上游 bug，已回退关闭）**：`POST /release_memory_occupation`
   （tags=kv_cache,weights）触发 scheduler `weight_updater.py:547` CUDA illegal
   memory access → SIGQUIT 全进程重启。与方案 §6.9 预判一致（MTP+memory-saver
   组合官方未验证）。处置：`SLEEP_MODE_ENABLED=false` 常驻，4 卡各占 ~11 GiB。
   代码路径保留（单测覆盖），上游修复后可直接重开。
   注意：崩溃前显存确实全部释放过（2 MiB），说明是释放路径后段的 bug，非配置问题。
2. **`/flush_cache` 漏网**：SGLang 该端点不在原封锁清单，带用户 key 可穿透代理。
   已加入 `INTERNAL_ONLY_ENDPOINTS` 并热更新代理（`start.sh --proxy-only`）。
3. **gpu-guard 误报**：SGLang 主进程（HTTP server，~584 MiB）名为
   `/opt/sglang/bin/python`，已加白名单。
4. **benchmark.sh 参数适配**：该镜像 `sglang.benchmark.serving` 无
   `--endpoint/--ignore-eos/--percentile-metrics/--metric-percentiles`；
   `random` 数据集需联网下 ShareGPT（离线环境失败）→ 改 `random-ids`（纯本地随机 token）。
5. **代理要求 Content-Length**：手动 curl 控制端点需 `-H 'Content-Length: 0'`（既有行为，非 bug）。
6. ** tokenizer drift 告警**：`Qwen4VLProcessor` 缺 `_get_num_multimodal_tokens`，
   多模态 token 估算回退 decode+retokenize；纯文本路径无影响。

## 4. 运维速查

```bash
export LLM_PROFILE=qwen4-35b-a3b
bash scripts/verify.sh                 # 冒烟
bash scripts/stop.sh                   # 停（权重/缓存保留）
REQUIRE_API_KEY=1 bash scripts/start.sh  # 起（~5 min，缓存在 /data）
bash scripts/wait-ready.sh 900
bash scripts/benchmark.sh 4 16 1024 128
python3 scripts/gpu-guard.py --json
# API：http://127.0.0.1:18003/v1  模型名 qwen4-35b-a3b  key 在 .secrets.env
```

- 256K 请求客户端超时设 ≥300s（实测 TTFT ~16s，但排队/多轮会更久）。
- 思考默认开；关闭用 `chat_template_kwargs: {"enable_thinking": false}`。
- 多轮需回传 `reasoning_content`（preserve_thinking 默认 true）。
- 无 sleep：4 卡常驻 ~11 GiB/卡；如需让卡，`stop.sh` 完全释放。

## 5. 未尽事项

- sleep/wake 待上游修复后重测（代码已就绪，改 `SLEEP_MODE_ENABLED=true` +
  `MIN_FREE_MIB_PER_GPU` 校准即可）。
- 27B/9B vLLM 容器已由用户删除（2026-12-05 确认），权重目录也已清空
  （主 checkout `models/` 仅剩 `.gitkeep`，`/data/chr/llm-models` 只有 Qwen4）。
  profiles（qwen3.5-9b-a/b、qwen3.8-27b）与网关脚本保留在仓库；如需恢复服务，
  先重新下载权重再 start。GPU 0/1/2 空闲，与 Qwen4（4-7）无冲突。
  两个 legacy 备份容器（`llm-*-gpu01-backup`）已于 2026-12-05 删除。
- 根分区仍紧张（~8 GiB），Qwen4 自身缓存已全部落 /data；清理建议见前次会话。
