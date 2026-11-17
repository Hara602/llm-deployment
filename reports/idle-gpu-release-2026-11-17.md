# 空闲释放显卡与快速唤醒（vLLM sleep mode）

日期：2026-11-17
适用配置：GPU 0、1，`Qwen/Qwen3.8-27B-FP8`，TP=2，FP8 KV cache，`MAX_MODEL_LEN=262144`

## 1. 问题与结论

GPU 0、1 是共用设备，长期空转占用会挤占其他人的可用显存。目标是在没有推理请求时尽快把显存还给调度方，需要时又能立刻提供服务。

结论：使用 vLLM 内置 sleep mode（level 1）释放显存，由准入代理按空闲时间和请求到达自动切换。实测：

| 指标 | 结果 |
| --- | --- |
| 进入休眠 | `0.66–0.70 s`（首次休眠 `16.0 s`，见第 4 节） |
| 唤醒 | `0.61–0.66 s` |
| 每卡显存占用 | `20,533–20,557 MiB` → `1,657 MiB`，释放约 `18.9 GiB/卡` |
| 每卡可分配空闲显存 | `11,553 MiB` → `30,950 MiB` |
| 从休眠状态发出请求到拿到完整响应 | `0.86 s`（含唤醒 `0.66 s` 与生成） |
| 三轮 sleep/wake 后进程 RSS | 无变化（`25.79 GiB` / `25.71 GiB`），无泄漏 |
| 质量门禁（唤醒后执行） | `38/40`，加权 `95.0%`，与休眠前基线完全一致 |
| 近 256K 检索（唤醒后执行） | `2/2` 通过，检索用例 `91.2 s` |

休眠不终止进程：模型权重从显存撤到宿主内存，KV cache 直接丢弃。因此唤醒不需要重新读盘、重新编译或重新捕获 CUDA graph，代价是宿主内存多占约 `29 GiB` 和 KV/前缀缓存失效。

## 2. 为什么不是整机停容器

`docker stop` 把进程和 CUDA 上下文一起销毁，恢复要重新加载 28.77 GiB 权重、建 KV pool、捕获 CUDA graph。即使编译缓存和页缓存都命中，热恢复仍需数十秒到数分钟，且每次都要跑完整初始化。

sleep mode 只释放显存，进程、CUDA 上下文、NCCL 通信子和编译产物都保留，所以两个方向都是秒级。这是选择 sleep 而不是 scale-to-zero 的唯一理由：**共用显卡需要的是"秒级让卡"，不是"省进程"**。

## 3. 实现

### 3.1 vLLM 侧

`start.sh` 在 `SLEEP_MODE_ENABLED=true` 时追加 `--enable-sleep-mode`，并注入 `VLLM_SERVER_DEV_MODE=1`。

vLLM 0.26 的 `/sleep`、`/wake_up`、`/is_sleeping` 注册在 dev 路由中，只有 `VLLM_SERVER_DEV_MODE=1` 时才挂载，启动日志会打印：

```text
WARNING: Development endpoints are enabled! This should NOT be used in production!
Route: /sleep, Methods: POST
Route: /is_sleeping, Methods: GET
```

sleep mode 会强制使用 cumem allocator（日志 `Enabling cumem allocator because sleep mode requires it`）。

只用 **level 1**：

| level | 行为 | 能否就地唤醒 |
| --- | --- | --- |
| 0 | 只暂停调度，不动显存 | 能，但不释放显存 |
| 1 | 权重撤到宿主内存，KV cache 丢弃 | 能，`wake_up` 拷回权重并重建 KV |
| 2 | 权重和 KV 全部丢弃 | 不能，权重没有备份 |

因此 `SLEEP_LEVEL` 只允许 `1`，`start.sh` 和代理都会拒绝其他值。

`POST /sleep?level=1&mode=wait` 使用 `mode=wait`，让引擎先处理完在途请求再进入休眠；`wake_up` 之后 `post_kv_cache_wake_up()` 会重新初始化 FP8 KV scale，否则 KV 值全为零、输出变成乱码。

### 3.2 准入代理侧

`scripts/admission_proxy.py` 新增 `EngineSleepController`，与长请求队列共用同一层准入：

- `begin_request()`：请求开始前登记在途计数；若引擎在休眠，触发 `wake_up` 并等待就绪（受 `SLEEP_TRANSITION_TIMEOUT_SECONDS` 约束）。
- `end_request()`：清除在途计数并刷新最近活动时间。
- 后台监视线程每 `SLEEP_CHECK_INTERVAL_SECONDS` 检查一次，连续 `IDLE_SLEEP_SECONDS` 无请求且无在途请求时自动休眠。
- `sleep_now()` 在有任何在途请求时返回 `409 engine_busy`，不会把正在生成的请求掐断。
- 启动时先用 `/is_sleeping` 对齐后端真实状态，避免代理重启后误判。

端点：

| 端点 | 作用 |
| --- | --- |
| `GET /admission/stats` | 原有统计，新增 `sleep` 段（状态、计数、最近耗时、错误） |
| `GET /admission/health` | 新增 `sleep` 段 |
| `POST /admission/sleep[?level=1]` | 立即休眠，在途请求存在时返回 `409` |
| `POST /admission/wake` | 立即唤醒并等待就绪 |

`scripts/power.sh status|sleep|wake` 是对这三个端点的简单封装。

不计 GPU 的请求（`/tokenize`、`/detokenize`、`/tokenizer_info`）不触发唤醒，休眠期间仍可用；`GET` 请求（例如 `/v1/models`）同样不唤醒。实测休眠状态下 `/v1/models` 与 `/tokenize` 都返回 `200`，引擎保持休眠。

### 3.3 安全边界

`VLLM_SERVER_DEV_MODE=1` 会同时暴露 `/collective_rpc`、`/update_weights`、`/pause`、`/reset_prefix_cache` 等端点，且 **dev 路由不校验 API key**。因此：

1. vLLM 容器不发布任何宿主端口，只在 `llm-deployment-net` 内监听。
2. 准入代理维护 `INTERNAL_ONLY_ENDPOINTS` 拒绝表，覆盖全部 dev 路由，返回 `404 endpoint_not_available`。
3. 拒绝判断使用规范化路径（`urllib` 解码 + `posixpath.normpath`），`//sleep`、`/sleep/`、`/%73leep`、`/x/../sleep` 等变形都会被命中；测试里逐条断言这些变形无法到达后端。

只有具备 Docker 权限、能自行接入该网络的人才能绕过上述限制。宿主 `127.0.0.1:18000` 只暴露代理。

## 4. 实测记录

### 4.1 显存与宿主内存

| 状态 | GPU 0 已用 | GPU 1 已用 | 每卡空闲 | 后端容器内存 | 进程 RSS（TP0/TP1） |
| --- | ---: | ---: | ---: | ---: | --- |
| 唤醒 | `20,557 MiB` | `20,557 MiB` | `11,553 MiB` | `78 GiB` | `25.79 / 25.71 GiB` |
| 休眠 | `1,657 MiB` | `1,657 MiB` | `30,950 MiB` | `78 GiB` | `25.79 / 25.71 GiB` |

休眠后仍在每卡保留约 `1.6 GiB`：CUDA 上下文、NCCL 缓冲和驱动开销不在 cumem 分配器池内，vLLM 也不会释放。这部分无法让出，但释放出的约 `18.9 GiB/卡` 已能被其他进程分配。

宿主 `MemAvailable` 在两种状态下基本不变（约 `406 GiB`），vLLM 把权重备份到既有宿主页池中，没有引发额外换页。`free` 报的 `used` 也不因此上升一个 29 GiB 台阶。

### 4.2 切换耗时

| 操作 | 第 1 次 | 后续 |
| --- | ---: | ---: |
| sleep | `16.0 s` | `0.66–0.70 s` |
| wake | `0.65 s` | `0.61–0.66 s` |

首次休眠 `16.0 s` 是 cumem 分配器为 29 GiB 权重申请并 pin 宿主内存的一次性成本；之后释放的宿主页被同一进程复用，降到亚秒级。唤醒稳定在 0.6 秒级，等于把 29 GiB 通过 PCIe 拷回显存。

### 4.3 端到端

休眠状态下用 `scripts/call.py` 直接提问，客户端无需任何改动：

```text
耗时: 0.807 s
```

对应代理日志中的唤醒 `655.1 ms`，即客户端只感知到一次约 0.8 秒的普通请求。

### 4.4 连续切换稳定性

连续 3 轮 sleep/wake 后进程 RSS 与显存占用回到原值，`sleep_failures`、`wake_failures` 均为 `0`。

### 4.5 功能与质量验收（均在休眠后执行）

| 验收 | 结果 |
| --- | --- |
| `scripts/verify.sh` | 通过：`/health`、模型列表、非流式、流式、无 key `401`，并新增断言 `sleep.enabled=true`、`sleep_level=1` |
| `scripts/gpu-guard.py` | PASS，报告含 `sleep` 字段 |
| `scripts/quality-test.sh`（40 项核心集） | `38/40`，加权 `95.0%` |
| 失败项 | `zh_math_09`（期望 `1118元`，实际 `1138元`）、`en_exact_22`（期望 `Ready.`，实际 `Ready`），与休眠前完全相同的两项 |
| `tests/quality/context-256k.json` | `2/2`：近 256K 检索通过（`91.2 s`），超限请求被正确拒绝 |
| `tests/test_admission_proxy.py` | `17/17` 通过，含休眠、预检跳过与唤醒熔断测试 |

## 5. 配置

```text
SLEEP_MODE_ENABLED=true
IDLE_SLEEP_SECONDS=300
SLEEP_LEVEL=1
SLEEP_CHECK_INTERVAL_SECONDS=30
SLEEP_TRANSITION_TIMEOUT_SECONDS=300
WAKE_ON_REQUEST=true
MIN_FREE_MIB_PER_GPU=20000
```

| 变量 | 含义 |
| --- | --- |
| `SLEEP_MODE_ENABLED` | 总开关。关闭时不追加 `--enable-sleep-mode`，不启用 dev 路由，代理也不调用休眠端点 |
| `IDLE_SLEEP_SECONDS` | 空闲多久后自动休眠，`0` 表示只能手动 `power.sh sleep` |
| `SLEEP_LEVEL` | 只能为 `1` |
| `SLEEP_CHECK_INTERVAL_SECONDS` | 监视轮询间隔，决定实际休眠时刻相对阈值最多晚这么久 |
| `SLEEP_TRANSITION_TIMEOUT_SECONDS` | 单次 sleep/wake 调用的超时 |
| `WAKE_ON_REQUEST` | `true` 表示请求自动唤醒；`false` 时休眠期间推理请求返回 `503 engine_asleep` |
| `MIN_FREE_MIB_PER_GPU` | 唤醒前预检：任一保留卡空闲显存低于此值时不唤醒，保持休眠，`503 engine_wake_skipped`；`0` 关闭预检 |

只改这些变量时用 `bash scripts/start.sh --proxy-only` 即可；打开或关闭 `SLEEP_MODE_ENABLED` 需要重建 vLLM 容器。

## 6. 限制与风险

1. **唤醒需要显存，不足会把引擎卡死**：唤醒要在 1.6 GiB 基线上重新映射约 18.9 GiB/卡。若休眠期间这部分被邻居占走，`wake_up` 会中途 OOM，把引擎留在半映射的死状态——`/is_sleeping` 仍返回 true 但 `/sleep` 也 500，显存无法回收，只能重启后端容器（实测：邻居占 12 GiB/卡、空闲 17.6 GiB 时唤醒即卡死，每卡残留约 31.9 GiB）。代理用 `MIN_FREE_MIB_PER_GPU=20000` 做唤醒前预检：空闲不足就不唤醒，保持干净休眠，等邻居释放后自动恢复。因此共用显卡的前提是显存约定优先给本项目唤醒使用；预检阈值必须覆盖唤醒所需（当前 20000 MiB 对约 18.9 GiB 留有余量）。
2. **KV 与前缀缓存随休眠失效**：唤醒后首个长请求需要重新预填充。满 256K 请求的预填充成本会原样重来，延迟敏感场景应把 `IDLE_SLEEP_SECONDS` 调大。
3. **宿主内存**：常驻约 `29 GiB` 的权重备份，加上页缓存。宿主机内存不足时 wake 会退化为重新读盘甚至失败。
4. **不释放 1.6 GiB/卡**：CUDA 上下文和 NCCL 缓冲常驻，sleep 无法归还。
5. **首次休眠较慢**：`16 s` 一次性成本，出现在冷启动后第一次休眠；如果对首次让卡时延敏感，可在启动验收后立即手动 `sleep` 一次预热。
6. **进程仍存活**：`nvidia-smi` 仍能看到两个 `VLLM::Worker` 进程（各约 `1.6 GiB`），但显存已可被他人分配。GPU 利用率、温度和风扇不会因此降为零负载。
7. **dev 端点**：代理的拒绝表是白名单式黑名单，vLLM 升级新增 dev 路由时需要同步补充 `INTERNAL_ONLY_ENDPOINTS`，并在升级后重跑 `test_internal_sleep_endpoint_is_blocked`。
8. **排队请求不断链**：队列中的长请求属于"在途"，休眠不会发生在它们等待期间；因此排队超过 `IDLE_SLEEP_SECONDS` 不会误触发休眠。
9. **唤醒失败熔断**：万一预检放行后仍因竞态 OOM，代理把状态锁为 `failed`、停止重试并明确告警（`gpu-guard.py` 检测到 `state=failed` 时报 issue），避免对一个已卡死的引擎反复唤醒、刷日志。恢复需重启后端容器。

## 7. 唤醒前显存预检（OOM 卡死防护）

### 7.1 发现的缺陷

共用显卡的核心风险在唤醒而非休眠。初版实现假设唤醒总成功，失败时保持 `asleep` 并退避 5 秒重试。实测推翻了该假设：

邻居进程占用每卡 12 GiB 后，空闲降到 17.6 GiB，低于唤醒所需的约 18.9 GiB。此时 `wake_up` 中途 `CUDA Error: out of memory`，vLLM 把引擎留在“部分映射”的死状态：

| 现象 | 实测值 |
| --- | --- |
| `/is_sleeping` | 仍返回 `true` |
| 再次 `/sleep` | 返回 HTTP 500 |
| 每卡残留占用 | `31,910 MiB`（空闲仅 `200 MiB`） |
| 残留能否回收 | 否，只能重启后端容器 |
| 代理行为 | 每个请求都重试唤醒，`wake_failures` 累计到 166，日志刷屏 |

即一次唤醒失败就让引擎彻底不可用，且代理还在制造重试风暴。

### 7.2 修复

两层防护，均已实机验证：

1. **唤醒前预检**：`EngineSleepController._memory_ok_for_wake()` 在发起唤醒前调用 `nvidia-smi` 读取每张保留卡的空闲显存，低于 `MIN_FREE_MIB_PER_GPU` 就**不唤醒**，保持干净休眠，返回 `503 engine_wake_skipped`。`nvidia-smi` 查询失败时视为放行，绝不因工具缺失而阻断唤醒。
2. **失败熔断**：万一预检放行后仍因竞态 OOM，`_wake_worker` 把状态锁为 `failed` 而非回到 `asleep`，停止一切重试，后续请求返回 `503 engine_failed`，`gpu-guard.py` 检测到该状态报 issue 提示重启。

代理容器为读取显存获得 utility-only GPU 访问（`NVIDIA_DRIVER_CAPABILITIES=utility`），不创建 CUDA 上下文、不占显存、不出现在 compute-apps，且容器保持 `--read-only`。仅在 `MIN_FREE_MIB_PER_GPU!=0` 时注入。

### 7.3 实机验证

复现 OOM 场景：休眠 → 邻居占 12 GiB/卡 → 空闲 17,670 MiB（< 20000 阈值）→ 发推理请求：

```text
HTTP 503 {"code":"engine_wake_skipped",
          "details":"insufficient free memory: min=17670 MiB < required=20000 MiB"}
```

引擎状态保持 `asleep`、`wake_count=0`（根本没尝试唤醒）、显存完好；停掉邻居后空闲回到 30,461 MiB，下一个请求**自动唤醒成功**（`0.874 s`，唤醒 `619.6 ms`），回复正确。整个“让卡 → 邻居用 → 邻居释放 → 自动恢复”闭环通过，全程无卡死、无重试风暴。
