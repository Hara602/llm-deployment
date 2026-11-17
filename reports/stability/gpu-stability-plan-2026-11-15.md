# GPU 隔离与稳定运行评估

日期：2026-11-15  
检查时间：2026-11-15 03:41–03:44（Asia/Shanghai）  
服务：`llm-deployment-api`  
保留 GPU：物理 GPU 0、1

## 当前结论

当前运行状态正常，但两台 GPU 没有硬件级排他隔离，不能承诺其他任务绝对不会争用。

- `gpu-guard.py` 检查结果为 PASS。
- GPU 0：已用 21,029 MiB，空闲 11,081 MiB，利用率 0%，温度 30°C。
- GPU 1：已用 20,991 MiB，空闲 11,119 MiB，利用率 0%，温度 30°C。
- GPU 0、1 上只有 `VLLM::Worker_TP0` 和 `VLLM::Worker_TP1`。
- GPU 0、1 的 Compute Mode 均为 `Default`。
- 容器运行正常，OOMKilled 为 false，RestartCount 为 0，重启策略为 `unless-stopped`。
- Docker 服务已设为开机启用；容器日志轮转配置为 10 MiB × 3。
- 其余 5 个正在运行的容器均使用 `runc`，没有 NVIDIA runtime 或 GPU 设备可见性配置。

## 风险判断

### 1. CUDA 任务争用

其他进程不会直接从已经运行的 vLLM 进程中“抢走”已分配的显存，但在 `Default` 计算模式下可以：

- 在剩余约 11 GiB 显存中创建 CUDA context 并运行计算。
- 争用 SM、显存带宽、PCIe、CPU、内存带宽和电源。
- 在 vLLM 后续临时申请显存时造成 CUDA OOM。
- 让长上下文请求延迟显著上升或触发调用方超时。

宿主机上的 `/dev/nvidia0`、`/dev/nvidia1` 当前对所有本地用户可读写。Docker 的
`NVIDIA_VISIBLE_DEVICES=0,1` 只控制容器内部能看到哪些设备，不是权限隔离。

### 2. 容器被人为停止或删除

本机 `docker` 组当前有 5 个账号。Docker 组权限等同于高权限系统管理能力，
组内成员能够执行 `docker stop`、`docker rm`、修改重启策略或启动其他 GPU 容器。
因此 `unless-stopped` 只能处理进程退出和 Docker 守护进程重启，不能阻止有权限的用户
主动停止容器。

### 3. 服务和主机故障

当前容器是单实例。进程退出后 Docker 会自动拉起，但近 `256K` 模型冷启动实测约需
3 分钟；进程未退出而 API 卡死时，`unless-stopped` 也不会自动恢复。
驱动重置、宿主机重启、管理员维护、底层存储故障和电源/散热故障都可能导致服务中断。

## 推荐的稳定措施

### P0：立即执行

1. 明确 GPU 0、1 为本项目保留设备，所有其他 GPU 任务只调度到 GPU 2–7。
2. 每 5 分钟运行 `gpu-guard.py`，监控非本项目 CUDA 进程、剩余显存、温度、容器状态、
   `/health` 和 `/v1/models`，并把非零退出码接入告警。
3. 应用层限制长上下文并发。同一时刻只允许一个接近 256K 的请求；短请求并发不超过
   `MAX_NUM_SEQS=4`，并设置客户端超时、重试和有上限的输出 token。
4. 保持当前 0.65 显存利用率，不为了“占卡”盲目提高到 90% 以上；当前约 11 GiB
   余量用于 CUDA graph、NCCL 和运行时波动。

### P1：需要协调维护窗口

1. 如需硬件级 CUDA 排他，可协调全部 GPU 0/1 使用者后设置：

   ```bash
   sudo nvidia-smi -i 0,1 -c EXCLUSIVE_PROCESS
   ```

   `EXCLUSIVE_PROCESS` 允许多线程使用同一进程的 CUDA context，但只允许一个进程
   在目标 GPU 上持有 context。本项目每卡只有一个 vLLM worker，结构上兼容。
   该设置会影响所有 GPU 0/1 使用者；重启或驱动维护后必须复核，生产环境应使用
   受管 systemd 单元在启动阶段重新设置。
2. 重建容器以应用已经加入 `start.sh` 的 Docker healthcheck。Docker 只会标记
   `unhealthy`，不会自动重启不健康容器，因此仍需外部 Python watchdog 连续检测并告警。
3. 禁止无人值守升级 NVIDIA 驱动和内核；驱动、内核和 Docker 升级统一安排维护窗口，
   升级后重做 GPU、TP=2、256K 和质量冒烟测试。

### P2：有持续可用性要求时

1. 使用剩余两张可调度 GPU 运行第二套实例，并由健康检查网关切换流量。这样可以覆盖
   单实例进程故障，但会增加两套模型显存占用和运维复杂度。
2. 第二套实例仍位于同一宿主机，不能覆盖宿主机重启、驱动或电源故障。严格要求持续
   可用时，需要第二台 GPU 主机或跨主机的服务副本。
3. 设置明确的 SLO，例如 99% 请求成功率、P95 延迟、故障恢复时间，再通过压测和
   故障注入验证，不能用“容器处于 running”替代业务可用性验收。

## 验收命令

```bash
cd /home/chr/llm-deployment
sg docker -c 'python3 scripts/gpu-guard.py'
```

退出码为 0 表示当前检查通过；退出码为 1 或 2 时应立即告警并人工确认。
最新检查报告位于 `reports/stability/gpu-guard-latest.json`。
