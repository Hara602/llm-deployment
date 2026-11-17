# Docker 环境检查报告

检查日期：2026-11-14  
项目：`/home/chr/llm-deployment`  
范围：只读检查及用户完成组变更后的复查；项目检查操作没有安装组件、修改账号权限、拉取镜像、启动或停止容器、重启服务。

## 结论

用户已将 `chr` 加入 `docker` 组并执行 `newgrp docker`，Docker 访问权限问题已解决。复查成功读取服务端、容器、镜像和运行时信息。

后续容器清理：经用户确认，已删除 60 个 MAGMA Poppler 测试容器和 1 个 `firmrec` 容器。当前剩余 6 个容器，其中 5 个运行、1 个停止；23 个镜像标签和 1 个卷仍保留。详见 [删除清单](container-deletion-manifest-2026-11-14.json) 和 [复核结果](container-deletion-result-2026-11-14.json)。

当前 GPU 部署的主要前置问题是 NVIDIA Container Toolkit 缺失：未发现标准软件包及命令，Docker 注册运行时中也没有 `nvidia`。容器内 CUDA 尚未验证。

另发现宿主机 `8000` 端口已有监听，项目默认宿主端口调整为检查时空闲的 `18000`；容器内部端口仍为 `8000`。宿主 Docker 有 5 个正在运行的容器，后续运行时配置及 Docker 重启应安排维护窗口。

## 已确认结果

| 检查项 | 结果 | 依据 |
| --- | --- | --- |
| Docker 客户端 | `29.3.0`，API `1.54` | `docker version` 的 Client 信息 |
| Docker 服务端 | `29.3.0`，API `1.54` | 组权限生效后读取 Server 信息 |
| Docker Engine 软件包 | `docker-ce`、`docker-ce-cli` 均已安装，版本 `5:29.3.0-1~ubuntu.22.04~jammy` | `dpkg-query` |
| containerd 软件包 | `containerd.io` 已安装，版本 `2.2.2-1~ubuntu.22.04~jammy` | `dpkg-query` |
| Compose | `v5.1.0` | `docker compose version` |
| Docker context | `default` | `docker context show` |
| Docker endpoint | `unix:///var/run/docker.sock` | context endpoint 检查 |
| Docker 服务 | `active / running`，开机启用 | `systemctl show docker` |
| containerd 服务 | `active / running`，开机启用 | `systemctl show containerd` |
| 套接字权限 | `root:docker`，`srw-rw----`，即 `0660` | 沙箱外文件状态检查 |
| 当前账号用户组 | 已包含 `docker` | 用户终端输出及账号组数据库复查 |
| Docker API 访问 | 成功 | `docker version`、`docker info`、`docker ps` 等 |
| 容器数量 | 共 67 个：5 个运行、62 个停止 | `docker info`、`docker ps -a` |
| 镜像数量 | 23 个 | `docker info`、`docker image ls` |
| 存储与 cgroup | `overlayfs`、cgroup v2、systemd cgroup 驱动 | `docker info` |
| Docker 数据目录 | `/data/docker`，所在文件系统剩余约 3593.6 GiB | `docker info` 及文件系统空间检查 |
| 注册运行时 | `io.containerd.runc.v2`、`runc`，默认 `runc` | `docker info` |
| Live restore | `false` | `docker info` |
| 宿主机端口 | `8000` 已监听，`18000` 检查时无监听 | `ss -ltnp` |
| 宿主 GPU | 8 张 RTX 5090，每张 `32607 MiB` | 沙箱外 `nvidia-smi` |
| GPU 驱动 | `580.126.20` | `nvidia-smi` |
| GPU 负载快照 | 各卡利用率均为 0%，显存占用 2–6 MiB | 仅代表检查时状态 |
| 项目文件系统剩余空间 | 约 418.6 GiB | 项目路径所在文件系统检查 |

组变更前已启动的检查进程仍保留旧组身份，复查通过 `sg docker` 运行只读 Docker 命令并成功获取服务端响应。无需依赖非交互 sudo 读取 Docker 信息。

## 现有容器、镜像与磁盘

| 运行中容器 | 重启策略 |
| --- | --- |
| `split-view-exp1-sherpa` | `no` |
| `zzjh-attachment-analyzer` | `unless-stopped` |
| `xollvm22` | `no` |
| `zzjh-roundcube` | `unless-stopped` |
| `zzjh-mailserver` | `unless-stopped` |

这 5 个容器均使用 `runc`，`DeviceRequests` 为空；这些检查不能代替专门的 GPU 容器测试。现有镜像标签中未发现 vLLM、SGLang、`nvidia/cuda` 或 TensorRT 推理镜像。

`docker system df` 报告镜像约 153.4 GB、容器可写层约 1.661 GB、构建缓存约 63.92 GB。未执行任何清理；报告中的逻辑占用与文件系统物理剩余空间分别记录。

当前未启用 live restore，且两个运行中容器的重启策略为 `no`。后续如需重启 Docker，应先安排已有服务的中断与恢复，不能假设所有容器会自动恢复。

## NVIDIA 容器组件

以下四个软件包均未在 dpkg 数据库中找到：

```text
nvidia-container-toolkit
nvidia-container-toolkit-base
libnvidia-container1
libnvidia-container-tools
```

`nvidia-ctk`、`nvidia-container-cli`、`nvidia-container-runtime` 均不在命令搜索路径中，在常见安装位置也未找到。以下配置文件同样未发现：

```text
/etc/nvidia-container-runtime/config.toml
/etc/cdi/nvidia.yaml
/var/run/cdi/nvidia.yaml
```

可读的 `/etc/docker/daemon.json` 中没有 `runtimes` 或 `default-runtime` 配置项。复查取得的 Docker 运行时清单只有 `io.containerd.runc.v2` 和 `runc`，未注册 `nvidia`。

## 尚未验证的项目

- Toolkit 安装配置后的运行时 / CDI 与实际 GPU 设备注入能力。
- 容器内 CUDA 运算及双卡模型推理。
- 模型部署前所选 GPU 和宿主 `18000` 端口是否仍然空闲。

## 后续处理顺序

1. 已完成：将账号加入 `docker` 组，并成功读取 Docker 服务端。
2. 待执行：安装 NVIDIA Container Toolkit，并按官方 Docker 接入流程配置运行时。
3. 待执行：结合现有 5 个容器及其重启策略，安排配置生效和 Docker 重启。
4. 待执行：重新检查 `docker info`，再用只暴露所选两张 GPU 的测试容器验证设备可见性和 CUDA。
5. 待执行：确认宿主 `18000` 端口可用，再准备模型镜像和权重；默认使用双卡，最多按需使用四卡。

步骤 1 由用户完成，复查已确认。其余步骤尚未执行；Toolkit 安装和宿主 Docker 配置变更需要管理员权限。

## 官方依据

Docker 文档说明了 Unix 套接字、Docker 用户组、重新登录要求和 live restore 行为；NVIDIA 官方文档说明了 Toolkit 安装、Docker 运行时配置和服务重启流程。

- Docker：`https://docs.docker.com/engine/install/linux-postinstall/`
- Live restore：`https://docs.docker.com/engine/daemon/live-restore/`
- NVIDIA：`https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html`
