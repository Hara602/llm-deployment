# 模型与镜像选择记录

日期：2026-11-15  
状态：已锁定并导入镜像、完成模型下载；NVIDIA runtime、双卡 GPU 容器、TP=2 模型服务和接口冒烟均已验证。实际运行结果见 [部署报告](deployment-report-2026-11-15.md)。

## 首期模型

| 项目 | 值 |
| --- | --- |
| 仓库 | `Qwen/Qwen3.8-27B-FP8` |
| Revision | `c3a462cc3d38cf351f3b26cbd763469eeb74ef81` |
| Last modified | 2026-11-07T04:42:31Z |
| 架构 | `Qwen3_5ForConditionalGeneration` |
| 权重精度 | 官方 block-scaled FP8 |
| 权重分片 | 64 个 layer 文件、1 个 MTP 文件、1 个 outside 文件 |
| 本机顶层模型文件总量 | `30,890,041,705` bytes，约 28.77 GiB（2026-11-15 核查） |
| 适配设计 | 首期使用 `--language-model-only`，不加载视觉输入 |

仓库包含文本、图像和视频配置。首期 API 只提供文本推理；模型的多模态能力不带到首期服务。

BF16 仓库 `Qwen/Qwen3.8-27B@37561816e66b5b9153b1b64c10968c18c1e6f4a0` 曾作为初版候选。其文件总量约 55.6 GB、权重约 51.7 GiB，在双卡上会明显压缩 KV cache 和运行缓冲空间。官方 vLLM recipe 的 2×RTX 5090 路线采用 FP8，因此项目将 BF16 改为按需质量对照，不作为首期默认配置。

## 镜像

| 项目 | 值 |
| --- | --- |
| 标签 | `vllm/vllm-openai:qwen38` |
| linux/amd64 manifest digest | `sha256:d392f621bb3e372ecc09f0b0cb88099afe9fa05d37a0450de45eeb8c12b6787e` |
| vLLM source commit | `3a0914114705fa38d4c3171d0746c1a6b6f10209` |
| 镜像构建标识 | `inferactinc/dev:wtn-3a09141-x86_64-cu13.0.1` |
| CUDA | 13.0 |
| 镜像声明的驱动范围 | 包含驱动 575 及以上分支 |
| 本机驱动 | `580.126.20` |
| CUDA arch list | 包含 `12.0`，对应 RTX 5090 的 SM120 |

## Docker 镜像获取

安装 Toolkit 前，本机 Docker 服务进程加载了失效的阿里云 registry mirror，直接执行 `docker pull vllm/vllm-openai:qwen38` 会返回：

```text
403 Forbidden
```

Docker Hub 的直接清单检查成功。为避免在导入镜像前重启共享 Docker 服务，项目使用经 SHA256 校验的 `crane v0.22.1` 从 Docker Hub 直接拉取 linux/amd64 镜像并生成本地 tar，再通过 `docker load` 导入。Toolkit 安装阶段已完成 Docker 重启并恢复原有容器，重启后的 runtime 清单包含 `nvidia`。

## 双卡选择

| GPU | UUID | PCI Bus | NVIDIA 报告 NUMA | CPU 亲和范围 |
| --- | --- | --- | --- | --- |
| 0 | `GPU-f91c40dc-939b-86fd-1f12-0ea1b49fee4d` | `00000000:01:00.0` | 3 | 48-63,176-191 |
| 1 | `GPU-70adb66c-29ad-6f18-513c-27fb84a91d1a` | `00000000:21:00.0` | 2 | 32-47,160-175 |

首期选择 GPU 0、1。检查时 8 张卡均为 0% 利用率、无计算进程；GPU 0、1 的 CPU 亲和区邻近。`nvidia-smi topo -m` 对所有 GPU 对显示 `SYS`，即没有 NVLink 或 PCIe 同级直连标记。实际启动确认 TP=2 可通过 NCCL 运行；SM120 的 SymmMem 与 custom allreduce P2P 路径不可用，vLLM 回退到 PyNCCL。当前容器只在 GPU 0、1 上占用显存，GPU 2–7 保持空闲。

项目合计最多使用 4 张 GPU。双卡满足功能和性能要求后，不自动占用另外两张卡。
