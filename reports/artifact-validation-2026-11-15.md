# 镜像与模型工件校验

日期：2026-11-15  
状态：镜像已导入 Docker；FP8 模型已下载并通过权重校验；双卡 GPU runtime、模型服务启动、功能和接口冒烟已完成。最终结果见 [部署报告](deployment-report-2026-11-15.md)。

## Docker 镜像

| 项目 | 结果 |
| --- | --- |
| 镜像引用 | `vllm/vllm-openai:qwen38` |
| 本地 image ID | `sha256:08907901e3d9e731e54b0b8fe868bd75645e66a0586c182a3757c13f1ece067a` |
| 镜像大小 | `15,188,660,233` bytes，Docker 显示约 30.6 GB |
| vLLM 包版本 | `0.1.dev19754+g3a0914114` |
| PyTorch | `2.13.0+cu130` |
| CUDA | `13.0` |
| Transformers | `5.15.0` |
| vLLM source commit | `3a0914114705fa38d4c3171d0746c1a6b6f10209` |
| 官方 linux/amd64 manifest digest | `sha256:d392f621bb3e372ecc09f0b0cb88099afe9fa05d37a0450de45eeb8c12b6787e` |

候选镜像标签本身可访问，但本机旧 Docker daemon 加载的阿里云 registry mirror 对镜像拉取返回 `403 Forbidden`。项目使用经 SHA256 校验的 `crane v0.22.1`，从返回相同 manifest digest 的 `docker.m.daocloud.io` 获取 linux/amd64 镜像，再由 Docker 导入。`docker load` 完成后，本地标签和镜像标签均指向同一 image ID。

镜像内已确认启动脚本使用的 vLLM CLI 参数可用。实际部署时发现该版本已移除 `--disable-log-requests`，并要求模型路径作为 `vllm serve` 位置参数；`start.sh` 已同步修正。GPU 容器内已验证恰好 2 张 RTX 5090、compute capability `(12, 0)`、CUDA 13.0 矩阵运算和 TP=2 模型加载。

## 模型文件

| 项目 | 结果 |
| --- | --- |
| 仓库 | `Qwen/Qwen3.8-27B-FP8` |
| Revision | `c3a462cc3d38cf351f3b26cbd763469eeb74ef81` |
| 本地目录 | `models/Qwen3.8-27B-FP8/c3a462cc3d38cf351f3b26cbd763469eeb74ef81` |
| 仓库顶层文件 | 81 个；另有 1 个本地完成记录 |
| 模型顶层文件大小 | `30,890,041,705` bytes，约 28.77 GiB / 30.89 GB |
| safetensors 文件 | 66 个 |
| weight map 条目 | 1606 |
| 缺失 safetensors | 0 |

模型通过固定 revision 下载。由于官方 Hugging Face Xet 路径在现有代理上持续报告连接不稳，下载改用 `hf-mirror.com` 的标准 CDN 路径并关闭 Xet；下载库按每文件 SHA256/ETag 验证完整性。

容器内已逐一打开全部 66 个 safetensors 文件的 header，结果均正常。Transformers 将该目录解析为 `Qwen3_5Config`，架构为 `Qwen3_5ForConditionalGeneration`，量化配置为动态激活、E4M3、`quant_method=fp8`。

仓库的 `crc32.txt` 列出 77 个文件。逐文件检查结果为 74 个完全匹配，3 个不匹配：

| 文件 | 本地/远端 SHA256 | 结论 |
| --- | --- | --- |
| `chat_template.jinja` | `af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375` | 与固定 revision 的远端文件逐字节一致 |
| `generation_config.json` | `e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e` | 与固定 revision 的远端文件逐字节一致 |
| `tokenizer_config.json` | `207c03c41a06a9c3b0cc527d8a56115159c1eac6b59a4ffae85b646e773d074e` | 与固定 revision 的远端文件逐字节一致 |

三个不匹配文件均与同一固定 revision 的远端内容一致，因此仓库自带 `crc32.txt` 对这三项是滞后记录，不是本地文件损坏。全部 66 个 safetensors 权重都通过 CRC32 校验。

## 清理

镜像已持久保存在 Docker 后，用于导入的 15 GB tar 可以删除。模型下载过程中上一进程留下的未完成临时文件也可以删除；已完成文件保持不动。
