# Docker 容器归属检查

检查日期：2026-11-14  
检查范围：本机全部 67 个 Docker 容器  
方式：只读检查容器标签、Compose 项目元数据、挂载路径与目录属主、镜像名称、容器创建时间；未启动、停止、删除或修改任何容器。

原始证据：[container-attribution-evidence-2026-11-14.json](container-attribution-evidence-2026-11-14.json)。

后续清理：用户确认可删除两条已停止容器组。2026-11-14 已删除 61 个容器，删除清单和复核结果分别见 [container-deletion-manifest-2026-11-14.json](container-deletion-manifest-2026-11-14.json) 与 [container-deletion-result-2026-11-14.json](container-deletion-result-2026-11-14.json)。清理后剩余 6 个容器：5 个运行、1 个停止。本文其余内容保留删除前的归属证据。

## 结论

Docker 容器元数据不直接记录执行创建命令的 Linux 账号。下列“维护者”或“项目来源”由 Compose 路径、目录属主和挂载来源推断，不等同于在日志中验证到的执行者。Docker 没有配置授权插件，无法从现有 API 数据补齐调用者身份；系统 journal 对当前账号受限，`/var/log/auth.log` 属于 `syslog:adm`，当前账号无读取权限。

| 归属判断 | 容器数量 | 依据 |
| --- | ---: | --- |
| 用户 `xjw` 的 `mail-lab` Compose 项目 | 3 个运行中 | `com.docker.compose.project=zzjh-mail-lab`；配置和工作目录均在 `/data/xjw/.../mail-lab`，属主为 `xjw` |
| 用户 `wxl` 的 XOLLVM 项目 | 1 个运行中 | 容器挂载 `/data/wxl/llvm/xollvm-release`，源目录属主为 `wxl`；另一个 `/home/wxl/projects/clone_agent` 已不存在 |
| 用户 `user` 的 MAGMA Poppler 批量实验 | 60 个已停止 | 全部挂载 `/home/user/lsd/magma/...`；源目录属于 `user`，但当前账号无权进入 |
| 用户 `chr` 路径下的 FirmRec 任务 | 1 个已停止 | 挂载源为 `/data/chr/FirmRec/inout`；路径现已不存在，无法复核目录属主 |
| 仅能按容器名或镜像推测 | 2 个 | `split-view-exp1-sherpa` 和 `dr` 没有 Compose、属主路径或执行者记录 |

## 运行中的容器

| 容器 | 创建时间（UTC） | 归属 | 判断强度 |
| --- | --- | --- | --- |
| `zzjh-attachment-analyzer` | 2026-09-13 | `xjw` 的 `zzjh-mail-lab` Compose 项目 | 高，有三个 Compose 标签及同属主的配置路径 |
| `zzjh-roundcube` | 2026-08-31 | 同上 | 高 |
| `zzjh-mailserver` | 2026-08-31 | 同上 | 高 |
| `xollvm22` | 2026-09-06 | `wxl` 的 XOLLVM 项目 | 高，有 `wxl` 属主的项目挂载 |
| `split-view-exp1-sherpa` | 2026-11-13 | 未知 | 无可验证执行者或项目目录；仅有标签 `split-view.experiment=exp1` |

`zzjh` 可能也是项目或团队名称。它出现在镜像和 Compose 项目名中，不能据此认定账号名同为 `zzjh`；本机账号列表中也没有 `zzjh`。可验证的路径维护者是 `xjw`。

`split-view-exp1-sherpa` 使用 `ghcr.io/nlmatics/nlm-ingestor` 镜像，没有 bind mount 或 Compose 标签。`split-view.experiment=exp1` 说明它属于一次实验，但不能确定操作用户。在 `/home` 和 `/data` 中搜索容器名、实验标签及镜像名未找到可读的项目配置。

## 已停止的容器

| 镜像 | 数量 | 归属线索 | 限制 |
| --- | ---: | --- | --- |
| `magma/aflplusplus/poppler` | 30 | `/home/user/.../workdir_afl++/` | 当前账号无权读取 `/home/user`；依据来自挂载路径和目录属主信息 |
| `magma/aflplusplus_cmplog/poppler` | 30 | `/home/user/.../workdir_afl++/` | 同上 |
| `firmrec` | 1 | `/data/chr/FirmRec/inout` | 挂载源已不存在，不能只凭路径下结论为 `chr` 亲手创建 |
| `dr` | 1 | 无 | 没有挂载、Compose 标签或账号线索 |

两组 Poppler 容器都在 2026-01-09 批量创建，第一组从 04:03:57 UTC 开始，第二组从 04:08:43 UTC 开始，很像同一批 fuzzing 实验的自动创建任务。技术上可以确定它们读取的是 `user` 目录下的实验数据，不能证明 Docker API 调用者就是 `user`。

## 为什么不能进一步确认

Docker Engine 默认按 socket 权限鉴权，不记录每个 API 请求对应的 Linux 用户。当前 Docker 的授权插件列表为空。容器记录中也没有执行者、SSH 登录或 sudo 会话字段。

系统 journal 包含当前启动周期的数据，但当前账号不在 `adm` 或 `systemd-journal` 组，无法读取 Docker 服务的系统日志。容器创建时间跨越数月至近期，旧的认证日志是否保留也需管理员核对。因此本次不能把上述高可信线索升级为日志证实。

## 管理员可选核查

如果必须确认每条创建命令的操作者，需要系统管理员根据创建时间检查认证、sudo 和审计日志，例如：

```bash
sudo journalctl --since '2026-11-13 13:25:00 +0800' --until '2026-11-13 13:40:00 +0800'
sudo rg -n 'docker|3226542f2251|split-view' /var/log/auth.log
sudo ausearch -ts '2026-11-13 13:25:00' -te '2026-11-13 13:40:00'
```

对较早的容器，应按表中的 UTC 创建时间换算为本地时间后查看对应轮转日志。认证日志即使证明某账号当时登录或执行过 sudo，也未必能直接证明其调用过具体 Docker API；要精确审计，应在后续操作中启用 Docker 授权插件或主机审计规则。

## 风险提示

现有 `split-view-exp1-sherpa` 在 2026-11-13 创建。由于没有可确认维护者，建议通过团队渠道核实后再改动。本项目检查未操作剩余容器；经用户后续明确授权，只删除了两组 MAGMA Poppler 测试容器和 `firmrec`。
