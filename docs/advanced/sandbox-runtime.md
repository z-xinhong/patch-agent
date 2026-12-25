# 沙箱运行、恢复和评测

工作台在单个服务进程内调度不同会话。每个 Docker 会话有独立的工作副本和审核基线。容器挂载工作副本，白名单模式额外挂载只读代理目录，每轮结束时回收。CLI 进程之间不共享队列和预算。默认的本地模式直接操作项目目录。

## 一条请求如何执行

以“修复函数并运行测试”为例，Agent 循环和调度器留在宿主机。容器运行 Bash 和测试进程。文件工具和容器共用同一份工作副本。

```text
Web / CLI → Session.start → TaskScheduler → TaskRun → AgentLoop ⇄ 模型
                                             │           │
                                             │      ToolExecutor
                                             │       ├─ 读文件、搜索、打补丁 → workspace_root
                                             │       └─ Bash、测试 → Docker /workspace ↗
                                             ↓
                                       记录事件和检查点

project_root ── 创建会话 ──→ base ── 复制 ──→ workspace_root
      ↑                       │                    │
      └── 用户 Accept ──── 比较三份内容、处理冲突 ←────┘
```

用户可以先批准运行测试，再决定是否接受文件修改。Bash 也可以读写副本，禁止写入时要开启只读模式。任务结束、测试通过或恢复检查点都不会自动提交到原项目。多个会话修改同一项目时，先接受的改动会成为其他会话的上游变化。

## 启动

```bash
mini-extra workbench -w . -c sandbox
mini -w . -c sandbox
```

需要服务重启后自动继续安全的任务时，使用 `mini-extra workbench -w . -c sandbox -c workbench.runtime.auto_resume=true`。若同时加载模型配置，先指定模型配置，再追加 `-c sandbox`。已有会话继续使用创建时的执行后端，切换到沙箱请新建会话。

模型沿用现有设置。[sandbox.yaml](../../src/minisweagent/config/sandbox.yaml) 是可直接加载的示例。默认镜像包含 Python 和 Bash。实际项目请用预装好测试工具及依赖的可信镜像，例如追加 `-c workbench.docker_image=my-project:dev`。运行环境需要 Linux、Docker 和宿主机与 Docker 守护进程都能访问的同一路径。文本合并依赖宿主机 Git。不要把包含密钥的文件放进任务目录。副本会过滤 .git、部分缓存、符号链接、.env 前缀和部分凭证文件，无法识别所有秘密。插件仍在宿主机执行，只启用可信插件。

## 沙箱出站网络

`-c sandbox` 默认启用以下配置。单独选择 Docker 后端而未配置网络时保持断网。可用 `-c workbench.network.mode=none` 禁用代理。项目可通过启动配置中的 `workbench.projects.<项目绝对路径>.network` 整体覆盖网络策略。恢复已有 Docker 会话时采用当前启动策略。配置不适用于本地后端，也不限制宿主机模型请求、插件或镜像拉取。

```yaml
workbench:
  network:
    mode: allowlist
    allowed_domains:
      - pypi.org
      - files.pythonhosted.org
      - registry.npmjs.org
      - docs.python.org
    allowed_ports: [443]
```

仅允许精确域名上的 HTTPS GET 和 HEAD。子域名及跳转目标必须分别列出。域名不包含协议、路径、通配符或端口。仅支持公网 IPv4 目标。容器仍使用 `--network=none`，由容器内的回环代理通过只读挂载中的 Unix 套接字连接宿主机网关。网关核对 CONNECT、Host 和 DNS 解析结果，连接已校验的地址并验证上游证书。直接访问外网、任意 TCP 隧道、明文 HTTP 及 POST 均不支持。

网关终止客户端 TLS，能看到请求路径和内容。每个容器独立生成临时证书，私钥仅在宿主机使用。代理只重建下载请求，不转发客户端的 Cookie、认证及其他自定义请求头。仅用于公开资源下载。允许的站点仍可收到 URL 中的数据，请勿在任务目录中放入密钥。客户端须支持 HTTPS 代理并信任注入的临时证书。证书固定、私有仓库认证和部分依赖安装流程可能不兼容。

宿主机需要 OpenSSL 和可以共享 Unix 套接字的本地 Linux 文件系统，Docker 守护进程必须可见同一临时目录，容器镜像需要 Python 3 和可写的 /tmp。预热、冷启动和重建时均创建独立网关。网关启动失败会中止启动，禁止回退到普通 Docker 网络。离线使用时可选择 none 并预装依赖。

## 调度

```yaml
workbench:
  backend: docker
  docker_image: python:3.12-slim
  max_workers: 2
  resources: {cpus: 2, memory_mb: 2048, pids: 256}
  projects:
    /home/me/small-project:
      docker_image: my-project:dev
      resources: {cpus: 1, memory_mb: 1024, pids: 128}
  runtime:
    cpu_budget: 4
    memory_budget_mb: 4096
    pool_size: 1
    pool_ttl_seconds: 120
    queue_timeout_seconds: 600
    model_rpm: 0
    recovery_limit: 2
    auto_resume: false
    checkpoint_limit: 8
    checkpoint_actions: true
  tools:
    approval: ask
    approval_by_tool: {apply_patch: auto, bash: ask, run_tests: ask}
```

- 将 `projects` 写在启动配置中，用项目绝对路径选择镜像和资源。已归档会话保留原有镜像和资源。每个工作台存储目录只供一个 Web 服务打开。
- 任务按优先级从高到低调度，同级按提交顺序。Web 提供高、普通、低三档。消息 API 支持 -10 到 10 的整数 priority。当前资源不足时可让较小的任务先执行。审批等待占用执行名额，排队时间单独计量。单项申请超过总预算会被拒绝。
- CPU 和内存预算按声明的额度计入运行任务与预热容器。Docker 按容器限制 CPU、内存和进程数。本地模式仅做调度记账。未配置预算、队列超时或模型限速时，对应值默认为 0，表示不限制。model_rpm 控制模型请求间隔，包含摘要请求，供应商 SDK 内部重试另计。
- 预热默认关闭。开启后新建会话可提前启动容器，也可通过 Web 的预热按钮申请。每个容器绑定专属工作目录，过期、预算不足、审核或服务关闭时释放。容器只供一轮使用。池满时按需冷启动。复用同一会话的文件，后台进程和未固化到镜像里的依赖会随容器消失。
- Docker 模式提供 list_directory、search_code、workspace_diff，配置 verify 后提供 run_tests。前三个为只读工具。审批可按工具或 preflight、verification 设置。全局 never 和只读模式优先。项目指定的验收命令会执行项目代码，自动批准前应检查项目和命令来源。

## 审核与恢复

在 Web 的文件改动面板或终端进行操作。审核只在任务空闲时执行。Accept、同步和丢弃都会建立新基线或新的恢复起点，清空之前的检查点列表。

| 终端命令 | 行为 |
| --- | --- |
| /diff | 展示待接受改动、上游变化和冲突 |
| /sync | 用 Git 对文本执行三方合并，更新基线和副本，保留原项目 |
| /accept | 校验预览版本和目录身份，合并并回写项目，同时同步基线与副本 |
| /discard | 放弃所有未接受改动及副本内临时文件 |
| /checkpoint | 保存当前工作副本和会话状态 |
| /checkpoints | 列出可用检查点 |
| /restore ID | 通过完整 ID 或唯一前缀恢复，原项目保持不变 |

有交叠的编辑、删除与修改冲突、二进制冲突和超过 2 MB 的双向变化需要先同步。逐个冲突选择 project 或 workspace 表示整份文件取舍。合并引入上游修改后，建议先同步、重新执行测试，再接受。写回前保存回滚记录。进程中断后重开会话可回滚未完成的批次。若回滚碰到额外的外部修改，保留备份并停止，需人工核对。跨文件更新期间其他程序仍可能看到中间状态。

任务开始、写入工具批次后、结束或取消时记录检查点。存储目录为会话下的 .sandbox/checkpoints，普通项目文件按 SHA-256 去重。恢复前校验基线和内容。只恢复参与沙箱跟踪的文件、权限、任务信息、消息和验证记录，不恢复缓存、容器进程、外部数据库或已花费的模型费用。轮次记录和证据继续保留。若工作目录丢失，有有效检查点时重开会话会自动还原最近副本并提示核验。

命令发起前发现容器消失时按 recovery_limit 重建。如果执行过程中容器消失导致结果未知，停止自动执行并记录 unknown。检查工作副本、证据和外部副作用后再续做。重启服务时会按租约清理已退出进程的遗留容器。可通过 auto_resume 明确允许 Web 自动续做上次排队或运行中的 Docker 会话。默认关闭。未决审批、未知操作、工作区身份变化和恢复警告都会阻止自动续做。终端仍通过 mini --resume 恢复。

## 观测与评测

运行中可查看 Web 侧栏和本机 GET /api/runtime。每个会话的 events.jsonl 按 turn_id 记录排队、模型、工具、容器和结束信息。

```bash
mini-extra workbench-report /path/to/session --trace /tmp/task-trace.json
mini-extra runtime-eval -o /tmp/new-runtime-run --jobs 4 --workers 1 --workers 2 --workers 4
mini-extra runtime-eval -o /tmp/new-local-run --local-only
```

[示例时间线](../../benchmark-results/sandbox-runtime/example-trace.json) 可导入 Perfetto。评测命令需要新的输出目录。它创建独立夹具，使用确定性模型驱动真实的工具和文件操作，不调用外部模型。默认对比本地、Docker 冷启动和预热，另做两种容器删除与工作副本丢失实验。输出 report.json 和逐会话轨迹。进程资源数据来自夹具 Python 进程，未包含整个宿主机开销。

### 本次实测

每组 4 个任务。[报告](../../benchmark-results/sandbox-runtime/report.json) 和 [去除消息内容的事件记录](../../benchmark-results/sandbox-runtime/events.jsonl) 记录每次结果。P95 采用最近秩法，样本仅 4 条时等于组内最大延迟。总时长包含准备和预热。吞吐量及请求延迟从任务提交阶段计量。

| 并发 | 模式 | 命中预热 | 准备秒 | 总时长秒 | 任务/秒 | P95 秒 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 本地 | 0 | 0.028 | 0.450 | 9.49 | 0.418 |
| 1 | 冷启动 | 0 | 0.028 | 4.162 | 0.97 | 4.130 |
| 1 | 预热 | 1 | 0.340 | 3.363 | 1.32 | 3.019 |
| 2 | 本地 | 0 | 0.027 | 0.260 | 17.23 | 0.228 |
| 2 | 冷启动 | 0 | 0.027 | 1.928 | 2.10 | 1.895 |
| 2 | 预热 | 2 | 0.369 | 1.942 | 2.54 | 1.568 |
| 4 | 本地 | 0 | 0.028 | 0.248 | 18.20 | 0.214 |
| 4 | 冷启动 | 0 | 0.028 | 1.153 | 3.55 | 1.118 |
| 4 | 预热 | 4 | 0.474 | 1.361 | 4.51 | 0.879 |

36 个任务全部通过。四并发时预热降低了提交后的等待，但计入准备开销后批次耗时更长。该数据只用于验证运行路径，不代表真实仓库修复率或长期吞吐量。
