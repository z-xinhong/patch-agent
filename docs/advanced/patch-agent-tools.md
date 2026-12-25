# Patch Agent 工具执行策略

终端会话和浏览器 Workbench 共用工具执行策略。配置可以写进启动 YAML，或通过 `-c workbench.tools.read_only=true` 等参数覆盖。

```yaml
workbench:
  tools:
    read_only: false
    allowed_tools: null
    approval: ask
    approval_timeout_seconds: 120
    duplicate_limit: 2
    inherit_env: [PATH, LANG, LC_ALL, LC_CTYPE, TERM, TZ, TMPDIR, SYSTEMROOT, COMSPEC, PATHEXT]
```

- `read_only` 仅允许结构化文件读取、证据搜索和回读。Bash、文件写入、保存项目记忆和执行项目检查都不能通过只读策略。
- `allowed_tools` 限制本次会话可供模型调用的工具。设置为 `null` 时，使用当前上下文策略支持的工具。项目预检和验收由会话发起，继续受只读和审批规则约束。
- `approval` 支持 `ask`（确认后执行）、`auto`（自动批准）、`never`（拒绝有副作用的调用）。`--yolo` 可自动确认终端的审批提示，仍受只读和工具允许列表约束。
- `duplicate_limit` 是同一轮内、观测状态未变时相同调用允许执行的次数。设为 `0` 关闭检查。文件路径会先规范化，工作区写入后会重新计算。
- `inherit_env` 是本地子进程继承变量的列表。显式提供的环境变量也按敏感名称过滤。模型凭据仍由模型客户端单独读取。

默认本地 Bash 以当前系统用户的权限执行。需要操作系统层面的执行隔离时，可选 Docker 后端。会话容器以当前 UID/GID 挂载工作区，禁用外网直连，可通过[域名白名单](sandbox-runtime.md#沙箱出站网络)下载公开资源，移除 Linux capabilities，并禁止提权。结构化文件工具限制相对路径、符号链接和文本大小，替换已有内容时还要核对文件哈希。Docker 镜像及其内置环境需要由使用者信任。

每次工具结果的 `tool_result` 同时出现在证据和 `events.jsonl`，包含是否执行、状态、错误码、耗时、可观测变更路径和 Git 控制状态变化。失败且检测到变更时会标记 `partial_success`，供 checkpoint 复核。工作区快照有扫描上限，Bash 变更检查覆盖可枚举的工作区文件以及选定的 Git 控制状态。通过 `mini-extra workbench-report <会话目录>` 可查看聚合的工具统计。

工具输出、展示命令、后续模型请求和新写入的会话记录会遮盖已知凭据值以及常见的明文凭据格式。该检查可以降低误泄露，但无法穷举所有自定义格式和编码。旧会话原文件仍可能包含曾经记录的原文。

## 工具治理专项评测

复用 Pico 的评测思路，为每个场景固定工具输入，核对结构化状态和真实执行副作用。Patch Agent 使用本地 Workbench 会话入口执行，模型响应由脚本固定。场景包括路径检查、参数校验、允许运行的工具、只读策略、审批拒绝及超时、重复调用、正常写入、命令半成功、执行超时和脱敏。

本轮 17 个场景各重复 3 次，51/51 次符合预期。路径拦截 9 次（3 类），无效参数拒绝 12 次（4 类），重复调用拦截 6 次（2 类）。正常写入与半成功检测各通过 3 次。测试使用本地后端，结果覆盖执行策略与文件副作用。 [逐项报告](../../benchmark-results/tool-governance/comparison.json)

```sh
LITELLM_LOCAL_MODEL_COST_MAP=True .venv/bin/python examples/workbench_eval/tool_governance/run.py /tmp/patch-agent-tool-governance.json
```
