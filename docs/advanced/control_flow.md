# Patch Agent runtime

Terminal and Web requests start a task in the same runtime.

- `Session` owns message history, evidence and checkpoints. It starts the current task and exposes its status to both interfaces.
- `TaskRun` owns live state for one request, including the cancellation signal, approvals, budgets and verification attempts. It handles preflight and settles the task on exit.
- `AgentLoop.run()` prepares context, queries the model, dispatches tools or processes a final answer, and sends results back to the session. Tool registration pairs a definition with its handler. The executor applies the session's permission policy.

Use `-c workbench.context.auto_recall=false` to turn off automatic memory recall while retaining current-task context and configured archive tools. Use `workbench.tools.allowed_tools` to select registered tools. Set `workbench.tools.plugins` to dotted Python factory paths in your launch configuration to load custom tools. Each factory receives the workspace and returns the tool's function schema and handler. Custom tools go through the session's tool policy and require the same approval as other non-read tools.

::: minisweagent.run.utilities.workbench_loop.AgentConfig
