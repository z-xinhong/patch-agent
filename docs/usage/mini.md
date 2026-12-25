# Terminal sessions

`mini` opens a persistent Patch Agent session. Use `--workspace` to select a repository,
`--task` to submit a request immediately, and `--resume` with the printed session ID to
reopen it. The `--session` flag is accepted for compatibility.

```sh
mini --workspace /path/to/project -c examples/patch-agent.yaml
mini --resume SESSION_ID -c examples/patch-agent.yaml
```

The terminal and Web use the same [session runtime](../advanced/control_flow.md).
