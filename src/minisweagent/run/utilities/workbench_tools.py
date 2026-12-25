import hashlib
import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

from minisweagent.run.utilities.workbench_changes import WorkspaceSnapshot, workspace_identity
from minisweagent.run.utilities.workbench_lifecycle import check_cancelled

if TYPE_CHECKING:
    from minisweagent.run.utilities.workbench_session import Session

READ_TOOLS = frozenset({"read_file", "recall_output", "search_evidence", "list_directory", "search_code", "workspace_diff"})
_SAFE_ENV = ["PATH", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "TZ", "TMPDIR", "SYSTEMROOT", "COMSPEC", "PATHEXT"]
_SECRET_NAME = re.compile(
    r"(?:API[_-]?KEY|ACCESS[_-]?KEY|PRIVATE[_-]?KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|COOKIE|AUTHORIZATION)",
    re.I,
)
_SECRET_TEXT = re.compile(
    r"(?im)(?P<key>\b[\w-]*(?:api[_-]?key|access[_-]?key|token|secret|password|passwd|credential|cookie)"
    r"[\w-]*[\"']?[ \t]*[:=][ \t]*)(?P<value>\[REDACTED\]|\"[^\"\n]*\"|'[^'\n]*'|[^\s,;\"'\]}]+)"
    r"|\bBearer[ \t]+[A-Za-z0-9_.~+/=-]+|\b(?:gh[pousr]_|github_pat_|sk-)[\w-]{12,}"
)


class ToolPolicy(BaseModel):
    read_only: bool = False
    allowed_tools: list[str] | None = None
    plugins: list[str] = Field(default_factory=list)
    approval: Literal["ask", "auto", "never"] = "ask"
    approval_by_tool: dict[str, Literal["auto", "ask", "never"]] = Field(default_factory=dict)
    approval_timeout_seconds: float = Field(120, gt=0)
    duplicate_limit: int = Field(2, ge=0)
    inherit_env: list[str] = Field(default_factory=lambda: _SAFE_ENV.copy())

    @field_validator("inherit_env")
    @classmethod
    def validate_env_names(cls, names: list[str]) -> list[str]:
        if any(not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name) or _SECRET_NAME.search(name) for name in names):
            raise ValueError("Use literal, non-secret environment variable names.")
        return names

    def permits(self, name: str) -> bool:
        return (not self.read_only or name in READ_TOOLS) and (
            self.allowed_tools is None or name in self.allowed_tools
        )


class SecretRedactor:
    def __init__(self, *sources: dict):
        secrets = set()

        def collect(data: dict) -> None:
            for key, value in data.items():
                if isinstance(value, dict):
                    collect(value)
                elif isinstance(value, str) and len(value) >= 4 and _SECRET_NAME.search(str(key)):
                    secrets.add(value)

        for source in sources:
            collect(source)
        self.values = sorted(secrets, key=len, reverse=True)

    def clean(self, value):
        if isinstance(value, str):
            for secret in self.values:
                value = value.replace(secret, "[REDACTED]")
            def replace(match: re.Match) -> str:
                value = match["value"] or ""
                quote = value[0] if value.startswith(("\"", "'")) and value[-1:] == value[0] else ""
                return (match["key"] or "") + quote + "[REDACTED]" + quote

            return _SECRET_TEXT.sub(replace, value)
        if isinstance(value, dict):
            return {self.clean(key): self.clean(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.clean(item) for item in value]
        return value


def command_environment(policy: ToolPolicy, explicit: dict[str, str], *, local: bool) -> dict[str, str]:
    inherited = {key: os.environ[key] for key in policy.inherit_env if local and key in os.environ}
    return inherited | {key: value for key, value in explicit.items() if not _SECRET_NAME.search(key)}


def shell_identity(root: Path) -> dict:
    identity = workspace_identity(root)
    if git_directory := identity.get("git_directory"):
        control = WorkspaceSnapshot.capture(
            Path(git_directory[0]), contents=False,
            paths=[Path(git_directory[0]) / name for name in ("HEAD", "index", "config", "packed-refs")],
        )
        identity["git_control"] = control.files
    return identity


@dataclass
class ToolAction:
    label: str
    purpose: str = "command"
    id: str = field(default_factory=lambda: uuid4().hex)
    tool: str = "bash"


def rejected(name: str, code: str, message: str) -> dict:
    return {"output": "", "returncode": -1, "exception_info": message, "extra": {"tool_result": {
        "tool": name, "status": "rejected", "error_code": code, "executed": False,
        "risk": "read" if name in READ_TOOLS else "write",
        "affected_paths": [], "changes": [], "workspace_changed": False, "audit_limited": False,
    }}}


def validate_arguments(arguments: dict, schema: dict) -> None:
    fields = schema["properties"]
    if not isinstance(arguments, dict) or arguments.keys() - fields.keys() or set(schema["required"]) - arguments.keys():
        raise ValueError("Provide only the documented arguments and include all required fields.")
    for name, value in arguments.items():
        spec = fields[name]
        if spec["type"] == "string":
            if not isinstance(value, str) or "\0" in value or not spec.get("minLength", 0) <= len(value) <= spec.get("maxLength", 2_000_000):
                raise ValueError(f"Invalid text for {name}.")
        elif type(value) is not int or not spec.get("minimum", 1) <= value <= spec.get("maximum", 2**31 - 1):
            raise ValueError(f"Invalid number for {name}.")
    if arguments.get("end_line", 2**31 - 1) < arguments.get("start_line", 1):
        raise ValueError("End line must be at or after the start line.")
    if "command" in arguments and not arguments["command"].strip():
        raise ValueError("The command is empty.")


class ToolExecutor:
    def __init__(self, session: "Session"):
        self.session = session
        self.attempts: dict[str, tuple[WorkspaceSnapshot | None, dict | None, int]] = {}

    def validate(self, name: str, arguments: dict, schemas: dict) -> dict | None:
        if name not in schemas:
            return rejected(name, "unknown_tool", "This tool is unavailable in the current strategy.")
        if not self.session.config.tools.permits(name):
            code = "read_only" if self.session.config.tools.read_only and name not in READ_TOOLS else "tool_not_allowed"
            return rejected(name, code, "The tool policy does not permit this action.")
        try:
            validate_arguments(arguments, schemas[name])
        except ValueError as exc:
            return rejected(name, "invalid_arguments", str(exc))
        if "path" in arguments:
            try:
                self.session.workspace.path(arguments["path"])
            except (ValueError, OSError, RuntimeError) as exc:
                return rejected(name, "invalid_path", str(exc))
        return None

    def approve(self, actions: list[ToolAction]) -> str | None:
        policy = self.session.config.tools
        check_cancelled(self.session.cancel_event)
        if policy.read_only:
            return "read_only"
        if policy.approval == "never":
            return "approval_denied"
        pending = []
        for action in actions:
            key = action.tool if action.purpose == "command" else action.purpose
            mode = policy.approval_by_tool.get(key, policy.approval)
            if mode == "never":
                return "approval_denied"
            if mode == "ask" or "AGENTS.md" in action.label:
                pending.append(action)
        if not pending:
            return None
        task = self.session.current_task
        if task is None:
            return "approval_denied"
        return None if task.confirm(pending) else task.approval_error

    def _call_key(self, tool: str, arguments: dict, target: Path | None) -> str:
        normalized = arguments | ({"path": target.relative_to(self.session.workspace_root).as_posix()} if target else {})
        return hashlib.sha256(json.dumps([tool, normalized], sort_keys=True).encode()).hexdigest()

    def repeat_rejection(self, tool: str, arguments: dict) -> dict | None:
        session = self.session
        limit = session.config.tools.duplicate_limit
        if not limit or not any(entry[2] >= limit for entry in self.attempts.values()):
            return None
        with session.commands.acquire(session.workspace_root, session.cancel_event):
            try:
                target = session.workspace.path(arguments["path"]) if "path" in arguments else None
            except (ValueError, OSError, RuntimeError) as exc:
                return rejected(tool, "invalid_path", str(exc))
            key = self._call_key(tool, arguments, target)
            previous, identity, count = self.attempts.get(key, (None, None, 0))
            if count < limit or (previous and previous.limited):
                return None
            current = WorkspaceSnapshot.capture(
                session.workspace_root, contents=False, paths=[target] if target else None,
            ) if previous else None
            if previous == current and identity == (shell_identity(session.workspace_root) if tool == "bash" else None):
                return self._repeated(tool)
        return None

    @staticmethod
    def _repeated(tool: str) -> dict:
        return rejected(tool, "repeated_call",
                        "This call already ran repeatedly against the same state. Reuse the earlier result or change the arguments.")

    def execute(self, action: ToolAction, arguments: dict, invoke: Callable[[], dict]) -> dict:
        session = self.session
        tool = action.tool
        write = tool not in READ_TOOLS
        shell = tool in {"bash", "run_tests"}
        limit = session.config.tools.duplicate_limit if action.purpose == "command" else 0
        started = time.monotonic()
        with session.commands.acquire(session.workspace_root, session.cancel_event):
            try:
                target = session.workspace.path(arguments["path"]) if "path" in arguments else None
            except (ValueError, OSError, RuntimeError) as exc:
                return rejected(tool, "invalid_path", str(exc))
            paths = [target] if target is not None else None
            before = WorkspaceSnapshot.capture(session.workspace_root, contents=False, paths=paths) if shell or target else None
            identity = shell_identity(session.workspace_root) if shell else None
            count = 0
            if limit:
                key = self._call_key(tool, arguments, target)
                previous, previous_identity, count = self.attempts.get(key, (None, None, 0))
                count = count if previous == before and previous_identity == identity and not (before and before.limited) else 0
                if count >= limit:
                    return self._repeated(tool)
                self.attempts[key] = before, identity, count + 1
            session.record_action(action, "started")
            try:
                result = invoke()
            except (ValueError, TypeError, OSError, RuntimeError) as exc:
                result = {"output": "", "returncode": 1, "exception_info": str(exc),
                          "extra": {"exception_type": type(exc).__name__}}
            result = {"returncode": 0, "exception_info": "", **result}
            extra = result.get("extra", {})
            after = WorkspaceSnapshot.capture(session.workspace_root, contents=False, paths=paths) if write and before else before
            changed_identity = shell and identity != shell_identity(session.workspace_root)
            changes = [] if after is None or before is None else [
                {"path": change["path"], "status": change["status"]} for change in before.changes(after)
                if (change["status"] != "added" or not before.limited)
                and (change["status"] != "deleted" or not after.limited)
            ]
            limited = bool(before and before.limited or after and after.limited or len(changes) > 12)
            changed = bool(changes or changed_identity)
            if changed or (write and limit and (target is None and not shell or limited)):
                self.attempts.clear()
            if limit and tool == "read_file" and count == 0 and result["returncode"] == 0:
                # A new observation can change the results of a repeated archive search.
                self.attempts = {key: value for key, value in self.attempts.items() if value[0] is not None}
            failed = result["returncode"] != 0
            exception = extra.get("exception_type")
            code = (
                "cancelled" if failed and session.cancel_event.is_set()
                else "timeout" if exception == "TimeoutExpired"
                else "tool_error" if exception
                else "nonzero_exit" if failed else None
            )
            status = "partial_success" if failed and changed else {
                "cancelled": "cancelled", "timeout": "timed_out",
            }.get(code, "failed" if failed else "ok")
            audit = {
                "tool": tool, "status": status, "error_code": code, "executed": True,
                "risk": "write" if write else "read", "affected_paths": [row["path"] for row in changes[:12]],
                "changes": changes[:12],
                "workspace_changed": changed, "workspace_identity_changed": changed_identity,
                "audit_limited": limited, "elapsed_ms": round((time.monotonic() - started) * 1000, 2),
                "container_cleanup_failed": extra.get("container_cleanup_failed", False),
            }
            if status == "partial_success":
                extra = extra | {"partial_success": {
                    "returncode": result["returncode"], "files": changes[:12], "limited": limited,
                    "workspace_identity_changed": changed_identity,
                }}
            return result | {"extra": extra | {"tool_result": audit}}
