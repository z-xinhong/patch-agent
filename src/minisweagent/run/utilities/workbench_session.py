"""Manage persistent Patch Agent sessions shared by the terminal and Web."""

import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from threading import Condition, Event, Thread
from uuid import uuid4

from markdown_it import MarkdownIt

from minisweagent import global_config_dir
from minisweagent.config import builtin_config_dir, get_config_from_spec
from minisweagent.environments.docker import DockerEnvironment
from minisweagent.models import get_model_class, get_model_name
from minisweagent.models.litellm_model import LitellmModel
from minisweagent.run.utilities.workbench_changes import WorkspaceSnapshot, workspace_identity
from minisweagent.run.utilities.workbench_checkpoints import CheckpointStore
from minisweagent.run.utilities.workbench_context import (
    ContextBudget,
    ContextConfig,
    WorkbenchModel,
    recall_heading,
    write_json,
)
from minisweagent.run.utilities.workbench_lifecycle import WorkspaceCommands
from minisweagent.run.utilities.workbench_loop import AgentLoop
from minisweagent.run.utilities.workbench_memory import ProjectMemory, UserMemory
from minisweagent.run.utilities.workbench_memory_extractor import project_facts
from minisweagent.run.utilities.workbench_sandbox import SessionSandbox
from minisweagent.run.utilities.workbench_scheduler import TaskScheduler
from minisweagent.run.utilities.workbench_task import TaskRun
from minisweagent.run.utilities.workbench_tools import SecretRedactor, ToolAction, ToolExecutor, rejected
from minisweagent.run.utilities.workbench_workspace import EvidenceStore, WorkbenchConfig, Workspace
from minisweagent.utils.serialize import recursive_merge

_MARKDOWN = MarkdownIt("commonmark", {"html": False}).enable(["table", "strikethrough"]).disable("image")
_CHECKPOINT_SCHEMA = 1
_TRAJECTORY_FORMAT = "mini-swe-agent-1.1"
_HANDOFF_STATUSES = {"interrupted", "cancelled", "error"}
_CONTINUE_TASK = "Continue the saved task."
_UNRESOLVED_ACTIONS = {"started", "unknown", "awaiting_approval", "approved"}
_HANDOFF_ACTION_LIMIT = 8
_HANDOFF_SOURCE_LIMIT = 6
_INTERRUPTED = (
    "The last run was interrupted. Its pending or running commands may not have completed. "
    "Do not assume their effects or replay them automatically. Inspect the current workspace before continuing."
)


def render_event(event: dict) -> dict:
    if event["kind"] in {"assistant", "finish"} and (text := event.get("text")):
        return event | {"html": _MARKDOWN.render(text)}
    return event


def _read_json(path: Path, default: dict) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def _storage_dir(config: dict) -> Path:
    return Path(config.get("workbench", {}).get("storage_dir", global_config_dir / "workbench")).expanduser().resolve()


def _partial_success_notice(change: dict) -> str:
    paths = ", ".join(f"{item['status']} {item['path'][:80]!r}" for item in change["files"][:4])
    remainder = " and possibly other files" if change["limited"] or len(change["files"]) > 4 else ""
    details = f"Workspace changes include {paths}{remainder}. " if paths else ""
    if change.get("workspace_identity_changed"):
        details += "Repository identity or Git control state changed. "
    return (
        f"Command failed with exit code {change['returncode']}. {details}"
        "Inspect the current files and diff before retrying."
    )


def get_workbench_config(specs: list[str]) -> dict:
    return recursive_merge(*(get_config_from_spec(spec) for spec in [
        builtin_config_dir / "mini.yaml", "agent.step_limit=30", *specs,
    ]))


def _read_events(directory: Path) -> list[dict]:
    path = directory / "events.jsonl"
    if not path.is_file():
        return []
    raw = path.read_text(encoding="utf-8", errors="replace")
    lines = raw.splitlines()
    events = []
    for index, line in enumerate(lines):
        try:
            if line.strip():
                events.append(json.loads(line))
        except ValueError:
            if index != len(lines) - 1:
                raise
    if raw and not raw.endswith("\n"):
        # A process can die during the last append. Preserve the completed records.
        repaired = path.with_suffix(".repair")
        repaired.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
        repaired.replace(path)
    return events


class Session:
    def __init__(
        self, root: Path, config: dict, *, archive: Path | None = None, metadata: dict | None = None,
    ):
        metadata = metadata or {}
        self.id = archive.name if archive is not None else uuid4().hex
        self.project_root = root
        self.condition = Condition()
        self._idle_cancel = Event()
        self.commands = WorkspaceCommands()
        self.redactor = SecretRedactor(dict(os.environ), config.get("model", {}), config.get("environment", {}))
        self._idle_executor = ToolExecutor(self)
        self.current_task: TaskRun | None = None
        self.resume_notice = ""
        recovery = metadata.get("checkpoint_recovery")
        self.checkpoint_recovery = recovery if isinstance(recovery, str) else ""
        identity = metadata.get("workspace_identity")
        self.saved_workspace_identity: dict | None = identity if isinstance(identity, dict) else None
        self.directory = archive if archive is not None else _storage_dir(config) / self.id
        if self.directory.is_relative_to(root):
            raise ValueError("Workbench storage must be outside the workspace.")
        self.directory.mkdir(parents=True, mode=0o700, exist_ok=archive is not None)
        self.created_at = metadata.get("created_at", self.directory.stat().st_mtime)
        self.updated_at = metadata.get("updated_at", self.created_at)
        self.events = self.redactor.clean(_read_events(self.directory)) if archive is not None else []
        self.last_goal = ""
        self.resume_instruction = ""
        self.checkpoint_sources: dict[str, dict] = {}
        self.action_progress: dict[str, dict] = {}
        self._restored_status = metadata.get("status", "ready")
        self.crashed = self._restored_status in {"queued", "running"}
        self.resume_count = metadata.get("resume_count", 0)
        self.last_timing = metadata.get("timing")
        self.last_task_status = metadata.get("task_status")
        if self.status in {"queued", "running", "stopping", "error"}:
            self._restored_status = "interrupted"
            self.last_task_status = "interrupted"
        checkpoint = metadata.get("task_checkpoint") or {}
        self.short_resume = self.status in _HANDOFF_STATUSES and bool(checkpoint.get("goal"))
        if checkpoint:
            self.last_goal = checkpoint["goal"]
            self.resume_instruction = checkpoint.get("instruction", "")
            self.action_progress = {action["action_id"]: action for action in checkpoint["actions"]}
            self.checkpoint_sources = {source["path"]: source for source in checkpoint["sources"]}
        else:
            for event in self.events:
                self._track_action(event)
        self.archived_trajectory = (
            {} if self.short_resume else self.redactor.clean(_read_json(self.directory / "trajectory.json", {}))
        )
        stats = metadata.get("model_stats", self.archived_trajectory.get("info", {}).get("model_stats", {}))
        self.calls = stats.get("api_calls", 0)
        self.cost = stats.get("instance_cost", 0.0)
        self.evidence = EvidenceStore(self.directory / "evidence")
        storage = _storage_dir(config)
        if storage.name == ".terminal":
            storage = storage.parent
        self.project_memory = ProjectMemory(root, storage / ".project-memory")

        self.memory_stores = {
            "global": ProjectMemory(root, storage / ".project-memory", shared=True),
            "project": self.project_memory,
        }
        startup = config.get("workbench", {})
        profile = startup.get("projects", {}).get(str(root), {})
        self.user_memory = {
            "global": UserMemory.model_validate(startup.get("user_memory", {})),
            "project": UserMemory.model_validate(profile.get("user_memory", {})),
        }
        settings = startup | {k: profile[k] for k in ("resources", "docker_image") if k in profile}
        settings.update(metadata.get("settings", {}))
        settings["network"] = profile.get("network", startup.get("network", {}))
        settings["tools"] = settings.get("tools", {}) | startup.get("tools", {})
        self.config = WorkbenchConfig.model_validate({"storage_dir": _storage_dir(config), **settings})
        self.scheduler = TaskScheduler(self.config.max_workers, self.config.runtime)
        self.sandbox = None
        self.checkpoints = None
        self.workspace_root = self.project_root
        if self.config.backend == "docker":
            self.sandbox = SessionSandbox(root, self.directory)
            if archive is None:
                if not self.config.docker_image:
                    raise ValueError("Docker requires workbench.docker_image.")
                self.sandbox.create()
            self.workspace_root = self.sandbox.root
            if self.sandbox.directory.is_dir():
                if self.sandbox.directory.resolve() != self.sandbox.directory:
                    raise ValueError("沙箱目录无效。")
                DockerEnvironment.reap(self.sandbox.directory / "lease.json")
                self.sandbox.recover_review()
                previous = self.sandbox.directory / "previous"
                if previous.exists() and not self.workspace_root.exists():
                    previous.rename(self.workspace_root)
                self.checkpoints = CheckpointStore(self.sandbox, self.config.runtime.checkpoint_limit)
                if not self.workspace_root.exists() and (points := self.checkpoints.listing()):
                    self.checkpoints.restore(points[-1]["id"])
                    self.checkpoint_recovery = "Restored missing workspace from the last checkpoint. Verify recent actions."
                    self.crashed = False
                    self._restored_status = self.last_task_status = "interrupted"
                    self.short_resume = bool(self.last_goal)
        self.startup_context = ContextConfig.model_validate(config.get("workbench", {}).get("context", {}))
        self.context_since = metadata.get("context_since", 1)
        model_config = config.get("model", {}).copy()
        model_config.update(metadata.get("model", {}))
        self.model_name = get_model_name(config=model_config)
        self.model_class = metadata.get("model", {}).get("model_class")
        if not self.model_class:
            model_class = get_model_class(self.model_name, model_config.get("model_class", ""))
            self.model_class = f"{model_class.__module__}.{model_class.__name__}"
        self.startup_config = config | {"workbench": settings, "model": model_config}
        configured_checks = (self.workspace_root / ".mini-workbench.yaml").is_file() or settings.get("checks", {}).get("verify")
        self.verification = _read_json(self.directory / "verification.json", {
            "status": "not_run" if configured_checks else "unconfigured",
        })
        baseline = _read_json(self.directory / "baseline.json", {})
        self.baseline = WorkspaceSnapshot(
            {name: tuple(value) for name, value in baseline["files"].items()}, baseline["limited"],
        ) if baseline else None
        self.workspace: Workspace | None = None
        self.loop: AgentLoop | None = None
        self._messages: list[dict] = []
        if archive is None:
            self._initialize()
            self.saved_workspace_identity = workspace_identity(self.workspace_root)
            self.save_metadata()

    @classmethod
    def restore(cls, directory: Path, config: dict) -> "Session | None":
        recovery = ""
        try:
            metadata = _read_json(directory / "session.json", {})
        except json.JSONDecodeError:
            metadata = {}
            recovery = "The session checkpoint was unreadable."
        if not isinstance(metadata, dict):
            metadata = {}
            recovery = "The session checkpoint had an invalid structure."
        version = metadata.get("schema_version", _CHECKPOINT_SCHEMA)
        if type(version) is not int or version != _CHECKPOINT_SCHEMA:
            recovery = "The session checkpoint uses an unsupported schema version."
        if not metadata or recovery:
            try:
                trajectory = _read_json(directory / "trajectory.json", {})
            except json.JSONDecodeError:
                trajectory = {}
            if not isinstance(trajectory, dict):
                trajectory = {}
            info = trajectory.get("info")
            if not isinstance(info, dict) or not isinstance(info.get("workspace"), str) or not info["workspace"] or (
                not isinstance(trajectory.get("messages"), list)
            ) or (
                recovery and trajectory.get("trajectory_format") != _TRAJECTORY_FORMAT
            ):
                if recovery:
                    raise ValueError(f"{recovery} No compatible trajectory is available.")
                return None
            events = _read_events(directory)
            status = "ready" if events and events[-1]["kind"] == "finish" else "interrupted"
            metadata = {
                "workspace": info["workspace"], "status": "interrupted" if recovery else status,
                "workspace_identity": info.get("workspace_identity"), "settings": info.get("execution", {}),
            }
            if model := info.get("model"):
                metadata["model"] = {"model_name": model}
        if (directory / ".sandbox").exists():
            metadata.setdefault("settings", {})["backend"] = "docker"
        root = Path(metadata["workspace"]).expanduser()
        if not root.is_absolute():
            raise ValueError("Persisted workspace must use an absolute path.")
        session = cls(root, config, archive=directory, metadata=metadata)
        if recovery:
            session.checkpoint_recovery = f"{recovery} Rebuilt from the saved trajectory. Review the workspace and pending actions."
        return session

    @property
    def root(self) -> Path:
        return self.workspace_root

    @property
    def workspace_available(self) -> bool:
        return self.workspace_root.is_dir() and self.workspace_root.resolve() == self.workspace_root

    def cleanup(self) -> None:
        self.scheduler.drop(self.id)
        if self.config.backend == "docker" and self.workspace is not None:
            self.workspace.env.cleanup()

    @property
    def title(self) -> str:
        task = next(
            (event["text"] for event in self.events if event["kind"] == "user" and not event.get("continues_checkpoint")),
            self.last_goal,
        )
        return " ".join(task.split())[:72] or self.project_root.name or str(self.project_root)

    @property
    def strategy(self) -> str | None:
        model_class = get_model_class(self.model_name, self.model_class)
        if model_class is LitellmModel or issubclass(model_class, WorkbenchModel):
            return self.config.context.strategy
        return None

    def listing(self) -> dict:
        with self.condition:
            return {
                "id": self.id, "title": self.title, "workspace": str(self.project_root),
                "status": self.status, "updated_at": self.updated_at,
                "task_status": self.current_task.status if self.current_task else self.last_task_status,
                "timing": self.current_task.timing() if self.current_task else self.last_timing,
                "needs_approval": self.status == "running" and self.pending is not None and self.decision is None,
            }

    def save_metadata(self, *, context: ContextConfig | None = None, context_since: int | None = None) -> None:
        with self.condition:
            write_json(self.directory / "session.json", self.redactor.clean(self.listing() | {
                "schema_version": _CHECKPOINT_SCHEMA,
                "workspace_identity": self.saved_workspace_identity,
                "checkpoint_recovery": self.checkpoint_recovery, "resume_count": self.resume_count,
                "created_at": self.created_at,
                "context_since": self.context_since if context_since is None else context_since,
                "model": {"model_class": self.model_class, "model_name": self.model_name},
                "model_stats": self.usage(),
                "task_checkpoint": self.task_checkpoint(),
                "settings": {
                    "backend": self.config.backend, "docker_image": self.config.docker_image,
                    "resources": self.config.resources.model_dump(),
                    "context": (context or self.config.context).model_dump(),
                    "checks": self.config.checks.model_dump(exclude_unset=True),
                    "tools": self.config.tools.model_dump(),
                },
            }))

    def task_checkpoint(self) -> dict | None:
        if not self.last_goal:
            return None
        actions = list(reversed(self.action_progress.values()))
        prioritized = sorted(actions, key=lambda a: (
            a["state"] not in {"started", "unknown"},
            a["state"] not in _UNRESOLVED_ACTIONS,
            "partial_success" not in a,
        ))
        selected = {action["action_id"] for action in prioritized[:_HANDOFF_ACTION_LIMIT]}
        fields = ("action_id", "command", "purpose", "state", "returncode", "evidence", "partial_success")
        return {
            "goal": self.last_goal, "instruction": self.resume_instruction,
            "actions": [
                {key: action[key] for key in fields if key in action} | {"command": action["command"][:240]}
                for action in self.action_progress.values() if action["action_id"] in selected
            ],
            "sources": list(self.checkpoint_sources.values()),
        }

    def memories(self, action: str = "list", scope: str = "project", id: int = 0, value: str = "") -> list[dict]:
        with self.condition:
            if self.running or not self.workspace_available:
                raise ValueError("请在工作区可用且任务结束后管理记忆")
            self._initialize()
            if action != "list":
                if not isinstance(scope, str) or scope not in self.memory_stores or not isinstance(action, str) or type(id) is not int or not isinstance(value, str):
                    raise ValueError("无效记忆操作")
                self.memory_stores[scope].manage(id, action, self.redactor.clean(value))
            project_facts(self)
            return self.redactor.clean([row | {"scope": name} for name, store in self.memory_stores.items()
                                        for row in store.listing()])

    def context_settings(self) -> dict | None:
        if self.strategy is None:
            return None
        return {
            "effective": self.config.context.model_dump(),
            "startup": self.startup_context.model_dump(),
            "differs_from_startup": self.config.context != self.startup_context,
        }

    def apply_startup_context(self) -> None:
        with self.condition:
            if self.running:
                raise ValueError("本轮结束后才能应用启动配置。")
            if self.strategy is None:
                raise ValueError("当前模型未启用上下文预算。")
            if self.config.context == self.startup_context:
                return
            budget = self.loop.model.context if self.loop is not None else None
            last_request = next((event["request"] for event in reversed(self.events) if event["kind"] == "context"), 0)
            context_since = max(last_request, budget.requests if budget is not None else 0) + 1
            self.save_metadata(context=self.startup_context, context_since=context_since)
            self.context_since = context_since
            self.config.context = self.startup_context
            if budget is not None:
                budget.reconfigure(self.config.context)

    def _initialize(self) -> None:
        if self.loop is not None:
            return
        if not self.workspace_available:
            raise ValueError(f"工作区目录不存在：{self.workspace_root}")
        if self.workspace is None:
            self.workspace = Workspace(
                self.workspace_root, self.config, self.startup_config.get("environment", {}),
                self.startup_config["workbench"].get("checks", {}),
            )
        if not (self.directory / "verification.json").is_file():
            self.verification = {"status": "not_run" if self.workspace.checks.verify else "unconfigured"}
        if self.baseline is None and not self.sandbox:
            self.baseline = WorkspaceSnapshot.capture(self.workspace_root)
            write_json(self.directory / "baseline.json", self.redactor.clean({
                "files": self.baseline.files, "limited": self.baseline.limited,
            }))
        self.loop = AgentLoop(self, self.startup_config)
        self._messages = self.archived_trajectory.get("messages", [])
        if isinstance(self.loop.model, WorkbenchModel):
            self.loop.model.context.restore(self._messages, self.events, context_since=self.context_since)
        self.archived_trajectory = {}

    def emit(self, kind: str, **fields) -> None:
        with self.condition:
            if kind in {"finish", "error"} and self.current_task:
                fields["timing"] = self.current_task.timing()
                fields["runtime"] = self.current_task.metrics()
            event = self.redactor.clean({"kind": kind, "turn_id": self.turn_id, "time_ns": time.time_ns(), **fields})
            with (self.directory / "events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, ensure_ascii=True) + "\n")
            self.events.append(event)
            self._track_action(event)
            if kind == "user" or "action_id" in event:
                self.save_metadata()
            self.condition.notify_all()

    def _track_action(self, event: dict) -> None:
        if event["kind"] == "user":
            if event.get("continues_checkpoint"):
                if event["text"] != _CONTINUE_TASK:
                    self.resume_instruction = event["text"]
            else:
                self.last_goal = event["text"]
                self.resume_instruction = ""
                self.action_progress.clear()
                self.checkpoint_sources.clear()
        elif action_id := event.get("action_id"):
            self.action_progress.pop(action_id, None)
            self.action_progress[action_id] = event
            if source := event.get("source"):
                self.checkpoint_sources.pop(source["path"], None)
                self.checkpoint_sources[source["path"]] = source
                if len(self.checkpoint_sources) > _HANDOFF_SOURCE_LIMIT:
                    del self.checkpoint_sources[next(iter(self.checkpoint_sources))]

    def record_action(self, action: ToolAction, state: str) -> None:
        self.emit("action_state", action_id=action.id, command=action.label, purpose=action.purpose, state=state)

    def run_workspace_command(self, action: ToolAction, execute: Callable[[], dict]) -> dict:
        if error := self.executor.approve([action]):
            return rejected(action.tool, error, "The action was not approved.")
        return self.executor.execute(action, {"command": action.label}, execute)

    def source_status(self, id: str) -> dict | None:
        if source := self.evidence.source(id):
            return source | {"status": self.workspace.check_source(source)}
        return None

    def settle_actions(self, *, cancelled: bool = False) -> None:
        for event in list(self.action_progress.values()):
            state = event["state"]
            if state in {"awaiting_approval", "approved", "started"}:
                action = ToolAction(event["command"], event["purpose"], event["action_id"])
                outcome = "unknown" if state == "started" else "cancelled" if cancelled else "skipped"
                self.record_action(action, outcome)

    def resume_details(self) -> dict | None:
        if self.status not in _HANDOFF_STATUSES or not self.last_goal:
            return None
        actions = list(reversed(self.action_progress.values()))
        attention = [
            action | {"state": "unknown", "previous_state": "started"} for action in actions
            if action["state"] == "started"
        ]
        outstanding = [action for action in actions if action["state"] in {"unknown", "awaiting_approval", "approved"}]
        action = next(iter(attention or outstanding or actions), None)
        if action is not None:
            action = {key: action[key] for key in ("action_id", "command", "purpose", "state", "evidence") if key in action}
        details = {"goal": self.last_goal, "action": action}
        warnings = [*self.partial_success_notices(), *([self.checkpoint_recovery] if self.checkpoint_recovery else [])]
        if warnings:
            details["warnings"] = warnings
        return details

    def partial_success_notices(self) -> list[str]:
        changes = [event["partial_success"] for event in reversed(self.action_progress.values())
                   if "partial_success" in event]
        return [_partial_success_notice(change) for change in changes[:3]]

    def _checkpoint_notice(self, *, task: str) -> str:
        checkpoint = self.task_checkpoint()
        lines = [
            "Task checkpoint", f"The interrupted user request was: {checkpoint['goal']}",
            "Use this checkpoint to continue the task. Commands below describe past actions.",
            "Inspect the current workspace before continuing. Check uncertain effects before retrying.",
        ]
        if checkpoint["instruction"] and checkpoint["instruction"] != task:
            lines.append(f"Previous resume instruction: {checkpoint['instruction']}")
        if checkpoint["actions"]:
            lines.append("Recorded actions:")
        for action in checkpoint["actions"]:
            state = "unknown" if action["state"] == "started" else action["state"]
            code = f", exit code {action['returncode']}" if "returncode" in action else ""
            evidence = f" ({action['evidence']})" if "evidence" in action else ""
            lines.append(f"- {state}{code}{evidence}: {action['command']}")
        return "\n".join([*lines, *self.partial_success_notices()])

    def _start_checkpoint_segment(self) -> None:
        archive = self.directory / "trajectories" / uuid4().hex
        for name in ("trajectory.json", "task-summary.json", "working-memory.json"):
            if (path := self.directory / name).is_file():
                archive.mkdir(parents=True, exist_ok=True)
                (archive / name).hardlink_to(path)
                if name != "trajectory.json":
                    path.unlink()
        self.archived_trajectory = {}
        self.loop = None
        self._initialize()
        if isinstance(self.loop.model, WorkbenchModel):
            self.context_since = self.loop.model.context.requests + 1
        self.save_trajectory()
        for action_id, action in self.action_progress.items():
            if action["state"] == "started":
                self.action_progress[action_id] = action | {"state": "unknown"}
            elif action["state"] in {"awaiting_approval", "approved"}:
                self.action_progress[action_id] = action | {"state": "skipped"}

    def record_output(self, action: ToolAction, output: dict, *, state: str | None = None) -> dict:
        output = self.redactor.clean(output)
        label = self.redactor.clean(action.label)
        if output.get("extra", {}).get("uncertain"):
            state = "unknown"
        if state is None:
            if self.cancel_event.is_set() and output["returncode"] != 0:
                state = "cancelled"
            elif output.get("extra", {}).get("tool_result", {}).get("status") == "rejected":
                state = "declined"
            else:
                state = "completed" if output["returncode"] == 0 else "failed"
        evidence = self.evidence.save(label, output)
        text = output["output"]
        extra = output.get("extra", {}) | {
            "evidence_id": evidence, "label": label, "action_id": action.id,
            "tool_name": action.tool, "purpose": action.purpose, "action_state": state,
        }
        event_fields = {"tool_result": extra["tool_result"]} if "tool_result" in extra else {}
        if extra.get("container_rebuilt"):
            self.emit("notice", text="容器已重建，继续使用原工作副本。")
        if id := extra.get("recalled"):
            event_fields.update(recalled=id, start_line=extra["start_line"], recall_heading=recall_heading(extra))
        source = f"\nSHA-256: {extra['sha256']}" if extra.get("sha256") else ""
        heading = event_fields.get("recall_heading") or (
            "Recall failed." if action.tool == "recall_output" else f"Evidence {evidence}{source}"
        )
        if change := extra.get("partial_success"):
            heading += "\n" + _partial_success_notice(change)
            event_fields["partial_success"] = change
        if action.tool in {"read_file", "apply_patch"} and extra.get("path") and extra.get("sha256"):
            event_fields["source"] = {"path": extra["path"], "sha256": extra["sha256"], "evidence": evidence}
        if action.tool == "read_file" and state == "completed" and self.loop and isinstance(self.loop.model, WorkbenchModel):
            self.loop.model.context.remember_file(evidence, extra, text)
        shown, error = f"{heading}\n{text}", output.get("exception_info") or ""
        context = self.config.context
        if self.strategy == "evidence" and context.limit_tool_output:
            shown, limited_error = ContextBudget.limit_output(
                heading, text, error, context.tool_output_tokens, extra, task=self.last_goal,
            )
            if shown != f"{heading}\n{text}" or limited_error != error:
                extra["output_limited"] = True
            error = limited_error
        if "file_lines" in extra and not extra.get("output_limited"):
            if extra["end_line"] < extra["file_lines"]:
                shown += f"\nNext file line: {extra['end_line'] + 1}."
        self.emit("tool", action_id=action.id, purpose=action.purpose, state=state, command=label,
                  text=text[:24_000], truncated=len(text) > 24_000, output_limited=extra.get("output_limited", False),
                  returncode=output["returncode"], error=output.get("exception_info", ""), evidence=evidence, **event_fields)
        return output | {"output": shown, "exception_info": error, "extra": extra}

    def decide(self, approval_id: str, approved: bool) -> None:
        with self.condition:
            if self.current_task is None:
                raise ValueError("审批请求已过期。")
            self.current_task.decide(approval_id, approved)

    @property
    def status(self) -> str:
        if not self.current_task:
            return self._restored_status
        return "ready" if self.current_task.status in {"completed", "failed"} else self.current_task.status

    @property
    def turn_id(self) -> str | None:
        return self.current_task.id if self.current_task else None

    @property
    def worker(self) -> Thread | None:
        return self.current_task.worker if self.current_task else None

    @property
    def cancel_event(self) -> Event:
        return self.current_task.cancel_event if self.current_task and self.running else self._idle_cancel

    @property
    def executor(self) -> ToolExecutor:
        return self.current_task.executor if self.current_task and self.running else self._idle_executor

    @property
    def pending(self) -> dict | None:
        return self.current_task.pending if self.current_task else None

    @property
    def decision(self) -> bool | None:
        return self.current_task.decision if self.current_task else None

    @property
    def running(self) -> bool:
        return self.status in {"queued", "running", "stopping"}

    def stop(self, turn_id: str) -> None:
        with self.condition:
            if self.current_task is None or not self.running or self.turn_id != turn_id:
                raise ValueError("这轮请求已结束。")
            self.current_task.stop()

    def resume_after_crash(self) -> bool:
        limits = self.config.runtime
        if not (self.sandbox and self.workspace_available and limits.auto_resume and self.crashed and self.last_goal):
            return False
        if not self.scheduler.can_admit(self):
            return False
        if not self.events or self.events[-1]["kind"] in {"finish", "error"}:
            return False
        if self.saved_workspace_identity and self.saved_workspace_identity != workspace_identity(self.workspace_root):
            return False
        if self.resume_count >= limits.recovery_limit or self.checkpoint_recovery or any(
            a["state"] in _UNRESOLVED_ACTIONS for a in self.action_progress.values()
        ):
            return False
        latest = next((event for event in reversed(self.events) if event["kind"] == "user"), None)
        if not latest or latest.get("text") not in {self.last_goal, self.resume_instruction, _CONTINUE_TASK}:
            return False
        states = {
            event["action_id"]: event.get("state") for event in self.events
            if event.get("turn_id") == latest.get("turn_id") and event.get("action_id")
        }
        if _UNRESOLVED_ACTIONS.intersection(states.values()):
            return False
        self.resume_count += 1
        self.crashed = False
        self.start(_CONTINUE_TASK, automatic=True)
        return True

    def start(self, task: str, priority: int = 0, *, automatic: bool = False) -> None:
        with self.condition:
            if self.running:
                raise ValueError("当前需求仍在运行。")
            if not self.workspace_available:
                raise ValueError(f"工作区目录不可用：{self.workspace_root}")
            if type(priority) is not int or not -10 <= priority <= 10:
                raise ValueError("优先级必须为 -10 到 10 的整数。")
            self.scheduler.check(self)
            if not automatic:
                self.resume_count = 0
            self.resume_notice = ""
            resume_from_checkpoint = self.status in _HANDOFF_STATUSES and (
                self.short_resume or (self.loop is not None and bool(self.last_goal))
            )
            if resume_from_checkpoint:
                self.short_resume = True
                self.resume_notice = self._checkpoint_notice(task=task)
                self._start_checkpoint_segment()
            else:
                self._initialize()
            if not resume_from_checkpoint and self.status in _HANDOFF_STATUSES:
                self.resume_notice = _INTERRUPTED
                details = self.resume_details()
                if details and (action := details["action"]):
                    self.resume_notice += f" Last action state: {action['state']} ({action['purpose']})."
                latest = next((i for i, event in reversed(list(enumerate(self.events))) if event["kind"] == "user"), 0)
                evidence = [event["evidence"] for event in self.events[latest:] if event.get("evidence")]
                if evidence:
                    self.resume_notice += " Recorded output IDs: " + ", ".join(dict.fromkeys(evidence[-8:]))
                recent_request = self.events[latest] if self.events else {}
                last_task = next((
                    m["extra"].get("task_text") for m in reversed(self._messages)
                    if m.get("extra", {}).get("context_category") == "task"
                ), None)
                if recent_request.get("kind") == "user" and recent_request["text"] != last_task:
                    self.resume_notice += " The interrupted user request was: " + recent_request["text"]
                self.resume_notice = " ".join(filter(None, [self.resume_notice, *self.partial_success_notices()]))
            assert self.loop is not None
            self.current_task = TaskRun(self, self.loop, task, priority)
            self.updated_at = time.time()
            self.emit("user", text=task, continues_checkpoint=resume_from_checkpoint)
            self.scheduler.submit(self.current_task)

    def finish_task(self, task: TaskRun) -> None:
        self.calls += task.n_calls
        self.cost += task.cost
        self.short_resume = False
        self.updated_at = time.time()
        self.condition.notify_all()
        self.save_metadata()

    def confirm_workspace_identity(self, identity: dict) -> None:
        self.saved_workspace_identity = identity
        self.checkpoint_recovery = ""
        self.save_trajectory()

    def add_resume_notice(self, notice: str) -> None:
        self.resume_notice += notice

    def take_resume_notice(self) -> str:
        notice, self.resume_notice = self.resume_notice, ""
        return notice

    def record_preflight_failure(self, result: dict) -> None:
        write_json(self.directory / "preflight.json", result)

    def save_changes(self) -> None:
        write_json(self.directory / "changes.json", self.changes_payload())

    @property
    def messages(self) -> tuple[dict, ...]:
        with self.condition:
            return tuple(self._messages)

    def append_messages(self, *messages: dict) -> list[dict]:
        cleaned = self.redactor.clean(list(messages))
        with self.condition:
            self._messages.extend(cleaned)
        return cleaned

    def clear_exit(self) -> None:
        with self.condition:
            if self._messages and self._messages[-1].get("role") == "exit":
                self._messages.pop()

    def complete_request(self, index: int, result: dict) -> None:
        with self.condition:
            message = self._messages[index]
            self._messages[index] = message | {"extra": message["extra"] | {"completion": {
                "end": len(self._messages) - 1, "submission": result.get("submission", ""),
                "verification": self.verification.get("evidence") if self.verification["status"] == "passed" else None,
            }}}
            self.save_trajectory()

    def usage(self) -> dict:
        task = self.current_task if self.running else None
        return {
            "api_calls": self.calls + (task.n_calls if task else 0),
            "instance_cost": self.cost + (task.cost if task else 0.0),
        }

    def save_trajectory(self) -> dict:
        with self.condition:
            last = self._messages[-1] if self._messages else {}
            result = last.get("extra", {}) if last.get("role") == "exit" else {}
            trajectory = {
                "trajectory_format": _TRAJECTORY_FORMAT, "messages": self._messages.copy(),
                "info": {
                    "workspace": str(self.project_root), "model": self.model_name,
                    "execution": {"backend": self.config.backend, "docker_image": self.config.docker_image},
                    "workspace_identity": self.saved_workspace_identity, "model_stats": self.usage(),
                    **result,
                },
            }
            write_json(self.directory / "trajectory.json", trajectory)
            return trajectory

    def record_verification(self, verification: dict) -> None:
        with self.condition:
            write_json(self.directory / "verification.json", verification)
            self.verification = verification
            self.emit("verification", **verification)

    def check_recovery(self, identity: dict) -> None:
        notices = [self.resume_notice]
        if self.checkpoint_recovery:
            self.emit("restore_fallback", text=self.checkpoint_recovery)
            notices.append(self.checkpoint_recovery)
        before = self.saved_workspace_identity
        if before is not None and before != identity:
            changed = [key for key in sorted(before.keys() | identity.keys()) if before.get(key) != identity.get(key)]
            message = (
                f"Workspace drift detected in {', '.join(changed)}. "
                "Recheck the current repository, project instructions, and relevant files before making changes."
            )
            self.emit("workspace_drift", fields=changed, text=message)
            notices.append(message)
            if self.verification["status"] == "passed":
                self.verification = self.verification | {"status": "stale"}
                write_json(self.directory / "verification.json", self.verification)
        if before is None:
            self.saved_workspace_identity = identity
        self.resume_notice = "\n".join(filter(None, notices))
        if self.resume_notice:
            self.emit("notice", text=self.resume_notice)

    def current_verification(self) -> dict:
        result = self.verification
        if result["status"] == "passed":
            try:
                current = Workspace.version_of(self.workspace_root) if self.workspace_available else None
            except OSError:
                current = None
            if current != result["version"]:
                return result | {"status": "stale"}
        return result

    def checkpoint(self, kind: str, *, reset: bool = False) -> str | None:
        if not self.checkpoints:
            return None
        return self.checkpoints.save(kind, self.turn_id, {
            "messages": self._messages or self.archived_trajectory.get("messages", []),
            "checkpoint": self.task_checkpoint(), "verification": self.verification,
        }, reset=reset)

    def _restore_point(self, key: str) -> None:
        state = self.checkpoints.restore(key)
        self._messages = state["messages"]
        self.archived_trajectory = {"messages": self._messages}
        self.verification = state["verification"]
        checkpoint = state["checkpoint"] or {}
        self.last_goal = checkpoint.get("goal", "")
        self.resume_instruction = checkpoint.get("instruction", "")
        self.action_progress = {a["action_id"]: a for a in checkpoint.get("actions", [])}
        self.checkpoint_sources = {a["path"]: a for a in checkpoint.get("sources", [])}
        self.current_task = None
        self.last_timing = None
        self.last_task_status = "interrupted"
        self._restored_status = "interrupted"
        self.short_resume = bool(self.last_goal)
        self.save_trajectory()
        self.emit("notice", text=f"已恢复检查点 {key[:8]}。后续操作记录仅供审计。")

    def review(self, action: str, revision: str, *, point: str = "", resolutions: dict | None = None) -> None:
        with self.condition:
            if not self.sandbox or self.running or not self.workspace_available:
                raise ValueError("只能在空闲的沙箱会话中处理改动。")
            self.scheduler.drop(self.id)
            if self.workspace:
                self.workspace.env.release()
            with self.commands.acquire(self.project_root, self._idle_cancel):
                if action in {"restore", "checkpoint"}:
                    if revision != self.sandbox.preview()["revision"]:
                        raise ValueError("工作区已变化，请刷新 Diff。")
                    if action == "checkpoint":
                        self.checkpoint("manual")
                        return
                    self._restore_point(point)
                else:
                    if resolutions is not None and not isinstance(resolutions, dict):
                        raise ValueError("无效的冲突处理选项。")
                    self.sandbox.review(action, revision, resolutions)
                self.verification = self.current_verification()
                write_json(self.directory / "verification.json", self.verification)
                if action != "restore":
                    self.archived_trajectory = {"messages": self._messages} if self.loop else self.archived_trajectory
                initialized = self.loop is not None
                self.loop = None
                self.workspace = None
                if initialized:
                    self._initialize()
                self.checkpoint(action, reset=action != "restore")
            self.save_changes()
            self.save_metadata()

    def changes_payload(self) -> dict:
        if self.sandbox and self.workspace_available:
            with self.condition:
                return self.redactor.clean(self.sandbox.preview() | {
                    "verification": self.current_verification(), "checkpoints": self.checkpoints.listing(),
                    "can_prewarm": bool(self.config.runtime.pool_size),
                })
        if self.baseline is None or not self.workspace_available:
            recorded = _read_json(self.directory / "changes.json", {"files": [], "limited": False})
            recorded.pop("revision", None)
            return self.redactor.clean(recorded | {"verification": self.current_verification()})
        current = WorkspaceSnapshot.capture(self.workspace_root)
        changes = self.baseline.changes(current)
        return self.redactor.clean({
            "files": changes, "limited": current.limited or self.baseline.limited or len(changes) == 100,
            "verification": self.current_verification(),
        })

    def view(self, offset: int = 0) -> dict:
        with self.condition:
            usage = self.usage()
            return self.listing() | {
                "model": self.model_name,
                "workspace_available": self.workspace_available,
                "scheduler": self.scheduler.stats(self.turn_id), "runtime": self.scheduler.metrics(),
                "backend": self.config.backend,
                "workspace_context": self.redactor.clean(self.workspace.context.overview()) if self.workspace else None,
                "context_strategy": self.strategy,
                "context_settings": self.context_settings(),
                "resume": self.resume_details(),
                "verification": self.verification, "archive": str(self.directory),
                "pending": self.pending if self.status == "running" and self.decision is None else None,
                "turn_id": self.turn_id,
                "calls": usage["api_calls"], "cost": usage["instance_cost"],
                "events": [render_event(event) for event in self.events[offset : offset + 100]],
                "cursor": min(offset + 100, len(self.events)),
                "more": offset + 100 < len(self.events),
            }
