"""Drive one user task and own its live execution state."""

from __future__ import annotations

import shlex
import time
from concurrent.futures import Future
from threading import Event, Thread, Timer
from typing import TYPE_CHECKING
from uuid import uuid4

from minisweagent.exceptions import LimitsExceeded, Submitted, TimeExceeded
from minisweagent.run.utilities.workbench_changes import workspace_identity
from minisweagent.run.utilities.workbench_lifecycle import TurnCancelled, check_cancelled
from minisweagent.run.utilities.workbench_loop import _SUBMIT_MARKER
from minisweagent.run.utilities.workbench_memory_extractor import consolidate
from minisweagent.run.utilities.workbench_tools import ToolAction, ToolExecutor

if TYPE_CHECKING:
    from minisweagent.run.utilities.workbench_loop import AgentLoop
    from minisweagent.run.utilities.workbench_session import Session


class TaskRun:
    def __init__(self, session: Session, loop: AgentLoop, text: str, priority: int = 0):
        self.session = session
        self.loop = loop
        self.text = text
        self.draft_rules = text == "/init"
        self.priority = priority
        self.expiry: Timer | None = None
        self.warm = False
        self.preparation: Future | None = None
        self.model_ms = 0.0
        self.id = uuid4().hex
        self.status = "queued"
        self.queued_at = time.monotonic()
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self.cancel_event = Event()
        self.worker: Thread | None = None
        self.executor = ToolExecutor(session)
        self.pending: dict | None = None
        self.decision: bool | None = None
        self.approval_error = "approval_denied"
        self.n_calls = 0
        self.cost = 0.0
        self.verification_attempts = 0
        self.turn_version: str | None = None

    @property
    def elapsed(self) -> float:
        return (self.finished_at or time.monotonic()) - self.started_at if self.started_at else 0.0

    def timing(self) -> dict:
        return {
            "queued_seconds": round((self.started_at or self.finished_at or time.monotonic()) - self.queued_at, 3),
            "execution_seconds": round(self.elapsed, 3),
        }

    def expire(self) -> None:
        with self.session.condition:
            if self.session.scheduler.remove(self.id):
                self.session.scheduler.drop(self.session.id)
                self.session.emit("finish", reason="QueueTimeout", text="排队超时，未执行。")
                self._finish("failed")

    def metrics(self) -> dict:
        result = {"priority": self.priority, "pool_hit": self.warm, "model_ms": round(self.model_ms, 2)}
        if self.session.sandbox and self.started_at:
            result["docker"] = self.session.workspace.env.metrics.copy()
        return result

    def _finish(self, status: str) -> None:
        with self.session.condition:
            self.finished_at = time.monotonic()
            self.status = status
            self.session.finish_task(self)

    def record_request(self) -> None:
        with self.session.condition:
            self.n_calls += 1

    def discard_request(self) -> None:
        with self.session.condition:
            self.n_calls -= 1

    def record_cost(self, cost: float) -> None:
        with self.session.condition:
            self.cost += cost

    def check_budget(self) -> None:
        check_cancelled(self.cancel_event)
        config = self.loop.config
        if 0 < config.step_limit <= self.n_calls or 0 < config.cost_limit <= self.cost:
            raise LimitsExceeded({
                "role": "exit", "content": "LimitsExceeded",
                "extra": {"exit_status": "LimitsExceeded", "submission": ""},
            })
        if 0 < config.wall_time_limit_seconds <= self.elapsed:
            raise TimeExceeded({
                "role": "exit", "content": "TimeExceeded",
                "extra": {"exit_status": "TimeExceeded", "submission": ""},
            })

    def check_budget_for_summary(self) -> None:
        try:
            self.check_budget()
        except (LimitsExceeded, TimeExceeded) as exc:
            raise ValueError("The turn has no remaining budget for summarization.") from exc

    def stop(self) -> None:
        with self.session.condition:
            if not self.cancel_event.is_set():
                self.cancel_event.set()
                if self.session.scheduler.remove(self.id):
                    self.session.scheduler.drop(self.session.id)
                    self.session.emit("finish", reason="Cancelled", text="已取消排队，未开始执行。")
                    self._finish("cancelled")
                    return
                self.status = "stopping"
                self.session.emit("notice", text="Stop requested. Waiting for the active operation to end.")

    def confirm(self, actions: list[ToolAction]) -> bool:
        with self.session.condition:
            check_cancelled(self.cancel_event)
            commands = [action.label for action in actions]
            purpose = actions[0].purpose
            self.pending = {
                "id": uuid4().hex, "commands": commands, "tools": [action.tool for action in actions], "purpose": purpose,
            }
            for action in actions:
                self.session.record_action(action, "awaiting_approval")
            self.session.emit("command_pending", commands=commands, purpose=purpose)
            self.decision = None
            self.approval_error = "approval_denied"
            try:
                resolved = self.session.condition.wait_for(
                    lambda: self.decision is not None or self.cancel_event.is_set(),
                    timeout=self.session.config.tools.approval_timeout_seconds,
                )
                check_cancelled(self.cancel_event)
                if not resolved:
                    self.approval_error = "approval_timeout"
                for action in actions:
                    self.session.record_action(action, "approved" if self.decision else "declined")
                return bool(self.decision)
            finally:
                self.pending = None

    def decide(self, approval_id: str, approved: bool) -> None:
        with self.session.condition:
            if (self.cancel_event.is_set() or self.pending is None
                    or self.pending["id"] != approval_id or self.decision is not None):
                raise ValueError("这批命令已处理，请刷新会话。")
            self.decision = approved
            self.session.condition.notify_all()

    def run(self) -> None:
        session = self.session
        status = "error"
        try:
            try:
                with session.condition:
                    check_cancelled(self.cancel_event)
                    self.started_at = time.monotonic()
                    self.status = "running"
                    session.save_metadata()
                    session.condition.notify_all()
                session.checkpoint("before")
                result, identity = self._execute()
            finally:
                if session.sandbox:
                    session.workspace.env.release()
            if result["exit_status"] == "PreflightFailed":
                session.record_preflight_failure(result)
            session.checkpoint("after")
            session.save_changes()
            session.settle_actions(cancelled=result["exit_status"] == "Cancelled")
            if result["exit_status"] == "Submitted" and (session.saved_workspace_identity != identity or session.checkpoint_recovery):
                session.confirm_workspace_identity(identity)
            if result["exit_status"] == "Submitted":
                status = "consolidating"
                consolidate(self)
                status = "error"
                session.save_trajectory()
            self._emit_result(result)
            status = {
                "ContainerLost": "interrupted", "Submitted": "completed", "Cancelled": "cancelled", "ContextBudgetExceeded": "interrupted",
            }.get(result["exit_status"], "failed")
        except TurnCancelled as exc:
            session.append_messages(*exc.messages)
            session.save_trajectory()
            session.save_changes()
            session.settle_actions(cancelled=True)
            session.checkpoint("cancelled")
            session.emit("finish", reason="Cancelled", text="")
            status = "cancelled"
        except Exception as exc:
            if status == "consolidating":
                status = "completed"
                session.emit("notice", text=f"记忆提取未完成 · {type(exc).__name__}")
                session.save_trajectory()
                self._emit_result(result)
            else:
                session.settle_actions(cancelled=self.cancel_event.is_set())
                session.emit("error", text=f"{type(exc).__name__}: {str(exc)[:1000]}")
        finally:
            self._finish(status)

    def _emit_result(self, result: dict) -> None:
        self.session.emit("finish", reason=result.get("exit_status", ""),
                          text="" if result.get("answered") else result.get("submission", ""))

    def _execute(self) -> tuple[dict, dict]:
        session = self.session
        with session.commands.acquire(session.workspace_root, self.cancel_event):
            identity = workspace_identity(session.workspace_root)
            if session.workspace.checks.verify and not self.draft_rules:
                self.turn_version = session.workspace.version()
            if session.short_resume and session.checkpoint_sources:
                files = [
                    f"- {session.workspace.check_source(source)}: {source['path'][:240]} ({source['evidence']})"
                    for source in session.checkpoint_sources.values()
                ]
                session.add_resume_notice("\nKey files checked against the checkpoint:\n" + "\n".join(files))
        session.check_recovery(identity)
        return self.preflight() or self.loop.run(self), identity

    def preflight(self) -> dict | None:
        argv = self.session.workspace.checks.dependency_check()
        if not argv or self.draft_rules or self.session.config.tools.read_only:
            return None
        label = shlex.join(argv)
        action = ToolAction(label, "preflight")
        result = self.session.run_workspace_command(action, lambda: self.session.workspace.check(argv, self.cancel_event))
        self.session.record_output(action, result)
        if result.get("extra", {}).get("uncertain"):
            return {"exit_status": "ContainerLost", "submission": result["exception_info"]}
        check_cancelled(self.cancel_event)
        if result["returncode"] != 0:
            return {"exit_status": "PreflightFailed", "submission": "环境预检失败，请查看命令输出后再试。"}
        return None

    def requires_verification(self) -> bool:
        if self.turn_version is None or self.session.config.tools.read_only:
            return False
        with self.session.commands.acquire(self.session.workspace_root, self.cancel_event):
            return self.session.workspace.version() != self.turn_version

    def verify_submission(self, submitted: Submitted) -> tuple[dict, Submitted | None]:
        argv = self.session.workspace.checks.verify
        submission = submitted.messages[-1]["extra"]["submission"]
        if not argv or self.draft_rules or self.session.config.tools.read_only:
            return {"output": _SUBMIT_MARKER + "\n" + submission, "returncode": 0, "exception_info": ""}, submitted
        label = shlex.join(argv)
        action = ToolAction(label, "verification")
        self.verification_attempts += 1
        version = None
        before = None

        def verify() -> dict:
            nonlocal before, version
            before = self.session.workspace.version()
            result = self.session.workspace.check(argv, self.cancel_event)
            version = self.session.workspace.version()
            return result

        result = self.session.run_workspace_command(action, verify)
        audit = result["extra"]["tool_result"]
        if audit["status"] == "rejected":
            status = "declined"
        elif before != version or audit["workspace_changed"]:
            status = "stale"
        else:
            status = "passed" if result["returncode"] == 0 else "failed"
        archived = self.session.record_output(action, result, state="declined" if status == "declined" else None)
        check_cancelled(self.cancel_event)
        self.session.record_verification({
            "status": status, "version": version, "evidence": archived["extra"]["evidence_id"],
            "returncode": result["returncode"], "command": self.session.redactor.clean(label), "attempt": self.verification_attempts,
        })
        if result["extra"].get("uncertain"):
            return result, Submitted({
                "role": "exit", "content": result["exception_info"],
                "extra": {"exit_status": "ContainerLost", "submission": result["exception_info"]},
            })
        if status == "passed":
            return {"output": _SUBMIT_MARKER + "\n" + submission, "returncode": 0, "exception_info": ""}, submitted
        terminal = None
        if status == "declined" or self.verification_attempts > self.session.workspace.checks.verification_retries:
            terminal = Submitted({
                "role": "exit", "content": "Verification failed.",
                "extra": {"exit_status": "VerificationFailed", "submission": ""},
            })
        return ({
            "output": f"Submission blocked: verification {status}.\n{archived['output']}",
            "returncode": 1, "exception_info": "Review the verification output before attempting submission again.",
        }, terminal)
