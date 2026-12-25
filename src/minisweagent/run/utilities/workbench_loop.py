"""Execute the model-tool loop for Patch Agent."""

from __future__ import annotations

import json
import shlex
import time
import traceback
from collections.abc import Callable
from importlib import import_module
from typing import TYPE_CHECKING

from pydantic import BaseModel

from minisweagent.exceptions import FormatError, InterruptAgentFlow, Submitted
from minisweagent.models import get_model, get_model_class, get_model_name
from minisweagent.models.litellm_model import LitellmModel
from minisweagent.models.utils.actions_toolcall import BASH_TOOL
from minisweagent.models.utils.content_string import get_content_string
from minisweagent.run.utilities import workbench_prompt as prompt
from minisweagent.run.utilities.workbench_context import (
    APPLY_PATCH_TOOL,
    READ_FILE_TOOL,
    RECALL_TOOL,
    REMEMBER_TOOL,
    SEARCH_TOOL,
    ContextBudget,
    ContextBudgetExceeded,
    WorkbenchModel,
    _tool,
    needs_workspace,
)
from minisweagent.run.utilities.workbench_lifecycle import check_cancelled
from minisweagent.run.utilities.workbench_memory import MemoryKind
from minisweagent.run.utilities.workbench_memory_extractor import preferences, project_facts
from minisweagent.run.utilities.workbench_tools import READ_TOOLS, ToolAction, rejected
from minisweagent.utils.serialize import recursive_merge

if TYPE_CHECKING:
    from minisweagent.run.utilities.workbench_session import Session
    from minisweagent.run.utilities.workbench_task import TaskRun

_SUBMIT_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


class AgentConfig(BaseModel):
    """Check the config files in minisweagent/config for example settings."""

    system_template: str
    """Template for the system message (the first message)."""
    instance_template: str
    """Template for the first user message specifying the task (the second message overall)."""
    step_limit: int = 0
    """Maximum number of steps the agent can take."""
    cost_limit: float = 3.0
    """Stop agent after exceeding (!) this cost."""
    wall_time_limit_seconds: int = 0
    """Stop agent after this many seconds of wall-clock time. 0 means no limit."""
    max_consecutive_format_errors: int = 3
    """Exit after this many format errors in a row (0 = no limit)."""


class AgentLoop:
    def __init__(self, session: Session, config: dict):
        self.session = session
        model_config = config.get("model", {})
        name = get_model_name(config=model_config)
        if get_model_class(name, model_config.get("model_class", "")) is LitellmModel:
            model_config = model_config | {"model_class": f"{WorkbenchModel.__module__}.{WorkbenchModel.__name__}"}
        model = get_model(config=model_config)
        self.memory = preferences(session)
        self.prompt = prompt.PromptBuilder(self.memory)
        if isinstance(model, WorkbenchModel):
            model.context = ContextBudget(session.config.context, session.directory, session.emit)
            model.get_prefix = self.get_prefix
            model.context.check_source = session.source_status
            model.context.verification = session.current_verification
            model.context.project_facts = lambda: project_facts(session)
            model.context.check_project_source = session.workspace.check_source
            model.summarize_tasks = self.summarize_tasks
            model.cancel_event = session.cancel_event
            model.tool_permitted = session.config.tools.permits
            model.redact = session.redactor.clean
        self.config = AgentConfig(**config["agent"])
        self.model = model
        self.env = session.workspace.env
        self.extra_template_vars: dict = {}
        self._tools: dict[str, tuple[dict, Callable[..., dict], Callable[[], bool] | None]] = {}
        self.register_tool(BASH_TOOL, self._bash)
        if session.sandbox:
            self.register_tool(_tool("list_directory", "List sandbox files in a directory, default root.",
                                     {"path": {"type": "string"}}, []), session.workspace.list_directory)
            self.register_tool(_tool("search_code", "Search sandbox source for literal text.",
                                     {"query": {"type": "string", "minLength": 1, "maxLength": 200}}, ["query"]),
                               session.workspace.search_code)
            self.register_tool(_tool("workspace_diff", "Preview current sandbox edits.", {}, []), self._workspace_diff)
            if session.workspace.checks.verify:
                self.register_tool(_tool("run_tests", "Run the configured verification command.", {}, []),
                                   self._run_tests)
        self.register_tool(READ_FILE_TOOL, session.workspace.read_file)
        self.register_tool(APPLY_PATCH_TOOL, session.workspace.apply_patch)
        self.register_tool(RECALL_TOOL, self._recall_output, self._evidence_tools_enabled)
        self.register_tool(
            REMEMBER_TOOL, self.remember_project_fact,
            lambda: self._evidence_tools_enabled() and bool(session.config.context.project_memory_tokens),
        )
        self.register_tool(
            SEARCH_TOOL, self.search_evidence,
            lambda: self._evidence_tools_enabled() and session.config.context.search_evidence,
        )
        for path in session.config.tools.plugins:
            module, separator, name = path.rpartition(".")
            if not separator or not module or not name:
                raise ValueError(f"Tool plugin must be a dotted factory path: {path}")
            factory = getattr(import_module(module), name, None)
            if not callable(factory):
                raise ValueError(f"Tool plugin factory is not callable: {path}")
            schema, handler = factory(session.workspace)
            self.register_tool(schema, handler)
        if isinstance(model, WorkbenchModel):
            model.tool_definitions = self.tool_definitions

    def register_tool(
        self, schema: dict, handler: Callable[..., dict], enabled: Callable[[], bool] | None = None,
    ) -> None:
        name = schema["function"]["name"]
        if name in self._tools:
            raise ValueError(f"Tool already registered: {name}")
        self._tools[name] = schema, handler, enabled

    def _evidence_tools_enabled(self) -> bool:
        return not isinstance(self.model, WorkbenchModel) or self.session.config.context.strategy == "evidence"

    def tool_definitions(self) -> list[dict]:
        turn = self.session.current_task
        return [
            schema for name, (schema, _, enabled) in self._tools.items()
            if (not turn or not turn.draft_rules or name in READ_TOOLS) and (enabled is None or enabled())
        ]

    def get_template_vars(self, **kwargs) -> dict:
        turn = self.session.current_task
        return recursive_merge(
            self.config.model_dump(), self.env.get_template_vars(), self.model.get_template_vars(),
            {
                "n_model_calls": turn.n_calls if turn else 0,
                "model_cost": turn.cost if turn else 0.0,
                "elapsed_seconds": int(turn.elapsed) if turn else 0,
            },
            self.extra_template_vars, kwargs,
        )

    def get_prefix(self) -> prompt.PromptPrefix:
        memory = preferences(self.session)
        if memory != self.memory:
            self.memory = memory
            self.prompt = prompt.PromptBuilder(memory)
        task = self.extra_template_vars.get("task", "")
        baseline = bool(self.session.config.context.workspace_tokens and needs_workspace(task))
        return self.prompt.refresh(self.session.workspace.refresh_context(baseline=baseline))

    def start_task(self, text: str) -> int:
        self.session.clear_exit()
        self.extra_template_vars["task"] = text
        index = len(self.session.messages)
        notice = self.session.take_resume_notice()
        if isinstance(self.model, WorkbenchModel):
            notice = self.model.context.resume_notice(notice)
        messages = prompt.task_messages(
            self.session.messages, self.get_template_vars(), self.model.format_message, self.session.workspace.context.cwd,
            compact=self.model.context.config.compact_prompt if isinstance(self.model, WorkbenchModel) else None,
            notice=notice, resume_goal=self.session.last_goal if self.session.short_resume else "",
        )
        self.session.append_messages(*messages)
        self.session.save_trajectory()
        return index + next(i for i, m in enumerate(messages) if m.get("extra", {}).get("context_category") == "task")

    def run(self, turn: TaskRun) -> dict:
        if isinstance(self.model, WorkbenchModel):
            self.model.cancel_event = turn.cancel_event
        index = self.start_task(turn.text)
        consecutive_format_errors = 0
        while True:
            try:
                turn.check_budget()
                turn.record_request()
                history = list(self.session.messages)
                try:
                    if isinstance(self.model, WorkbenchModel) and type(self.model).query is LitellmModel.query:
                        prepared = self.model.prepare_request(history)
                        self.session.scheduler.throttle(turn)
                        started = time.monotonic()
                        message = self.model.query_prepared(prepared)
                    else:
                        self.session.scheduler.throttle(turn)
                        started = time.monotonic()
                        if not isinstance(self.model, WorkbenchModel):
                            prefix = ContextBudget.limit_workspace(self.get_prefix(), self.session.config.context.workspace_tokens)
                            parts = prompt.PromptParts.from_history(history, prefix)
                            _, history = parts.assemble(self.session.redactor.clean)
                        message = self.model.query(history)
                    elapsed = (time.monotonic() - started) * 1000
                    turn.model_ms += elapsed
                    self.session.emit("model_call", elapsed_ms=round(elapsed, 2))
                except ContextBudgetExceeded:
                    turn.discard_request()
                    raise
                turn.record_cost(message.get("extra", {}).get("cost", 0.0))
                self.add_messages(message)
                if isinstance(self.model, WorkbenchModel) and not message.get("extra", {}).get("actions"):
                    self.finish_answer(message)
                else:
                    self.execute_actions(message)
                consecutive_format_errors = 0
            except FormatError as exc:
                turn.record_cost(exc.messages[0].get("extra", {}).get("cost", 0.0))
                consecutive_format_errors += 1
                self.add_messages(*exc.messages)
                if 0 < self.config.max_consecutive_format_errors <= consecutive_format_errors:
                    self.add_messages({
                        "role": "exit", "content": "RepeatedFormatError",
                        "extra": {"exit_status": "RepeatedFormatError", "submission": ""},
                    })
            except InterruptAgentFlow as exc:
                self.add_messages(*exc.messages)
            except Exception as exc:
                self.add_messages(self.model.format_message(
                    role="exit", content=str(exc),
                    extra={
                        "exit_status": type(exc).__name__, "submission": "",
                        "exception_str": str(exc), "traceback": traceback.format_exc(),
                    },
                ))
                raise
            finally:
                self.session.save_trajectory()
            if self.session.messages[-1].get("role") == "exit":
                break
        result = self.session.messages[-1]["extra"]
        if result["exit_status"] == "Submitted":
            self.session.complete_request(index, result)
        return result

    def summarize_tasks(self, messages: list[dict], reserve: int) -> str:
        turn = self.session.current_task
        if turn is None:
            raise ValueError("Summarization requires an active task.")
        turn.check_budget_for_summary()
        self.session.scheduler.throttle(turn)
        turn.record_request()
        started = time.monotonic()
        summary, cost = self.model.summarize(messages, reserve)
        turn.model_ms += (time.monotonic() - started) * 1000
        turn.record_cost(cost)
        return summary

    def add_messages(self, *messages: dict) -> list[dict]:
        for message in messages:
            if message.get("extra", {}).get("interrupt_type") == "FormatError":
                self.session.emit("notice", text=get_content_string(message))
            elif message.get("role") == "assistant" or message.get("object") == "response":
                text = get_content_string({k: v for k, v in message.items() if k != "tool_calls" and k != "output"})
                if not text and isinstance(message.get("output"), list):
                    text = get_content_string({"output": [m for m in message["output"] if m.get("type") == "message"]})
                if text:
                    self.session.emit("assistant", text=text)
        return self.session.append_messages(*messages)

    def action_label(self, action: dict) -> str:
        if "command" in action:
            return action["command"]
        tool, arguments = action["tool"], action["arguments"]
        if tool == "run_tests" and self.session.workspace.checks.verify:
            return f"run_tests · {shlex.join(self.session.workspace.checks.verify)}"
        label = f"{tool} {json.dumps(arguments, ensure_ascii=False)}"
        if tool == "remember_project_fact":
            try:
                source, fact = self.session.evidence.project_fact(arguments["evidence_id"], arguments["line"])
            except (KeyError, ValueError, OSError):
                return label
            return f"{label} · {source['path']}:{arguments['line']} · {fact}"
        return label

    def remember_project_fact(self, evidence_id: str, line: int, kind: MemoryKind = "fact") -> dict:
        if kind not in {"fact", "decision", "experience"}:
            raise ValueError("Use fact, decision or experience.")
        source, fact = self.session.evidence.project_fact(evidence_id, line)
        if self.session.workspace.check_source(source) != "current":
            raise ValueError("The source changed or is unavailable. Read it again before saving a project fact.")
        if "[REDACTED]" in fact:
            raise ValueError("Redacted source material cannot be saved as a project fact.")
        self.session.project_memory.remember(source, line=line, fact=fact, kind=kind)
        return {"output": f"Saved a project fact from {source['path']}:{line}."}

    def search_evidence(self, query: str, limit: int = 5) -> dict:
        started = time.monotonic()
        hits = self.session.evidence.search(query, limit, cancel_event=self.session.cancel_event, with_context=True)
        lines = []
        sources = []
        excerpts = []
        for hit in hits:
            evidence = hit["id"]
            label = " ".join(hit["label"].split())[:160]
            location = f" · archived line {hit['line']}" if hit["line"] is not None else ""
            preview = hit["preview"]
            current = True
            if source := self.session.source_status(evidence):
                status = f"source {source['status']}"
                current = source["status"] == "current"
                if not current:
                    preview = f"Use read_file for the current content of {source['path'][:160]}."
                elif preview:
                    sources.append(evidence)
            else:
                status = "historical output"
            if preview and current:
                excerpts.append({"id": evidence, "line": hit["line"], "text": preview})
            snippet = f" · {preview}" if preview else ""
            lines.append(f"{evidence} · {label}{location} · {status}{snippet}")
            if current and (following := hit.get("following")):
                number = hit["line"] + 1
                lines.append(f"{evidence} · archived line {number} · {following}")
                excerpts.append({"id": evidence, "line": number, "text": following})
        self.session.emit(
            "evidence_search", query=query, hits=len(hits), elapsed_ms=round((time.monotonic() - started) * 1000, 2),
        )
        return {
            "output": "\n".join(lines) or "No matching evidence in this session.",
            "extra": {"search_sources": sources, "evidence_excerpts": excerpts},
        }

    def execute_action(self, action: dict, recorded: ToolAction) -> dict:
        tool, arguments = self._tool_request(action)
        recorded.tool = tool
        if failure := self.session.executor.validate(tool, arguments, self._tool_schemas()):
            return failure
        return self.session.executor.execute(recorded, arguments, lambda: self._invoke_tool(tool, arguments))

    @staticmethod
    def _tool_request(action: dict) -> tuple[str, dict]:
        if "command" in action:
            return "bash", {"command": action["command"]}
        arguments = action.get("arguments", {})
        if action["tool"] == "list_directory" and arguments in ({"path": "."}, {"path": ""}):
            return "list_directory", {}
        return action["tool"], arguments

    def _tool_schemas(self) -> dict:
        return {tool["function"]["name"]: tool["function"]["parameters"] for tool in self.tool_definitions()}

    def _invoke_tool(self, tool: str, arguments: dict) -> dict:
        return self._tools[tool][1](**arguments)

    def _workspace_diff(self) -> dict:
        files = self.session.sandbox.preview()["files"]
        return {"output": "\n".join(f"{f['status']} {f['path']}\n{f['diff'] or ''}" for f in files)[:24000]}

    def _run_tests(self) -> dict:
        workspace = self.session.workspace
        return workspace.check(workspace.checks.verify, self.session.cancel_event)

    def _bash(self, command: str) -> dict:
        return self.env.execute({"command": command}, check_submission=False, cancel_event=self.session.cancel_event)

    def _recall_output(self, **arguments) -> dict:
        started = time.monotonic()
        result = self.session.evidence.recall(**arguments)
        evidence = result["extra"]["recalled"]
        if (source := self.session.source_status(evidence)) and source["status"] != "current":
            warning = (
                f"Historical snapshot of {source['path']} ({evidence}); "
                f"the current file is {source['status']}. Use read_file for the current content.\n"
            )
            result["extra"]["source_warning"] = warning
            result["extra"]["recalled_end_line"] = None
            result["output"] = warning.rstrip()
        self.session.emit(
            "recall", evidence=evidence, characters=len(result["output"]),
            estimated_tokens=ContextBudget.rough(result["output"]),
            elapsed_ms=round((time.monotonic() - started) * 1000, 2),
        )
        return result

    def finish_answer(self, message: dict) -> None:
        check_cancelled(self.session.cancel_event)
        answer = message["content"]
        completed = Submitted({
            "role": "exit", "content": answer,
            "extra": {"exit_status": "Submitted", "submission": answer, "answered": True},
        })
        turn = self.session.current_task
        if turn is None or not turn.requires_verification():
            raise completed
        result, terminal = turn.verify_submission(completed)
        if terminal is not None:
            raise terminal
        self.add_messages(self.model.format_message(role="user", content=result["output"]))

    def execute_actions(self, message: dict) -> list[dict]:
        actions = message.get("extra", {}).get("actions", [])
        records = [ToolAction(self.session.redactor.clean(self.action_label(action)), tool=action.get("tool", "bash"))
                   for action in actions]
        schemas = self._tool_schemas()
        failures, gated = [], []
        for action, record in zip(actions, records):
            tool, arguments = self._tool_request(action)
            failure = self.session.executor.validate(tool, arguments, schemas)
            if not failure and tool not in READ_TOOLS:
                if not gated:
                    failure = self.session.executor.repeat_rejection(tool, arguments)
                if not failure:
                    gated.append(record)
            failures.append(failure)
        outputs = []
        try:
            check_cancelled(self.session.cancel_event)
            approval_error = self.session.executor.approve(gated) if gated else None
            for action, record, failure in zip(actions, records, failures):
                check_cancelled(self.session.cancel_event)
                if failure:
                    outputs.append(self.session.record_output(record, failure, state="declined"))
                    continue
                if approval_error and record.tool not in READ_TOOLS:
                    outputs.append(self.session.record_output(
                        record, rejected(record.tool, approval_error, "The action was not approved."),
                        state="declined",
                    ))
                    continue
                result = self.execute_action(action, record)
                archived = self.session.record_output(record, result)
                if result.get("extra", {}).get("uncertain"):
                    outputs.append(archived)
                    raise InterruptAgentFlow({
                        "role": "exit", "content": result["exception_info"],
                        "extra": {"exit_status": "ContainerLost", "submission": result["exception_info"]},
                    })
                lines = result["output"].lstrip().splitlines(keepends=True)
                if record.tool == "bash" and result["returncode"] == 0 and lines and lines[0].strip() == _SUBMIT_MARKER:
                    submission = self.session.redactor.clean("".join(lines[1:]))
                    completed = Submitted({"role": "exit", "content": submission, "extra": {
                        "exit_status": "Submitted", "submission": submission,
                    }})
                    check_cancelled(self.session.cancel_event)
                    result, terminal = self.session.current_task.verify_submission(completed)
                    outputs.append(archived if result["returncode"] == 0 else result)
                    if terminal:
                        raise terminal
                    break
                outputs.append(archived)
                check_cancelled(self.session.cancel_event)
        finally:
            observations = self.model.format_observation_messages(message, outputs, self.get_template_vars())
            # Text adapters and function-calling adapters both keep the same evidence references.
            for observation, output in zip(observations, outputs):
                observation["extra"] = observation.get("extra", {}) | output.get("extra", {})
            self.add_messages(*observations)
            if self.session.config.runtime.checkpoint_actions and any(
                output.get("extra", {}).get("tool_result", {}).get("workspace_changed") for output in outputs
            ):
                self.session.checkpoint("action")
        return observations
