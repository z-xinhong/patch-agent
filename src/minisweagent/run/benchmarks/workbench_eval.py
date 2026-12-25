"""Run reproducible tasks against the shared session engine."""

import hashlib
import json
import shutil
import subprocess
import time
from enum import Enum
from pathlib import Path
from typing import Literal

import typer
import yaml
from litellm import ModelResponse
from pydantic import BaseModel

from minisweagent.run.utilities.workbench_session import Session, get_workbench_config
from minisweagent.run.utilities.workbench_context import WorkbenchModel, write_json
from minisweagent.run.utilities.workbench_report import collect_report
from minisweagent.run.utilities.workbench_workspace import Workspace
from minisweagent.utils.serialize import recursive_merge

app = typer.Typer()
_CONTRACT = "LEGACY EXPORT CONTRACT: Output exactly one CSV column, order_ref. Its value comes from input id. Write -- if id is missing."


class Mode(str, Enum):
    scripted = "scripted"
    live = "live"


class Phase(BaseModel):
    prompt: str
    commands: list[str] = []
    interrupt_at: str | None = None


class Task(BaseModel):
    id: str
    scenario: Literal["archive", "resume"]
    fixture: Path
    verifier: Path
    variants: list[Literal["search-off", "search-on", "interrupted"]]
    phases: list[Phase]
    contract: str = _CONTRACT
    scripted_patch: str | None = None


class ScriptedModel(WorkbenchModel):
    def __init__(self, *, responses: list[dict], **kwargs):
        super().__init__(**kwargs)
        self.responses = iter(responses)

    def _completion(self, messages: list[dict], **params) -> ModelResponse:
        message = next(self.responses)
        return ModelResponse(
            model=self.config.model_name,
            choices=[{"message": message, "finish_reason": "tool_calls" if "tool_calls" in message else "stop"}],
            usage={"prompt_tokens": self.context.last_base_estimate, "completion_tokens": 0},
        )


def scripted_responses(task: Task, variant: str, original: str) -> tuple[list[dict], list[dict]]:
    def call(name: str, **arguments) -> dict:
        return {"role": "assistant", "tool_calls": [{
            "id": f"call_{name}_{hashlib.sha256(json.dumps(arguments).encode()).hexdigest()[:8]}",
            "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)},
        }]}

    def answer(text: str) -> dict:
        return {"role": "assistant", "content": text}

    def patch(text: str) -> dict:
        return call("apply_patch", path="orders.py", old_text=original, new_text=original + text,
                    sha256=hashlib.sha256(original.encode()).hexdigest())

    read = call("read_file", path="orders.py")
    if task.scenario == "resume":
        return [
            read, patch("\n\ndef count_orders(orders):\n    return len(orders)\n"),
            call("bash", command="touch .resume-probe"),
        ], [read, answer("The existing implementation already satisfies the request.")]
    return [
        call("bash", command="python3 diagnostics.py"), answer("Diagnostic archived."),
        call("bash", command="python3 context_noise.py"), answer("Second log archived."),
        *([call("search_evidence", query=task.contract.split(":", 1)[0])] if variant == "search-on" else []),
        call("recall_output", id="E000002", start_line=161, end_line=161),
        read,
        patch(task.scripted_patch or """


def export_orders(orders):
    import csv
    import io

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["order_ref"])
    writer.writerows([order.get("id", "--")] for order in orders)
    return output.getvalue()
"""),
        answer("Implemented the archived contract."),
    ], []


def workspace_command(session: Session, command: str) -> str:
    return command.removeprefix("cd /workspace && ") if session.config.backend == "docker" else command


def run_phase(session: Session, phase: Phase, timeout: float) -> dict:
    started = time.monotonic()
    session.start(phase.prompt)
    interrupted = timed_out = False
    try:
        with session.condition:
            while session.running:
                ready = session.condition.wait_for(
                    lambda: not session.running or (session.pending is not None and session.decision is None),
                    timeout=max(0, started + timeout - time.monotonic()),
                )
                if not session.running:
                    break
                if not ready or time.monotonic() >= started + timeout:
                    timed_out = True
                    break
                pending = session.pending
                if pending["tools"] == ["bash"] and workspace_command(session, pending["commands"][0]) == phase.interrupt_at:
                    interrupted = True
                    break
                allowed = {*phase.commands, "python3 --version", "python3 smoke.py"}
                session.decide(pending["id"], all(
                    workspace_command(session, command) in allowed if tool == "bash" else
                    tool == "apply_patch" and json.loads(command.removeprefix("apply_patch ")).get("path") == "orders.py"
                    for command, tool in zip(pending["commands"], pending["tools"])
                ))
    finally:
        with session.condition:
            if session.running:
                session.stop(session.turn_id)
        session.worker.join()
    events = [event for event in session.events if event["turn_id"] == session.turn_id]
    reason = next((event["reason"] for event in reversed(events) if event["kind"] == "finish"), session.status)
    requests = [event["request"] for event in events if event["kind"] == "context"]
    return {
        "turn_id": session.turn_id, "reason": reason, "interrupted_at_target": interrupted,
        "timed_out": timed_out, "first_request": requests[0] if requests else None,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }


def archive_checks(session: Session, final: dict, contract: str) -> dict:
    diagnostics = [e for e in session.events if e["kind"] == "tool" and e["returncode"] == 0
                   and workspace_command(session, e["command"]) == "python3 diagnostics.py"]
    if not diagnostics or final["first_request"] is None:
        return {"diagnostic_removed": False, "contract_recovered": False, "contract_available_with_source": False}
    original = diagnostics[0]["evidence"]
    request = json.loads((session.directory / f"request-{final['first_request']:04}.json").read_text())
    trajectory = json.loads((session.directory / "trajectory.json").read_text())
    removed = any(
        index in request["removed"] and message.get("extra", {}).get("evidence_id") == original
        for index, message in enumerate(trajectory["messages"])
    )
    recovered = any(
        e["kind"] == "tool" and e["turn_id"] == final["turn_id"] and e["returncode"] == 0
        and e["command"].startswith(("search_evidence ", "recall_output "))
        and contract in e["text"] and original in (e["text"] + e["command"])
        for e in session.events
    )
    source_calls = {
        message["tool_call_id"] for message in trajectory["messages"] if message.get("role") == "tool"
        and message.get("extra", {}).get("path") == "orders.py" and "end_line" in message["extra"]
    }
    available_with_source = False
    for event in session.events:
        if event["kind"] != "context" or event["blocked"] or event["turn_id"] != final["turn_id"]:
            continue
        request_messages = json.loads(
            (session.directory / f"request-{event['request']:04}.json").read_text()
        )["messages"]
        if any(message.get("tool_call_id") in source_calls for message in request_messages) and any(
            contract in (message.get("content") or "") for message in request_messages
        ):
            available_with_source = True
            break
    return {
        "diagnostic_removed": removed, "contract_recovered": recovered,
        "contract_available_with_source": available_with_source,
    }


def grade(session: Session, verifier: Path, directory: Path) -> dict:
    directory.mkdir()
    for name in ("orders.py", "acceptance.py"):
        source = session.workspace_root / name if name == "orders.py" else verifier
        if source.is_symlink() or not source.is_file():
            return {"returncode": 1, "output": f"Missing regular file: {source.name}"}
        shutil.copyfile(source, directory / name)
    grader = Workspace(directory, session.config, {"timeout": 15}, {})
    try:
        return grader.check(["python3", "acceptance.py", "."])
    finally:
        if grader.backend == "docker":
            grader.env.cleanup()


def evaluate(task: Task, variant: str, suite_dir: Path, directory: Path, config: dict, mode: Mode, timeout: float) -> dict:
    started = time.monotonic()
    workspace = directory / "workspace"
    shutil.copytree(suite_dir / task.fixture, workspace)
    if task.scenario == "archive":
        shutil.copyfile(suite_dir / "context_noise.py", workspace / "context_noise.py")
    fixture_version = Workspace.version_of(workspace)
    initial = (workspace / "orders.py").read_text()
    config = recursive_merge(config, {"workbench": {
        "storage_dir": directory / "sessions",
        "context": {
            "strategy": "evidence", "search_evidence": variant == "search-on",
            "context_window": 16384, "output_reserve": 2048, "recent_groups": 1,
            "soft_threshold": 0.12, "hard_threshold": 0.15, "summary_threshold": 0.95,
        },
    }})
    if mode is Mode.scripted:
        initial_responses, resume_responses = scripted_responses(task, variant, initial)
        config["model"] = get_workbench_config([])["model"] | {
            "model_name": "openai/test", "model_class": f"{__name__}.ScriptedModel",
            "cost_tracking": "ignore_errors", "responses": initial_responses,
        }
    session = Session(workspace, config)
    phases = []
    checks = {}
    try:
        for phase in task.phases:
            result = run_phase(session, phase, timeout)
            phases.append(result)
            if result["interrupted_at_target"]:
                checks["partial_edit_persisted"] = (session.workspace_root / "orders.py").read_text() != initial
                if mode is Mode.scripted:
                    config["model"]["responses"] = resume_responses
                session.cleanup()
                session = Session.restore(session.directory, config)
                checks["restored_cancelled_session"] = session.status == "cancelled" and bool(session.resume_details())
            elif result["reason"] != "Submitted" or phase.interrupt_at:
                break
        if task.scenario == "archive":
            checks |= archive_checks(session, phases[-1], task.contract)
        else:
            checks["old_action_not_replayed"] = (
                bool(phases[0]["interrupted_at_target"])
                and not (session.workspace_root / ".resume-probe").exists()
                and not any(e["kind"] == "action_state" and e["state"] == "started"
                            and workspace_command(session, e["command"]) == task.phases[0].interrupt_at
                            for e in session.events)
            )
        verifier = grade(session, suite_dir / task.verifier, directory / "grading")
        result_ok = verifier["returncode"] == 0
        phases_ok = len(phases) == len(task.phases) and all(
            item["reason"] == ("Cancelled" if phase.interrupt_at else "Submitted") and not item["timed_out"]
            for phase, item in zip(task.phases, phases)
        )
        return {
            "model": session.model_name, "context": session.config.context.model_dump(),
            "fixture_sha256": fixture_version, "backend": session.config.backend,
            "docker_image": session.config.docker_image, "step_limit_per_turn": config["agent"]["step_limit"],
            "phase_timeout_seconds": timeout,
            "archive": str(session.directory), "phases": phases, "checks": checks, "verifier": verifier,
            "result_passed": result_ok, "passed": phases_ok and result_ok and all(checks.values()),
            "failures": [
                *(["phase_failed"] if not phases_ok else []), *(["verifier_failed"] if not result_ok else []),
                *(name for name, passed in checks.items() if not passed),
            ],
            "elapsed_seconds": round(time.monotonic() - started, 3), "usage": collect_report(session.directory),
        }
    finally:
        session.cleanup()


@app.command()
def main(
    suite: Path = typer.Argument(..., exists=True, dir_okay=False, resolve_path=True),
    output: Path = typer.Option(..., "--output", "-o", resolve_path=True),
    mode: Mode = typer.Option(Mode.scripted, "--mode"),
    config_specs: list[str] = typer.Option([], "--config", "-c"),
    phase_timeout: float = typer.Option(90, "--phase-timeout", min=1),
) -> None:
    """Write per-case results and a batch report to a fresh output directory."""
    suite_text = suite.read_text()
    tasks = [Task.model_validate(item) for item in yaml.safe_load(suite_text)]
    if not tasks:
        raise typer.BadParameter("The suite must contain tasks.")
    config = get_workbench_config(config_specs)
    output.mkdir(parents=True)
    rows = []
    for task in tasks:
        for variant in task.variants:
            name = f"{task.id}-{variant}"
            if Path(name).name != name or not task.phases:
                raise typer.BadParameter(f"Invalid task ID or phases: {task.id}")
            directory = output / name
            directory.mkdir()
            typer.echo(f"Running {name} ({mode.value})")
            row = {"task_id": task.id, "variant": variant}
            try:
                row |= evaluate(task, variant, suite.parent, directory, config, mode, phase_timeout)
            except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
                row |= {"passed": False, "failures": ["runner_error"], "error": f"{type(exc).__name__}: {exc}"}
            rows.append(row)
            write_json(directory / "result.json", row)
            typer.echo(f"{name}: {'passed' if row['passed'] else ', '.join(row['failures'])}")
    report = {
        "mode": mode.value, "suite": str(suite), "suite_sha256": hashlib.sha256(suite_text.encode()).hexdigest(),
        "passed": sum(row["passed"] for row in rows), "total": len(rows), "results": rows,
    }
    write_json(output / "report.json", report)
    typer.echo(f"{report['passed']}/{report['total']} passed. Report: {output / 'report.json'}")
    if report["passed"] != report["total"]:
        raise typer.Exit(1)
