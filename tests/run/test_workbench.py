import asyncio
import json
import re
import subprocess
import time
from pathlib import Path
from threading import Event, Thread

import pytest
from litellm import ModelResponse
from typer.testing import CliRunner

from minisweagent.config import builtin_config_dir, get_config_from_spec
from minisweagent.exceptions import FormatError, Submitted
from minisweagent.models.test_models import make_toolcall_output
from minisweagent.run.utilities.workbench_changes import WorkspaceSnapshot
from minisweagent.run.utilities.workbench_context import ContextBudget
from minisweagent.run.utilities.workbench_lifecycle import TurnCancelled, WorkspaceCommands, wait_for_model
from minisweagent.run.utilities.workbench_report import app as report_app
from minisweagent.run.utilities.workbench_session import Session, ToolAction, render_event
from minisweagent.run.utilities.workbench_workspace import WorkbenchConfig, Workspace


def _action(command: str, call_id: str) -> dict:
    return make_toolcall_output(None, [], [{"command": command, "tool_call_id": call_id}])


def _wait_for(session: Session, field: str, value=None) -> dict:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        view = session.view()
        if (value is None and view[field]) or (value is not None and view[field] == value):
            return view
        time.sleep(0.01)
    pytest.fail(f"Expected {field} to be {value!r}, got {session.view()!r}")


def test_workbench_confirms_commands_and_continues_same_session(tmp_path: Path) -> None:
    config = get_config_from_spec(builtin_config_dir / "mini.yaml")
    config["workbench"] = {"storage_dir": tmp_path / "runs"}
    workspace = tmp_path / "project"
    workspace.mkdir()
    submit = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
    config["model"].update(
        model_class="minisweagent.models.test_models.DeterministicToolcallModel",
        model_name="test",
        outputs=[
            _action("echo original > orders.py", "write"),
            _action(submit, "submit-first"),
            _action("echo changed > orders.py", "rejected"),
            _action(submit, "submit-second"),
        ],
    )
    session = Session(workspace, config)

    session.start("Create the order file.")
    active = _wait_for(session, "pending")
    pending = active["pending"]
    assert active["calls"] == 1
    first_turn_id = active["turn_id"]
    assert pending["commands"] == ["echo original > orders.py"]
    assert not (workspace / "orders.py").exists()
    session.decide(pending["id"], True)
    session.decide(_wait_for(session, "pending")["pending"]["id"], True)
    assert _wait_for(session, "status", "ready")["calls"] == 2

    config["model"]["outputs"] = config["model"]["outputs"][2:]
    session = Session.restore(session.directory, config)
    assert session.loop is None
    assert session.view()["calls"] == 2
    assert session.evidence.recall("E000001")["output"] == ""
    assert session.changes_payload()["files"][0]["path"] == "orders.py"

    session.start("Keep working on the order file.")
    active = _wait_for(session, "pending")
    pending = active["pending"]
    assert active["calls"] == 3
    with pytest.raises(ValueError, match="已结束"):
        session.stop(first_turn_id)
    with pytest.raises(ValueError, match="已处理"):
        session.decide("stale-id", True)
    session.decide(pending["id"], False)
    session.decide(_wait_for(session, "pending")["pending"]["id"], True)
    assert _wait_for(session, "status", "ready")["calls"] == 4
    assert (workspace / "orders.py").read_text() == "original\n"
    assert [m["tool_call_id"] for m in session.messages if m.get("role") == "tool"] == [
        "write",
        "submit-first",
        "rejected",
        "submit-second",
    ]
    assert [m["role"] for m in session.messages].count("exit") == 1
    tasks = [m["extra"] for m in session.messages if m.get("extra", {}).get("context_category") == "task"]
    assert [t["task_text"] for t in tasks] == ["Create the order file.", "Keep working on the order file."]
    assert all("completion" in t for t in tasks)
    assert session.evidence.count == 4
    output = next(event for event in session.view()["events"] if event.get("evidence") == "E000001")
    assert [event["state"] for event in session.events if event.get("action_id") == output["action_id"]] == [
        "awaiting_approval", "approved", "started", "completed",
    ]
    assert [event["text"] for event in session.view()["events"] if event["kind"] == "user"] == [
        "Create the order file.",
        "Keep working on the order file.",
    ]

    assert session.baseline.changes(WorkspaceSnapshot.capture(workspace)) == [
        {
            "path": "orders.py",
            "status": "added",
            "diff": "--- /dev/null\n+++ b/orders.py\n@@ -0,0 +1 @@\n+original",
            "truncated": False,
        }
    ]


def test_restores_empty_and_interrupted_sessions_without_replaying_commands(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    config = get_config_from_spec(builtin_config_dir / "mini.yaml")
    config["workbench"] = {"storage_dir": tmp_path / "runs"}
    config["model"].update(
        model_class="minisweagent.models.test_models.DeterministicToolcallModel",
        model_name="test",
        outputs=[_action("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", "finish")],
    )
    original = Session(root, config)
    assert Session.restore(original.directory, config).view()["status"] == "ready"

    original._restored_status = "running"
    original.save_metadata()
    original.emit("user", text="Create the first file.")
    uncertain = ToolAction("touch never-replay")
    original.record_action(uncertain, "awaiting_approval")
    original.record_action(uncertain, "approved")
    original.record_action(uncertain, "started")
    original.emit("command_pending", commands=["touch never-replay"], purpose="command")
    with (original.directory / "events.jsonl").open("a") as stream:
        stream.write('{"kind":')

    restored = Session.restore(original.directory, config)
    assert restored.view()["status"] == "interrupted"
    assert restored.view()["pending"] is None
    assert restored.view()["resume"] == {
        "goal": "Create the first file.",
        "action": {"action_id": uncertain.id, "command": uncertain.label, "purpose": "command", "state": "unknown"},
    }
    restored.start("Check the project and finish.")
    approval = _wait_for(restored, "pending")["pending"]
    assert approval["commands"] == ["echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"]
    restored.decide(approval["id"], True)
    assert _wait_for(restored, "status", "ready")["calls"] == 1
    assert not (root / "never-replay").exists()
    assert any("The interrupted user request was: Create the first file." in (m.get("content") or "")
               for m in restored.messages)
    assert [event["kind"] for event in Session.restore(original.directory, config).events].count("finish") == 1


@pytest.mark.parametrize(("replacement", "changed_field"), [(False, "branch"), (True, "directory")])
def test_resume_reports_workspace_drift_before_requesting_a_command(
    tmp_path: Path, replacement: bool, changed_field: str,
) -> None:
    root = tmp_path / "project"
    root.mkdir()
    (root / "policy.txt").write_text("same content\n")
    subprocess.run(["git", "init", "-q", "-b", "initial"], cwd=root, check=True)
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "initial"],
        cwd=root, check=True,
    )
    config = get_config_from_spec(builtin_config_dir / "mini.yaml")
    config["workbench"] = {"storage_dir": tmp_path / "runs"}
    config["model"].update(
        model_class="minisweagent.models.test_models.DeterministicToolcallModel",
        model_name="test", outputs=[_action("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", "finish")],
    )
    original = Session(root, config)
    (original.directory / "verification.json").write_text(json.dumps({
        "status": "passed", "version": original.workspace.version(),
    }))
    original.save_trajectory()
    if replacement:
        root.rename(tmp_path / "old-project")
        root.mkdir()
        (root / "policy.txt").write_text("same content\n")
        subprocess.run(["git", "init", "-q", "-b", "initial"], cwd=root, check=True)
    else:
        subprocess.run(["git", "checkout", "-qb", "other"], cwd=root, check=True)

    restored = Session.restore(original.directory, config)
    restored.start("Review the policy.")
    approval = _wait_for(restored, "pending")["pending"]
    drift, = [e for e in restored.events if e["kind"] == "workspace_drift"]
    assert changed_field in drift["fields"]
    assert next(i for i, e in enumerate(restored.events) if e is drift) < next(
        i for i, e in enumerate(restored.events) if e["kind"] == "command_pending"
    )
    assert any("Workspace drift detected" in (m.get("content") or "") for m in restored.messages)
    assert restored.current_verification()["status"] == "stale"
    restored.decide(approval["id"], True)
    _wait_for(restored, "status", "ready")
    assert Session.restore(original.directory, config).saved_workspace_identity != original.saved_workspace_identity


def test_resume_rebuilds_incompatible_checkpoint_only_from_compatible_trajectory(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    config = get_config_from_spec(builtin_config_dir / "mini.yaml")
    config["workbench"] = {"storage_dir": tmp_path / "runs"}
    config["model"].update(
        model_class="minisweagent.models.test_models.DeterministicToolcallModel",
        model_name="test", outputs=[_action("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", "finish")],
    )
    original = Session(root, config)
    original.emit("user", text="Keep working.")
    original.save_trajectory()
    checkpoint = original.directory / "session.json"
    original_metadata = json.loads(checkpoint.read_text())
    checkpoint.write_text(json.dumps({k: v for k, v in original_metadata.items() if k != "schema_version"}))
    assert Session.restore(original.directory, config).root == root
    checkpoint.write_text(json.dumps(original_metadata | {"schema_version": 999, "workspace": str(tmp_path)}))

    restored = Session.restore(original.directory, config)
    assert restored.root == root and restored.status == "interrupted"
    assert "unsupported schema" in restored.resume_details()["warnings"][0]
    restored.save_metadata()
    restored = Session.restore(original.directory, config)
    assert "unsupported schema" in restored.resume_details()["warnings"][0]
    restored.start("Review the restored work.")
    approval = _wait_for(restored, "pending")["pending"]
    assert any(e["kind"] == "restore_fallback" for e in restored.events)
    restored.decide(approval["id"], True)
    _wait_for(restored, "status", "ready")
    assert json.loads(checkpoint.read_text())["schema_version"] == original_metadata["schema_version"]

    checkpoint.write_text(json.dumps(original_metadata | {"schema_version": 999}))
    (original.directory / "trajectory.json").unlink()
    with pytest.raises(ValueError, match="No compatible trajectory"):
        Session.restore(original.directory, config)


def test_resume_reports_the_side_effect_of_failed_command_without_replaying(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    config = get_config_from_spec(builtin_config_dir / "mini.yaml")
    config["workbench"] = {"storage_dir": tmp_path / "runs"}
    config["model"].update(
        model_class="minisweagent.models.test_models.DeterministicToolcallModel",
        model_name="test", outputs=[_action("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", "finish")],
    )
    original = Session(root, config)
    original.emit("user", text="Write the effect marker exactly once.")
    action = ToolAction("printf 'once\\n' >> effect.txt; exit 7")
    output = original.loop.execute_action({"command": action.label}, action)
    observed = original.record_output(action, output)
    assert observed["returncode"] == 7 and "added 'effect.txt'" in observed["output"]
    assert observed["extra"]["partial_success"]["files"] == [{"path": "effect.txt", "status": "added"}]
    later = ToolAction("exit 9")
    assert "partial_success" not in original.loop.execute_action({"command": later.label}, later).get("extra", {})
    original._restored_status = "running"
    original.save_metadata()
    restored = Session.restore(original.directory, config)
    assert "exit code 7" in restored.resume_details()["warnings"][0]
    restored.start("Check the saved marker.")
    approval = _wait_for(restored, "pending")["pending"]
    assert any("added 'effect.txt'" in (m.get("content") or "") for m in restored.messages)
    restored.decide(approval["id"], True)
    _wait_for(restored, "status", "ready")
    assert (root / "effect.txt").read_text() == "once\n"


def test_preflight_and_verification_use_direct_exit_codes(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    (root / "check.py").write_text("raise SystemExit(4)\n")
    config = get_config_from_spec(builtin_config_dir / "mini.yaml")
    config["workbench"] = {
        "storage_dir": tmp_path / "runs",
        "checks": {"preflight": ["missing-workbench-dependency"], "verify": ["python3", "check.py"]},
    }
    submit = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
    config["model"].update(
        model_class="minisweagent.models.test_models.DeterministicToolcallModel",
        model_name="test",
        outputs=[
            _action(submit, "submit-fails"),
            _action("printf 'print(123)\\n' > check.py", "repair"),
            _action(submit, "submit-passes"),
        ],
    )
    session = Session(root, config)
    assert session.workspace.env.execute({"command": "python3 check.py | tail -n 1"})["returncode"] == 0
    session.start("Verify the workspace.")
    approval = _wait_for(session, "pending")["pending"]
    assert approval["purpose"] == "preflight"
    session.decide(approval["id"], True)
    view = _wait_for(session, "status", "ready")
    assert view["calls"] == 0
    assert view["events"][-1]["reason"] == "PreflightFailed"

    session.workspace.checks.preflight = []
    session.start("Repair the verifier and submit.")
    for purpose in ("preflight", "command", "verification", "command", "command", "verification"):
        approval = _wait_for(session, "pending")["pending"]
        assert approval["purpose"] == purpose
        session.decide(approval["id"], True)
    view = _wait_for(session, "status", "ready")
    assert view["events"][-1]["reason"] == "Submitted"
    assert [(event["status"], event["returncode"]) for event in view["events"] if event["kind"] == "verification"] == [
        ("failed", 4), ("passed", 0),
    ]
    assert session.current_verification()["status"] == "passed"
    (root / "check.py").write_text("raise SystemExit(5)\n")
    assert session.current_verification()["status"] == "stale"


def test_structured_patch_checks_source_version_and_workspace(tmp_path: Path) -> None:

    root = tmp_path / "project"
    root.mkdir()
    (root / "config.py").write_text("DEFAULT = 20\n")
    workspace = Workspace(root, WorkbenchConfig(storage_dir=tmp_path / "runs"), {}, {})
    source = workspace.read_file("config.py")
    assert source["output"] == "DEFAULT = 20"
    workspace.apply_patch("config.py", "50", "20", source["extra"]["sha256"])
    with pytest.raises(ValueError, match="source changed"):
        workspace.apply_patch("config.py", "30", "50", source["extra"]["sha256"])
    with pytest.raises(ValueError, match="relative"):
        workspace.read_file("../config.py")
    assert (root / "config.py").read_text() == "DEFAULT = 50\n"


def test_plain_answer_finishes_workbench_but_truncated_reply_does_not(tmp_path: Path) -> None:
    config = get_config_from_spec(builtin_config_dir / "mini.yaml")
    config["workbench"] = {"storage_dir": tmp_path / "runs"}
    config["model"]["model_name"] = "openai/test"
    root = tmp_path / "project"
    root.mkdir()
    session = Session(root, config)
    text = "The project has an order module."
    message = {"role": "assistant", "content": text}
    stopped = ModelResponse(choices=[{"message": message, "finish_reason": "stop"}])
    assert session.loop.model._parse_actions(stopped) == []
    with pytest.raises(Submitted) as result:
        session.loop.finish_answer(message)
    assert result.value.messages[0]["extra"] == {
        "exit_status": "Submitted", "submission": text, "answered": True,
    }

    for reason, content in (("length", text), ("stop", " ")):
        response = ModelResponse(choices=[{"message": message | {"content": content}, "finish_reason": reason}])
        with pytest.raises(FormatError):
            session.loop.model._parse_actions(response)


def test_assistant_markdown_renders_code_and_does_not_execute_raw_html() -> None:
    text = "## 与对账的连接\n\n调用 `reports.totals_by_customer`。\n\n<script>danger()</script>\n\n[x](javascript:alert(1))"
    event = render_event({"kind": "assistant", "text": text})
    assert "<h2>与对账的连接</h2>" in event["html"]
    assert "<code>reports.totals_by_customer</code>" in event["html"]
    assert "&lt;script&gt;" in event["html"] and "<script>" not in event["html"]
    assert 'href="javascript:' not in event["html"]
    assert event["text"] == text


def test_stopping_pending_turn_does_not_stop_another_session(tmp_path: Path) -> None:
    config = get_config_from_spec(builtin_config_dir / "mini.yaml")
    config["workbench"] = {"storage_dir": tmp_path / "runs"}
    config["model"].update(
        model_class="minisweagent.models.test_models.DeterministicToolcallModel",
        model_name="test",
        outputs=[
            _action("touch marker", "write"),
            _action("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", "finish"),
        ],
    )
    root = tmp_path / "project"
    root.mkdir()
    first, second = Session(root, config), Session(root, config)
    first.commands = second.commands = WorkspaceCommands()
    first.start("First request.")
    second.start("Second request.")
    pending_first = _wait_for(first, "pending")["pending"]
    pending_second = _wait_for(second, "pending")["pending"]

    with pytest.raises(ValueError, match="已结束"):
        first.stop("stale-turn")
    first.stop(first.turn_id)
    assert _wait_for(first, "status", "cancelled")["pending"] is None
    with pytest.raises(ValueError, match="已处理"):
        first.decide(pending_first["id"], True)
    assert not (root / "marker").exists()

    second.decide(pending_second["id"], True)
    second.decide(_wait_for(second, "pending")["pending"]["id"], True)
    assert _wait_for(second, "status", "ready")["events"][-1]["reason"] == "Submitted"


def test_stop_terminates_local_command_and_preserves_partial_output(tmp_path: Path) -> None:
    config = get_config_from_spec(builtin_config_dir / "mini.yaml")
    config["workbench"] = {"storage_dir": tmp_path / "runs"}
    config["model"].update(
        model_class="minisweagent.models.test_models.DeterministicToolcallModel",
        model_name="test",
        outputs=[_action("printf begun; touch started; sleep 20; touch should-not-run", "long")],
    )
    root = tmp_path / "project"
    root.mkdir()
    session = Session(root, config)
    session.start("Run the long command.")
    session.decide(_wait_for(session, "pending")["pending"]["id"], True)
    deadline = time.monotonic() + 5
    while not (root / "started").exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert (root / "started").exists()

    session.stop(session.turn_id)
    final = _wait_for(session, "status", "cancelled")
    tools = [event for event in final["events"] if event["kind"] == "tool"]
    assert len(tools) == 1
    assert tools[0]["returncode"] != 0 and tools[0]["text"] == "begun"
    assert "cancelled" in tools[0]["error"]
    assert not (root / "should-not-run").exists()
    assert final["calls"] == 1 and final["events"][-1]["reason"] == "Cancelled"


def test_stop_cancels_inflight_model_coroutine() -> None:
    cancel, started, closed = Event(), Event(), Event()
    outcome = []

    async def provider() -> None:
        started.set()
        try:
            await asyncio.sleep(20)
        finally:
            closed.set()

    def run() -> None:
        with pytest.raises(TurnCancelled):
            wait_for_model(provider, cancel)
        outcome.append("cancelled")

    worker = Thread(target=run, daemon=True)
    worker.start()
    assert started.wait(3)
    cancel.set()
    worker.join(timeout=3)
    assert not worker.is_alive() and outcome == ["cancelled"]
    assert closed.wait(3)


def test_workspace_commands_queue_overlapping_paths_only(tmp_path: Path) -> None:
    commands = WorkspaceCommands()
    cancel = Event()
    root = tmp_path / "project"
    nested_waiting, nested_cancelled, other_ran = Event(), Event(), Event()

    def nested() -> None:
        nested_waiting.set()
        with pytest.raises(TurnCancelled):
            with commands.acquire(root / "src", cancel):
                pytest.fail("An overlapping command ran before the active command released its lock.")
        nested_cancelled.set()

    def unrelated() -> None:
        with commands.acquire(tmp_path / "other-project", Event()):
            other_ran.set()

    with commands.acquire(root, Event()):
        Thread(target=nested, daemon=True).start()
        assert nested_waiting.wait(3)
        Thread(target=unrelated, daemon=True).start()
        assert other_ran.wait(3)
        cancel.set()
        assert nested_cancelled.wait(3)


def test_applies_startup_context_to_restored_session_and_reconsiders_history(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    config = get_config_from_spec(builtin_config_dir / "mini.yaml")
    config["model"]["model_name"] = "openai/test"
    config["workbench"] = {"storage_dir": tmp_path / "runs"}
    low = {
        "context_window": 16_384, "output_reserve": 4096, "soft_threshold": 0.15, "hard_threshold": 0.25,
        "summary_threshold": 0.35, "recent_groups": 1,
    }
    session = Session(root, config | {"workbench": config["workbench"] | {"context": low}})
    history = [
        {"role": "system", "content": "Work in the project."},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "old"}]},
        {"role": "tool", "tool_call_id": "old", "content": "a" * 7_800, "extra": {"evidence_id": "E000001"}},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "new"}]},
        {"role": "tool", "tool_call_id": "new", "content": "b" * 11_000},
    ]
    session.append_messages(*history)
    session.save_trajectory()
    session.loop.model.context.prepare(history, [], list)
    assert session.loop.model.context.removed == {1, 2}

    restored = Session.restore(session.directory, config)
    settings = restored.view()["context_settings"]
    assert settings["effective"]["soft_threshold"] == 0.15
    assert settings["startup"]["soft_threshold"] == 0.50
    assert settings["differs_from_startup"]
    restored.apply_startup_context()
    assert not restored.view()["context_settings"]["differs_from_startup"]

    reopened = Session.restore(session.directory, config)
    reopened._initialize()
    budget = reopened.loop.model.context
    assert budget.requests == 1
    assert budget.removed == set()
    assert budget.prepare(history, [], list) == history
    assert budget.removed == set() and budget.requests == 2
    assert reopened.view()["context_settings"]["effective"]["summary_threshold"] == 0.85
    assert budget.input_limit == 14_336


def test_resumed_model_validates_archived_read_file_evidence(tmp_path: Path) -> None:
    config = get_config_from_spec(builtin_config_dir / "mini.yaml")
    config["model"]["model_name"] = "openai/test"
    config["workbench"] = {"storage_dir": tmp_path / "runs"}
    root = tmp_path / "project"
    root.mkdir()
    path = root / "config.py"
    path.write_text("PAGE_SIZE = 20\n")
    session = Session(root, config)
    action = ToolAction("read_file config.py")
    output = session.loop.execute_action(
        {"tool": "read_file", "arguments": {"path": "config.py"}}, action,
    )
    archived = session.record_output(action, output)
    evidence = archived["extra"]["evidence_id"]
    session.append_messages(
        {"role": "user", "content": "Check old configuration.", "extra": {"completion": {}, "context_category": "task"}},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "read"}]},
        {"role": "tool", "tool_call_id": "read", "content": archived["output"], "extra": archived["extra"]},
    )
    session.save_trajectory()
    path.write_text("PAGE_SIZE = 50\n")
    restored = Session.restore(session.directory, config)
    restored._initialize()
    request = restored.loop.model._prepare_messages_for_api(list(restored.messages))
    observation, = [message for message in request if message.get("tool_call_id") == "read"]
    assert "Use read_file for the current content" in observation["content"]
    assert request[-3]["content"] == "Check old configuration."
    assert request[-1] == observation
    assert restored.events[-1]["source_checks"][0]["status"] == "changed"
    historical = restored.loop.execute_action(
        {"tool": "recall_output", "arguments": {"id": evidence}}, ToolAction("recall_output"),
    )["output"]
    assert "Historical snapshot" in historical and "Use read_file" in historical
    assert "PAGE_SIZE = 20" not in historical
    assert restored.evidence.recall(evidence)["output"] == "PAGE_SIZE = 20"


def test_tool_output_budget_keeps_archives_and_pages_source_reads(tmp_path: Path) -> None:
    config = get_config_from_spec(builtin_config_dir / "mini.yaml")
    config["model"]["model_name"] = "openai/test"
    config["workbench"] = {"storage_dir": tmp_path / "runs", "context": {"tool_output_tokens": 256}}
    root = tmp_path / "project"
    root.mkdir()
    lines = [f"LINE_{i} = " + repr("x" * 60) for i in range(1, 41)]
    (root / "config.py").write_text("\n".join(lines))
    session = Session(root, config)

    def read(start: int, end: int) -> dict:
        action = ToolAction("read_file config.py", tool="read_file")
        output = session.loop.execute_action({
            "tool": "read_file", "arguments": {"path": "config.py", "start_line": start, "end_line": end},
        }, action)
        return session.record_output(action, output)

    raw = ("setup\n" * 200) + "ERROR: this test failed\n" + ("cleanup\n" * 200)
    log = session.record_output(ToolAction("pytest"), {"output": raw, "returncode": 1})
    assert log["returncode"] == 1 and log["extra"]["output_limited"]
    assert "ERROR: this test failed" in log["output"] and "cleanup" in log["output"]
    assert ContextBudget.rough(log["output"]) <= 256
    evidence = log["extra"]["evidence_id"]
    assert session.evidence.recall(evidence, 201, 201)["output"] == "ERROR: this test failed"

    session.last_goal = "Recover the legacy CSV header contract."
    matching = session.record_output(ToolAction("diagnostics"), {
        "output": "setup\n" * 300 + "Legacy CSV header is order_ref.\n" + "cleanup\n" * 300,
        "returncode": 0,
    })
    assert "Archived line 301: Legacy CSV header is order_ref." in matching["output"]
    assert ContextBudget.rough(matching["output"]) <= 256
    assert session.evidence.recall(matching["extra"]["evidence_id"], 301, 301)["output"] == (
        "Legacy CSV header is order_ref."
    )
    recall_action = ToolAction("recall_output", tool="recall_output")
    recall = session.record_output(recall_action, session.loop.execute_action({
        "tool": "recall_output", "arguments": {"id": evidence, "start_line": 195},
    }, recall_action))
    assert recall["extra"]["output_limited"] and recall["output"].startswith(
        f"Recalled evidence {evidence}, starting at archived line 195."
    )
    archived_line = int(re.search(r"Next archived line: (\d+)", recall["output"])[1])
    assert recall["extra"]["recall_excerpt"].splitlines() == raw.splitlines()[194:archived_line - 1]

    page = read(1, 40)
    assert page["extra"]["output_limited"] and "SHA-256:" in page["output"]
    next_line = int(re.search(r"Next file line: (\d+)", page["output"])[1])
    assert page["output"].splitlines()[3:] == lines[:next_line - 1]
    assert lines[next_line - 1] in read(next_line, next_line)["output"].splitlines()
    assert session.evidence.recall(page["extra"]["evidence_id"], 40, 40)["output"] == lines[-1]

    session.config.context.limit_tool_output = False
    unbounded = session.record_output(ToolAction("pytest"), {"output": raw, "returncode": 1})
    assert unbounded["output"].endswith(raw) and "output_limited" not in unbounded["extra"]


def test_compact_startup_keeps_project_rules_task_and_custom_workflow(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    (root / "AGENTS.md").write_text("Keep the public interface.")
    task = "Fix the export. Keep all rows."
    config = get_config_from_spec(builtin_config_dir / "mini.yaml")
    config["model"]["model_name"] = "openai/test"

    def startup(config: dict, *, compact: bool) -> list[dict]:
        session = Session(root, config | {"workbench": {
            "storage_dir": tmp_path / "runs", "context": {"compact_prompt": compact},
        }})
        agent = session.loop
        agent.start_task(task)
        assert [m["role"] for m in session.messages] == ["system", "user"]
        return agent.model.prepare_request(session.messages)

    lean, full = startup(config, compact=True), startup(config, compact=False)
    assert ContextBudget.message_tokens(lean[0]) < ContextBudget.message_tokens(full[0]) / 2
    assert "verify with targeted tests" in lean[0]["content"]
    assert lean[1]["content"] == "Project instructions (AGENTS.md):\nKeep the public interface."
    assert len(lean) == 3 and lean[2]["content"] == task
    custom = startup(config | {"agent": config["agent"] | {"instance_template": "Run the local CSV checker."}}, compact=True)
    assert "Run the local CSV checker." in custom[0]["content"]


def test_search_evidence_after_reopening_session(tmp_path: Path) -> None:
    config = get_config_from_spec(builtin_config_dir / "mini.yaml")
    config["model"]["model_name"] = "openai/test"
    config["workbench"] = {"storage_dir": tmp_path / "runs"}
    root = tmp_path / "project"
    root.mkdir()
    path = root / "config.py"
    path.write_text("PAGE_SIZE = 20\n")
    session = Session(root, config)
    output = session.workspace.read_file("config.py")
    source_id = session.evidence.save("read_file config.py", output)
    source_copy = session.evidence.save("recall_output", session.evidence.recall(source_id))
    shell_id = session.evidence.save("python diagnostics.py", {
        "output": "setup\nlegacy page size is configured in config.py\ncleanup", "returncode": 0,
    })
    config_log = session.evidence.save("retry diagnostics", {
        "output": "setup\nRetry policy:\nWait seven seconds before retrying.\ncleanup", "returncode": 0,
    })
    session.evidence.save("recall_output", session.evidence.recall(shell_id))
    other_session = Session(root, config)
    other_session.evidence.save("private log", {"output": "unrelated archive marker"})
    restored = Session.restore(session.directory, config)
    restored._initialize()
    agent = restored.loop

    def tool_response(name: str, **arguments) -> dict:
        tool_calls = [{
            "id": name, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)},
        }]
        message = {"role": "assistant", "tool_calls": tool_calls, "content": None}
        response = ModelResponse(choices=[{"message": message, "finish_reason": "tool_calls"}])
        return message | {"extra": {"actions": agent.model._parse_actions(response)}}

    message = tool_response("search_evidence", query="config.py PAGE_SIZE", limit=1)
    agent.add_messages(message)
    result, = agent.execute_actions(message)
    assert f"{source_id} · read_file config.py · archived line 1 · source current · PAGE_SIZE = 20" in (
        result["extra"]["raw_output"]
    )
    assert restored.pending is None
    path.write_text("PAGE_SIZE = 50\n")
    request = agent.model._prepare_messages_for_api(list(restored.messages))
    assert "Archived source needs recheck" in request[-1]["content"]
    assert "PAGE_SIZE = 20" not in request[-1]["content"]
    found, = agent.execute_actions(tool_response("search_evidence", query="retry policy", limit=1))
    assert f"{config_log} · archived line 3 · Wait seven seconds before retrying." in found["extra"]["raw_output"]
    assert [entry["line"] for entry in found["extra"]["evidence_excerpts"]] == [2, 3]
    changed, = agent.execute_actions(tool_response("search_evidence", query="config.py"))
    raw_output = changed["extra"]["raw_output"]
    assert f"{source_id} · read_file config.py · archived line 1 · source changed" in raw_output
    assert f"{shell_id} · python diagnostics.py · archived line 2 · historical output" in raw_output
    assert "PAGE_SIZE = 20" not in raw_output
    assert raw_output.count("\n") == 2  # Evidence ID header and two original hits.
    stale_copy = agent.execute_action(
        {"tool": "recall_output", "arguments": {"id": source_copy}}, ToolAction("recall_output"),
    )
    assert "Use read_file" in stale_copy["output"] and "PAGE_SIZE = 20" not in stale_copy["output"]
    recall_call = tool_response("recall_output", id=shell_id, start_line=2, end_line=2)
    recalled, = agent.execute_actions(recall_call)
    assert json.loads(recalled["content"])["output"] == (
        f"Recalled evidence {shell_id}. Archived lines 2-2 of 3. Next archived line: 3.\n"
        "legacy page size is configured in config.py"
    )
    copy_id = recalled["extra"]["evidence_id"]
    assert copy_id != shell_id
    assert restored.events[-1]["recalled"] == shell_id
    assert restored.evidence.recall(copy_id)["output"] == "legacy page size is configured in config.py"
    assert copy_id not in agent.model.context.preview(recalled)["content"]
    legacy = recalled | {
        "content": json.dumps({"output": f"Evidence {copy_id}\nlegacy page size is configured in config.py"}),
        "extra": {key: value for key, value in recalled["extra"].items() if key != "archive_lines"},
    }
    visible = agent.model._prepare_messages_for_api([recall_call, legacy])[-1]["content"]
    assert copy_id not in visible and f"Recalled evidence {shell_id}. Starting at archived line 2." in visible
    assert not restored.evidence.search("unrelated archive marker")
    missing, = agent.execute_actions(tool_response("search_evidence", query="unrelated archive marker"))
    assert "No matching evidence in this session." in missing["extra"]["raw_output"]

    report = CliRunner().invoke(report_app, [str(restored.directory)])
    assert report.exit_code == 0
    assert {key: json.loads(report.stdout)[key] for key in ("search_calls", "search_hits", "recall_calls")} == {
        "search_calls": 4, "search_hits": 4, "recall_calls": 2,
    }

    restored.config.context.search_evidence = False
    assert "recall_output" in {tool["function"]["name"] for tool in agent.model.tools}
    with pytest.raises(FormatError) as error:
        tool_response("search_evidence", query="config.py")
    assert "Unknown tool 'search_evidence'" in error.value.messages[0]["content"]
