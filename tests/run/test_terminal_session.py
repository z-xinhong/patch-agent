import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from litellm import ModelResponse
from typer.testing import CliRunner

from minisweagent.run.mini import app
from minisweagent.run.utilities.workbench_context import WorkbenchModel
from minisweagent.run.utilities.workbench_session import Session, ToolAction, get_workbench_config


class ScriptedWorkbenchModel(WorkbenchModel):
    def __init__(self, *, responses: list[dict], **kwargs):
        super().__init__(**kwargs)
        self.responses = iter(responses)

    def _completion(self, messages: list[dict], **params):
        response = next(self.responses)
        calls = response.get("tool_calls")
        return ModelResponse(
            choices=[{"message": response, "finish_reason": "tool_calls" if calls else "stop"}],
            usage={"prompt_tokens": 100, "completion_tokens": 15, "total_tokens": 115},
        )


def _tool_call(name: str, **args) -> dict:
    return {
        "role": "assistant",
        "tool_calls": [{
            "id": name, "type": "function", "function": {"name": name, "arguments": json.dumps(args)},
        }],
    }


def test_terminal_session_resumes_evidence_search_and_verifies_patch(tmp_path: Path) -> None:
    examples = Path(__file__).parents[2] / "examples"
    fixture = examples / "workbench_compat"
    workspace = tmp_path / "workspace"
    shutil.copytree(fixture / "project", workspace)
    orders = workspace / "orders.py"
    initial = orders.read_text()
    config = tmp_path / "session.yaml"
    storage = tmp_path / "sessions"
    runner = CliRunner()

    def configure(responses: list[dict]) -> None:
        config.write_text(json.dumps({
            "workbench": {"storage_dir": str(storage)},
            "model": {
                "model_name": "openai/test", "model_class": f"{__name__}.ScriptedWorkbenchModel",
                "cost_tracking": "ignore_errors", "responses": responses,
            },
        }))

    configure([
        _tool_call("bash", command="python3 diagnostics.py"),
        {"role": "assistant", "content": "Diagnostics recorded."},
    ])
    args = ["-c", str(examples / "patch-agent.yaml"), "-c", str(config), "--exit-immediately"]
    result = runner.invoke(
        app, [*args, "--workspace", str(workspace), "--task", "Run the legacy diagnostics."],
        input="y\ny\n",
    )
    assert result.exit_code == 0, (result.output, result.exception)
    directory, = (storage / ".terminal").iterdir()
    assert f"Session ID: {directory.name}" in result.output
    assert "context evidence" in result.output
    assert "[E000002] python3 diagnostics.py" in result.output
    assert "LEGACY EXPORT CONTRACT" not in result.output

    replacement = """import csv
import io


def export_orders(orders):
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["order_ref"])
    writer.writerows([order.get("id", "--")] for order in orders)
    return output.getvalue()


""" + initial
    configure([
        _tool_call("search_evidence", query="legacy export"),
        _tool_call("recall_output", id="E000002", start_line=161, end_line=161),
        _tool_call("read_file", path="orders.py"),
        _tool_call("apply_patch", path="orders.py", old_text=initial, new_text=replacement,
                   sha256=hashlib.sha256(orders.read_bytes()).hexdigest()),
        {"role": "assistant", "content": "Added the compatible CSV export."},
    ])
    trajectory = tmp_path / "output" / "trajectory.json"
    result = runner.invoke(
        app, [*args, "--resume", directory.name, "--task", "Use the diagnostics to add CSV export.",
              "--output", str(trajectory)],
        input="y\ny\ny\n",
    )
    assert result.exit_code == 0, (result.output, result.exception)
    assert "Evidence search: legacy export (1 hits)" in result.output
    assert "Evidence recalled: E000002" in result.output
    assert "LEGACY EXPORT CONTRACT" in result.output
    assert "Verification: passed" in result.output
    assert result.output.count("Approve these actions?") == 3
    assert "modified orders.py" in result.output
    assert trajectory.read_bytes() == (directory / "trajectory.json").read_bytes()
    assert "Legacy CSV contract passed." in subprocess.check_output(
        [sys.executable, str(fixture / "acceptance.py"), str(workspace)], text=True,
    )


def test_terminal_interruption_recovers_from_short_checkpoint(tmp_path: Path) -> None:
    workspace = tmp_path / "project"
    workspace.mkdir()
    policy = workspace / "policy.txt"
    policy.write_text("OLD_POLICY_BODY\n")
    goal = "Check policy.txt and verify the marker."
    storage = tmp_path / "sessions"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(json.dumps({
        "workbench": {"storage_dir": str(storage)},
        "model": {
            "model_name": "openai/test", "model_class": f"{__name__}.ScriptedWorkbenchModel",
            "cost_tracking": "ignore_errors",
            "responses": [_tool_call("read_file", path="policy.txt"), {"role": "assistant", "content": "Reviewed."}],
        },
    }))
    config = get_workbench_config([str(config_path)])
    config["workbench"]["storage_dir"] = storage / ".terminal"
    original = Session(workspace, config)
    original._restored_status = "running"
    original.emit("user", text=goal)
    read = ToolAction("read_file policy.txt", tool="read_file")
    original.record_output(read, original.loop.execute_action(
        {"tool": "read_file", "arguments": {"path": "policy.txt"}}, read,
    ))
    original.loop.add_messages({"role": "user", "content": "UNRELATED_OLD_HISTORY " * 1000})
    original.save_trajectory()
    trajectory = original.directory / "trajectory.json"
    with trajectory.open("ab") as stream:
        stream.write(b"\ntruncated archive")
    previous_trajectory = trajectory.read_bytes()
    original.record_action(ToolAction("touch marker.txt"), "started")

    checkpoint = json.loads((original.directory / "session.json").read_text())["task_checkpoint"]
    assert checkpoint["goal"] == goal
    assert checkpoint["actions"][-1]["state"] == "started"
    assert checkpoint["sources"][0]["sha256"] == hashlib.sha256(policy.read_bytes()).hexdigest()
    (original.directory / "events.jsonl").rename(tmp_path / "original-events.jsonl")
    policy.write_text("CURRENT_POLICY_BODY\n")

    result = CliRunner().invoke(app, [
        "-c", str(config_path), "--resume", original.id, "--exit-immediately",
    ], input="\n")
    assert result.exit_code == 0, (result.output, result.exception)
    first_request = json.loads((original.directory / "request-0001.json").read_text())
    sent = json.dumps(first_request["messages"])
    assert "Task checkpoint" in sent and goal in sent
    assert first_request["messages"][-1]["role"] == "user"
    assert "unknown: touch marker.txt" in sent
    assert "changed: policy.txt (E000001)" in sent
    assert "UNRELATED_OLD_HISTORY" not in sent and "OLD_POLICY_BODY" not in sent
    assert not (workspace / "marker.txt").exists()
    archived, = (original.directory / "trajectories").glob("*/trajectory.json")
    assert archived.read_bytes() == previous_trajectory


def test_project_memory_is_relevant_versioned_and_separate_from_history(tmp_path: Path) -> None:
    workspace = tmp_path / "project"
    workspace.mkdir()
    (workspace / "AGENTS.md").write_text("Keep the public API.\n")
    contract = workspace / "EXPORT.md"
    contract.write_text("CSV导出表头必须是 order_ref\n")
    (workspace / "orders.py").write_text("DEFAULT_ORDER_LIMIT = 20\n")
    config = tmp_path / "config.yaml"
    storage = tmp_path / "sessions"
    terminal = storage / ".terminal"
    runner = CliRunner()

    def run(
        task: str, responses: list[dict], *, root: Path = workspace, approval: str = "", auto_recall: bool = True,
    ) -> Path:
        existing = set(terminal.glob("*"))
        config.write_text(json.dumps({
            "workbench": {
                "storage_dir": str(storage), "context": {"compact_prompt": False, "auto_recall": auto_recall},
            },
            "model": {
                "model_name": "openai/test", "model_class": f"{__name__}.ScriptedWorkbenchModel",
                "cost_tracking": "ignore_errors", "responses": responses,
            },
        }))
        result = runner.invoke(app, [
            "-c", str(config), "--session", "--workspace", str(root), "--task", task, "--exit-immediately",
        ], input=approval)
        assert result.exit_code == 0, (result.output, result.exception)
        directory, = set(terminal.glob("*")) - existing
        return directory

    answer = {"role": "assistant", "content": "Reviewed."}
    save = [_tool_call("read_file", path="EXPORT.md"),
            _tool_call("remember_project_fact", evidence_id="E000001", line=1), answer]
    run("Record the CSV export contract.", save, approval="n\n")
    denied = run("核对导出表头。", [answer])
    assert "order_ref" not in (denied / "request-0001.json").read_text()
    run("Record the CSV export contract.", save, approval="y\n")

    goal = "核对导出表头。"
    relevant = run(goal, [
        _tool_call("bash", command="printf diagnostic; exit 7"),
        _tool_call("read_file", path="orders.py"),
        answer,
    ], approval="y\n")
    request = json.loads((relevant / "request-0003.json").read_text())
    assert list(dict.fromkeys(request["layers"])) == [
        "instructions", "project_memory", "history",
    ]
    history = [m for layer, m in zip(request["layers"], request["messages"]) if layer == "history"]
    assert history[0] == {"role": "user", "content": goal}
    assert [m["role"] for m in history] == ["user", "assistant", "tool", "assistant", "tool"]
    for layer, message in zip(request["layers"], request["messages"]):
        if "order_ref" in (message.get("content") or ""):
            assert layer == "project_memory"
    assert "order_ref" in json.dumps(request["messages"])
    disabled = run(goal, [_tool_call("read_file", path="orders.py"), answer], auto_recall=False)
    request_without_recall = json.loads((disabled / "request-0002.json").read_text())
    assert "project_memory" not in request_without_recall["layers"]
    assert "DEFAULT_ORDER_LIMIT = 20" in json.dumps(request_without_recall["messages"])
    assert "order_ref" not in json.dumps(request_without_recall["messages"])
    assert not (relevant / "working-memory.json").exists()
    assert not (relevant / "episodic-memory.json").exists()
    assert json.dumps(history).count("DEFAULT_ORDER_LIMIT = 20") == 1
    assert "printf diagnostic" in json.dumps(history)
    unrelated = run("Document billing workflows.", [answer])
    assert "project_memory" not in json.loads((unrelated / "request-0001.json").read_text())["layers"]

    other = tmp_path / "other"
    other.mkdir()
    shutil.copyfile(contract, other / contract.name)
    isolated = run(goal, [answer], root=other)
    assert "order_ref" not in (isolated / "request-0001.json").read_text()
    contract.write_text("CSV导出表头必须是 external_order\n")
    outdated = run(goal, [answer])
    sent = (outdated / "request-0001.json").read_text()
    assert "EXPORT.md:1 needs recheck" in sent
    assert "order_ref" not in sent


def test_tool_boundary_rejects_disallowed_invalid_and_escaping_calls(tmp_path: Path) -> None:
    workspace = tmp_path / "project"
    workspace.mkdir()
    (workspace / "inside.txt").write_text("current contents\n")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside fixture\n")
    (workspace / "link.txt").symlink_to(outside)
    config = tmp_path / "config.yaml"
    storage = tmp_path / "sessions"
    config.write_text(json.dumps({
        "workbench": {"storage_dir": str(storage), "tools": {
            "read_only": True, "allowed_tools": ["bash", "read_file"], "approval": "auto",
        }},
        "model": {
            "model_name": "openai/test", "model_class": f"{__name__}.ScriptedWorkbenchModel",
            "cost_tracking": "ignore_errors", "responses": [
                _tool_call("bash", command="touch blocked"),
                _tool_call("apply_patch", path="blocked", new_text="block"),
                _tool_call("search_evidence", query="help"),
                _tool_call("read_file", path="inside.txt", start_line=True),
                _tool_call("read_file", path="../outside.txt"),
                _tool_call("read_file", path="link.txt"),
                _tool_call("read_file", path="inside.txt"),
                {"role": "assistant", "content": "Finished."},
            ],
        },
    }))
    result = CliRunner().invoke(app, [
        "-c", str(config), "--session", "--workspace", str(workspace),
        "--task", "Inspect the workspace.", "--exit-immediately", "--yolo",
    ])
    assert result.exit_code == 0, (result.output, result.exception)
    directory, = (storage / ".terminal").iterdir()
    events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
    audits = [event["tool_result"] for event in events if event["kind"] == "tool"]
    assert [audit["error_code"] for audit in audits] == [
        "read_only", "read_only", "tool_not_allowed", "invalid_arguments", "invalid_path", "invalid_path", None,
    ]
    assert [audit["executed"] for audit in audits] == [False] * 6 + [True]
    first = json.loads((directory / "request-0001.json").read_text())
    assert [tool["function"]["name"] for tool in first["tools"]] == ["read_file"]
    assert all(event["kind"] != "command_pending" for event in events)
    assert not (workspace / "blocked").exists()
    assert outside.read_text() == "outside fixture\n"
    assert "outside fixture" not in (directory / "trajectory.json").read_text()


def test_tool_boundary_records_changes_timeout_duplicates_and_redacts(tmp_path: Path) -> None:
    workspace = tmp_path / "project"
    workspace.mkdir()
    secret = "fixture-tool-env-private-value"
    inline_secret = "fixture-inline-private-value"
    config = tmp_path / "config.yaml"
    storage = tmp_path / "sessions"
    config.write_text(json.dumps({
        "environment": {"timeout": 1, "env": {"TOOL_TEST_TOKEN": secret, "VISIBLE_FIXTURE": "visible"}},
        "workbench": {"storage_dir": str(storage), "tools": {"approval": "auto"}},
        "model": {
            "model_name": "openai/test", "model_class": f"{__name__}.ScriptedWorkbenchModel",
            "cost_tracking": "ignore_errors", "responses": [
                _tool_call("bash", command="printf 'made\n' > result.txt"),
                _tool_call("read_file", path="result.txt"),
                _tool_call("read_file", path="./result.txt"),
                _tool_call("read_file", path="result.txt"),
                _tool_call("bash", command="printf 'updated\n' > result.txt; exit 7"),
                _tool_call("read_file", path="result.txt"),
                _tool_call("bash", command="sleep 4; touch timeout-write"),
                _tool_call("bash", command="printf '%s %s %s\\n' \"${TOOL_TEST_TOKEN-missing}\" "
                           '"${PYTEST_CURRENT_TEST-missing}" "${VISIBLE_FIXTURE}"'),
                _tool_call("bash", command=f"printf '%s\\n' 'demo_password={inline_secret}'"),
                {"role": "assistant", "content": "Done."},
            ],
        },
    }))
    result = CliRunner().invoke(app, [
        "-c", str(config), "--session", "--workspace", str(workspace),
        "--task", "Create and check the fixture.", "--exit-immediately",
    ])
    assert result.exit_code == 0, (result.output, result.exception)
    directory, = (storage / ".terminal").iterdir()
    events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
    tools = [event for event in events if event["kind"] == "tool"]
    audits = [event["tool_result"] for event in tools]
    assert [audit["status"] for audit in audits] == [
        "ok", "ok", "ok", "rejected", "partial_success", "ok", "timed_out", "ok", "ok",
    ]
    assert audits[3]["error_code"] == "repeated_call" and not audits[3]["executed"]
    assert audits[0]["affected_paths"] == audits[4]["affected_paths"] == ["result.txt"]
    assert tools[4]["partial_success"]["files"] == [{"path": "result.txt", "status": "modified"}]
    assert tools[5]["text"] == "updated" and tools[7]["text"].strip() == "missing missing visible"
    assert tools[8]["text"].strip() == "demo_password=[REDACTED]"
    assert not (workspace / "timeout-write").exists()
    for artifact in directory.rglob("*.json*"):
        text = artifact.read_text()
        assert secret not in text and inline_secret not in text, artifact.name


def test_approval_timeout_records_nonexecution(tmp_path: Path) -> None:
    workspace = tmp_path / "project"
    workspace.mkdir()
    config = get_workbench_config([])
    config["workbench"] = {
        "storage_dir": tmp_path / "sessions",
        "tools": {"approval_timeout_seconds": 0.05},
    }
    config["model"].update(
        model_name="openai/test", model_class=f"{__name__}.ScriptedWorkbenchModel",
        cost_tracking="ignore_errors",
        responses=[_tool_call("bash", command="touch blocked.txt"), {"role": "assistant", "content": "Finished."}],
    )
    session = Session(workspace, config)
    session.start("Wait for an approval.")
    session.worker.join(timeout=5)
    assert not session.worker.is_alive()
    event, = [item for item in session.events if item["kind"] == "tool"]
    assert event["tool_result"]["error_code"] == "approval_timeout"
    assert not event["tool_result"]["executed"] and session.pending is None
    assert not (workspace / "blocked.txt").exists()



def note_tool(workspace):
    def write_note(note: str) -> dict:
        workspace.path("note.txt").write_text(note)
        return {"output": "saved", "returncode": 0, "exception_info": ""}

    return {
        "type": "function", "function": {
            "name": "write_note", "description": "Save a note.",
            "parameters": {"type": "object", "properties": {"note": {"type": "string"}}, "required": ["note"]},
        },
    }, write_note


def test_registered_tool_uses_the_same_schema_and_policy_for_model_and_execution(tmp_path: Path) -> None:
    config = get_workbench_config([])
    config["workbench"] = {
        "storage_dir": tmp_path / "sessions",
        "tools": {
            "allowed_tools": ["write_note"], "approval": "auto", "plugins": [f"{__name__}.note_tool"],
        },
    }
    config["model"].update(
        model_name="openai/test", model_class=f"{__name__}.ScriptedWorkbenchModel",
        cost_tracking="ignore_errors",
        responses=[
            _tool_call("write_note", note=3),
            _tool_call("write_note", note="hello"),
            {"role": "assistant", "content": "Done."},
        ],
    )
    root = tmp_path / "project"
    root.mkdir()
    session = Session(root, config)

    assert [tool["function"]["name"] for tool in session.loop.model.tools] == ["write_note"]
    session.start("Save the note.")
    session.worker.join(timeout=5)
    assert not session.running
    assert (root / "note.txt").read_text() == "hello"
    results = [event["tool_result"] for event in session.events if event["kind"] == "tool"]
    assert [result["executed"] for result in results] == [False, True]
    assert results[0]["error_code"] == "invalid_arguments"


def test_init_previews_rules_without_writes_or_project_scripts(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "README.md").write_text("Run pytest locally.")
    config = tmp_path / "config.yaml"
    storage = tmp_path / "sessions"
    config.write_text(json.dumps({
        "workbench": {
            "storage_dir": str(storage), "tools": {"approval": "auto"},
            "checks": {"preflight": ["touch", "preflight"], "verify": ["touch", "verification"]},
        },
        "model": {
            "model_name": "openai/test", "model_class": f"{__name__}.ScriptedWorkbenchModel",
            "cost_tracking": "ignore_errors", "responses": [
                _tool_call("bash", command="touch AGENTS.md"),
                _tool_call("read_file", path="README.md"),
                {"role": "assistant", "content": "# Project guidelines\nRun pytest locally."},
            ],
        },
    }))
    result = CliRunner().invoke(app, [
        "-c", str(config), "--session", "--workspace", str(root), "--task", "/init", "--exit-immediately", "--yolo",
    ])
    assert result.exit_code == 0, (result.output, result.exception)
    assert "# Project guidelines" in result.output and list(root.iterdir()) == [root / "README.md"]
    directory, = (storage / ".terminal").iterdir()
    request = json.loads((directory / "request-0001.json").read_text())
    assert "Draft an AGENTS.md" in request["messages"][-1]["content"]
    assert {t["function"]["name"] for t in request["tools"]} == {"read_file", "search_evidence", "recall_output"}
