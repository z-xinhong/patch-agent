import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from minisweagent.models.test_models import make_toolcall_output
from minisweagent.run.utilities.workbench import WorkbenchServer
from minisweagent.run.utilities.workbench_report import collect_report, export_trace
from minisweagent.run.utilities.workbench_session import Session, get_workbench_config


def _config(tmp_path: Path, workers: int = 1) -> dict:
    config = get_workbench_config([])
    config["workbench"] = {"storage_dir": tmp_path / "sessions", "max_workers": workers}
    config["model"].update(
        model_class="minisweagent.models.test_models.DeterministicToolcallModel", model_name="test",
        outputs=[
            make_toolcall_output(None, [], [{"command": command, "tool_call_id": str(i)}])
            for i, command in enumerate([
                "echo one > marker", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
                "cat marker > second", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
            ])
        ],
    )
    return config


def _approval(session: Session) -> str:
    with session.condition:
        assert session.condition.wait_for(
            lambda: not session.running or (session.pending and session.decision is None), timeout=10,
        )
        assert session.pending, session.events[-1]
        return session.pending["id"]


def test_fifo_cancel_restore_and_shutdown(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    config = _config(tmp_path)
    with WorkbenchServer(0, root, config) as server:
        first, second, cancelled, last = [Session(root, config) for _ in range(4)]
        for session in (first, second, cancelled, last):
            server.register(session)
            server.start_turn(session, "Write a file")
        _approval(first)
        assert last.view()["scheduler"] == {"max_workers": 1, "running": 1, "queued": 3, "position": 3}
        assert second.status == "queued" and second.worker is None
        assert Session.restore(second.directory, config).status == "interrupted"
        with pytest.raises(ValueError, match="运行"):
            server.start_turn(second, "duplicate")
        with pytest.raises(ValueError, match="停止"):
            server.delete_session(second)
        cancelled.stop(cancelled.turn_id)
        assert cancelled.status == "cancelled" and cancelled.view()["calls"] == 0
        assert cancelled.view()["timing"]["execution_seconds"] == 0
        assert last.view()["scheduler"]["position"] == 2
        first.stop(first.turn_id)
        _approval(second)
        assert first.status == "cancelled" and second.status == "running"
        assert last.view()["scheduler"]["position"] == 1
        assert second.view()["timing"]["queued_seconds"] > 0
    assert second.status == last.status == "cancelled"
    assert last.worker is None and not (root / "marker").exists()
    assert server.scheduler.stats()["running"] == server.scheduler.stats()["queued"] == 0


def test_parallel_slots_and_saved_timing(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    config = _config(tmp_path, 2)
    with WorkbenchServer(0, root, config) as server:
        first, second, last = [Session(root, config) for _ in range(3)]
        for session in (first, second, last):
            server.register(session)
            server.start_turn(session, "Write a file")
        _approval(first)
        second.decide(_approval(second), True)
        second.decide(_approval(second), True)
        _approval(last)
        assert second.status == "ready" and first.pending
        assert second.view()["task_status"] == "completed"
        assert last.view()["scheduler"]["running"] == 2
        assert (root / "marker").read_text() == "one\n"
        assert Session.restore(second.directory, config).view()["timing"] == second.view()["timing"]
        assert second.view()["timing"]["execution_seconds"] > 0


def test_docker_slot_releases_container_and_reuses_workspace(tmp_path: Path, container_executable: str) -> None:
    config = _config(tmp_path)
    config["workbench"].update(backend="docker", docker_image="python:3.12-slim")
    root = tmp_path / "project"
    root.mkdir()
    with WorkbenchServer(0, root, config) as server:
        session = Session(root, config)
        session.workspace.env.config.executable = container_executable
        server.register(session)
        for index in range(2):
            server.start_turn(session, "Edit the sandbox")
            session.decide(_approval(session), True)
            approval = _approval(session)
            container = session.workspace.env.container_id
            assert container
            if index:
                session.stop(session.turn_id)
            else:
                session.decide(approval, True)
            session.worker.join(timeout=10)
            assert session.status == ("cancelled" if index else "ready")
            assert session.workspace.env.container_id is None
            assert subprocess.run([container_executable, "inspect", container], capture_output=True).returncode != 0
            assert not (root / "marker").exists()
        assert (session.workspace_root / "second").read_text() == "one\n"


def test_failed_preflight_frees_slot_without_running_model(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    config = _config(tmp_path)
    with WorkbenchServer(0, root, config) as server:
        first, second = Session(root, config), Session(root, config)
        first.workspace.checks.preflight = ["false"]
        for session in (first, second):
            server.register(session)
            server.start_turn(session, "Run")
        assert second.status == "queued"
        first.decide(_approval(first), True)
        _approval(second)
        assert first.view()["task_status"] == "failed" and first.status == "ready"
        assert first.view()["calls"] == 0
        assert first.events[-1]["reason"] == "PreflightFailed"
        assert first.events[-1]["timing"]["execution_seconds"] > 0


def test_resource_budget_priority_timeout_and_rejection(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    config = _config(tmp_path, 3)
    config["workbench"]["runtime"] = {"cpu_budget": 2, "memory_budget_mb": 2048, "queue_timeout_seconds": 1}
    with WorkbenchServer(0, root, config) as server:
        first, low, high, oversized = [Session(root, config) for _ in range(4)]
        for session in (first, low, high, oversized):
            server.register(session)
        oversized.config.resources.memory_mb = 4096
        with pytest.raises(ValueError, match="预算"):
            server.start_turn(oversized, "too large")
        assert oversized.status == "ready"
        server.start_turn(first, "first")
        _approval(first)
        server.start_turn(low, "low", -2)
        server.start_turn(high, "high", 2)
        assert high.view()["scheduler"]["position"] == 1
        assert low.worker is None and server.scheduler.metrics()["reserved_cpu"] == 2
        first.stop(first.turn_id)
        _approval(high)
        with low.condition:
            assert low.condition.wait_for(lambda: not low.running, timeout=3)
        assert low.events[-1]["reason"] == "QueueTimeout" and not low.calls
        assert high.pending and high.worker.is_alive()


def test_real_pool_hit_and_container_rebuild(tmp_path: Path, container_executable: str) -> None:
    root = tmp_path / "project"
    root.mkdir()
    config = _config(tmp_path)
    config["workbench"].update(backend="docker", docker_image="python:3.12-slim", runtime={"pool_size": 1})
    with WorkbenchServer(0, root, config) as server:
        session = Session(root, config)
        env = session.workspace.env
        env.config.executable = container_executable
        server.register(session)
        server.scheduler.wait_for_pool()
        assert server.scheduler.metrics()["warm"] == 1 and env.healthy()
        original = env.container_id
        server.start_turn(session, "Write")
        session.decide(_approval(session), True)
        pending = _approval(session)
        assert session.current_task.warm and original == env.container_id
        subprocess.run([container_executable, "rm", "-f", original], check=True, capture_output=True)
        session.decide(pending, True)
        session.worker.join(timeout=15)
        assert session.view()["task_status"] == "completed" and env.container_id is None
        assert env.metrics["restarts"] == 1 and env.metrics["starts"] == 2
        assert not (session.sandbox.directory / "lease.json").exists()
        points = session.checkpoints.listing()
        assert [row["kind"] for row in points] == ["before", "action", "after"]
        session.review("restore", session.changes_payload()["revision"], point=points[0]["id"])
        assert not (session.workspace_root / "marker").exists()


def test_container_lost_during_write_stops_turn(tmp_path: Path, container_executable: str) -> None:
    root = tmp_path / "project"
    root.mkdir()
    config = _config(tmp_path)
    config["workbench"].update(backend="docker", docker_image="python:3.12-slim", tools={"approval": "auto"})
    config["model"]["outputs"] = [
        make_toolcall_output(None, [], [{"command": "echo once >> marker; sleep 30", "tool_call_id": "write"}]),
    ]
    with WorkbenchServer(0, root, config) as server:
        session = Session(root, config)
        env = session.workspace.env
        env.config.executable = container_executable
        server.register(session)
        server.start_turn(session, "Write")
        marker = session.workspace_root / "marker"
        deadline = time.monotonic() + 15
        while not marker.exists() and session.running and time.monotonic() < deadline:
            time.sleep(0.05)
        assert marker.exists() and env.container_id
        subprocess.run([container_executable, "rm", "-f", env.container_id], check=True, capture_output=True)
        session.worker.join(timeout=15)
        assert session.view()["task_status"] == "interrupted"
        assert session.resume_details()["action"]["state"] == "unknown"
        assert marker.read_text() == "once\n" and not (root / "marker").exists()
        assert session.calls == 1 and env.metrics["restarts"] == 0


def test_crash_resume_requires_unambiguous_action_state(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    config = _config(tmp_path)
    config["workbench"].update(backend="docker", docker_image="python:3.12-slim", runtime={"auto_resume": True})
    safe, unknown = Session(root, config), Session(root, config)
    large = Session(root, config)
    large.config.resources.cpus = 4
    for session in (safe, unknown, large):
        session._restored_status = "running"
        session.emit("user", text="continue my work")
    unknown.emit("action_state", action_id="a", state="started", purpose="command", command="touch marker")
    config["workbench"]["runtime"]["cpu_budget"] = 2
    with WorkbenchServer(0, root, config) as server:
        resumed = server.sessions[safe.id]
        _approval(resumed)
        assert resumed.resume_count == 1
        interrupted = server.sessions[unknown.id]
        assert interrupted.status == "interrupted" and interrupted.worker is None
        assert interrupted.resume_details()["action"]["state"] == "unknown"
        assert server.sessions[large.id].status == "interrupted" and server.sessions[large.id].worker is None


def test_orphan_lease_is_scoped_and_reaped_after_process_death(tmp_path: Path, container_executable: str) -> None:
    root = tmp_path / "project"
    root.mkdir()
    config = _config(tmp_path)
    config["workbench"].update(backend="docker", docker_image="python:3.12-slim")
    child = """
import json
import os
import sys
from pathlib import Path
from minisweagent.run.utilities.workbench_session import Session
root = Path(sys.argv[1])
session = Session(root, json.loads(sys.argv[2]))
session.workspace.env.config.executable = sys.argv[3]
assert session.workspace.check(["touch", "survivor"])["returncode"] == 0
session.checkpoint("manual")
(root.parent / "child").write_text(session.workspace.env.container_id)
os._exit(23)
"""
    assert subprocess.run([sys.executable, "-c", child, str(root), json.dumps(config, default=str), container_executable],
                          timeout=45).returncode == 23
    container = (tmp_path / "child").read_text()
    try:
        assert subprocess.run([container_executable, "inspect", container], capture_output=True).returncode == 0
        with WorkbenchServer(0, root, config) as server:
            session, = server.sessions.values()
            assert (session.workspace_root / "survivor").is_file()
            assert not (session.sandbox.directory / "lease.json").exists()
            assert subprocess.run([container_executable, "inspect", container], capture_output=True).returncode != 0
    finally:
        subprocess.run([container_executable, "rm", "-f", container], capture_output=True)


def test_pool_expires_idle_sessions(tmp_path: Path, container_executable: str) -> None:
    root = tmp_path / "project"
    root.mkdir()
    config = _config(tmp_path)
    config["workbench"].update(backend="docker", docker_image="python:3.12-slim",
                                runtime={"pool_size": 1, "pool_ttl_seconds": 1.5})
    with WorkbenchServer(0, root, config) as server:
        session = Session(root, config)
        env = session.workspace.env
        env.config.executable = container_executable
        server.register(session)
        server.scheduler.wait_for_pool()
        assert env.container_id
        deadline = time.monotonic() + 10
        while env.container_id and time.monotonic() < deadline:
            time.sleep(0.05)
        assert env.container_id is None and server.scheduler.metrics()["counts"]["evictions"] == 1
        assert server.scheduler.metrics()["reserved_cpu"] == 0


def test_runtime_trace_and_quota_throttling(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    config = _config(tmp_path)
    config["workbench"].update(runtime={"model_rpm": 120}, tools={"approval": "auto"})
    session = Session(root, config)
    session.start("write")
    session.worker.join(timeout=5)
    assert session.current_task.status == "completed"
    assert session.current_task.elapsed >= 0.5
    assert collect_report(session.directory)["runtime"]["turns"] == 1
    export_trace(session.directory, tmp_path / "trace.json")
    events = json.loads((tmp_path / "trace.json").read_text())["traceEvents"]
    assert {item["tid"] for item in events} == {"model", "tools", "tasks", "queue"}
    assert all(item["args"]["turn"] == session.turn_id for item in events)
