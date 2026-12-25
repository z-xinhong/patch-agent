import hashlib
import json
from pathlib import Path
from threading import Thread
from urllib.request import ProxyHandler, Request, build_opener

import pytest
from typer.testing import CliRunner

from minisweagent.run.mini import app
from minisweagent.run.utilities.workbench import WorkbenchServer
from minisweagent.run.utilities.workbench_session import Session, get_workbench_config


@pytest.fixture
def project(tmp_path: Path) -> tuple[Path, dict]:
    root = tmp_path / "project"
    root.mkdir()
    (root / "main.py").write_text("original\n")
    (root / ".env").write_text("private")
    (root / "link").symlink_to(root / "main.py")
    config = get_workbench_config(["model.model_name=openai/test"])
    config["workbench"] = {"storage_dir": str(tmp_path / "sessions"), "backend": "docker", "docker_image": "python:3.11-slim"}
    return root, config


def test_session_review_and_restore(project: tuple[Path, dict]) -> None:
    root, config = project
    first, second = Session(root, config), Session(root, config)
    assert first.project_root == second.project_root == root
    assert first.project_memory.workspace == root
    assert first.workspace_root != second.workspace_root
    assert set(first.workspace_root.iterdir()) == {first.workspace_root / "main.py"}
    args = first.workspace.env.config.run_args
    assert f"{first.workspace_root}:/workspace" in args and "--network=none" in args
    first.workspace.apply_patch("new.py", "new")
    (first.workspace_root / "main.py").write_text("changed\n")
    assert (root / "main.py").read_text() == "original\n"
    assert second.workspace.read_file("main.py")["output"] == "original"
    assert not (root / "new.py").exists()
    restored = Session.restore(first.directory, config)
    assert restored.workspace_root == first.workspace_root
    preview = restored.changes_payload()
    assert "+changed" in preview["files"][0]["diff"]
    assert preview["files"][1]["status"] == "added"
    restored.review("accept", preview["revision"])
    assert (root / "new.py").read_text() == "new"
    assert (root / "main.py").read_text() == "changed\n"
    assert restored.changes_payload()["files"] == []
    (restored.workspace_root / "new.py").unlink()
    restored.review("discard", restored.changes_payload()["revision"])
    assert (restored.workspace_root / "new.py").read_text() == "new"
    (restored.workspace_root / "new.py").unlink()
    restored.review("accept", restored.changes_payload()["revision"])
    assert not (root / "new.py").exists()
    assert (second.workspace_root / "main.py").read_text() == "original\n"


def test_stale_diff_and_project_conflict(project: tuple[Path, dict]) -> None:
    root, config = project
    session = Session(root, config)
    session.workspace.apply_patch("a.py", "new")
    revision = session.changes_payload()["revision"]
    (session.workspace_root / "main.py").unlink()
    with pytest.raises(ValueError, match="刷新"):
        session.review("accept", revision)
    (root / "main.py").write_text("user edit")
    with pytest.raises(ValueError, match="main.py"):
        session.review("accept", session.changes_payload()["revision"])
    assert not (root / "a.py").exists()
    assert (root / "main.py").read_text() == "user edit"
    (session.workspace_root / "main.py").write_text("original\n")
    (root / "a.py").symlink_to(root / "main.py")
    with pytest.raises(ValueError, match="路径冲突"):
        session.review("accept", session.changes_payload()["revision"])
    assert (root / "main.py").read_text() == "user edit"


def test_terminal_reviews_saved_session(project: tuple[Path, dict]) -> None:
    root, config = project
    config["workbench"]["storage_dir"] = str(root.parent / "sessions" / ".terminal")
    session = Session(root, config)
    session.workspace.apply_patch("new.py", "new")
    args = ["-c", f"workbench.storage_dir={root.parent / 'sessions'}", "--resume", session.id, "-w", str(root), "-t"]
    runner = CliRunner()
    assert "+new" in runner.invoke(app, [*args, "/diff"]).output
    assert runner.invoke(app, [*args, "/accept"], input="y\n").exit_code == 0
    assert (root / "new.py").read_text() == "new"
    (session.workspace_root / "new.py").unlink()
    assert runner.invoke(app, [*args, "/discard"], input="y\n").exit_code == 0
    assert (session.workspace_root / "new.py").read_text() == "new"


def test_web_review(project: tuple[Path, dict]) -> None:
    root, config = project
    session = Session(root, config)
    session.workspace.apply_patch("new.py", "new")
    with WorkbenchServer(0, root, config) as server:
        urlopen = build_opener(ProxyHandler({})).open
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        origin = f"http://127.0.0.1:{server.server_port}"
        url = f"{origin}/api/sessions/{session.id}"

        def changes() -> dict:
            with urlopen(f"{url}/changes", timeout=5) as response:
                return json.load(response)

        def review(action: str, **fields: str) -> None:
            request = Request(f"{url}/{action}", json.dumps({"revision": changes()["revision"], **fields}).encode(),
                              {"Content-Type": "application/json", "Origin": origin})
            with urlopen(request, timeout=5) as response:
                assert json.load(response)["ok"]

        try:
            with urlopen(f"{origin}/api/runtime", timeout=5) as response:
                runtime = json.load(response)
            assert runtime["reserved_cpu"] == runtime["warm"] == runtime["running"] == 0
            with urlopen(url, timeout=5) as response:
                assert json.load(response)["runtime"]["limits"] == runtime["limits"]
            review("checkpoint")
            point = changes()["checkpoints"][-1]["id"]
            (session.workspace_root / "new.py").write_text("temporary")
            review("restore", point=point)
            assert (session.workspace_root / "new.py").read_text() == "new"
            (root / "main.py").write_text("upstream")
            review("sync")
            assert (session.workspace_root / "main.py").read_text() == "upstream"
            assert not (root / "new.py").exists()
            for action in ("accept", "discard"):
                assert changes()["count"] == 1
                review(action)
                assert (root / "new.py").read_text() == "new"
                assert (session.workspace_root / "new.py").read_text() == "new"
                if action == "accept":
                    (session.workspace_root / "new.py").unlink()
        finally:
            server.shutdown()
            thread.join()


def test_docker_commands_share_file_tools_workspace(project: tuple[Path, dict], container_executable: str) -> None:
    root, config = project
    session = Session(root, config)
    session.workspace.env.config.executable = container_executable
    try:
        session.workspace.apply_patch("new.py", "before")
        assert session.workspace.check(["cat", "new.py"])["output"] == "before"
        assert session.workspace.check(["sh", "-c", "echo after > new.py"])["returncode"] == 0
        assert session.workspace.read_file("new.py")["output"] == "after"
        assert not (root / "new.py").exists()
        session.review("accept", session.changes_payload()["revision"])
        assert (root / "new.py").read_text() == "after\n"
        assert session.workspace.env.container_id is None
    finally:
        session.cleanup()


def test_review_includes_binary_modes_and_changes_beyond_preview(project: tuple[Path, dict]) -> None:
    root, config = project
    session = Session(root, config)
    (session.workspace_root / "main.py").chmod(0o755)
    for number in range(101):
        (session.workspace_root / f"{number}.bin").write_bytes(b"\0" + bytes([number]))
    preview = session.changes_payload()
    assert preview["limited"] and len(preview["files"]) == preview["count"] == 102
    assert preview["files"][0]["diff"] is None
    session.review("accept", preview["revision"])
    assert (root / "99.bin").read_bytes() == b"\0c"
    assert (root / "main.py").stat().st_mode & 0o777 == 0o755
    assert session.changes_payload()["files"] == []


def test_sandbox_restore_never_falls_back_to_project(project: tuple[Path, dict]) -> None:
    root, config = project
    session = Session(root, config)
    session.save_trajectory()
    (session.directory / "session.json").unlink()
    config["workbench"]["backend"] = "local"
    restored = Session.restore(session.directory, config)
    assert restored.config.backend == "docker" and restored.workspace_root == session.workspace_root
    session.workspace_root.rename(session.directory / "missing")
    assert not restored.workspace_available
    with pytest.raises(ValueError, match="工作区目录不可用"):
        restored.start("read files")
    assert (root / "main.py").read_text() == "original\n"


def test_three_way_accept_sync_and_conflict_choices(project: tuple[Path, dict]) -> None:
    root, config = project
    path = root / "main.py"
    path.write_text("old\nanchor\nUSD\n")
    session = Session(root, config)
    local = session.workspace_root / "main.py"
    local.write_text("fixed\nanchor\nUSD\n")
    stale = session.changes_payload()["revision"]
    path.write_text("old\nanchor\nCNY\n")
    (root / "other").write_text("user")
    with pytest.raises(ValueError, match="刷新"):
        session.review("accept", stale)
    session.review("accept", session.changes_payload()["revision"])
    assert path.read_text() == local.read_text() == "fixed\nanchor\nCNY\n"
    assert (session.workspace_root / "other").read_text() == "user"
    assert session.changes_payload()["count"] == 0
    local.write_text("agent\n")
    path.write_text("author\n")
    changes = session.changes_payload()
    assert changes["conflicts"] == ["main.py"]
    with pytest.raises(ValueError, match="冲突"):
        session.review("accept", changes["revision"])
    session.review("sync", changes["revision"], resolutions={"main.py": "workspace"})
    assert path.read_text() == "author\n" and local.read_text() == "agent\n"
    assert "-author" in session.changes_payload()["files"][0]["diff"]
    session.review("discard", session.changes_payload()["revision"])
    assert local.read_text() == "author\n"


def test_checkpoint_restore_retention_integrity_and_missing_workspace(project: tuple[Path, dict]) -> None:
    root, config = project
    config["workbench"]["runtime"] = {"checkpoint_limit": 3}
    session = Session(root, config)
    binary = session.workspace_root / "asset.bin"
    binary.write_bytes(b"\0first")
    binary.chmod(0o755)
    session.review("checkpoint", session.changes_payload()["revision"])
    point = session.checkpoints.listing()[0]["id"]
    binary.write_bytes(b"\0second")
    (session.workspace_root / "main.py").unlink()
    session.review("restore", session.changes_payload()["revision"], point=point)
    assert binary.read_bytes() == b"\0first" and binary.stat().st_mode & 0o111
    assert (session.workspace_root / "main.py").read_text() == "original\n"
    assert not (root / "asset.bin").exists()
    session.workspace_root.rename(session.directory / "lost")
    restored = Session.restore(session.directory, config)
    assert restored.workspace_available and binary.read_bytes() == b"\0first"
    for n in range(4):
        binary.write_text(str(n))
        restored.checkpoint("manual")
    assert len(restored.checkpoints.listing()) == 3
    with pytest.raises(ValueError, match="过期"):
        restored.checkpoints.restore(point)
    latest = restored.checkpoints.listing()[-1]["id"]
    for blob in restored.checkpoints.blobs.iterdir():
        blob.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="校验失败"):
        restored.checkpoints.restore(latest)
    assert binary.read_text() == "3"


def test_interrupted_review_restores_prior_files(project: tuple[Path, dict]) -> None:
    root, config = project
    session = Session(root, config)
    sandbox = session.sandbox
    backup = sandbox.directory / "backup-recovery" / "project"
    backup.mkdir(parents=True)
    source = root / "main.py"
    source.rename(backup / "main.py")
    source.write_text("interrupted change")
    sandbox.journal.write_text(json.dumps({
        "backup": "backup-recovery",
        "updates": [["project", "main.py", [hashlib.sha256(b"original\n").hexdigest(), 0o644],
                     [hashlib.sha256(source.read_bytes()).hexdigest(), source.stat().st_mode & 0o777]]],
    }))
    assert Session.restore(session.directory, config).workspace_available
    assert source.read_text() == "original\n"
    assert not sandbox.journal.exists()


def test_terminal_checkpoint_and_sync(project: tuple[Path, dict]) -> None:
    root, config = project
    config["workbench"]["storage_dir"] = str(root.parent / "sessions" / ".terminal")
    session = Session(root, config)
    runner = CliRunner()
    args = ["-c", f"workbench.storage_dir={root.parent / 'sessions'}", "--resume", session.id, "-t"]
    assert runner.invoke(app, [*args, "/checkpoint"]).exit_code == 0
    point = session.checkpoints.listing()[0]["id"]
    (session.workspace_root / "main.py").write_text("new")
    assert runner.invoke(app, [*args, f"/restore {point[:8]}"], input="y\n").exit_code == 0
    assert (session.workspace_root / "main.py").read_text() == "original\n"
    (root / "main.py").write_text("upstream")
    assert runner.invoke(app, [*args, "/sync"], input="y\n").exit_code == 0
    assert (session.workspace_root / "main.py").read_text() == "upstream"


def test_sandbox_project_profile_and_tool_policy(project: tuple[Path, dict]) -> None:
    root, config = project
    config["workbench"].update(projects={str(root): {"docker_image": "python:3.12-slim", "resources": {"cpus": 1}}},
                                tools={"approval_by_tool": {"apply_patch": "auto", "bash": "never"}})
    session = Session(root, config)
    assert session.workspace.env.config.image == "python:3.12-slim"
    assert "--cpus=1.0" in session.workspace.env.config.run_args
    assert session.workspace.list_directory()["output"] == "main.py"
    assert session.workspace.search_code("original")["output"] == "main.py:1: original"
    session.loop.execute_actions({"extra": {"actions": [
        {"tool": "apply_patch", "arguments": {"path": "extra.py", "new_text": "added"}, "tool_call_id": "write"},
    ]}})
    assert (session.workspace_root / "extra.py").read_text() == "added"
    assert session.workspace.env.container_id is None
    session.loop.execute_actions({"extra": {"actions": [
        {"command": "touch should_not_run", "tool_call_id": "denied"},
    ]}})
    assert not (session.workspace_root / "should_not_run").exists()
    assert session.events[-1]["state"] == "declined"


def test_sandbox_tools_share_the_approved_execution_context(project: tuple[Path, dict], container_executable: str) -> None:
    root, config = project
    config["workbench"].update(
        checks={"verify": ["python", "-c", "from pathlib import Path; print(Path('extra.py').read_text())"]},
        tools={"approval_by_tool": {"bash": "never", "run_tests": "auto"}},
    )
    session = Session(root, config)
    session.workspace.env.config.executable = container_executable
    session.workspace.apply_patch("extra.py", "sandbox only")
    try:
        session.loop.execute_actions({"extra": {"actions": [
            {"tool": name, "arguments": args, "tool_call_id": name}
            for name, args in [
                ("list_directory", {"path": "."}), ("search_code", {"query": "sandbox only"}),
                ("workspace_diff", {}), ("run_tests", {}),
            ]
        ]}})
        listing, search, diff, tests = [event for event in session.events if event["kind"] == "tool"]
        assert "extra.py" in listing["text"] and "extra.py:1: sandbox only" in search["text"]
        assert "+sandbox only" in diff["text"] and "sandbox only" in tests["text"]
        assert "python -c" in tests["command"] and tests["returncode"] == 0
        assert not (root / "extra.py").exists()
    finally:
        session.workspace.env.release()
