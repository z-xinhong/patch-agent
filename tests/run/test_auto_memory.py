import json
from pathlib import Path

from minisweagent.run.utilities.workbench_session import Session, get_workbench_config
from tests.run.test_terminal_session import ScriptedWorkbenchModel, _tool_call


def run_session(root: Path, user: str, actions: list[dict], memories: list[dict]) -> Session:
    config = get_workbench_config(["model.model_name=openai/test"])
    config["workbench"] = {"storage_dir": root.parent / "state", "tools": {"approval": "auto"}}
    config["model"].update(
        model_class=f"{ScriptedWorkbenchModel.__module__}.ScriptedWorkbenchModel",
        cost_tracking="ignore_errors",
        responses=[
            *actions,
            {"role": "assistant", "content": "Done"},
            {"role": "assistant", "content": json.dumps({"memories": memories})},
        ],
    )
    session = Session(root, config)
    session.start(user)
    session.worker.join(8)
    assert session.status == "ready", session.events[-2:]
    return session


def test_scoped_update_and_undo_across_sessions(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    user = "以后用中文回答。这个项目统一使用 pytest。这次不要提交。"
    pref = dict(kind="preference", scope="global", key="reply.language", quote="以后用中文回答")
    rule = dict(kind="rule", scope="project", key="tests.runner", quote="这个项目统一使用 pytest")
    session = run_session(root, user, [], [pref, rule, rule | {"key": "commit", "quote": "这次不要提交"}])
    assert session.calls == 2 and len(session.memories()) == 2, session.events[-4:]
    assert session.events[-3]["purpose"] == "memory"
    other = tmp_path / "other"
    other.mkdir()
    updated = run_session(other, "以后用英文回答", [], [pref | {"quote": "以后用英文回答"}])
    first = json.loads((updated.directory / "request-0001.json").read_text())
    assert "中文" in first["memory"]["user_memory"] and "pytest" not in first["memory"]["user_memory"]
    assert "英文" in session.loop.get_prefix().user_memory
    (item,) = updated.memories()
    updated.memories("undo", "global", item["id"])
    assert "中文" in session.loop.get_prefix().user_memory
    session.memories("edit", "global", item["id"], "简洁回答")
    assert "简洁回答" in updated.loop.get_prefix().user_memory
    session.memories("disable", "global", item["id"])
    assert not updated.loop.get_prefix().user_memory
    session.memories("enable", "global", item["id"])
    session.memories("delete", "global", item["id"])
    assert not updated.loop.get_prefix().user_memory
    session.memories("undo", "global", item["id"])
    assert "简洁回答" in updated.loop.get_prefix().user_memory
    session.memories("delete", "global", item["id"])
    assert session.memories("purge", "global", item["id"])[0]["scope"] == "project"


def test_evidence_eligibility_version_and_environment(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    path = root / "export.txt"
    path.write_text("Export always preserves order_ref")
    actions = [
        _tool_call("bash", command="test -e export.old"),
        _tool_call("bash", command="test -e export.txt"),
        _tool_call("read_file", path="export.txt"),
    ]
    fact = dict(kind="fact", key="export.header", quote=path.read_text(), evidence=["E000003"])
    experience = dict(
        kind="experience", key="export.check", quote="test -e export.txt", evidence=["E000001", "E000002"]
    )
    session = run_session(root, "Investigate export", actions, [fact, experience, fact | {"evidence": ["E999999"]}])
    assert len(session.memories()) == 2 and session.calls == 5, session.events[-4:]
    reopened = run_session(root, "Review export", [], [])
    assert reopened.calls == 1
    first = json.loads((reopened.directory / "request-0001.json").read_text())
    assert "order_ref" in first["memory"]["project_memory"] and "Succeeded" in first["memory"]["project_memory"]
    path.write_text("Different")
    (root / "pyproject.toml").write_text("[project]")
    assert {item["status"] for item in session.memories()} == {"stale"}
    path.unlink()
    assert {item["status"] for item in session.memories()} == {"invalid", "stale"}


def test_decisions_and_invalid_candidates_do_not_destroy_prior_memory(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    decision = dict(kind="decision", scope="project", key="storage.backend", quote="决定采用 SQLite 管理记忆")
    run_session(root, decision["quote"], [], [decision, decision | {"key": "storage.db"}])
    repeated = run_session(root, decision["quote"], [], [decision])
    assert len(repeated.memories()) == 1
    updated = run_session(
        root, "决定采用 PostgreSQL 管理记忆", [], [decision | {"quote": "决定采用 PostgreSQL 管理记忆"}]
    )
    (row,) = updated.memories()
    assert row["previous_version"] == {"status": "superseded", "fact": decision["quote"]}
    assert "PostgreSQL" in row["fact"]
    failed = run_session(root, "记住我的新偏好", [], [{"kind": "malformed"}])
    assert failed.memories() == [row]
    assert any("记忆提取未完成" in e.get("text", "") for e in failed.events)


def test_direct_rules_write_requires_confirmation_even_in_auto_mode(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    config = get_workbench_config(["model.model_name=openai/test"])
    config["workbench"] = {"storage_dir": tmp_path / "state", "tools": {"approval": "auto"}}
    config["model"].update(
        model_class=f"{ScriptedWorkbenchModel.__module__}.ScriptedWorkbenchModel",
        cost_tracking="ignore_errors",
        responses=[
            _tool_call("apply_patch", path="AGENTS.md", new_text="unapproved"),
            {"role": "assistant", "content": "Done"},
        ],
    )
    session = Session(root, config)
    session.start("Set up rules")
    with session.condition:
        assert session.condition.wait_for(lambda: session.pending, timeout=4)
        assert not (root / "AGENTS.md").exists()
        session.decide(session.pending["id"], False)
    session.worker.join(5)
    assert session.status == "ready" and not (root / "AGENTS.md").exists()
