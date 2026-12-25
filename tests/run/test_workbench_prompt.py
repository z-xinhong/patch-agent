import json
import subprocess
from pathlib import Path

import pytest

from minisweagent.run.utilities.workbench_baseline import WorkspaceContext
from minisweagent.run.utilities.workbench_context import ContextBudgetExceeded
from minisweagent.run.utilities.workbench_session import Session, get_workbench_config


def _config(tmp_path: Path) -> dict:
    config = get_workbench_config(["model.model_name=openai/test"])
    config["workbench"] = {
        "storage_dir": tmp_path / "state",
        "user_memory": {"preferences": ["用中文回答"]},
        "projects": {str(tmp_path / "repo"): {"user_memory": {"rules": ["保留导出接口"]}}},
    }
    return config


def test_live_git_baseline_and_rules_refresh_without_polluting_history(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()

    def git(*args: str) -> None:
        subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.org", *args], check=True, cwd=root)

    git("init", "-b", "main")
    readme = root / "README.md"
    readme.write_text("Run the exporter.\npassword=private-value\n" + "a" * 800 + "hidden-tail")
    (root / "pyproject.toml").write_text('[project]\nname = "exporter"')
    (root / "src").mkdir()
    git("add", "README.md", "pyproject.toml")
    git("commit", "-m", "Create exporter")
    git("update-ref", "refs/remotes/origin/main", "HEAD")
    git("symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/main")
    session = Session(root, _config(tmp_path))
    overview = session.view()["workspace_context"]
    assert overview["stack"] == ["Python"] and overview["directories"] == ["src"]
    assert not overview["has_rules"] and not overview["status"] and overview["repo_root"] == str(root)
    assert not (root / "AGENTS.md").exists() and not session.messages and session.calls == 0
    agent = session.loop
    agent.start_task("Inspect the exporter.")
    prefix = agent.get_prefix()
    assert agent.get_prefix() is prefix
    first = agent.model.prepare_request(list(session.messages))
    assert "Run the exporter." in first[1]["content"] and "Create exporter" in first[1]["content"]
    assert "private-value" not in str(first) and "hidden-tail" not in str(first)
    assert "用中文回答" in first[2]["content"] and "保留导出接口" in first[2]["content"]
    git("checkout", "-b", "feature")
    readme.write_text("New documentation")
    rules = root / "AGENTS.md"
    rules.write_text("Keep tests local.")
    second = agent.model.prepare_request(list(session.messages))
    assert "Branch: feature (default: main)" in second[2]["content"]
    assert "M README.md" in second[2]["content"] and "New documentation" in second[2]["content"]
    assert "Run the exporter" not in str(second) and str(second).count("Keep tests local.") == 1
    assert session.events[-1]["categories"]["workspace"] <= session.config.context.workspace_tokens
    rules.write_text("Keep tests offline.")
    assert "Keep tests offline." in agent.model.prepare_request(list(session.messages))[1]["content"]
    rules.unlink()
    assert "Keep tests" not in str(agent.model.prepare_request(list(session.messages)))
    assert [m["role"] for m in session.messages] == ["system", "user"]
    assert "New documentation" not in str(session.messages) and "用中文回答" not in str(session.messages)
    assert "private-value" not in (session.directory / "request-0001.json").read_text()


@pytest.mark.parametrize(("strategy", "tokens"), [("original", 0), ("window", 120), ("evidence", 0)])
def test_restore_replaces_legacy_rules_and_uses_current_scoped_preferences(
    tmp_path: Path, strategy: str, tokens: int,
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    config = _config(tmp_path)
    config["workbench"]["context"] = {"strategy": strategy, "workspace_tokens": tokens}
    session = Session(root, config)
    session.append_messages(
        {"role": "system", "content": "Use tools."},
        {"role": "system", "content": "Retired rule", "extra": {"context_category": "project_rules"}},
        {"role": "user", "content": "Inspect", "extra": {"context_category": "task"}},
    )
    session.save_trajectory()
    (root / "AGENTS.md").write_text("Current rule")
    config["workbench"]["user_memory"] = {"preferences": ["Be concise"]}
    restored = Session.restore(session.directory, config)
    restored._initialize()
    messages = restored.loop.model.prepare_request(list(restored.messages))
    assert "Current rule" in messages[1]["content"] and "Retired rule" not in str(messages)
    assert "Be concise" in messages[-2]["content"] and "保留导出接口" in messages[-2]["content"]
    assert "用中文回答" not in str(messages) and messages[-1]["content"] == "Inspect"
    request = json.loads((session.directory / "request-0001.json").read_text())
    baseline = ["workspace"] if tokens else []
    assert request["layers"] == ["instructions", "instructions", *baseline, "user_memory", "history"]
    assert request["selected"] == [0, 2] and request["categories"]["workspace"] <= tokens

    other = tmp_path / "other"
    other.mkdir()
    other_session = Session(other, config)
    other_session.loop.start_task("只在这次跳过测试")
    other_request = other_session.loop.model.prepare_request(list(other_session.messages))
    assert "Be concise" in str(other_request) and "保留导出接口" not in str(other_request)
    assert "跳过测试" not in other_session.events[-1]["memory"]["user_memory"]


def test_no_git_or_symlink_disclosure_and_sandbox_uses_container_paths(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    private = tmp_path / "private"
    private.write_text("secret outside workspace")
    for name in ("AGENTS.md", "README.md", "package.json"):
        (root / name).symlink_to(private)
    (root / ".env").write_text("token")
    (root / "go.mod").write_text("module local")
    local = WorkspaceContext.capture(root)
    assert not local.repo_root and not local.rules and local.documents == (("go.mod", "module local"),)
    docker = WorkspaceContext.capture(root, sandbox=True)
    assert docker.cwd == "/workspace" and str(root) not in str(docker) and docker.stack == ["Go"]


def test_large_baseline_yields_to_current_task_but_rules_are_protected(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "README.md").write_text("large document " * 100)
    config = _config(tmp_path)
    config["workbench"]["context"] = {"workspace_tokens": 60}
    session = Session(root, config)
    agent = session.loop
    agent.start_task("Inspect the workspace.")
    wire = agent.model.prepare_request(list(session.messages))
    assert wire[-1]["content"] == "Inspect the workspace."
    assert 0 < session.events[-1]["categories"]["workspace"] <= 60
    (root / "AGENTS.md").write_text("Mandatory instructions. " * 800)
    agent.model.context.reconfigure(session.config.context.model_copy(update={"context_window": 7000}))
    with pytest.raises(ContextBudgetExceeded):
        agent.model.prepare_request(list(session.messages))
    request = json.loads((session.directory / "request-0002.json").read_text())
    assert not request["sent"] and request["categories"]["workspace"] == 0
    assert request["messages"][1]["content"].count("Mandatory instructions.") == 800


@pytest.mark.parametrize(("strategy", "limit"), [("evidence", 90), ("window", 120)])
def test_sections_filter_prefix_and_recall_before_current_exchange(tmp_path: Path, strategy: str, limit: int) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "AGENTS.md").write_text(
        "# Security\nNever publish secrets.\n# CSS\n" + "color notes " * 200 + "\n# Redis\nUse a connection pool."
    )
    (root / "config.py").write_text("REDIS_TIMEOUT = 42\n")
    config = _config(tmp_path)
    config["workbench"]["context"] = {"strategy": strategy, "repository_tokens": limit, "user_memory_tokens": 100}
    config["workbench"]["user_memory"]["preferences"] += ["Prefer CSS grid", "Prefer Redis pipelines"]
    session = Session(root, config)
    agent = session.loop
    source = session.workspace.read_file("config.py")
    session.project_memory.remember(source["extra"], line=1, fact="REDIS_TIMEOUT = 42")
    agent.start_task("Earlier question")
    session.append_messages({"role": "assistant", "content": "Earlier answer"})
    agent.start_task("Explain Redis timeout")
    wire = agent.model.prepare_request(list(session.messages))
    report = json.loads((session.directory / "request-0001.json").read_text())
    assert report["sections"] == [
        "system", "repository", "user_memory", "history", "history", "project_memory", "current_request",
    ]
    assert "Never publish secrets" in wire[1]["content"] and "connection pool" in wire[1]["content"]
    assert "Redis pipelines" in wire[2]["content"] and "保留导出接口" in wire[2]["content"]
    assert "CSS" not in str(wire) and "REDIS_TIMEOUT = 42" in wire[-2]["content"]
    assert wire[-1]["content"] == "Explain Redis timeout" and not report["section_tokens"]["workspace"]
    assert report["section_tokens"]["repository"] <= limit and report["section_tokens"]["user_memory"] <= 100
    assert sum(report["section_tokens"].values()) == report["estimated"]


def test_resume_budget_protects_user_goal_and_uncertain_actions(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    session = Session(root, _config(tmp_path))
    budget = session.loop.model.context
    notice = (
        "Task checkpoint\nThe interrupted user request was: retain CSV headers.\nRecorded actions:\n"
        + "- completed: read export.py\n" * 40
        + "- unknown: update report.csv\nchanged: export.py (E000001)"
    )
    short = budget.resume_notice(notice)
    assert budget.text_tokens(short) <= budget.config.task_state_tokens < budget.text_tokens(notice)
    assert "retain CSV headers" in short and "unknown: update report.csv" in short and "changed: export.py" in short
    assert budget.resume_notice("") == ""
