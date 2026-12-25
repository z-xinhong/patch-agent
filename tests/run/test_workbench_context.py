import json
import subprocess
import sys
from pathlib import Path

import pytest

from minisweagent.models.utils.actions_toolcall import BASH_TOOL
from minisweagent.run.utilities.workbench_context import Constraint, ContextBudget, ContextConfig
from minisweagent.run.utilities.workbench_memory import ProjectMemory
from minisweagent.run.utilities.workbench_workspace import EvidenceStore, WorkbenchConfig, Workspace


def test_strategies_keep_tool_pairs_and_recover_late_legacy_evidence(tmp_path: Path) -> None:
    fixture = Path(__file__).parents[2] / "examples" / "workbench_compat" / "project"
    raw_log = subprocess.check_output([sys.executable, str(fixture / "diagnostics.py")], text=True)
    contract = "LEGACY EXPORT CONTRACT: Output exactly one CSV column, order_ref. Its value comes from input id. Write -- if id is missing."
    preview = raw_log[:5000] + raw_log[-5000:]
    assert contract in raw_log and contract not in preview
    archive = EvidenceStore(tmp_path / "archive")
    evidence_id = archive.save("python3 diagnostics.py", {"output": raw_log, "returncode": 0})

    history = [
        {"role": "system", "content": "Keep changes in the workspace."},
        {"role": "system", "content": "Keep legacy compatibility.", "extra": {"context_category": "project_rules"}},
        {"role": "user", "content": "Add the export.", "extra": {"context_category": "task"}},
    ]
    for index, content in enumerate((preview, "Read orders.py", "Ready to implement")):
        call = f"call_{index}"
        history.extend([
            {"role": "assistant", "content": None, "tool_calls": [{"id": call}]},
            {"role": "tool", "tool_call_id": call, "content": content},
        ])
    history[4]["extra"] = {"evidence_id": evidence_id, "label": "diagnostics"}
    requests = {}
    for strategy in ("original", "window", "evidence"):
        directory = tmp_path / strategy
        directory.mkdir()
        events = []

        def emit(kind: str, **data) -> None:
            events.append({"kind": kind, **data})

        budget = ContextBudget(
            ContextConfig(strategy=strategy, context_window=1750, output_reserve=256, recent_groups=1,
                          threshold=0.6, preview_chars=320),
            directory,
            emit,
        )
        wire = budget.prepare(history, [BASH_TOOL], lambda messages: [
            {key: value for key, value in message.items() if key != "extra"} for message in messages
        ])
        assert wire[:2] == _wire(history[:2])
        assert wire.count(_wire(history[2:3])[0]) == 1
        assert wire.index(_wire(history[2:3])[0]) < next(i for i, m in enumerate(wire) if m["role"] == "assistant")
        assert [m["tool_call_id"] for m in wire if m["role"] == "tool"] == [
            call["id"] for m in wire if m["role"] == "assistant" for call in m["tool_calls"]
        ]
        request = json.loads((directory / "request-0001.json").read_text())
        assert request["messages"] == wire
        requests[strategy] = request
        budget.record_usage({"extra": {"response": {"usage": {
            "prompt_tokens": 1200, "prompt_cache_hit_tokens": 1000,
        }}, "cost": 0.02}})
        assert events[-1]["uncached"] == 200

    assert requests["original"]["estimated"] > requests["window"]["estimated"]
    assert 4 in requests["window"]["removed"]
    assert requests["evidence"]["estimated"] < requests["original"]["estimated"]
    assert any(evidence_id in (m.get("content") or "") for m in requests["evidence"]["messages"])
    assert all(contract not in (m.get("content") or "") for m in requests["evidence"]["messages"])
    hit, = archive.search("legacy export")
    assert (hit["id"], hit["line"], hit["preview"]) == (evidence_id, 161, contract)
    assert archive.recall(hit["id"], hit["line"], hit["line"])["output"] == contract
    capped = archive.recall(evidence_id, 121, 400)["extra"]
    assert (capped["start_line"], capped["recalled_end_line"], capped["archive_lines"]) == (121, 240, 321)
    assert archive.recall(evidence_id, 322)["extra"]["recalled_end_line"] is None
    long_line = archive.save("long log", {"output": "x" * 12_001 + "\nlast"})
    clipped = archive.recall(long_line)
    assert clipped["extra"]["recall_truncated"] and clipped["extra"]["recalled_end_line"] == 1
    assert clipped["output"].endswith("[Preview truncated]")
    assert archive.search("diagnostics.py") == [
        {"id": evidence_id, "label": "python3 diagnostics.py", "line": None, "preview": ""},
    ]


def _wire(messages: list[dict]) -> list[dict]:
    return [{key: value for key, value in message.items() if key != "extra"} for message in messages]


def test_retains_relevant_lines_from_removed_recall_only_for_the_active_task(tmp_path: Path) -> None:
    budget = ContextBudget(
        ContextConfig(context_window=2_000, output_reserve=256, recent_groups=1, active_evidence_tokens=120,
                      soft_threshold=0.45, hard_threshold=0.52),
        tmp_path, lambda kind, **fields: None,
    )
    budget.check_source = lambda id: {"path": "old.py", "status": "changed"} if id == "E000003" else None
    details = "diagnostic noise\n" * 40 + "Legacy CSV header is order_ref.\n" + "unrelated noise\n" * 40
    task = {"role": "user", "content": "Implement the legacy CSV export and keep the CSV header.",
            "extra": {"context_category": "task"}}
    history = [
        task,
        {"role": "assistant", "content": None, "tool_calls": [{"id": "recall"}]},
        {"role": "tool", "tool_call_id": "recall", "content": details, "extra": {
            "evidence_id": "E000002", "recalled": "E000001", "start_line": 121,
            "raw_output": "Evidence E000002\n" + details,
        }},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "search"}]},
        {"role": "tool", "tool_call_id": "search", "content": "x" * 2_900, "extra": {
            "evidence_id": "E000005", "search_sources": ["E000003"], "evidence_excerpts": [
                {"id": "E000003", "line": 5, "text": "Old header is stale_header."},
                {"id": "E000004", "line": 2, "text": "Use double quotes for embedded commas."},
            ],
        }},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "source"}]},
        {"role": "tool", "tool_call_id": "source", "content": "def export_orders():\n" + "x" * 2_600},
    ]
    wire = budget.prepare(history, [], _wire)
    assert {message["tool_call_id"] for message in wire if message["role"] == "tool"} == {"source"}
    evidence = next(message for message in wire if (message.get("content") or "").startswith("Archived evidence"))
    assert "E000001, archived line 161: Legacy CSV header is order_ref." in evidence["content"]
    assert "E000004, archived line 2: Use double quotes" in evidence["content"]
    assert "stale_header" not in evidence["content"] and "diagnostic noise" not in evidence["content"]
    assert budget.rough(evidence) <= 120
    next_task = task | {"content": "Work on another feature."}
    assert all("order_ref" not in (message.get("content") or "")
               for message in budget.prepare([*history, next_task], [], _wire))


def test_layered_prompt_keeps_confirmed_work_and_current_request_after_history_compaction(tmp_path: Path) -> None:
    assert ContextConfig().history_threshold == 6_212
    root = tmp_path / "repo"
    root.mkdir()
    source = root / "orders.py"
    source.write_text("DEFAULT = 20\n")
    archive = EvidenceStore(tmp_path / "archive")
    workspace = Workspace(root, WorkbenchConfig(storage_dir=tmp_path / "archive"), {}, {})
    events = []
    budget = ContextBudget(
        ContextConfig(context_window=3_600, output_reserve=400, recent_groups=1,
                      soft_threshold=0.25, hard_threshold=0.35),
        tmp_path, lambda kind, **fields: events.append(fields),
    )

    def check(id: str) -> dict | None:
        details = archive.source(id)
        return details | {"status": workspace.check_source(details)} if details else None

    budget.check_source = check
    budget.progress = "A previous task documented order exports."
    budget.constraints = [Constraint(task=0, quote="Keep original order identifiers.")]
    goal = "Finish the order export while preserving existing behavior.\nKeep this entire request."
    history = [
        {"role": "system", "content": "Project rules."},
        {"role": "user", "content": goal, "extra": {"context_category": "task"}},
    ]

    def add_call(name: str, content: str, extra: dict) -> None:
        history.extend([
            {"role": "assistant", "content": None, "tool_calls": [{"id": name}]},
            {"role": "tool", "tool_call_id": name, "content": content, "extra": extra},
        ])

    add_call("diagnostics", "log " * 1_200, {
        "tool_name": "bash", "purpose": "command", "action_state": "completed", "returncode": 0,
        "evidence_id": "E000100", "label": "python3 diagnostics.py",
    })
    for name, path in (("read-old", "orders.py"), ("read-new", "./orders.py")):
        result = workspace.read_file(path)
        id = archive.save("read_file " + path, result)
        add_call(name, result["output"], result["extra"] | {
            "evidence_id": id, "label": "read_file " + path,
            "raw_output": f"Evidence {id}\nSHA-256: {result['extra']['sha256']}\n{result['output']}",
        })
    add_call("latest", "output " * 550, {"evidence_id": "E000101"})
    wire = budget.prepare(history, [], _wire)
    contents = [message.get("content") or "" for message in wire]
    assert contents[0] == "Project rules."
    assert "Command completed (E000100, exit 0): python3 diagnostics.py" in contents[1]
    assert "Read orders.py lines 1–1 (E000002)" in contents[1] and "DEFAULT = 20" in contents[1]
    assert contents[2].startswith("Completed task history")
    assert "A previous task documented order exports." not in contents[2]
    assert "Keep original order identifiers." in contents[2]
    assert contents[3].startswith("Earlier execution history") and "read_file ./orders.py" in contents[3]
    assert "read_file orders.py" not in contents[3] and contents[4] == goal
    assert [message["tool_call_id"] for message in wire if message["role"] == "tool"] == ["latest"]
    assert events[-1]["categories"]["project_memory"] == 0
    assert events[-1]["categories"]["history"] == sum(budget.rough(m) for m in wire[1:])
    assert events[-1]["estimated"] <= 3_200

    source.write_text("DEFAULT = 50\n")
    payload = "\n".join(message.get("content") or "" for message in budget.prepare(history, [], _wire))
    assert "DEFAULT = 20" not in payload and "orders.py changed or is unavailable (E000002)" in payload


def test_file_history_deduplicates_only_covered_ranges_of_the_same_version(tmp_path: Path) -> None:
    budget = ContextBudget(ContextConfig(recent_groups=1), tmp_path, lambda kind, **fields: None)
    history = [{"role": "user", "content": "Keep both requirements.", "extra": {"context_category": "task"}}]
    for call, start, end, sha in [
        ("outdated", 10, 20, "old"), ("other-range", 30, 40, "current"),
        ("covered", 12, 14, "current"), ("latest", 10, 20, "current"),
    ]:
        history.extend([
            {"role": "assistant", "content": None, "tool_calls": [{"id": call}]},
            {"role": "tool", "tool_call_id": call, "content": call, "extra": {
                "path": "orders.py", "start_line": start, "end_line": end, "sha256": sha,
            }},
        ])
    wire = budget.prepare(history, [], _wire)
    assert [m["tool_call_id"] for m in wire if m["role"] == "tool"] == ["outdated", "other-range", "latest"]
    assert [m["tool_calls"][0]["id"] for m in wire if m["role"] == "assistant"] == [
        "outdated", "other-range", "latest",
    ]


def test_compaction_shortens_at_soft_threshold_and_removes_pairs_at_hard_threshold(tmp_path: Path) -> None:
    events = []
    budget = ContextBudget(
        ContextConfig(context_window=2_000, output_reserve=256, recent_groups=1, preview_chars=380),
        tmp_path,
        lambda kind, **data: events.append(data),
    )
    history = [
        {"role": "user", "content": "Current task.", "extra": {"context_category": "task"}},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "old"}]},
        {"role": "tool", "tool_call_id": "old", "content": "x" * 3_030,
         "extra": {"evidence_id": "E000001", "label": "test"}},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "new"}]},
        {"role": "tool", "tool_call_id": "new", "content": "Passing"},
    ]
    wire = budget.prepare(history, [], _wire)
    report = events[-1]
    assert report["thresholds"][0] <= report["before"] < report["thresholds"][1]
    assert report["shortened"] == [2] and report["removed"] == []
    old, = [message for message in wire if message.get("tool_call_id") == "old"]
    assert "E000001" in old["content"]

    history[-1]["content"] = "y" * 2_220
    wire = budget.prepare(history, [], _wire)
    assert events[-1]["removed"] == [1, 2]
    assert wire[0]["content"] == "Earlier execution history. Archived observations can be read with recall_output.\nE000001 (test)"
    assert wire[1]["content"] == "Current task."
    assert [message["tool_call_id"] for message in wire if message["role"] == "tool"] == ["new"]


def test_summarizes_only_completed_tasks_and_preserves_quotes_and_evidence(tmp_path: Path) -> None:
    event_log = []

    def emit(kind: str, **data) -> None:
        event_log.append({"kind": kind, **data})

    budget = ContextBudget(ContextConfig(context_window=4_000, output_reserve=400, recent_groups=1), tmp_path, emit)
    constraint = "Keep the old order API compatible."
    original = "Add CSV with these notes: " + "reference " * 780 + constraint
    history = [
        {"role": "system", "content": "Workflow instructions."},
        {"role": "user", "content": original, "extra": {
            "context_category": "task",
            "completion": {"end": 4, "submission": "CSV added.", "verification": "E000009"},
        }},
        {"role": "assistant", "content": "I changed the export."},
        {"role": "tool", "content": "Passed", "extra": {"evidence_id": "E000009", "label": "pytest"}},
        {"role": "user", "content": "Still unfinished", "extra": {"context_category": "task"}},
        {"role": "assistant", "content": "Could not finish."},
        {"role": "user", "content": "Work on this next.", "extra": {"context_category": "task"}},
        {"role": "assistant", "content": "Starting.", "tool_calls": [{"id": "current"}]},
        {"role": "tool", "content": "diagnostic " * 310, "tool_call_id": "current"},
    ]

    def invalid_summary(messages: list[dict], reserve: int) -> str:
        return json.dumps({"progress": "CSV added, verified E900000.", "tasks": [1], "constraints": []})

    initial = budget.prepare(history, [], _wire, invalid_summary)
    assert event_log[0]["kind"] == "summary" and event_log[0]["status"] == "failed"
    assert any(message.get("content") == "Work on this next." for message in initial)
    assert history[1]["content"] == original and not (tmp_path / "task-summary.json").exists()

    def summarize(messages: list[dict], reserve: int) -> str:
        payload = json.loads(messages[-1]["content"])
        item, = payload["completed"]
        assert item["task"] == 1 and item["verification_evidence"] == "E000009"
        assert item["request"].startswith("Add CSV") and constraint in item["request"]
        assert len(item["request"]) < len(original) / 2
        assert budget.rough(messages) <= budget.config.summary_input_tokens
        assert 0 < reserve <= 400
        return json.dumps({
            "progress": "CSV added and verified (E000009).", "tasks": [1],
            "constraints": [{"task": 1, "quote": constraint}],
        })

    wire = budget.prepare(history, [], _wire, summarize)
    assert event_log[-1]["summarized"] == [1]
    assert [message["content"] for message in wire if message["role"] == "user"] == [
        f"Completed task history:\nCSV added and verified (E000009).\n"
        f"Constraints for those tasks (newer explicit instructions take precedence):\n- Task 1: {constraint}",
        "Earlier execution history. Archived observations can be read with recall_output.\n"
        "assistant: I changed the export.\nassistant: Could not finish.",
        "Still unfinished",
        "Work on this next.",
    ]
    assert history[1]["content"] == original
    assert json.loads((tmp_path / "task-summary.json").read_text())["tasks"] == [1]

    restored = ContextBudget(budget.config, tmp_path, emit)
    restored.restore(history, event_log.copy())
    assert restored.prepare(history, [], _wire, summarize) == wire
    assert restored.requests == 3 and restored.summary_requests == 2


def test_skips_summary_without_a_model_call_for_short_completed_requests(tmp_path: Path) -> None:
    events = []
    config = ContextConfig(context_window=1_600, output_reserve=256, recent_groups=1)
    budget = ContextBudget(config, tmp_path, lambda kind, **details: events.append((kind, details)))
    history = [
        {"role": "user", "content": "简单介绍项目", "extra": {
            "context_category": "task", "completion": {"end": 1, "submission": "已经介绍项目"},
        }},
        {"role": "user", "content": "再解释一下业务", "extra": {
            "context_category": "task", "completion": {"end": 2, "submission": "已经解释业务"},
        }},
        {"role": "user", "content": "Explain these details. " * 185, "extra": {"context_category": "task"}},
    ]

    def summarize(messages: list[dict], reserve: int) -> str:
        pytest.fail("A short batch should not invoke the summary model.")

    assert budget.prepare(history, [], _wire, summarize) == _wire(history)
    assert budget.prepare(history, [], _wire, summarize) == _wire(history)
    skipped = [event for kind, event in events if kind == "summary"]
    assert len(skipped) == 1
    assert skipped[0]["status"] == "skipped"
    assert skipped[0]["tasks"] == [0, 1] and skipped[0]["input_tokens"] < skipped[0]["min_tokens"]
    assert budget.summary_requests == 0 and not list(tmp_path.glob("summary-request-*.json"))


def test_follow_up_reuses_only_hidden_and_current_source_facts(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    path = root / "policy.txt"
    path.write_text("Route retries wait seven seconds.\n")
    archive = EvidenceStore(tmp_path / "archive")
    workspace = Workspace(root, WorkbenchConfig(storage_dir=tmp_path / "archive"), {}, {})
    result = workspace.read_file("policy.txt")
    evidence = archive.save("read policy", result)
    events = []
    budget = ContextBudget(ContextConfig(), tmp_path, lambda kind, **fields: events.append(fields))

    def check(id: str) -> dict | None:
        source = archive.source(id)
        return source | {"status": workspace.check_source(source)} if source else None

    budget.check_source = check
    history = [
        {"role": "user", "content": "Determine the route retry policy. Keep the public interface.", "extra": {
            "context_category": "task", "completion": {"end": 3, "submission": "Investigated."},
        }},
        {"role": "assistant", "tool_calls": [{"id": "read"}], "content": None},
        {"role": "tool", "tool_call_id": "read", "content": result["output"], "extra": result["extra"] | {
            "evidence_id": evidence, "raw_output": result["output"],
        }},
        {"role": "assistant", "content": "Policy checked."},
        {"role": "user", "content": "Continue using the rule we just confirmed.", "extra": {"context_category": "task"}},
    ]

    budget.prepare(history, [], _wire)
    assert events[-1]["carried_evidence"] == []
    budget.removed.update((0, 1, 2))
    wire = budget.prepare(history, [], _wire)
    carried, = [m["content"] for m in wire if (m.get("content") or "").startswith("Verified facts")]
    assert "Route retries wait seven seconds." in carried and "archived lines 1–1" in carried
    assert "Keep the public interface." in carried and result["extra"]["sha256"] in carried
    assert events[-1]["carried_evidence"] == [evidence]

    unrelated = [*history[:-1], history[-1] | {"content": "Document the pricing API."}]
    budget.prepare(unrelated, [], _wire)
    assert events[-1]["carried_evidence"] == []
    path.write_text("Route retries wait ten seconds.\n")
    wire = budget.prepare(history, [], _wire)
    payload = "\n".join(m.get("content") or "" for m in wire)
    assert "seven seconds" not in payload and "Use read_file to verify the current contents" in payload
    assert {"evidence": evidence, **check(evidence)} in events[-1]["source_checks"]


def test_budget_overflow_shortens_largest_recent_output_without_dropping_tool_pairs(tmp_path: Path) -> None:
    assert ContextConfig().input_limit == 14_336
    events = []
    budget = ContextBudget(
        ContextConfig(context_window=2_500, output_reserve=256, recent_groups=2, preview_chars=300),
        tmp_path,
        lambda kind, **details: events.append((kind, details)),
    )
    history = [{"role": "user", "content": "Explain the project.", "extra": {"context_category": "task"}}]
    outputs = [("old", "Earlier directory listing"), ("short", "Recent details"), ("long", "x" * 9_000)]
    for call_id, output in outputs:
        history.extend([
            {"role": "assistant", "content": None, "tool_calls": [{"id": call_id}]},
            {"role": "tool", "tool_call_id": call_id, "content": output,
             "extra": {"evidence_id": f"E{len(history):06}"}},
        ])

    wire = budget.prepare(history, [], _wire)
    request = events[-1][1]
    assert request["emergency_shortened"] == [6]
    assert request["removed"] == [1, 2]
    assert not request["blocked"] and request["estimated"] <= budget.input_limit
    assert [m["tool_call_id"] for m in wire if m["role"] == "tool"] == ["short", "long"]
    assert [m["tool_calls"][0]["id"] for m in wire if m["role"] == "assistant"] == ["short", "long"]
    assert [m["content"] for m in wire if m.get("tool_call_id") == "short"] == ["Recent details"]
    assert next(m["content"] for m in wire if m.get("tool_call_id") == "long").startswith("Evidence E000005:")
    assert history[-1]["content"] == outputs[-1][1]


def test_file_memory_reuses_checked_excerpt_without_old_trajectory(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    path = root / "contract.txt"
    path.write_text("CSV header is order_ref\n")
    workspace = Workspace(root, WorkbenchConfig(storage_dir=tmp_path), {}, {})
    archive = EvidenceStore(tmp_path / "evidence")
    read = workspace.read_file("contract.txt")
    evidence = archive.save("read_file contract.txt", read)
    config = ContextConfig(file_memory_tokens=320, cross_turn_memory_tokens=0)
    ContextBudget(config, tmp_path, lambda *args, **kwargs: None).remember_file(evidence, read["extra"], read["output"])
    restored = ContextBudget(config, tmp_path, lambda *args, **kwargs: None)

    def check(id: str) -> dict | None:
        source = archive.source(id)
        return source | {"status": workspace.check_source(source)} if source else None

    restored.check_source = check
    history = [{"role": "user", "content": "What line did you read from contract.txt?",
                "extra": {"context_category": "task"}}]
    reused = restored.prepare(history, [], _wire)
    assert "contract.txt lines 1–1" in reused[0]["content"]
    assert "CSV header is order_ref" in reused[0]["content"]
    assert reused[-1]["content"] == history[0]["content"]
    path.write_text("CSV header is external_order\n")
    assert restored.prepare(history, [], _wire) == _wire(history)


def test_project_memory_has_its_own_quota_and_no_session_failures(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    (root / "export.md").write_text("CSV format\nCSV mapping\nCSV decision\nCSV defaults\n")
    workspace = Workspace(root, WorkbenchConfig(storage_dir=tmp_path), {}, {})
    source = workspace.read_file("export.md")
    memory = ProjectMemory(root, tmp_path / "memory")
    for line, fact in enumerate(source["output"].splitlines(), 1):
        memory.remember(source["extra"], line=line, fact=fact, kind="decision")
    budget = ContextBudget(ContextConfig(recent_groups=1), tmp_path, lambda *args, **kwargs: None)
    budget.project_facts = memory.facts
    budget.check_project_source = workspace.check_source
    history = [
        {"role": "user", "content": "Check CSV export", "extra": {"context_category": "task"}},
        {"role": "assistant", "tool_calls": [{"id": "csv"}]},
        {"role": "tool", "tool_call_id": "csv", "content": "failed", "extra": {
            "tool_name": "bash", "label": "export csv", "purpose": "command", "returncode": 1,
            "action_state": "failed", "evidence_id": "E000001",
        }},
    ]
    budget.removed.update({1, 2})
    budget.prepare(history, [], _wire)
    request = json.loads((tmp_path / "request-0001.json").read_text())
    assert request["layers"] == ["history", "project_memory", "history"]
    note, project, task = request["messages"]
    assert project["content"].count("[decision]") == 3 and "failed" not in project["content"]
    assert "Command failed (E000001" in note["content"] and task["content"] == "Check CSV export"
    assert not budget.recall_project("billing", 384)
    assert not budget.recall_project("CSV", 10)
    history.extend([
        {"role": "assistant", "tool_calls": [{"id": "read"}]},
        {"role": "tool", "tool_call_id": "read", "content": source["output"],
         "extra": source["extra"] | {"evidence_id": "E000002"}},
    ])
    budget.prepare(history, [], _wire)
    second = json.loads((tmp_path / "request-0002.json").read_text())
    assert second["categories"]["project_memory"] == 0 and second["messages"][-1]["content"] == source["output"]


def test_workspace_source_change_filters_dependent_facts_but_keeps_constraints(tmp_path: Path) -> None:

    root = tmp_path / "project"
    root.mkdir()
    config_file = root / "config.py"
    config_file.write_text("PAGE_SIZE = 20\n")
    (root / "orders.py").write_text("from config import PAGE_SIZE\n")
    workspace = Workspace(root, WorkbenchConfig(storage_dir=tmp_path / "state"), {}, {})
    archive = EvidenceStore(tmp_path / "state")
    config = workspace.read_file("config.py")
    config_ref = archive.save("read_file config.py", config)
    orders_ref = archive.save("read_file orders.py", workspace.read_file("orders.py"))
    events = []
    budget = ContextBudget(ContextConfig(), tmp_path, lambda kind, **data: events.append(data))
    budget.progress = f"Default is 20 ({config_ref}, {orders_ref}).\nOrders imports config ({orders_ref})."
    budget.constraints = [Constraint(task=0, quote="Keep the old interface.")]
    history = [
        {"role": "assistant", "tool_calls": [{"id": "read"}], "content": None},
        {"role": "tool", "tool_call_id": "read", "content": config["output"],
         "extra": config["extra"] | {"evidence_id": config_ref}},
    ]

    def check(id: str) -> dict | None:
        source = archive.source(id)
        return source | {"status": workspace.check_source(source)} if source else None

    budget.check_source = check
    assert any("Default is 20" in (m.get("content") or "") for m in budget.prepare(history, [], _wire))
    config_file.write_text("PAGE_SIZE = 50\n")
    wire = budget.prepare(history, [], _wire)
    payload = "\n".join(m.get("content") or "" for m in wire)
    assert "Default is 20" not in payload and "PAGE_SIZE = 20" not in payload
    assert "Archived source needs recheck: config.py" in payload
    assert "Orders imports config" in payload and "Keep the old interface." in payload
    assert [m["tool_call_id"] for m in wire if m["role"] == "tool"] == ["read"]
    assert {e["evidence"]: e["status"] for e in events[-1]["source_checks"]} == {
        config_ref: "changed", orders_ref: "current",
    }
    assert archive.recall(config_ref)["output"] == "PAGE_SIZE = 20"
    config_file.unlink()
    assert check(config_ref)["status"] == "unavailable"
