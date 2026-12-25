import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from minisweagent.run.utilities.workbench_context import ContextBudget, ContextConfig
from minisweagent.run.utilities.workbench_memory import ProjectMemory
from minisweagent.run.utilities.workbench_workspace import WorkbenchConfig, Workspace


def trial(fixture: dict, state: str) -> dict:
    with TemporaryDirectory() as directory:
        storage = Path(directory)
        root = storage / "workspace"
        root.mkdir()
        source = root / fixture["file"]
        fact = fixture["expected"]
        source.write_text(fact + "\n")
        workspace = Workspace(root, WorkbenchConfig(storage_dir=storage), {}, {})
        memory = ProjectMemory(root, storage / "project-memory")
        read = workspace.read_file(source.name)
        memory.remember(read["extra"], line=1, fact=read["output"])
        if state == "changed":
            source.write_text("Updated source contents.\n")
        elif state == "deleted":
            source.unlink()
        task = f"Review the rule in {source.name}." if state != "unrelated" else "Document billing workflows."
        budget = ContextBudget(ContextConfig(), storage, lambda *args, **kwargs: None)
        budget.project_facts = memory.facts
        budget.check_project_source = workspace.check_source
        history = [{"role": "user", "content": task, "extra": {"context_category": "task"}}]
        budget.prepare(history, [], lambda messages: [{k: v for k, v in m.items() if k != "extra"} for m in messages])
        request = json.loads((storage / "request-0001.json").read_text())
        memory_text = "\n".join(
            m["content"] for layer, m in zip(request["layers"], request["messages"]) if layer == "project_memory"
        )
        hit = fact in memory_text
        warning = "needs recheck" in memory_text
        assert hit == (state == "current")
        assert warning == (state in {"changed", "deleted"})
        return {"case": source.name, "state": state, "fact_in_memory": hit, "recheck_notice": warning, "passed": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fixtures = json.loads(Path(__file__).with_name("memory-fixtures.json").read_text())
    rows = [trial(fixture, state) for fixture in fixtures for state in ("current", "changed", "deleted", "unrelated")]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "protocol": "Deterministic source-state and relevance check on the actual follow-up prompt. No model calls.",
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )
