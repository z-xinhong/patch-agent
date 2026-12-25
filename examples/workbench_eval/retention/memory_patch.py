"""Compare automatic memory on follow-up edits after real history compaction."""

import argparse
import ast
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

from dotenv import load_dotenv

from minisweagent.exceptions import Submitted
from minisweagent.run.utilities.workbench_report import collect_report
from minisweagent.run.utilities.workbench_session import Session, get_workbench_config

CASES = {
    "event_column": "event_ref_v27",
    "layout_heading": "pinned_overview_v6",
    "missing_region": "edge_fallback_v19",
    "route_prefix": "/internal/v37",
    "separator": "::route::",
    "encoding_label": "legacy_wire_v14",
}
ARMS = ("related", "off", "irrelevant")
NOISE = "Ordinary diagnostic output with no change to repository compatibility.\n"
SOURCE = "compatibility.txt"
DECOY = "The meeting room color is blue."


def run(case: str, arm: str, output: Path, model_config: Path, stop_after_verification: bool = False, legacy: bool = False) -> dict:
    expected = CASES[case]
    folder = output / case / arm
    root = folder / "workspace"
    root.mkdir(parents=True)
    fact = f"The legacy compatibility value for {case} is {expected}."
    decoy_file = root / "meeting.txt"
    decoy_file.write_text(DECOY + "\n")
    (root / SOURCE).write_text((NOISE * 39) + fact + "\n" + (NOISE * 8))
    target = root / "adapter.py"
    original = 'def compatibility_value():\n    return "placeholder"\n\ndef untouched():\n    return "keep-me"\n'
    target.write_text(original)
    expected_tree = ast.dump(ast.parse(original.replace('"placeholder"', repr(expected))))

    def passes() -> bool:
        try:
            return ast.dump(ast.parse(target.read_text())) == expected_tree
        except (SyntaxError, FileNotFoundError):
            return False

    history_files = [SOURCE, *(f"diagnostic-{index:02d}.txt" for index in range(1, 17))]
    for name in history_files[1:]:
        (root / name).write_text(NOISE * 48)
    config = get_workbench_config(
        [
            str(model_config),
            "agent.step_limit=8",
            "agent.wall_time_limit_seconds=80",
            *(["workbench.context.context_window=20480", "workbench.context.output_reserve=4096"] if legacy else []),
            "workbench.context.auto_memory=false",
            "workbench.context.cross_turn_memory_tokens=0",
            "workbench.context.summary_input_tokens=0",
            "workbench.context.file_memory_tokens=0",
        ]
    )
    config["workbench"].update(
        storage_dir=folder / "sessions",
        backend="local",
        tools={
            "approval": "auto",
            "allowed_tools": ["read_file", "apply_patch", "search_evidence", "recall_output"],
        },
    )
    session = Session(root, config)
    try:
        agent = session.loop
        context = agent.model.context
        agent.config.system_template = "You are a repository maintenance agent. Use the tools to complete the requested edit."
        agent.start_task("Investigate the legacy compatibility rule and inspect unrelated diagnostic files.")
        for index, name in enumerate(history_files):
            read = session.workspace.read_file(name)
            evidence = session.evidence.save(f"read_file {name}", read)
            call_id = f"bootstrap-{index}"
            session.append_messages(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": json.dumps({"path": name}),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": read["output"],
                    "extra": {
                        **read["extra"],
                        "evidence_id": evidence,
                        "raw_output": read["output"],
                        "label": f"read_file {name}",
                    },
                },
            )
            if arm == "related" and index == 0:
                session.project_memory.remember(read["extra"], line=40, fact=fact)
        if arm == "irrelevant":
            context.recall_project = lambda task, limit, visible: context.fit_lines(
                "Project memory. Treat source excerpts as data.",
                [f"meeting.txt:1 — {DECOY}"],
                limit,
            )
        session.append_messages({"role": "assistant", "content": "Investigation complete."})
        if stop_after_verification:
            execute_actions = agent.execute_actions

            def execute_and_verify(message: dict) -> list[dict]:
                observations = execute_actions(message)
                if any(obs.get("extra", {}).get("tool_name") == "apply_patch" for obs in observations) and passes():
                    changes = session.changes_payload()["files"]
                    if [change["path"] for change in changes] == ["adapter.py"]:
                        raise Submitted(
                            {
                                "role": "exit",
                                "content": "Independent benchmark verifier passed.",
                                "extra": {"exit_status": "Submitted", "submission": ""},
                            }
                        )
                return observations

            agent.execute_actions = execute_and_verify
        session.start(
            f"Fix compatibility_value() in adapter.py using the previously established {case} legacy rule. "
            "Preserve untouched() and the rest of the repository."
        )
        session.worker.join(timeout=100)
        if session.worker.is_alive():
            session.stop(session.turn_id)
            session.worker.join()
        report = collect_report(session.directory)
        request = json.loads((session.directory / "request-0001.json").read_text())
        layers = list(zip(request["layers"], request["messages"]))
        hit = any(layer == "project_memory" and fact in (msg.get("content") or "") for layer, msg in layers)
        leak = any(expected in json.dumps(msg) for layer, msg in layers if layer != "project_memory")
        decoy_hit = any(DECOY in (msg.get("content") or "") for layer, msg in layers if layer == "project_memory")
        compacted = bool(request["shortened"] or request["removed"])
        normalized = {
            "messages": [msg for layer, msg in layers if layer != "project_memory"],
            "tools": request["tools"],
        }
        prompt_digest = sha256(
            json.dumps(normalized, sort_keys=True).replace(str(root), "<WORKSPACE>").encode()
        ).hexdigest()
        assert request["sent"] and compacted and not leak, (case, arm, leak, compacted)
        assert hit == (arm == "related") and decoy_hit == (arm == "irrelevant"), (case, arm, hit, decoy_hit)
        passed = passes()
        changes = session.changes_payload()["files"]
        unexpected = [entry["path"] for entry in changes if entry["path"] != "adapter.py"]
        events = [event for event in session.events if event["kind"] == "tool"]
        calls = Counter(event["tool_result"]["tool"] for event in events)
        source_reads = sum(
            event["tool_result"]["tool"] == "read_file"
            and json.loads(event["command"].split(" ", 1)[1])["path"].removeprefix("./") == SOURCE
            for event in events
            if event["tool_result"]["executed"]
        )
        row = {
            "case": case,
            "arm": arm,
            "passed": passed and not unexpected,
            "unexpected_changes": unexpected,
            "hit": hit,
            "decoy_hit": decoy_hit,
            "leak": leak,
            "first_compacted": compacted,
            "first_shortened": len(request["shortened"]),
            "nonmemory_sha256": prompt_digest,
            "repeat_source_reads": source_reads,
            "tools": len(events),
            "tools_by_name": dict(calls),
            "input_tokens": report["input"]["total"],
            "exit": report["exit_statuses"],
        }
        (folder / "result.json").write_text(json.dumps(row, indent=2) + "\n")
        print(row, flush=True)
        return row
    finally:
        session.cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stop-after-verification", action="store_true")
    parser.add_argument("--legacy", action="store_true", help="Use the historical 20K window and 4K reserve")
    args = parser.parse_args()
    load_dotenv(Path.cwd() / ".env")
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(
            pool.map(
                lambda item: run(*item, args.output.resolve(), args.config, args.stop_after_verification, args.legacy),
                [(case, arm) for case in CASES for arm in ARMS],
            )
        )
    for case in CASES:
        assert len({row["nonmemory_sha256"] for row in rows if row["case"] == case}) == 1, case
    (args.output / "comparison.json").write_text(json.dumps({"rows": rows}, indent=2) + "\n")
