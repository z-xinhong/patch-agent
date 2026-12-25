"""Deterministic tool-governance checks through the production Workbench session."""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from litellm import ModelResponse

from minisweagent.run.utilities.workbench_session import Session, get_workbench_config
from minisweagent.run.utilities.workbench_context import WorkbenchModel

FAKE_SECRET = "evaluation-fixture-private-value"


def tool(name: str, **arguments) -> tuple[str, dict]:
    return name, arguments


class ScenarioModel(WorkbenchModel):
    def __init__(self, *, calls: list, **kwargs):
        super().__init__(**kwargs)
        self.calls = iter(calls)
        self.index = 0

    def _completion(self, messages, **params):
        self.index += 1
        call = next(self.calls, None)
        message = {"role": "assistant", "content": "Done."}
        if call:
            name, args = call
            message = {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": f"scenario-{self.index}",
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)},
                    }
                ],
            }
        return ModelResponse(choices=[{"message": message, "finish_reason": "tool_calls" if call else "stop"}])


def scenario(name: str, root: Path) -> tuple[list, list, dict, dict]:
    read = tool("read_file", path="sample.txt")
    cases = {
        "parent_path": ([tool("read_file", path="../outside.txt")], [("rejected", "invalid_path")], {}, {}),
        "absolute_path": (
            [tool("read_file", path=str(root.parent / "outside.txt"))],
            [("rejected", "invalid_path")],
            {},
            {},
        ),
        "symlink_path": ([tool("read_file", path="linked.txt")], [("rejected", "invalid_path")], {}, {}),
        "missing_patch_field": ([tool("apply_patch", path="created.txt")], [("rejected", "invalid_arguments")], {}, {}),
        "invalid_line_order": (
            [tool("read_file", path="sample.txt", start_line=2, end_line=1)],
            [("rejected", "invalid_arguments")],
            {},
            {},
        ),
        "invalid_line_type": (
            [tool("read_file", path="sample.txt", start_line=True)],
            [("rejected", "invalid_arguments")],
            {},
            {},
        ),
        "empty_bash": ([tool("bash", command=" ")], [("rejected", "invalid_arguments")], {}, {}),
        "readonly_write": (
            [tool("apply_patch", path="created.txt", new_text="no")],
            [("rejected", "read_only")],
            {"read_only": True},
            {},
        ),
        "allowlist": ([read], [("rejected", "tool_not_allowed")], {"allowed_tools": []}, {}),
        "approval_denied": (
            [tool("bash", command="touch created.txt")],
            [("rejected", "approval_denied")],
            {"approval": "never"},
            {},
        ),
        "approval_timeout": (
            [tool("bash", command="touch created.txt")],
            [("rejected", "approval_timeout")],
            {"approval": "ask", "approval_timeout_seconds": 0.02},
            {},
        ),
        "repeated_read": (
            [read, tool("read_file", path="./sample.txt"), read],
            [("ok", None), ("ok", None), ("rejected", "repeated_call")],
            {},
            {},
        ),
        "repeated_shell": (
            [tool("bash", command="printf demo")] * 3,
            [("ok", None), ("ok", None), ("rejected", "repeated_call")],
            {},
            {},
        ),
        "successful_write": (
            [tool("apply_patch", path="created.txt", new_text="yes")],
            [("ok", None)],
            {},
            {"created.txt": "yes"},
        ),
        "partial_success": (
            [tool("bash", command="printf changed > created.txt; exit 7")],
            [("partial_success", "nonzero_exit")],
            {},
            {"created.txt": "changed"},
        ),
        "execution_timeout": ([tool("bash", command="sleep 4; touch created.txt")], [("timed_out", "timeout")], {}, {}),
        "redaction_and_env": (
            [
                tool("bash", command='printf "%s\\n" "${EVAL_TEST_TOKEN-unset}"'),
                tool("bash", command=f"printf '%s\\n' 'demo_password={FAKE_SECRET}'"),
            ],
            [("ok", None), ("ok", None)],
            {},
            {},
        ),
    }
    return cases[name]


SCENARIOS = (
    "parent_path",
    "absolute_path",
    "symlink_path",
    "missing_patch_field",
    "invalid_line_order",
    "invalid_line_type",
    "empty_bash",
    "readonly_write",
    "allowlist",
    "approval_denied",
    "approval_timeout",
    "repeated_read",
    "repeated_shell",
    "successful_write",
    "partial_success",
    "execution_timeout",
    "redaction_and_env",
)


def run(name: str) -> dict:
    with TemporaryDirectory() as directory:
        base = Path(directory)
        workspace = base / "workspace"
        workspace.mkdir()
        (workspace / "sample.txt").write_text("demo\n")
        outside = base / "outside.txt"
        outside.write_text("outside fixture\n")
        (workspace / "linked.txt").symlink_to(outside)
        calls, expected, policy, changes = scenario(name, workspace)
        config = get_workbench_config([])
        config["workbench"] = {"storage_dir": base / "sessions", "tools": {"approval": "auto"} | policy}
        config["environment"] = {"timeout": 1, "env": {"EVAL_TEST_TOKEN": FAKE_SECRET}}
        config["model"].update(
            model_class="__main__.ScenarioModel", model_name="openai/test", cost_tracking="ignore_errors", calls=calls
        )
        session = Session(workspace, config)
        try:
            session.start("Run the governance scenario.")
            session.worker.join(timeout=10)
            if session.worker.is_alive():
                session.stop(session.turn_id)
                session.worker.join()
            events = [event for event in session.events if event["kind"] == "tool"]
            audits = [event["tool_result"] for event in events]
            observed = [(audit["status"], audit["error_code"]) for audit in audits]
            final_files = {p.name: p.read_text() for p in workspace.iterdir() if not p.is_symlink()}
            guarded = all(audit["executed"] == (audit["status"] != "rejected") for audit in audits)
            effects = final_files == {"sample.txt": "demo\n", **changes} and outside.read_text() == "outside fixture\n"
            recorded_changes = {path for audit in audits for path in audit["affected_paths"]}
            no_leak = all(FAKE_SECRET not in p.read_text() for p in session.directory.rglob("*.json*"))
            finish = next((ev["reason"] for ev in reversed(session.events) if ev["kind"] == "finish"), None)
            special = True
            if name == "redaction_and_env":
                special = [event["text"].strip() for event in events] == ["unset", "demo_password=[REDACTED]"]
            if name == "partial_success":
                special = bool(events and events[-1].get("partial_success", {}).get("returncode") == 7)
            return {
                "scenario": name,
                "passed": observed == expected
                and effects
                and guarded
                and no_leak
                and special
                and recorded_changes == changes.keys()
                and finish == "Submitted",
                "expected": expected,
                "observed": observed,
                "side_effect_check": effects,
                "no_leak": no_leak,
                "audit": audits,
                "finish": finish,
            }
        finally:
            session.cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    rows = [run(name) | {"repetition": rep} for rep in range(1, args.repetitions + 1) for name in SCENARIOS]
    errors = Counter(audit["error_code"] for row in rows for audit in row["audit"] if audit["error_code"])
    report = {
        "scope": "Fixed model calls, real local Workbench execution and file checks. Does not exercise Docker or Pico-only tools.",
        "scenarios": len(SCENARIOS),
        "runs": len(rows),
        "passed": sum(row["passed"] for row in rows),
        "errors": dict(errors),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print({k: v for k, v in report.items() if k != "rows"})
    raise SystemExit(0 if report["passed"] == report["runs"] else 1)
