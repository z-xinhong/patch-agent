import json
from pathlib import Path

from typer.testing import CliRunner

from minisweagent.run.benchmarks.workbench_eval import app


def test_scripted_benchmark_runs_both_mechanisms_and_writes_evidence(tmp_path: Path) -> None:
    suite = Path(__file__).parents[2] / "examples" / "workbench_eval" / "tasks.yaml"
    output = tmp_path / "evaluation"
    result = CliRunner().invoke(app, [str(suite), "-o", str(output)])
    assert result.exit_code == 0, (result.output, result.exception)

    report = json.loads((output / "report.json").read_text())
    assert (report["mode"], report["passed"], report["total"]) == ("scripted", 3, 3)
    without_search, with_search, interrupted = report["results"]
    assert [row["usage"]["search_calls"] for row in (without_search, with_search)] == [0, 1]
    assert all(row["checks"] == {
        "diagnostic_removed": True, "contract_recovered": True, "contract_available_with_source": True,
    } for row in (without_search, with_search))
    assert interrupted["checks"] == {
        "partial_edit_persisted": True, "restored_cancelled_session": True, "old_action_not_replayed": True,
    }
    assert [phase["reason"] for phase in interrupted["phases"]] == ["Cancelled", "Submitted"]
    for row in report["results"]:
        assert row["verifier"]["returncode"] == 0
        assert (Path(row["archive"]) / "events.jsonl").is_file()
