"""Summarize one workbench run without calling the model."""

import json
from collections import Counter
from pathlib import Path

import typer

from minisweagent.run.utilities.workbench_context import write_json

app = typer.Typer()


def _total(events: list[dict], key: str) -> dict:
    reported = [event[key] for event in events if isinstance(event.get(key), (int, float))]
    return {"total": sum(reported) if reported else None, "samples": len(reported)}


def collect_report(directory: Path, actual_cost: float | None = None, currency: str = "CNY") -> dict:
    events = [json.loads(line) for line in (directory / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    requests = [event for event in events if event["kind"] == "context"]
    usage = [event for event in events if event["kind"] == "usage"]
    summary_usage = [event for event in usage if event.get("purpose") == "summary"]
    recall = [event for event in events if event["kind"] == "recall"]
    searches = [event for event in events if event["kind"] == "evidence_search"]
    terminal = [event["reason"] for event in events if event["kind"] == "finish"]
    audits = [event["tool_result"] for event in events if event["kind"] == "tool" and "tool_result" in event]
    turns = [event for event in events if event["kind"] in {"finish", "error"} and "runtime" in event]
    change_path = directory / "changes.json"
    changes = json.loads(change_path.read_text(encoding="utf-8")) if change_path.is_file() else None
    return {
        "runtime": {
            "turns": len(turns), "pool_hits": sum(e["runtime"]["pool_hit"] for e in turns),
            "queued_seconds": _total([e["timing"] for e in turns], "queued_seconds"),
            "execution_seconds": _total([e["timing"] for e in turns], "execution_seconds"),
            "model_ms": _total([e["runtime"] for e in turns], "model_ms"),
            "tool_ms": _total(audits, "elapsed_ms"),
            "docker": {key: _total([e["runtime"].get("docker", {}) for e in turns], key)
                       for key in ("starts", "restarts", "lost_commands", "startup_ms", "release_ms")},
        },
        "strategy": requests[-1]["strategy"] if requests else None,
        "exit_statuses": terminal, "requests": sum(not event["blocked"] for event in requests),
        "blocked_requests": sum(event["blocked"] for event in requests), "reported_usage_samples": len(usage),
        "estimated_peak_input": max((event["estimated"] for event in requests), default=None),
        "limited_tool_outputs": sum(event.get("output_limited", False) for event in events if event["kind"] == "tool"),
        **{key: _total(usage, key) for key in ("input", "cached", "uncached", "reported_cost")},
        "summary_calls_with_usage": len(summary_usage), "summary_input": _total(summary_usage, "input"),
        "search_calls": len(searches), "search_hits": sum(event["hits"] for event in searches),
        "search_elapsed_ms": _total(searches, "elapsed_ms"),
        "recall_calls": len(recall), "recall_characters": _total(recall, "characters"),
        "recall_estimated_tokens": _total(recall, "estimated_tokens"),
        "recall_elapsed_ms": _total(recall, "elapsed_ms"),
        "tool_audit": {
            "attempted": len(audits), "executed": sum(item["executed"] for item in audits),
            "workspace_changes": sum(item["workspace_changed"] for item in audits),
            "statuses": dict(Counter(item["status"] for item in audits)),
            "error_codes": dict(Counter(item["error_code"] for item in audits if item["error_code"])),
            "protocol_errors": sum(event["kind"] == "tool_protocol_error" for event in events),
        },
        "actual_cost": {"amount": actual_cost, "currency": currency} if actual_cost is not None else None,
        "verification": changes["verification"] if changes else None,
        "diff": str(change_path) if changes else None,
    }


def export_trace(directory: Path, destination: Path) -> None:
    spans = []
    for line in (directory / "events.jsonl").read_text().splitlines():
        event = json.loads(line)
        if "time_ns" not in event:
            continue
        end = event["time_ns"] // 1000
        turn = event.get("turn_id") or "session"

        def span(name: str, duration_us: int, lane: str, finish: int) -> None:
            spans.append({"name": name, "ph": "X", "pid": 1, "tid": lane, "ts": finish - duration_us,
                          "dur": duration_us, "args": {"turn": turn}})

        if event["kind"] == "model_call":
            span("model", round(event["elapsed_ms"] * 1000), "model", end)
        if audit := event.get("tool_result"):
            span(audit["tool"], round(audit.get("elapsed_ms", 0) * 1000), "tools", end)
        if timing := event.get("timing"):
            duration = round(timing["execution_seconds"] * 1e6)
            span(event.get("reason", event["kind"]), duration, "tasks", end)
            span("queue", round(timing["queued_seconds"] * 1e6), "queue", end - duration)
    write_json(destination, {"traceEvents": spans})


@app.command()
def main(
    directory: Path = typer.Argument(..., exists=True, file_okay=False),
    trace: Path | None = typer.Option(None, "--trace", help="Export a Chrome/Perfetto trace JSON."),
    actual_cost: float | None = typer.Option(None, min=0, help="Actual provider charge, if known."),
    currency: str = typer.Option("CNY", help="Currency for --actual-cost."),
) -> None:
    if trace:
        export_trace(directory, trace)
    typer.echo(json.dumps(collect_report(directory, actual_cost, currency), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    app()
