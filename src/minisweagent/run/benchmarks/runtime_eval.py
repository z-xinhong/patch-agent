"""Measure real task admission, container startup and recovery with a deterministic workload."""

import json
import math
import shutil
import subprocess
import time
from pathlib import Path
from statistics import mean
from threading import Thread

import typer

from minisweagent.models.test_models import make_toolcall_output
from minisweagent.run.utilities.workbench_context import write_json
from minisweagent.run.utilities.workbench_scheduler import TaskScheduler
from minisweagent.run.utilities.workbench_session import Session, get_workbench_config

app = typer.Typer()


def _config(directory: Path, image: str, workers: int, warm: bool) -> dict:
    config = get_workbench_config([])
    config["workbench"] = {
        "backend": "docker" if image else "local", "docker_image": image, "max_workers": workers,
        "storage_dir": str(directory / "sessions"), "tools": {"approval": "auto"},
        "runtime": {"pool_size": workers if warm else 0},
    }
    config["model"].update(
        model_class="minisweagent.models.test_models.DeterministicToolcallModel", model_name="test",
        outputs=[make_toolcall_output(None, [], [{"command": cmd, "tool_call_id": str(i)}])
                 for i, cmd in enumerate(["python3 task.py", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"])],
    )
    return config


def _project(root: Path) -> Path:
    root.mkdir(parents=True)
    (root / "task.py").write_text(
        "from pathlib import Path\n"
        "import time, resource, json\n"
        "time.sleep(0.05)\n"
        "Path('answer').write_text(str(sum(range(1000))))\n"
        "Path('usage.json').write_text(json.dumps(dict(cpu_s=time.process_time(), "
        "rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))\n"
    )
    return root


def load_test(directory: Path, mode: str, workers: int, jobs: int, image: str) -> dict:
    start = time.monotonic()
    config = _config(directory, "" if mode == "local" else image, workers, mode == "warm")
    sessions = [Session(_project(directory / f"fixture-{i}"), config) for i in range(jobs)]
    scheduler = TaskScheduler(workers, sessions[0].config.runtime)
    rows = []
    try:
        for session in sessions:
            session.scheduler = scheduler
            scheduler.prewarm(session)
        scheduler.wait_for_pool()
        ready = time.monotonic()
        for session in sessions:
            session.start("Compute the answer")
        for session in sessions:
            with session.condition:
                if not session.condition.wait_for(lambda: not session.running, timeout=180):
                    session.stop(session.turn_id)
                    raise TimeoutError(session.id)
            answer = session.workspace_root / "answer"
            usage = session.workspace_root / "usage.json"
            rows.append({
                "process": json.loads(usage.read_text()) if usage.is_file() else None,
                "id": session.id, **session.current_task.timing(), **session.current_task.metrics(),
                "passed": session.current_task.status == "completed" and answer.is_file()
                and answer.read_text() == "499500" and (mode == "local" or not (session.project_root / "answer").exists()),
            })
        end = time.monotonic()
    finally:
        scheduler.shutdown()
    latencies = sorted(row["queued_seconds"] + row["execution_seconds"] for row in rows)
    return {
        "mode": mode, "workers": workers, "jobs": jobs, "passed": sum(row["passed"] for row in rows),
        "setup_s": ready - start, "elapsed_s": end - start, "tasks_per_second": jobs / (end - ready),
        "p95_s": latencies[math.ceil(jobs * 0.95) - 1], "mean_queue_s": mean(row["queued_seconds"] for row in rows),
        "pool_hits": sum(row["pool_hit"] for row in rows), "tasks": rows,
    }


def fault_test(directory: Path, image: str) -> dict:
    config = _config(directory, image, 1, False)
    session = Session(_project(directory / "fixture"), config)
    env = session.workspace.env
    try:
        if session.workspace.check(["python3", "task.py"])["returncode"]:
            raise ValueError("Initial command failed")
        session.checkpoint("manual")
        subprocess.run([env.config.executable, "rm", "-f", env.container_id], capture_output=True, check=True)
        started = time.monotonic()
        result = session.workspace.check(["cat", "answer"])
        recovery = time.monotonic() - started
        command = ["sh", "-c", "echo once >> marker; sleep 30"]
        interrupted = []
        worker = Thread(target=lambda: interrupted.append(session.workspace.check(command)))
        worker.start()
        marker = session.workspace_root / "marker"
        deadline = time.monotonic() + 10
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        subprocess.run([env.config.executable, "rm", "-f", env.container_id], capture_output=True, check=True)
        worker.join(timeout=10)
        uncertain = bool(interrupted and interrupted[0].get("extra", {}).get("uncertain"))
        exactly_once = marker.is_file() and marker.read_text() == "once\n"
        env.release()
        session.workspace_root.rename(directory / "lost")
        restored = Session.restore(session.directory, config)
        return {
            "uncertain_command": uncertain, "no_duplicate_write": exactly_once,
            "recovery_s": recovery, "rebuild": env.metrics["restarts"] == 1 and result["output"] == "499500",
            "restore": (restored.workspace_root / "answer").read_text() == "499500",
            "isolated": not (session.project_root / "answer").exists(),
        }
    finally:
        env.release()


@app.command()
def main(
    output: Path = typer.Option(..., "-o", "--output", help="New directory for raw traces and report.json."),
    image: str = typer.Option("python:3.12-slim", "--image"),
    jobs: int = typer.Option(4, min=1, max=1000),
    workers: list[int] = typer.Option([1, 2], "--workers", min=1, max=64),
    local_only: bool = typer.Option(False, "--local-only"),
) -> None:
    """Run an isolated workload. No model credentials or user repository needed."""
    output = output.resolve()
    if not local_only and (not image.strip() or not shutil.which("docker")):
        raise typer.BadParameter("A Docker image and CLI are required. Use --local-only for local execution.")
    output.mkdir(parents=True, exist_ok=False)
    report = {"image": image if not local_only else None, "runs": []}
    for count in dict.fromkeys(workers):
        for mode in (["local"] if local_only else ["local", "cold", "warm"]):
            result = load_test(output / f"{mode}-{count}", mode, count, jobs, image)
            report["runs"].append(result)
            write_json(output / "report.json", report)
            typer.echo(f"{mode} x{count}  {result['passed']}/{jobs} passed  P95 {result['p95_s']:.3f}s")
    if not local_only:
        report["faults"] = fault_test(output / "faults", image)
        write_json(output / "report.json", report)
        typer.echo(json.dumps(report["faults"]))
    if any(r["passed"] != jobs for r in report["runs"]) or False in report.get("faults", {}).values():
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
