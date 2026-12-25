"""Run the shared session engine in a terminal."""

import fcntl
import json
import re
import sys
from pathlib import Path

import typer

from minisweagent.run.utilities.workbench_session import _CONTINUE_TASK, Session, _storage_dir


def _print_event(event: dict) -> None:
    match event["kind"]:
        case "assistant" | "notice" | "error":
            typer.echo(event["text"])
        case "tool":
            heading = event.get("recall_heading") or f"[{event['evidence']}] {event['command']}"
            typer.echo(f"{heading} (exit {event['returncode']})")
            if audit := event.get("tool_result"):
                if audit["status"] != "ok" or audit["workspace_changed"]:
                    details = [audit["status"], audit["error_code"], *audit["affected_paths"]]
                    typer.echo("  " + " · ".join(filter(None, details)))
            text = event["text"]
            if text:
                typer.echo(text if len(text) <= 2400 else text[:1200] + "\n…\n" + text[-1200:])
            if event["error"]:
                typer.echo(event["error"])
        case "context":
            change = f"{event['before']:,} -> {event['estimated']:,} estimated input tokens"
            typer.echo(f"Context {event['request']} ({event['strategy']}): {change} / {event['limit']:,}")
            budgets = event.get("section_budgets", {})
            sections = [
                f"{name.replace('_', ' ')} {tokens:,}" + (f"/{budgets[name]:,}" if budgets.get(name) is not None else "")
                for name, tokens in event.get("section_tokens", event["categories"]).items()
            ]
            typer.echo("  " + " · ".join(sections))
        case "usage":
            typer.echo(f"Model usage: input={event['input']}, cached={event['cached']}, cost={event['reported_cost']}")
        case "summary":
            typer.echo(f"Task summary: {event['status']}")
        case "evidence_search":
            typer.echo(f"Evidence search: {event['query']} ({event['hits']} hits)")
        case "recall":
            typer.echo(f"Evidence recalled: {event['evidence']}")
        case "verification":
            typer.echo(f"Verification: {event['status']} ({event['evidence']})")
        case "finish":
            if event["text"]:
                typer.echo(event["text"])
            typer.echo(f"Turn finished: {event['reason']}")


def _run_turn(session: Session, task: str, *, yolo: bool) -> int:
    offset = len(session.events)
    session.start(task)
    exit_code = 0
    try:
        while True:
            with session.condition:
                session.condition.wait_for(lambda: len(session.events) > offset or not session.running)
                events = session.events[offset:]
                offset += len(events)
                running = session.running
                pending = session.pending if running and session.decision is None else None
            for event in events:
                _print_event(event)
                if event["kind"] == "error" or (event["kind"] == "finish" and event["reason"] != "Submitted"):
                    exit_code = 1
            if pending:
                for command in pending["commands"]:
                    typer.echo(f"  {command}")
                approved = (yolo and not any("AGENTS.md" in c for c in pending["commands"])) or typer.confirm("Approve these actions?")
                with session.condition:
                    if session.pending and session.pending["id"] == pending["id"] and session.decision is None:
                        session.decide(pending["id"], approved)
            if not running:
                break
    except (KeyboardInterrupt, typer.Abort):
        exit_code = 130
    finally:
        with session.condition:
            if session.running:
                session.stop(session.turn_id)
        session.worker.join()
    if exit_code == 130:
        typer.echo("Turn stopped. Resume with --resume " + session.id)
    else:
        timing = session.current_task.timing()
        typer.echo(f"Queued {timing['queued_seconds']}s · execution {timing['execution_seconds']}s")
        changes = session.changes_payload()
        typer.echo(f"Workspace changes: {len(changes['files'])} file(s) · verification {changes['verification']['status']}")
        for change in changes["files"]:
            typer.echo(f"  {change['status']} {change['path']}")
    return exit_code


def _review_changes(session: Session, task: str) -> None:
    changes = session.changes_payload()
    typer.echo(f"{len(changes['files'])} changed file(s)")
    for file in changes["files"]:
        typer.echo(f"{file['status']} {file['path']}")
        typer.echo(file["diff"] or "(no text diff)")
        if file["truncated"]:
            typer.echo("(truncated)")
    if changes["limited"]:
        typer.echo("Preview limited.")
    for row in changes.get("checkpoints", []):
        typer.echo(f"{row['id']}  {row['kind']}  {row['files']} files")
    if changes.get("upstream"):
        typer.echo(f"Upstream changes: {len(changes['upstream'])} · conflicts: {changes['conflicts']}")
    if task in {"/diff", "/checkpoints"}:
        return
    if not session.sandbox or "revision" not in changes:
        raise typer.BadParameter("Accept and discard require an available Docker sandbox.")
    action, _, point = task[1:].partition(" ")
    resolutions = {}
    if action == "restore":
        matches = [item["id"] for item in changes["checkpoints"] if point and item["id"].startswith(point)]
        if len(matches) != 1:
            raise typer.BadParameter("Use /restore <unique checkpoint ID or prefix>.")
        point = matches[0]
    if action == "sync":
        for name in changes["conflicts"]:
            resolutions[name] = typer.prompt(f"{name} · keep project or workspace?")
    prompts = {
        "accept": f"Apply all {changes['count']} changes to {session.project_root}?",
        "discard": "Reset the sandbox to its last baseline and remove temporary files?",
        "sync": "Merge upstream changes into this sandbox and update the baseline?",
        "restore": "Replace uncommitted sandbox contents with this checkpoint?",
    }
    if action == "checkpoint" or typer.confirm(prompts[action]):
        session.review(action, changes["revision"], point=point, resolutions=resolutions)
        typer.echo({"accept": "Changes accepted.", "discard": "Changes discarded."}.get(action, f"{action} complete."))


def run_terminal_session(
    config: dict, task: str | None, *, workspace: Path | None, resume: str | None,
    yolo: bool, exit_immediately: bool, output: Path | None,
) -> None:
    storage = _storage_dir(config) / ".terminal"
    settings = config.get("workbench", {}) | {"storage_dir": storage}
    config = config | {"workbench": settings}
    if resume is None:
        session = Session(workspace or Path.cwd().resolve(), config)
        directory = session.directory
    else:
        directory = storage / resume
        if not re.fullmatch(r"[0-9a-f]{32}", resume) or not directory.is_dir() or directory.is_symlink():
            raise typer.BadParameter("Use a terminal session ID from this storage directory.", param_hint="--resume")

    with (directory / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise typer.BadParameter("This terminal session is already open.", param_hint="--resume") from exc
        if resume is not None:
            try:
                session = Session.restore(directory, config)
            except ValueError as exc:
                raise typer.BadParameter(str(exc), param_hint="--resume") from exc
            if session is None or not session.workspace_available:
                raise typer.BadParameter("Session or workspace unavailable.", param_hint="--resume")
            if workspace is not None and workspace != session.project_root:
                raise typer.BadParameter("Resume uses the session's original workspace.", param_hint="--workspace")

        typer.echo(f"Session ID: {session.id}\nArchive: {session.directory}\nWorkspace: {session.project_root}")
        typer.echo(f"Model: {session.model_name} · backend {session.config.backend} · context {session.strategy or 'unavailable'}")
        if session.sandbox:
            typer.echo(f"Sandbox: {session.workspace_root} · /diff · /sync · /accept · /discard · /checkpoint · /checkpoints · /restore ID")
        info = session.resume_details()
        if info:
            typer.echo(f"Previous task: {info['goal']}")
            if action := info["action"]:
                typer.echo(f"Last action ({action['state']}): {action['command']}")
            for warning in info.get("warnings", []):
                typer.echo(warning)
        exit_code = 0
        try:
            if task is None:
                if info:
                    task = typer.prompt("Task (Enter to continue the saved task)", default=_CONTINUE_TASK).strip()
                else:
                    task = typer.prompt("Task (Enter to quit)", default="", show_default=False).strip()
            while task:
                if task == "/memory" or task.startswith("/memory "):
                    args = task.split(maxsplit=4)
                    if len(args) == 1:
                        items = session.memories()
                    elif len(args) >= 4 and args[3].isdigit():
                        items = session.memories(args[1], args[2], int(args[3]), args[4] if len(args) == 5 else "")
                    else:
                        raise typer.BadParameter("/memory [edit|disable|enable|delete|undo|purge global|project ID [text]]")
                    typer.echo(json.dumps(items, ensure_ascii=False, indent=2))
                elif task in {"/diff", "/accept", "/discard", "/sync", "/checkpoint", "/checkpoints"} or task.startswith("/restore "):
                    _review_changes(session, task)
                else:
                    exit_code = _run_turn(session, task, yolo=yolo)
                if exit_code == 130 or exit_immediately or not sys.stdin.isatty():
                    break
                task = typer.prompt("Next task (Enter to quit)", default="", show_default=False).strip()
        finally:
            session.cleanup()
            trajectory = directory / "trajectory.json"
            if output is not None and trajectory.is_file():
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(trajectory.read_bytes())
                typer.echo(f"Saved trajectory to {output}")
        if exit_code:
            raise typer.Exit(exit_code)
