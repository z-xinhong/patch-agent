"""Run Patch Agent in a persistent terminal session."""

from pathlib import Path
from typing import Annotated

import typer

from minisweagent.run.utilities.terminal_session import run_terminal_session
from minisweagent.run.utilities.workbench_session import get_workbench_config
from minisweagent.utils.serialize import UNSET, recursive_merge

_HELP_TEXT = "Run Patch Agent in your local environment."
_CONFIG_SPEC_HELP_TEXT = "YAML files, built-in config names, or key=value overrides, merged left to right."

app = typer.Typer(rich_markup_mode="rich")


# fmt: off
@app.command(help=_HELP_TEXT)
def main(
    model_name: str | None = typer.Option(None, "-m", "--model", help="Model to use",),
    model_class: str | None = typer.Option(None, "--model-class", help="Model class to use (e.g., 'litellm' or 'minisweagent.models.litellm_model.LitellmModel')", rich_help_panel="Advanced"),
    session: Annotated[bool, typer.Option("--session", help="Compatibility flag. The terminal always uses a persistent Patch Agent session.")] = False,
    resume: Annotated[str | None, typer.Option("--resume", help="Resume a terminal session by its printed ID.")] = None,
    workspace: Annotated[Path | None, typer.Option("-w", "--workspace", exists=True, file_okay=False, resolve_path=True, help="Workspace for a persistent session.")] = None,
    task: str | None = typer.Option(None, "-t", "--task", help="Task/problem statement", show_default=False),
    yolo: bool = typer.Option(False, "-y", "--yolo", help="Auto-approve actions that would prompt for confirmation."),
    cost_limit: float | None = typer.Option(None, "-l", "--cost-limit", help="Cost limit. Set to 0 to disable."),
    config_spec: list[str] = typer.Option([], "-c", "--config", help=_CONFIG_SPEC_HELP_TEXT),
    output: Path | None = typer.Option(None, "-o", "--output", help="Export the trajectory to this file."),
    exit_immediately: bool = typer.Option(False, "--exit-immediately", help="Exit immediately when the agent wants to finish instead of prompting.", rich_help_panel="Advanced"),
) -> None:
    # fmt: on
    config = recursive_merge(get_workbench_config(config_spec), {
        "agent": {"cost_limit": cost_limit if cost_limit is not None else UNSET},
        "model": {"model_class": model_class or UNSET, "model_name": model_name or UNSET},
    })
    run_terminal_session(
        config, task or config.get("run", {}).get("task"), workspace=workspace, resume=resume,
        yolo=yolo, exit_immediately=exit_immediately, output=output,
    )


if __name__ == "__main__":
    app()
