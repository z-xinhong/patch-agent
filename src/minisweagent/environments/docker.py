import json
import logging
import os
import platform
import shlex
import subprocess
import time
import uuid
from pathlib import Path
from threading import Event
from typing import Any

from pydantic import BaseModel

from minisweagent.environments.local import CommandCancelled, _run
from minisweagent.exceptions import Submitted
from minisweagent.utils.serialize import recursive_merge


class DockerEnvironmentConfig(BaseModel):
    image: str
    cwd: str = "/"
    """Working directory in which to execute commands."""
    env: dict[str, str] = {}
    """Environment variables to set in the container."""
    forward_env: list[str] = []
    """Environment variables to forward to the container.
    Variables are only forwarded if they are set in the host environment.
    In case of conflict with `env`, the `env` variables take precedence.
    """
    timeout: int = 30
    """Timeout for executing commands in the container."""
    executable: str = os.getenv("MSWEA_DOCKER_EXECUTABLE", "docker")
    """Path to the docker/container executable."""
    run_args: list[str] = ["--rm"]
    """Additional arguments to pass to the docker/container executable.
    Default is ["--rm"], which removes the container after it exits.
    """
    container_timeout: str = "2h"
    """Max duration to keep container running. Uses the same format as the sleep command."""
    pull_timeout: int = 120
    """Timeout in seconds for pulling images."""
    interpreter: list[str] = ["bash", "-lc"]
    interrupt_container_on_timeout: bool = False
    """Interpreter to use to execute commands. Default is ["bash", "-lc"].
    The actual command will be appended as argument to this. Override this to e.g., modify shell flags
    (e.g., to remove the `-l` flag to disable login shell) or to use python instead of bash to interpret commands.
    """


class DockerEnvironment:
    def __init__(
        self,
        *,
        config_class: type = DockerEnvironmentConfig,
        logger: logging.Logger | None = None,
        lazy: bool = False,
        recovery_limit: int = 0,
        lease: Path | None = None,
        **kwargs,
    ):
        """This class executes bash commands in a Docker container using direct docker commands.
        See `DockerEnvironmentConfig` for keyword arguments.
        """
        self.logger = logger or logging.getLogger("minisweagent.environment")
        self.container_id: str | None = None
        self.container_unsafe = False
        self.recovery_limit = recovery_limit
        self.lease = lease
        self.reset_metrics()
        self.config = config_class(**kwargs)
        if not lazy:
            self._start_container()

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return recursive_merge(self.config.model_dump(), platform.uname()._asdict(), kwargs)

    def serialize(self) -> dict:
        return {
            "info": {
                "config": {
                    "environment": self.config.model_dump(mode="json"),
                    "environment_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                }
            }
        }

    @staticmethod
    def reap(lease: Path) -> None:
        if not lease.is_file() or lease.is_symlink():
            return
        data = json.loads(lease.read_text())
        if Path(f"/proc/{int(data['pid'])}").exists():
            return
        token = uuid.UUID(data["token"]).hex
        executable = DockerEnvironmentConfig(image="").executable
        result = subprocess.run(
            [executable, "ps", "-aq", "--filter", f"label=mini.workbench={token}"],
            capture_output=True, text=True, timeout=10, check=True,
        )
        for container in result.stdout.split():
            subprocess.run([executable, "rm", "-f", container], capture_output=True, check=True, timeout=15)
        lease.unlink()

    def reset_metrics(self) -> None:
        self.metrics = {"starts": 0, "restarts": 0, "startup_ms": 0.0, "release_ms": 0.0, "lost_commands": 0}

    def healthy(self) -> bool:
        if not self.container_id:
            return False
        result = subprocess.run(
            [self.config.executable, "inspect", "--format", "{{.State.Running}}", self.container_id],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode and "no such" not in result.stderr.lower():
            raise RuntimeError(result.stderr.strip())
        return result.stdout.strip() == "true"

    def ensure_ready(self) -> None:
        if self.container_id and not self.healthy():
            if self.metrics["restarts"] >= self.recovery_limit:
                raise RuntimeError("Container lost, recovery limit reached. Inspect the workspace before continuing.")
            self.release()
            self.metrics["restarts"] += 1
        if not self.container_id:
            self._start_container()

    def _start_container(self, *, mounts: tuple[str, ...] = (), command: list[str] | None = None) -> None:
        """Start the Docker container and return the container ID."""
        started = time.monotonic()
        container_name = f"minisweagent-{uuid.uuid4().hex[:8]}"
        cmd = [
            self.config.executable,
            "run",
            "-d",
            "--name",
            container_name,
            "-w",
            self.config.cwd,
            *self.config.run_args,
            *mounts,
            self.config.image,
            *(command or ["sleep", self.config.container_timeout]),
        ]
        if self.lease:
            token = uuid.uuid4().hex
            temp = self.lease.with_suffix(".tmp")
            temp.write_text(json.dumps({"pid": os.getpid(), "token": token}))
            temp.replace(self.lease)
            cmd[3:3] = ["--label", f"mini.workbench={token}"]
        self.logger.debug(f"Starting container with command: {shlex.join(cmd)}")
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=self.config.pull_timeout,  # docker pull might take a while
            check=True,
        )
        self.logger.info(f"Started container {container_name} with ID {result.stdout.strip()}")
        self.container_id = result.stdout.strip()
        self.metrics["starts"] += 1
        self.metrics["startup_ms"] += round((time.monotonic() - started) * 1000, 2)

    def execute(
        self, action: dict, cwd: str = "", *,
        timeout: int | None = None, check_submission: bool = True, cancel_event: Event | None = None,
    ) -> dict[str, Any]:
        """Execute a command in the Docker container and return the result as a dict."""
        command = action.get("command", "")
        cwd = cwd or self.config.cwd
        if self.container_unsafe:
            return {
                "output": "", "returncode": -1,
                "exception_info": "The previous container could not be stopped. Reopen the session before running commands.",
                "extra": {"exception_type": "ContainerCleanupFailed"},
            }
        if cancel_event is not None and cancel_event.is_set():
            return {"output": "", "returncode": -1, "exception_info": "Command cancelled."}
        previous = self.metrics["restarts"]
        if self.config.interrupt_container_on_timeout:
            self.ensure_ready()
        elif not self.container_id:
            self._start_container()
        assert self.container_id, "Container not started"

        cmd = [self.config.executable, "exec", "-w", cwd]
        for key in self.config.forward_env:
            if (value := os.getenv(key)) is not None:
                cmd.extend(["-e", f"{key}={value}"])
        for key, value in self.config.env.items():
            cmd.extend(["-e", f"{key}={value}"])
        cmd.extend([self.container_id, *self.config.interpreter, command])

        try:
            result = _run(cmd, None, None, timeout or self.config.timeout, cancel_event)
            output = {"output": result.stdout, "returncode": result.returncode, "exception_info": ""}
        except Exception as e:
            interrupted = isinstance(e, CommandCancelled) or (
                self.config.interrupt_container_on_timeout and isinstance(e, subprocess.TimeoutExpired)
            )
            if interrupted:
                try:
                    subprocess.run(
                        [self.config.executable, "rm", "-f", self.container_id],
                        check=True, timeout=15, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                    )
                except (OSError, subprocess.SubprocessError):
                    self.container_unsafe = True
                else:
                    self.container_id = None
                    if self.lease:
                        self.lease.unlink(missing_ok=True)
            raw_output = getattr(e, "output", None)
            raw_output = (
                raw_output.decode("utf-8", errors="replace") if isinstance(raw_output, bytes) else (raw_output or "")
            )
            output = {
                "output": raw_output,
                "returncode": -1,
                "exception_info": f"An error occurred while executing the command: {e}",
                "extra": {"exception_type": type(e).__name__, "exception": str(e)},
            }
            if self.container_unsafe:
                output["extra"]["container_cleanup_failed"] = True
        if self.config.interrupt_container_on_timeout and self.container_id and not self.container_unsafe:
            if output["returncode"] and not self.healthy():
                self.metrics["lost_commands"] += 1
                output["extra"] = output.get("extra", {}) | {"uncertain": True}
                output["exception_info"] = "Container disappeared. Effects unknown. Inspect files before retrying."
            elif self.metrics["restarts"] != previous:
                output["extra"] = output.get("extra", {}) | {"container_rebuilt": True}
        if check_submission:
            self._check_finished(output)
        return output

    def _check_finished(self, output: dict):
        """Raises Submitted if the output indicates task completion."""
        lines = output.get("output", "").lstrip().splitlines(keepends=True)
        if lines and lines[0].strip() == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" and output["returncode"] == 0:
            submission = "".join(lines[1:])
            raise Submitted(
                {
                    "role": "exit",
                    "content": submission,
                    "extra": {"exit_status": "Submitted", "submission": submission},
                }
            )

    def release(self) -> None:
        if self.container_id:
            started = time.monotonic()
            result = subprocess.run(
                [self.config.executable, "rm", "-f", self.container_id], capture_output=True, text=True, timeout=15,
            )
            if result.returncode and "no such" not in result.stderr.lower():
                raise ValueError(result.stderr.strip())
            self.container_id = None
            self.container_unsafe = False
            if self.lease:
                self.lease.unlink(missing_ok=True)
            self.metrics["release_ms"] += round((time.monotonic() - started) * 1000, 2)

    def cleanup(self):
        """Stop and remove the Docker container."""
        if getattr(self, "container_id", None) is not None:  # if init fails early, container_id might not be set
            cmd = f"(timeout 60 {self.config.executable} stop {self.container_id} || {self.config.executable} rm -f {self.container_id}) >/dev/null 2>&1 &"
            subprocess.Popen(cmd, shell=True)

    def __del__(self):
        """Cleanup container when object is destroyed."""
        self.cleanup()
