"""Run the local browser workbench."""

import fcntl
import json
import logging
import mimetypes
import shutil
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import typer

from minisweagent.models import get_model_name
from minisweagent.run.utilities.workbench_context import ContextConfig
from minisweagent.run.utilities.workbench_lifecycle import WorkspaceCommands
from minisweagent.run.utilities.workbench_scheduler import TaskScheduler
from minisweagent.run.utilities.workbench_session import Session, _storage_dir, get_workbench_config
from minisweagent.run.utilities.workbench_workspace import WorkbenchConfig

app = typer.Typer()
_ASSETS = Path(__file__).with_name("workbench_assets")
_LOGGER = logging.getLogger(__name__)


class WorkbenchServer(ThreadingHTTPServer):
    def __init__(self, port: int, workspace: Path, config: dict):
        settings = WorkbenchConfig.model_validate({"storage_dir": _storage_dir(config), **config.get("workbench", {})})
        self.scheduler = TaskScheduler(settings.max_workers, settings.runtime)
        self.workspace = workspace
        self.config = config
        self.sessions: dict[str, Session] = {}
        self.lock = Lock()
        self.closing = False
        storage = _storage_dir(config)
        storage.mkdir(parents=True, exist_ok=True)
        self.storage_lock = (storage / ".workbench.lock").open("a")
        fcntl.flock(self.storage_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        super().__init__(("127.0.0.1", port), WorkbenchHandler)
        self.commands = WorkspaceCommands()
        for directory in _storage_dir(config).glob("*"):
            if directory.name.startswith(".") or not directory.is_dir() or directory.is_symlink():
                continue
            try:
                session = Session.restore(directory, config)
            except (ValueError, OSError, KeyError, TypeError, ImportError) as exc:
                _LOGGER.warning("Could not load workbench session %s: %s", directory.name, exc)
                continue
            if session is not None:
                self.register(session)
        for session in self.sessions.values():
            session.resume_after_crash()

    def server_close(self) -> None:
        with self.lock:
            self.closing = True
            sessions = list(self.sessions.values())
        super().server_close()
        self.scheduler.shutdown()
        for session in sessions:
            if not session.running:
                session.cleanup()
        self.storage_lock.close()

    def register(self, session: Session) -> None:
        session.scheduler = self.scheduler
        session.commands = self.commands
        self.sessions[session.id] = session
        self.scheduler.prewarm(session)

    def start_turn(self, session: Session, task: str, priority: int = 0) -> None:
        with self.lock:
            if self.closing:
                raise ValueError("工作台正在关闭。")
            if self.sessions.get(session.id) is not session:
                raise ValueError("找不到此会话。")
            session.start(task, priority)

    def delete_session(self, session: Session) -> None:
        with self.lock, session.condition:
            if self.sessions.get(session.id) is not session:
                raise ValueError("找不到此会话。")
            if session.running:
                raise ValueError("请先停止这条会话正在运行的请求。")
            if session.directory.parent != _storage_dir(self.config) or session.directory.is_symlink():
                raise ValueError("这个目录不在工作台会话存储中。")
            self.scheduler.drop(session.id)
            removed = session.directory.with_name(f".deleted-{session.id}-{uuid4().hex}")
            session.directory.rename(removed)
            del self.sessions[session.id]
        session.cleanup()
        shutil.rmtree(removed)


class WorkbenchHandler(BaseHTTPRequestHandler):
    server: WorkbenchServer

    def log_message(self, format: str, *args) -> None:
        pass

    @property
    def host(self) -> str:
        return f"127.0.0.1:{self.server.server_port}"

    def respond(self, status: int, data: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
        )
        self.end_headers()
        self.wfile.write(data)

    def respond_json(self, status: int, data: dict) -> None:
        self.respond(status, json.dumps(data).encode(), "application/json; charset=utf-8")

    def do_GET(self) -> None:
        if self.headers.get("Host") != self.host:
            self.respond_json(403, {"error": "请使用终端显示的本地地址。"})
            return
        url = urlsplit(self.path)
        if asset := {"/": "index.html", "/app.js": "app.js", "/style.css": "style.css"}.get(url.path):
            content_type = mimetypes.guess_type(asset)[0] or "text/plain"
            self.respond(200, (_ASSETS / asset).read_bytes(), f"{content_type}; charset=utf-8")
            return
        if url.path == "/api/runtime":
            self.respond_json(200, self.server.scheduler.stats() | self.server.scheduler.metrics())
            return
        if url.path == "/api/sessions":
            with self.server.lock:
                sessions = sorted((session.listing() for session in self.server.sessions.values()),
                                  key=lambda session: session["updated_at"])
            self.respond_json(200, {
                "workspace": str(self.server.workspace), "sessions": sessions, "scheduler": self.server.scheduler.stats(),
            })
            return
        parts = url.path.removeprefix("/api/sessions/").split("/") if url.path.startswith("/api/sessions/") else [""]
        with self.server.lock:
            session = self.server.sessions.get(parts[0])
        if session is None:
            self.respond_json(404, {"error": "找不到此会话。"})
        elif len(parts) == 1:
            raw_offset = parse_qs(url.query).get("since", ["0"])[0]
            offset = int(raw_offset) if raw_offset.isascii() and raw_offset.isdecimal() and len(raw_offset) <= 10 else 0
            self.respond_json(200, session.view(offset))
        elif parts[1:] == ["changes"]:
            self.respond_json(200, session.changes_payload())
        elif len(parts) == 3 and parts[1] == "evidence":
            query = parse_qs(url.query)
            try:
                start = int(query.get("start", ["1"])[0])
                end = int(query["end"][0]) if "end" in query else None
                result = session.redactor.clean(session.evidence.recall(parts[2], start, end))
            except (ValueError, OSError) as exc:
                self.respond_json(400, {"error": str(exc)})
            else:
                self.respond_json(200, result)
        else:
            self.respond_json(404, {"error": "找不到此接口。"})

    def do_POST(self) -> None:
        if self.headers.get("Host") != self.host or self.headers.get("Origin") != f"http://{self.host}":
            self.respond_json(403, {"error": "只接受工作台页面发出的请求。"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 128_000 or self.headers.get_content_type() != "application/json":
                raise ValueError("请求必须是有效的 JSON。")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("请求必须是 JSON 对象。")
            result = self.handle_post(urlsplit(self.path).path, data)
        except (ValueError, OSError) as exc:
            self.respond_json(400, {"error": str(exc)})
            return
        self.respond_json(200, result)

    def handle_post(self, path: str, data: dict) -> dict:
        if path == "/api/sessions":
            workspace = data.get("workspace")
            if not isinstance(workspace, str) or not workspace.strip():
                raise ValueError("请输入工作区目录。")
            root = Path(workspace.strip()).expanduser().resolve()
            if not root.is_dir():
                raise ValueError(f"目录不存在：{root}")
            session = Session(root, self.server.config)
            with self.server.lock:
                self.server.register(session)
            return session.view()
        parts = path.split("/")
        if len(parts) != 5 or parts[1:3] != ["api", "sessions"]:
            raise ValueError("找不到此接口。")
        with self.server.lock:
            session = self.server.sessions.get(parts[3])
        if session is None:
            raise ValueError("找不到此会话。")
        if parts[4] == "messages":
            task = data.get("message")
            if not isinstance(task, str) or not task.strip():
                raise ValueError("请输入需求。")
            self.server.start_turn(session, task.strip(), data.get("priority", 0))
        elif parts[4] == "stop":
            turn_id = data.get("turn_id")
            if not isinstance(turn_id, str):
                raise ValueError("缺少本轮请求编号。")
            session.stop(turn_id)
        elif parts[4] == "delete":
            self.server.delete_session(session)
        elif parts[4] == "prewarm":
            with self.server.lock, session.condition:
                if self.server.sessions.get(session.id) is not session or session.running:
                    raise ValueError("只能预热空闲会话。")
                session._initialize()
                if not self.server.scheduler.prewarm(session):
                    raise ValueError("预热名额或资源不足，或已预热。")
        elif parts[4] in {"accept", "discard", "sync", "checkpoint", "restore"}:
            with self.server.lock:
                if self.server.sessions.get(session.id) is not session:
                    raise ValueError("找不到此会话。")
                session.review(parts[4], data.get("revision", ""), point=data.get("point", ""),
                               resolutions=data.get("resolutions"))
        elif parts[4] == "memory":
            return {"items": session.memories(data.get("action", "list"), data.get("scope", "project"),
                                              data.get("id", 0), data.get("value", ""))}
        elif parts[4] == "context":
            with self.server.lock:
                if self.server.sessions.get(session.id) is not session:
                    raise ValueError("找不到此会话。")
                session.apply_startup_context()
                return {"ok": True, "context_settings": session.context_settings()}
        elif parts[4] == "approval":
            approval_id, approved = data.get("id"), data.get("approved")
            if not isinstance(approval_id, str) or not isinstance(approved, bool):
                raise ValueError("请选择批准或拒绝。")
            session.decide(approval_id, approved)
        else:
            raise ValueError("找不到此接口。")
        return {"ok": True}


@app.command()
def main(
    workspace: Path = typer.Option(Path.cwd(), "--workspace", "-w", exists=True, file_okay=False, resolve_path=True),
    config_spec: list[str] = typer.Option([], "--config", "-c", help="YAML files or key=value overrides."),
    port: int = typer.Option(8765, "--port", min=0, max=65535),
) -> None:
    """Start the local Web interface for Patch Agent."""
    config = get_workbench_config(config_spec)
    get_model_name(config=config.get("model", {}))
    context = ContextConfig.model_validate(config.get("workbench", {}).get("context", {}))
    with WorkbenchServer(port, workspace, config) as server:
        typer.echo(f"Workbench: http://127.0.0.1:{server.server_port}")
        typer.echo(f"Concurrent tasks: {server.scheduler.max_workers}")
        thresholds = " / ".join(
            f"{ratio * 100:g}%" for ratio in (context.soft_threshold, context.hard_threshold, context.summary_threshold)
        )
        typer.echo(f"New session context: {context.strategy}, {context.input_limit:,} input tokens, {thresholds}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    app()
