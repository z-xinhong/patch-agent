"""Immutable file contents with bounded, per-session restore points."""

import hashlib
import json
import re
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from minisweagent.run.utilities.workbench_context import write_json
from minisweagent.run.utilities.workbench_sandbox import SessionSandbox, _copy, _fingerprint, _manifest


class CheckpointStore:
    def __init__(self, sandbox: SessionSandbox, limit: int):
        self.sandbox = sandbox
        self.limit = limit
        self.directory = sandbox.directory / "checkpoints"
        self.blobs = self.directory / "objects"
        self.blobs.mkdir(parents=True, exist_ok=True)
        self.index = self.directory / "index.json"

    def listing(self) -> list[dict]:
        return json.loads(self.index.read_text()) if self.index.exists() else []

    def _point(self, key: str) -> Path:
        if not re.fullmatch("[0-9a-f]{32}", key):
            raise ValueError("无效的检查点编号。")
        return self.directory / f"{key}.json"

    def save(self, kind: str, turn: str | None, state: dict, *, reset: bool = False) -> str:
        files = _manifest(self.sandbox.root)
        for name, (digest, _) in files.items():
            target = self.blobs / digest
            if not target.exists():
                with TemporaryDirectory(dir=self.directory) as directory:
                    temp = Path(directory) / "content"
                    _copy(self.sandbox.root / name, temp)
                    if _fingerprint(temp)[0] != digest:
                        raise ValueError(f"创建检查点期间文件发生变化：{name}")
                    temp.replace(target)
        key = uuid4().hex
        base = hashlib.sha256(json.dumps(_manifest(self.sandbox.base), sort_keys=True).encode()).hexdigest()
        write_json(self._point(key), {"files": files, "base": base, "state": state})
        entries = self.listing()
        kept = [] if reset else entries.copy()
        kept.append({"id": key, "kind": kind, "turn": turn, "created_at": time.time(), "files": len(files)})
        while len(kept) > self.limit:
            index = next((i for i, row in enumerate(kept[:-1]) if row["kind"] == "action"), 0)
            kept.pop(index)
        write_json(self.index, kept)
        if len(kept) <= len(entries):
            for row in entries:
                if row not in kept:
                    self._point(row["id"]).unlink(missing_ok=True)
            live = {digest for row in kept for digest, _ in json.loads(self._point(row["id"]).read_text())["files"].values()}
            for path in self.blobs.iterdir():
                if path.name not in live:
                    path.unlink()
        return key

    def restore(self, key: str) -> dict:
        if key not in {row["id"] for row in self.listing()}:
            raise ValueError("检查点不存在或已过期。")
        point = json.loads(self._point(key).read_text())
        base = hashlib.sha256(json.dumps(_manifest(self.sandbox.base), sort_keys=True).encode()).hexdigest()
        if base != point["base"]:
            raise ValueError("审核基线已变化，无法恢复旧检查点。")
        with TemporaryDirectory(dir=self.directory) as directory:
            for name, (digest, mode) in point["files"].items():
                if Path(name).is_absolute() or ".." in Path(name).parts or not re.fullmatch("[0-9a-f]{64}", digest):
                    raise ValueError("检查点文件路径无效。")
                target = Path(directory) / name
                _copy(self.blobs / digest, target)
                if _fingerprint(target)[0] != digest:
                    raise ValueError(f"检查点文件校验失败：{name}")
                target.chmod(mode & 0o777)
            self.sandbox.replace_workspace(Path(directory))
        return point["state"]
