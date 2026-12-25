"""Persistent working copy and review baseline for one Docker session."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from minisweagent.run.utilities.workbench_changes import WorkspaceSnapshot, _IGNORED_DIRS, _workspace_files
from minisweagent.run.utilities.workbench_context import write_json

_EXCLUDED = _IGNORED_DIRS | {".ssh", ".aws", ".gnupg", ".netrc", ".npmrc", "id_rsa", "id_ed25519"}


def _excluded(path: Path) -> bool:
    return any(part in _EXCLUDED or part.startswith(".env") or part.endswith((".pem", ".key")) for part in path.parts)


def _fingerprint(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest(), path.stat().st_mode & 0o777


def _manifest(root: Path) -> dict:
    if not root.is_dir() or root.resolve() != root:
        raise ValueError(f"沙箱目录不可用：{root}")
    return {
        str(path.relative_to(root)): _fingerprint(path)
        for path in _workspace_files(root)
        if not _excluded(path.relative_to(root)) and path.is_file() and path.resolve() == path
    }


def _copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    target.chmod(source.stat().st_mode & 0o777)


class SessionSandbox:
    def __init__(self, project: Path, directory: Path):
        self.project = project
        self.directory = directory / ".sandbox"
        self.base = self.directory / "base"
        self.root = self.directory / "workspace"
        self.journal = self.directory / "rollback.json"

    def _project_identity(self) -> list:
        stat = self.project.stat()
        return [str(self.project), stat.st_dev, stat.st_ino]

    def create(self) -> None:
        self.base.mkdir(parents=True)
        (self.directory / "project.json").write_text(json.dumps(self._project_identity()))
        for path in _workspace_files(self.project):
            relative = path.relative_to(self.project)
            if not _excluded(relative) and path.resolve() == path and path.is_file():
                _copy(path, self.base / relative)
        shutil.copytree(self.base, self.root)

    def _changes(self) -> tuple[dict, dict, dict, list[str], str]:
        before, after = _manifest(self.base), _manifest(self.root)
        names = sorted(name for name in before.keys() | after.keys() if before.get(name) != after.get(name))
        project = _manifest(self.project) if self.project.is_dir() and self.project.resolve() == self.project else {}
        revision = hashlib.sha256(json.dumps([before, after, project], sort_keys=True).encode()).hexdigest()
        return before, after, project, names, revision

    def preview(self) -> dict:
        before, after, project, names, revision = self._changes()
        upstream = sorted(n for n in before.keys() | project.keys() if before.get(n) != project.get(n))
        conflicts = [
            n for n in upstream if n in names and project.get(n) != after.get(n)
            and self._merge(n, before, after, project) is None
        ]

        def snapshot(root: Path, manifest: dict) -> WorkspaceSnapshot:
            result = WorkspaceSnapshot.capture(root, paths=[root / name for name in names[:100] if name in manifest])
            for name, (_, content) in result.files.items():
                result.files[name] = (str(manifest[name]), content)
            return result

        old, new = snapshot(self.base, before), snapshot(self.root, after)
        files = old.changes(new)
        project_changes = {
            item["path"]: item for item in old.changes(snapshot(self.project, project))
        }
        for item in files:
            if item["path"] in project_changes:
                item["upstream"] = project_changes[item["path"]]
        for name in names[100:]:
            status = "added" if name not in before else "deleted" if name not in after else "modified"
            files.append({"path": name, "status": status, "diff": None, "truncated": True})
        return {
            "files": files, "limited": old.limited or new.limited or len(names) > 100,
            "revision": revision, "count": len(names), "upstream": upstream, "conflicts": conflicts,
        }

    def _merge(self, name: str, before: dict, after: dict, project: dict) -> tuple[bytes, int] | None:
        if not all(name in files for files in (before, after, project)) or not shutil.which("git"):
            return None
        paths = [root / name for root in (self.root, self.base, self.project)]
        if any(p.stat().st_size > 2_000_000 or b"\0" in p.read_bytes() for p in paths):
            return None
        old, local, remote = (files[name][1] for files in (before, after, project))
        if len({old, local, remote}) == 3:
            return None
        result = subprocess.run(["git", "merge-file", "-p", *paths], capture_output=True, cwd=self.directory)
        if result.returncode == 0:
            return result.stdout, remote if local == old else local
        return None

    def _check_project(self) -> None:
        if not self.project.is_dir() or self.project.resolve() != self.project:
            raise ValueError("原项目目录不可用。")
        if self._project_identity() != json.loads((self.directory / "project.json").read_text()):
            raise ValueError("原项目目录已被替换。")

    def _target(self, tree: str, name: str) -> Path:
        root = {"project": self.project, "base": self.base, "workspace": self.root}[tree]
        path = root / name
        if (_excluded(Path(name)) or Path(name).is_absolute() or ".." in Path(name).parts
                or path.resolve() != path or path.is_symlink() or (path.exists() and not path.is_file())):
            raise ValueError(f"路径冲突：{name}")
        if any(parent.exists() and not parent.is_dir() for parent in path.parents):
            raise ValueError(f"目录冲突：{name}")
        return path

    @staticmethod
    def _replace(target: Path, source: Path | None) -> None:
        if source is None:
            target.unlink(missing_ok=True)
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as temp:
            staged = Path(temp) / "file"
            _copy(source, staged)
            staged.replace(target)

    def recover_review(self) -> None:
        if not self.journal.exists():
            return
        self._check_project()
        data = json.loads(self.journal.read_text())
        backup = self.directory / data["backup"]
        if backup.parent != self.directory or not backup.name.startswith("backup-") or backup.is_symlink():
            raise ValueError("无效的审核备份目录。")
        for row in reversed(data["updates"]):
            tree, name, old, new = row
            target = self._target(tree, name)
            current = list(_fingerprint(target)) if target.exists() else None
            if current == old:
                continue
            if current != new:
                raise ValueError(f"回滚时发现外部修改，备份已保留：{name}")
            original = backup / tree / name
            if old and (original.resolve() != original or list(_fingerprint(original)) != old):
                raise ValueError(f"备份校验失败：{name}")
            self._replace(target, original if old else None)
        self.journal.unlink()
        shutil.rmtree(backup)

    def _commit(self, updates: list[tuple], manifests: dict) -> None:
        backup = self.directory / f"backup-{uuid4().hex}"
        backup.mkdir()
        rows = []
        staged = []
        try:
            for tree, name, source in updates:
                target = self._target(tree, name)
                old = manifests[tree].get(name)
                if (_fingerprint(target) if target.exists() else None) != old:
                    raise ValueError(f"文件已变化，请刷新：{name}")
                if source == self.project / name:
                    new = manifests["project"][name]
                elif source == self.root / name:
                    new = manifests["workspace"][name]
                else:
                    new = _fingerprint(source) if source else None
                if new == old:
                    continue
                snapshot = None
                if source:
                    snapshot = backup / "staged" / tree / name
                    _copy(source, snapshot)
                if old:
                    _copy(target, backup / tree / name)
                    if _fingerprint(backup / tree / name) != old:
                        raise ValueError(f"备份期间文件已变化：{name}")
                rows.append((tree, name, old, new))
                staged.append(snapshot)
            write_json(self.journal, {"backup": backup.name, "updates": rows})
            for source, (tree, name, old, new) in zip(staged, rows):
                target = self._target(tree, name)
                if (_fingerprint(target) if target.exists() else None) != old or (
                    _fingerprint(source) if source else None
                ) != new:
                    raise ValueError(f"文件已变化，请刷新：{name}")
                self._replace(target, source)
            self.journal.unlink()
        finally:
            if self.journal.exists():
                self.recover_review()
            elif backup.exists():
                shutil.rmtree(backup)

    def review(self, action: str, revision: str, resolutions: dict | None = None) -> None:
        self.recover_review()
        before, after, project, names, current = self._changes()
        if revision != current:
            raise ValueError("沙箱或项目已变化，请刷新 Diff。")
        if action == "discard":
            self.replace_workspace(self.base)
            return
        if action not in {"sync", "accept"}:
            raise ValueError("请选择同步、接受或丢弃。")
        self._check_project()
        updates = []
        upstream = {n for n in before.keys() | project.keys() if before.get(n) != project.get(n)}
        with TemporaryDirectory(dir=self.directory) as temp:
            for name in sorted(upstream | set(names)):
                local = self._target("workspace", name)
                source = local if name in after else None
                target = self._target("project", name)
                remote = target if name in project else None
                if name in upstream:
                    if name not in names or project.get(name) == after.get(name):
                        source = remote
                    else:
                        choice = (resolutions or {}).get(name)
                        if choice == "project" and action == "sync":
                            source = remote
                        elif choice != "workspace" or action != "sync":
                            merged = self._merge(name, before, after, project)
                            if merged is None:
                                raise ValueError(f"原项目文件已变化，需先解决冲突：{name}")
                            source = Path(temp) / name
                            source.parent.mkdir(parents=True, exist_ok=True)
                            source.write_bytes(merged[0])
                            source.chmod(merged[1])
                    updates.append(("workspace", name, source))
                if action == "accept" and name in names:
                    updates.append(("project", name, source))
                if action == "accept" or name in upstream:
                    updates.append(("base", name, source if action == "accept" else remote))
            if self._changes()[-1] != revision:
                raise ValueError("合并期间文件已变化，请刷新。")
            self._commit(updates, {"base": before, "workspace": after, "project": project})

    def replace_workspace(self, source: Path) -> None:
        with TemporaryDirectory(dir=self.directory) as temp:
            replacement = Path(temp) / "workspace"
            shutil.copytree(source, replacement)
            old = self.directory / "previous"
            if self.root.exists():
                if old.exists():
                    shutil.rmtree(old)
                self.root.rename(old)
            replacement.rename(self.root)
            if old.exists():
                shutil.rmtree(old)
