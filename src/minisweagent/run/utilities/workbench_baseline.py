"""Read-only workspace facts, independent of chat history and prompt formatting."""

from dataclasses import dataclass, field
from pathlib import Path
from shutil import which
from subprocess import run
from time import time

_MANIFESTS = {
    "pyproject.toml": "Python", "requirements.txt": "Python", "pytest.ini": "Python",
    "package.json": "Node.js", "Cargo.toml": "Rust", "go.mod": "Go", "pom.xml": "Java",
}
_DOCS = ("README.md", *_MANIFESTS, "Makefile", "justfile")


@dataclass(frozen=True)
class WorkspaceContext:
    cwd: str
    repo_root: str = ""
    branch: str = ""
    default_branch: str = ""
    status: str = ""
    recent_commits: str = ""
    directories: tuple[str, ...] = ()
    documents: tuple[tuple[str, str], ...] = ()
    rules: str = ""
    sampled_at: float = field(default_factory=time, compare=False)

    @property
    def stack(self) -> list[str]:
        return list(dict.fromkeys(_MANIFESTS[name] for name, _ in self.documents if name in _MANIFESTS))

    def overview(self) -> dict:
        return {
            "sampled_at": self.sampled_at, "cwd": self.cwd, "repo_root": self.repo_root, "branch": self.branch,
            "default_branch": self.default_branch, "status": self.status, "recent_commits": self.recent_commits,
            "directories": self.directories, "stack": self.stack,
            "documents": [name for name, _ in self.documents], "has_rules": bool(self.rules),
        }

    @staticmethod
    def read_rules(root: Path) -> str:
        rules = root / "AGENTS.md"
        return rules.read_text(encoding="utf-8") if not rules.is_symlink() and rules.is_file() else ""

    @classmethod
    def capture(cls, root: Path, *, sandbox: bool = False) -> "WorkspaceContext":
        git = None if sandbox or (root / ".git").is_symlink() else which("git")

        def read_git(*args: str, fallback: str = "") -> str:
            result = run(
                [git, "--no-optional-locks", "-c", "core.fsmonitor=false", *args],
                cwd=root, capture_output=True, encoding="utf-8", errors="replace",
            )
            return result.stdout.rstrip() if result.returncode == 0 else fallback

        # Never expand the file tools' scope to a parent repository.
        repo = read_git("rev-parse", "--show-toplevel") if git else ""
        facts = {}
        if repo:
            facts = {
                "branch": read_git("symbolic-ref", "--short", "-q", "HEAD") or "detached HEAD",
                "default_branch": read_git("symbolic-ref", "--short", "-q", "refs/remotes/origin/HEAD").removeprefix("origin/"),
                "status": read_git("status", "--short", "--ignore-submodules=all", "--", ".", fallback="unavailable")[:1200],
                "recent_commits": read_git("log", "-5", "--oneline", "--no-show-signature", "--", ".")[:600],
            }

        documents = []
        for name in _DOCS:
            path = root / name
            if path.is_symlink() or not path.is_file():
                continue
            with path.open(encoding="utf-8", errors="replace") as stream:
                excerpt = stream.read(640)
            if "\0" not in excerpt:
                documents.append((name, excerpt.strip()))
        directories = sorted(
            path.name for path in root.iterdir()
            if not path.name.startswith(".") and path.name not in {"node_modules", "__pycache__"}
            and not path.is_symlink() and path.is_dir()
        )
        return cls(
            cwd="/workspace" if sandbox else str(root), repo_root=repo, **facts,
            directories=tuple(directories[:30]), documents=tuple(documents),
            rules=cls.read_rules(root),
        )
