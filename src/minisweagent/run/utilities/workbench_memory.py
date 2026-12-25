import hashlib
import json
import re
import sqlite3
import time
from collections.abc import Callable, Collection, Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

MemoryKind = Literal["fact", "decision", "experience"]


COMMON_TERMS = {
    "the",
    "and",
    "for",
    "from",
    "with",
    "this",
    "that",
    "use",
    "using",
    "run",
    "then",
    "output",
    "task",
    "code",
    "file",
    "files",
    "update",
    "change",
    "implement",
}


def project_memory_terms(text: str) -> set[str]:
    terms = set()
    for piece in re.findall(r"[a-z0-9_]{2,}|[\u3400-\u9fff]{2,}", text.casefold()):
        if piece.isascii():
            terms.add(piece)
        else:
            terms.update(piece[index : index + 2] for index in range(len(piece) - 1))
    return terms - COMMON_TERMS


def ranked_project_facts(
    task: str,
    facts: list[dict],
    check_source: Callable[[dict], str],
    visible: Collection[dict],
) -> Iterator[tuple[dict, bool]]:
    terms = project_memory_terms(task.replace("_", " ")) | project_memory_terms(task)
    ranked = []
    for fact in facts:
        if fact.get("sha256") and any(
            source["path"] == fact["path"]
            and source["sha256"] == fact["sha256"]
            and source["start_line"] <= fact["line"] <= source["end_line"]
            for source in visible
        ):
            continue
        tags = project_memory_terms(Path(fact["path"]).stem) | set(fact.get("keywords", []))
        text = f"{fact['path']} {fact['fact']}"
        overlap = len(terms & (tags | project_memory_terms(text) | project_memory_terms(text.replace("_", " "))))
        if overlap:
            ranked.append(((bool(terms & tags), overlap, fact.get("created", 0)), fact))

    checked = {}

    def current(fact: dict) -> bool:
        if not fact.get("sha256"):
            return True
        key = fact["path"], fact["sha256"]
        if key not in checked:
            checked[key] = check_source(fact)
        return checked[key] == "current"

    seen = set()
    for _, fact in sorted(ranked, key=lambda hit: hit[0], reverse=True):
        path, line = fact["path"], fact["line"]
        if (path, line) in seen:
            continue
        valid = current(fact)
        if not valid and any(row["path"] == path and row["line"] == line and current(row) for row in facts):
            continue
        seen.add((path, line))
        yield fact, valid


class UserMemory(BaseModel):
    preferences: list[str] = Field(default_factory=list)
    rules: list[str] = Field(default_factory=list)


class ProjectMemory:
    """One SQLite store per worktree, plus a separate store for global user instructions."""

    def __init__(self, workspace: Path, storage: Path, *, shared: bool = False):
        self.workspace = workspace
        self.storage = storage
        self.shared = shared

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        stat = self.workspace.stat()
        key = hashlib.sha256(f"{self.workspace}:{stat.st_dev}:{stat.st_ino}".encode()).hexdigest()
        self.storage.mkdir(parents=True, mode=0o700, exist_ok=True)
        path = self.storage / ("global.sqlite3" if self.shared else f"{key}.sqlite3")
        with closing(sqlite3.connect(path)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT, topic TEXT UNIQUE, payload TEXT, status TEXT,
                disabled INTEGER DEFAULT 0, updated REAL, previous TEXT
            )""")
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='facts'").fetchone():
                for row in db.execute("SELECT * FROM facts ORDER BY id"):
                    item = dict(row)
                    payload = dict(item, kind=item.get("kind", "fact"), scope="project", layer="project")
                    db.execute(
                        "INSERT OR REPLACE INTO memories(topic,payload,status,updated) VALUES(?,?,'active',?)",
                        (f"project:file:{item['path']}:{item['line']}", json.dumps(payload), item.get("created", 0)),
                    )
                db.execute("DROP TABLE facts")
            db.execute("DELETE FROM memories WHERE status='deleted' AND updated < ?", (time.time() - 86400,))
            yield db

    @staticmethod
    def rows(db: sqlite3.Connection) -> list[dict]:
        items = []
        for row in db.execute("SELECT * FROM memories ORDER BY updated DESC"):
            data = json.loads(row["payload"])
            data.update(
                id=row["id"],
                key=row["topic"],
                status=row["status"],
                disabled=bool(row["disabled"]),
                updated=row["updated"],
                undoable=bool(row["previous"]),
            )
            if row["previous"] not in (None, "add") and row["status"] != "deleted":
                previous = json.loads(row["previous"])
                if previous.get("revision") == "superseded":
                    data["previous_version"] = {"status": "superseded", "fact": json.loads(previous["payload"])["fact"]}
            items.append(data)
        return items

    def listing(self) -> list[dict]:
        with self.connect() as db:
            return self.rows(db)

    def save(self, key: str, item: dict, *, replace: bool = False) -> str:
        topic = item["layer"] + ":" + key
        normalized = " ".join(item["fact"].casefold().split())
        terms = project_memory_terms(normalized)
        with self.connect() as db:
            for other in self.rows(db):
                if other.get("layer") != item["layer"] or other["key"] == topic:
                    continue
                if normalized == " ".join(other["fact"].casefold().split()) or (
                    len(terms) >= 5
                    and terms == project_memory_terms(other["fact"])
                    and other["kind"] == item["kind"]
                    and other.get("path") == item.get("path")
                ):
                    return "noop"
            old = db.execute("SELECT * FROM memories WHERE topic=?", (topic,)).fetchone()
            if old:
                if old["disabled"] or old["status"] == "deleted":
                    return "noop"
                previous = json.loads(old["payload"])
                same = normalized == " ".join(previous["fact"].casefold().split())
                if not same and (not replace or previous.get("edited")):
                    return "noop"
                if (
                    same
                    and old["status"] == "active"
                    and all(previous.get(k) == item.get(k) for k in ("sha256", "environment", "kind"))
                ):
                    return "noop"
                action = "update" if same else "supersede"
                snapshot = json.dumps(dict(old) | {"previous": None, "revision": "superseded"})
                db.execute(
                    "UPDATE memories SET payload=?,status='active',updated=?,previous=? WHERE topic=?",
                    (json.dumps(item), time.time(), snapshot, topic),
                )
                return action
            db.execute(
                "INSERT INTO memories(topic,payload,status,updated,previous) VALUES(?,?,'active',?,'add')",
                (topic, json.dumps(item), time.time()),
            )
            return "add"

    def manage(self, id: int, action: str, value: str = "") -> None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM memories WHERE id=?", (id,)).fetchone()
            if not row:
                raise ValueError("记忆不存在")
            if action == "undo" and row["previous"]:
                if row["previous"] == "add":
                    db.execute("DELETE FROM memories WHERE id=?", (id,))
                    return
                state = json.loads(row["previous"])
            else:
                state = dict(row)
                state["previous"] = json.dumps(dict(row) | {"previous": None})
                if action == "delete":
                    state.update(status="deleted", payload="{}")
                elif action == "purge" and row["status"] == "deleted":
                    db.execute("DELETE FROM memories WHERE id=?", (id,))
                    return
                elif row["status"] == "deleted":
                    raise ValueError("请先恢复已删除的记忆")
                elif action in {"disable", "enable"}:
                    state["disabled"] = int(action == "disable")
                elif action == "edit" and 0 < len(value.strip()) <= 500:
                    state["payload"] = json.dumps(json.loads(row["payload"]) | {"fact": value.strip(), "edited": True})
                else:
                    raise ValueError("无效操作或内容")
            db.execute(
                """UPDATE memories SET payload=:payload,status=:status,disabled=:disabled,
                        updated=:updated,previous=:previous WHERE id=:id""",
                state | {"updated": time.time()},
            )

    def remember(self, source: dict, *, line: int, fact: str, kind: MemoryKind = "fact") -> None:
        self.save(
            f"file:{source['path']}:{line}",
            dict(
                path=source["path"],
                sha256=source["sha256"],
                line=line,
                fact=fact,
                kind=kind,
                layer="project",
                scope="project",
                created=time.time(),
            ),
            replace=True,
        )

    def facts(self) -> list[dict]:
        return [
            row
            for row in self.listing()
            if row["status"] == "active" and not row["disabled"] and row["layer"] == "project"
        ]
