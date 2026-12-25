"""Consolidate explicit instructions and evidence from a single completed task."""

from __future__ import annotations

import hashlib
import json
import platform
import re
import time
from typing import TYPE_CHECKING, Literal

import yaml
from pydantic import BaseModel, Field

from minisweagent.config import builtin_config_dir
from minisweagent.run.utilities.workbench_context import WorkbenchModel
from minisweagent.run.utilities.workbench_lifecycle import check_cancelled
from minisweagent.run.utilities.workbench_memory import UserMemory, project_memory_terms
from minisweagent.run.utilities.workbench_prompt import data_message

if TYPE_CHECKING:
    from minisweagent.run.utilities.workbench_session import Session
    from minisweagent.run.utilities.workbench_task import TaskRun

_DURATION = re.compile(
    r"以后|今后|记住|默认|始终|每次|统一|长期|我喜欢|我习惯|always|never|remember|prefer|from now on|by default", re.I
)
_TEMP = re.compile(
    r"这次|本次|这轮|本轮|暂时|先不|仅限|不要记住|this (time|task|turn|session)|temporarily|don't remember", re.I
)
_PROJECT = re.compile(r"项目|仓库|代码库|project|repo\b|repository", re.I)
_DECISION = re.compile(r"决定采用|确认采用|决定使用|确定采用|we (decided|agreed)|decision:", re.I)
_CHANGE = re.compile(r"以后|今后|改为|改成|不再|instead|from now on|replace", re.I)


class Candidate(BaseModel):
    kind: Literal["preference", "rule", "fact", "decision", "experience"]
    scope: Literal["global", "project"] = "project"
    key: str = Field(pattern=r"^[a-z][a-z0-9_.-]{1,79}$")
    quote: str = Field(min_length=3, max_length=500)
    evidence: list[str] = Field(default_factory=list, max_length=5)
    keywords: list[str] = Field(default_factory=list, max_length=8)


class Extraction(BaseModel):
    memories: list[Candidate] = Field(max_length=3)


def environment(session: Session) -> str:
    workspace = session.workspace
    files = {}
    for name in (
        "pyproject.toml",
        "requirements.txt",
        "uv.lock",
        "package.json",
        "package-lock.json",
        ".mini-workbench.yaml",
    ):
        path = workspace.root / name
        if not path.is_symlink() and path.is_file():
            files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    runtime = session.config.docker_image if session.sandbox else platform.python_version()
    return hashlib.sha256(json.dumps([runtime, workspace.checks.verify, files]).encode()).hexdigest()


def preferences(session: Session) -> dict[str, UserMemory]:
    groups = {name: group.model_copy(deep=True) for name, group in session.user_memory.items()}
    selected = {}
    for store in session.memory_stores.values():
        for item in store.listing():
            if item.get("layer") == "user" and item["status"] == "active" and not item["disabled"]:
                selected[item["key"]] = item
    for item in selected.values():
        group = groups[item["scope"]]
        (group.rules if item["kind"] == "rule" else group.preferences).append(item["fact"])
    return groups


def project_facts(session: Session) -> list[dict]:
    store = session.project_memory
    result = []
    fingerprint = None
    with store.connect() as db:
        for item in store.rows(db):
            if item.get("layer") != "project" or item["disabled"]:
                continue
            status = "active"
            if item.get("environment"):
                fingerprint = fingerprint or environment(session)
                if item["environment"] != fingerprint:
                    status = "stale"
            if item.get("sha256"):
                source = session.workspace.check_source(item)
                if source != "current":
                    status = "invalid" if source == "unavailable" else "stale"
            if status != item["status"]:
                db.execute("UPDATE memories SET status=? WHERE id=?", (status, item["id"]))
            if status == "active" or item.get("sha256"):
                result.append(item)
    return result


def save_candidate(session: Session, candidate: Candidate, user: str, events: dict[str, dict]) -> str:
    quote = candidate.quote.strip()
    kind = candidate.kind
    if (
        not quote
        or "[REDACTED]" in quote
        or quote in session.workspace.context.rules
        or any(quote in text for _, text in session.workspace.context.documents)
    ):
        return "skip"
    item = dict(
        kind=kind,
        scope=candidate.scope,
        fact=quote,
        created=time.time(),
        session=session.id,
        turn=session.turn_id,
        keywords=[k for k in candidate.keywords if k in quote][:6],
    )
    if kind in {"rule", "preference", "decision"}:
        sentence = next((s for s in re.split(r"[。！？；\n]|(?<=[.!?])\s+", user) if quote in s), "")
        if not sentence or _TEMP.search(sentence) or len(quote) < len(sentence.strip()) // 2:
            return "skip"
        item.update(quote=quote, evidence=[])
        if kind != "decision":
            if not _DURATION.search(quote) or (candidate.scope == "global" and _PROJECT.search(sentence)):
                return "skip"
            item.update(layer="user")
            return session.memory_stores[candidate.scope].save(candidate.key, item, replace=bool(_CHANGE.search(quote)))
        if not _DECISION.search(quote):
            return "skip"
    else:
        ids = candidate.evidence
        if not ids or not all(id in events for id in ids):
            return "skip"
        event = events[ids[-1]]
        if event["state"] != "completed" or event["returncode"] != 0:
            return "skip"
        item.update(evidence=ids)
        if kind == "fact":
            source = session.evidence.source(ids[-1])
            if (
                len(ids) != 1
                or event.get("tool_result", {}).get("tool") != "read_file"
                or not source
                or session.workspace.check_source(source) != "current"
            ):
                return "skip"
            lines = [line.strip() for line in event["text"].splitlines()]
            if quote not in lines or not 10 <= len(quote) <= 240:
                return "skip"
            line = source["start_line"] + lines.index(quote)
            if (
                line > source["end_line"]
                or session.workspace.read_file(source["path"], line, line)["output"].strip() != quote
            ):
                return "skip"
            item.update(path=source["path"], sha256=source["sha256"], line=line)
        else:
            first = events[ids[0]]
            if (
                len(ids) != 2
                or ids[0] >= ids[1]
                or any(e["tool_result"]["tool"] not in {"bash", "run_tests"} for e in (first, event))
                or first["state"] != "failed"
                or not first["returncode"]
                or first["command"] == quote
                or quote != event["command"]
                or not project_memory_terms(quote).intersection(project_memory_terms(first["command"]))
            ):
                return "skip"
            item.update(environment=environment(session), fact=f"Failed: {first['command'][:160]}. Succeeded: {quote}")
    if candidate.scope != "project" or not session.config.context.project_memory_tokens:
        return "skip"
    item.update(layer="project")
    item.setdefault("path", candidate.key)
    item.setdefault("line", 0)
    return session.project_memory.save(candidate.key, item, replace=kind == "decision")


def consolidate(turn: TaskRun) -> None:
    session, model = turn.session, turn.loop.model
    if (
        turn.draft_rules
        or not isinstance(model, WorkbenchModel)
        or not session.config.context.auto_memory
        or session.config.tools.read_only
        or session.short_resume
    ):
        return
    user = session.redactor.clean(turn.text)
    events = {
        e["evidence"]: e
        for e in session.events
        if e["kind"] == "tool"
        and e["turn_id"] == turn.id
        and e.get("state") in {"completed", "failed"}
        and e.get("evidence")
        and e.get("tool_result", {}).get("executed")
        and "[REDACTED]" not in e["command"]
    }
    verified = any(e["purpose"] == "verification" and e["state"] == "completed" for e in events.values())
    commands = [e for e in events.values() if e["tool_result"]["tool"] in {"bash", "run_tests"}]
    retry = any(e["state"] == "failed" for e in commands[:-1]) and commands[-1]["state"] == "completed"
    if not (
        _DURATION.search(user)
        or _DECISION.search(user)
        or verified
        or retry
        or sum(e["tool_result"]["tool"] == "read_file" for e in events.values()) >= 3
    ):
        return
    events = dict(list(events.items())[-10:])
    evidence = [
        {k: e[k] for k in ("command", "returncode", "evidence")} | {"text": e["text"][:500]} for e in events.values()
    ]
    keys = [
        row["key"].partition(":")[2]
        for store in session.memory_stores.values()
        for row in store.listing()
        if row["status"] == "active" and not row["disabled"]
    ][:64]
    template = yaml.safe_load((builtin_config_dir / "memory.yaml").read_text())
    messages = [
        {"role": "system", "content": template["system"]},
        data_message(json.dumps({"user": user[:3000], "evidence": evidence, "keys": keys}, ensure_ascii=False)),
    ]
    if model.context.rough(messages) > model.context.input_limit:
        return
    turn.check_budget_for_summary()
    session.scheduler.throttle(turn)
    turn.record_request()
    started = time.monotonic()
    raw, cost = model.summarize(messages, min(768, session.config.context.output_reserve), purpose="memory")
    turn.model_ms += (time.monotonic() - started) * 1000
    turn.record_cost(cost)
    check_cancelled(turn.cancel_event)
    candidates = Extraction.model_validate_json(session.redactor.clean(raw))
    actions = [save_candidate(session, candidate, user[:3000], events) for candidate in candidates.memories]
    labels = {"skip": "未通过校验", "noop": "保留原记录", "add": "新增", "update": "更新", "supersede": "替代"}
    session.emit("notice", text="记忆处理 · " + ("、".join(labels[a] for a in actions) or "无新增"))
