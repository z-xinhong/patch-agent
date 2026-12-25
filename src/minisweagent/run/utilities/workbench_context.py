import json
import math
import re
from collections.abc import Callable, Collection, Iterable
from dataclasses import replace
from pathlib import Path
from threading import Event
from typing import Literal

import litellm
from openai import OpenAIError
from pydantic import BaseModel, Field, model_validator

from minisweagent.exceptions import FormatError, InterruptAgentFlow
from minisweagent.models import GLOBAL_MODEL_STATS
from minisweagent.models.litellm_model import LitellmModel
from minisweagent.models.utils.actions_toolcall import parse_toolcall_actions
from minisweagent.run.utilities import workbench_prompt as prompt
from minisweagent.run.utilities.workbench_lifecycle import TurnCancelled, wait_for_model
from minisweagent.run.utilities.workbench_memory import COMMON_TERMS, project_memory_terms, ranked_project_facts


class ContextConfig(BaseModel):
    strategy: Literal["original", "window", "evidence"] = "evidence"
    search_evidence: bool = True
    auto_recall: bool = True
    auto_memory: bool = True
    context_window: int = Field(16_384, gt=0)
    output_reserve: int = Field(2_048, gt=0)
    soft_threshold: float = Field(0.50, gt=0, le=1)
    hard_threshold: float = Field(0.70, gt=0, le=1)
    summary_threshold: float = Field(0.85, gt=0, le=1)
    recent_groups: int = Field(2, ge=1)
    preview_chars: int = Field(600, ge=0)
    active_evidence_tokens: int = Field(384, ge=0)
    tool_output_tokens: int = Field(1_500, ge=256)
    limit_tool_output: bool = True
    compact_prompt: bool = True
    cross_turn_memory_tokens: int = Field(400, ge=0)
    system_tokens: int = Field(800, gt=0)
    repository_tokens: int = Field(800, gt=0)
    user_memory_tokens: int = Field(400, ge=0)
    task_state_tokens: int = Field(200, ge=0)
    workspace_tokens: int = Field(300, ge=0)
    project_memory_tokens: int = Field(600, ge=0)
    file_memory_tokens: int = Field(0, ge=0)
    summary_input_tokens: int = Field(1_200, ge=0)

    @model_validator(mode="before")
    @classmethod
    def migrate_threshold(cls, config: object) -> object:
        if isinstance(config, dict) and "threshold" in config:
            config = config.copy()
            threshold = config.pop("threshold")
            config.setdefault("soft_threshold", threshold)
            config.setdefault("hard_threshold", threshold)
            if isinstance(threshold, (int, float)):
                config.setdefault("summary_threshold", max(0.85, threshold))
        return config

    @model_validator(mode="after")
    def validate_budget(self) -> "ContextConfig":
        if self.context_window <= self.output_reserve:
            raise ValueError("context_window must exceed output_reserve")
        if not self.soft_threshold <= self.hard_threshold <= self.summary_threshold:
            raise ValueError("Thresholds must be ordered: soft_threshold <= hard_threshold <= summary_threshold")
        return self

    @property
    def input_limit(self) -> int:
        return self.context_window - self.output_reserve

    @property
    def history_threshold(self) -> int:
        return self.input_limit * 5_200 // 12_000


class ContextBudgetExceeded(InterruptAgentFlow):
    """The protected request items cannot fit the input budget."""


class Constraint(BaseModel):
    task: int
    quote: str = Field(min_length=1)


class TaskSummary(BaseModel):
    progress: str = Field(min_length=1)
    tasks: list[int]
    constraints: list[Constraint]


_EVIDENCE_ID = re.compile(r"\bE[0-9]{6,}\b")
_TERM = re.compile(r"[^\W_]{3,}")
_FOLLOW_UP = re.compile(
    r"\b(?:continue|follow.up|earlier|previous|prior|as discussed|just confirmed|this next)\b|继续|刚才|上[一个]?轮|此前",
    re.IGNORECASE,
)
_CONSTRAINT = re.compile(
    r"\b(?:must|never|keep|preserve|retain|avoid|do not|only|mustn't)\b|必须|不要|保持|保留|不得|禁止",
    re.IGNORECASE,
)
_MIN_SUMMARY_INPUT = 128


def needs_workspace(task: str) -> bool:
    return bool(re.search(
        r"\b(inspect|repository|repo|workspace|project|branch|git|directory|stack)\b|/init|仓库|项目|分支|目录|工作区|技术栈",
        task, re.I,
    ))


def context_terms(text: str) -> set[str]:
    return set(_TERM.findall(text.casefold())) - COMMON_TERMS


def source_excerpt(message: dict) -> str:
    raw = message["extra"].get("raw_output", "")
    if raw.startswith("Evidence "):
        raw = raw.split("\n", 2)[-1]
    return raw.strip()


def _tool(name: str, description: str, fields: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": {
            "type": "object", "properties": fields, "required": required, "additionalProperties": False,
        }},
    }


_PATH = {"type": "string", "description": "Path relative to the workspace root."}
_LINE_RANGE = {"start_line": {"type": "integer", "minimum": 1}, "end_line": {"type": "integer", "minimum": 1}}
READ_FILE_TOOL = _tool(
    "read_file", "Read workspace file lines and return its SHA-256 and evidence ID.",
    {"path": _PATH, **_LINE_RANGE}, ["path"],
)
APPLY_PATCH_TOOL = _tool(
    "apply_patch", "Replace an exact unique text fragment, or create a file by omitting old_text. "
    "For replacements use the current file SHA-256 from read_file.",
    {"path": _PATH, "old_text": {"type": "string"}, "new_text": {"type": "string"},
     "sha256": {"type": "string"}}, ["path", "new_text"],
)
FILE_TOOLS = [READ_FILE_TOOL, APPLY_PATCH_TOOL]
RECALL_TOOL = _tool("recall_output", "Re-read a range from an earlier tool result by evidence ID.",
                    {"id": {"type": "string"}, **_LINE_RANGE}, ["id"])
SEARCH_TOOL = _tool(
    "search_evidence", "Find archived observations in this session by path, command, or keywords. "
    "Use the numbered excerpts directly when sufficient. Otherwise recall only the needed archive lines. "
    "Use read_file for changed source files.",
    {"query": {"type": "string", "minLength": 1, "maxLength": 200},
     "limit": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5}},
    ["query"],
)
REMEMBER_TOOL = _tool(
    "remember_project_fact",
    "Save an approved project fact, documented decision or experience from current read_file evidence. "
    "Use for reusable project facts, not temporary findings, code dumps, or secrets.",
    {"evidence_id": {"type": "string"}, "line": {"type": "integer", "minimum": 1},
     "kind": {"type": "string", "enum": ["fact", "decision", "experience"]}}, ["evidence_id", "line"],
)


def write_json(path: Path, value: dict | list) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=True, default=str), encoding="utf-8")
    temp.replace(path)


def recall_heading(extra: dict) -> str:
    heading = f"Recalled evidence {extra['recalled']}."
    if extra.get("source_warning"):
        return heading
    start = extra["start_line"]
    if "archive_lines" not in extra:
        return f"{heading} Starting at archived line {start}."
    total = extra["archive_lines"]
    if (end := extra["recalled_end_line"]) is None:
        return f"{heading} No lines at {start}. The archive contains {total} lines."
    heading += f" Archived lines {start}-{end} of {total}."
    if extra["recall_truncated"]:
        return heading + " The preview is truncated."
    return heading + (f" Next archived line: {end + 1}." if end < total else " End of archive.")


class ContextBudget:
    def __init__(self, config: ContextConfig, storage: Path, emit: Callable):
        self.config = config
        self.storage = storage
        self.emit = emit
        self.requests = 0
        self.factor = 1.0
        self.last_base_estimate = 0
        self.shortened: dict[int, dict] = {}
        self.removed: set[int] = set()
        self.summarized: set[int] = set()
        self.progress = ""
        self.constraints: list[Constraint] = []
        self.summary_turn = -1
        self.summary_failures = 0
        self.summary_requests = 0
        self.skipped_summary: tuple[int, ...] = ()
        self.check_source: Callable[[str], dict | None] | None = None
        self.verification: Callable[[], dict] | None = None
        self.project_facts: Callable[[], list[dict]] | None = None
        self.check_project_source: Callable[[dict], str] | None = None

    def restore(self, history: list[dict], events: list[dict], *, context_since: int = 1) -> None:
        contexts = [event for event in events if event["kind"] == "context"]
        if contexts:
            last = contexts[-1]
            self.requests = last["request"]
            if self.requests >= context_since:
                self.removed = {index for index in last["removed"] if index < len(history)}
                for index in last["shortened"]:
                    if index < len(history) and history[index].get("role") == "tool":
                        self.shortened[index] = self.preview(history[index])
        self.requests = max(self.requests, self._last_request("request"))
        self.summary_requests = self._last_request("summary-request")
        usage = next((e for e in reversed(events) if e["kind"] == "usage" and e.get("purpose") not in {"summary", "memory"}), {})
        self.factor = usage.get("calibration", 1.0)
        summary = self.storage / "task-summary.json"
        if summary.is_file():
            saved = json.loads(summary.read_text(encoding="utf-8"))
            self.summarized = {
                i for i in saved["tasks"] if i < len(history) and history[i].get("extra", {}).get("completion")
            }
            if self.summarized:
                self.progress = saved["progress"]
                self.constraints = [Constraint.model_validate(item) for item in saved["constraints"]]

    def _last_request(self, prefix: str) -> int:
        return max(
            (int(path.stem.removeprefix(f"{prefix}-")) for path in self.storage.glob(f"{prefix}-[0-9]*.json")),
            default=0,
        )

    def reconfigure(self, config: ContextConfig) -> None:
        self.config = config
        self.shortened.clear()
        self.removed.clear()
        self.summary_failures = 0
        self.skipped_summary = ()

    def preview(self, message: dict) -> dict:
        extra = message["extra"]
        if id := extra.get("recalled"):
            body = extra.get("recall_excerpt", extra.get("raw_output", "").partition("\n")[2])
            return message | {
                "content": f"Recalled evidence {id}. Compacted preview from archived line {extra['start_line']}.\n"
                           + body[:self.config.preview_chars],
            }
        evidence = extra["evidence_id"]
        return message | {
            "content": f"Evidence {evidence}: use recall_output for the archived output.\n"
                       + message["content"][:self.config.preview_chars]
        }

    @property
    def input_limit(self) -> int:
        return self.config.input_limit

    @staticmethod
    def rough(value: object) -> int:
        return math.ceil(len(json.dumps(value, ensure_ascii=False, default=str).encode("utf-8")) / 3.5)

    @classmethod
    def message_tokens(cls, message: dict) -> int:
        return cls.rough({key: value for key, value in message.items() if key != "extra"})

    @classmethod
    def fit_text(cls, text: str, limit: int, *, tail: bool = False) -> str:
        if cls.rough(text) <= limit:
            return text
        low, high = 0, len(text)
        while low < high:
            size = (low + high + 1) // 2
            piece = text[-size:] if tail else text[:size]
            if cls.rough(piece) <= limit:
                low = size
            else:
                high = size - 1
        return (text[-low:] if tail else text[:low]) if low else ""

    @classmethod
    def limit_output(cls, heading: str, text: str, error: str, limit: int, extra: dict, *, task: str = "") -> tuple[str, str]:
        if cls.rough(f"{heading}\n{text}") + cls.rough(error) + 16 <= limit:
            return f"{heading}\n{text}", error
        original_error = error
        error = cls.fit_text(error, limit // 4 - 5)
        if error != original_error:
            error += " [cut]"
        if cls.rough(f"{heading}\n{text}") + cls.rough(error) + 16 <= limit:
            return f"{heading}\n{text}", error
        banner = f"Output limited. Archived evidence: {extra.get('recalled') or extra['evidence_id']}."
        room = limit - cls.rough(f"{heading}\n{banner}\n") - cls.rough(error) - 16
        if "start_line" in extra and ("sha256" in extra or extra.get("recalled")):
            start = extra["start_line"]
            archive = extra.get("recalled")
            unit = "archived" if archive else "file"
            if archive:
                heading = f"Recalled evidence {archive}, starting at archived line {start}."
            # Progress is based on complete lines, excluding any source warning or truncation notice.
            source_warning = extra.get("source_warning", "")
            displayed = text.removeprefix(source_warning).removesuffix("\n[Preview truncated]")
            warning = f"{cls.fit_text(source_warning, 45).rstrip()}\n" if source_warning else ""
            fragment = cls.fit_text(displayed, room - cls.rough(warning) - 55)
            truncated = extra.get("read_truncated") or extra.get("recall_truncated")
            end = len(fragment) if not truncated and (
                fragment == displayed or displayed[len(fragment):].startswith("\n")
            ) else fragment.rfind("\n")
            if end >= 0:
                complete = fragment[:end]
                if archive:
                    extra["recall_excerpt"] = complete
                next_line = start + complete.count("\n") + 1
                total = extra.get("file_lines", extra.get("archive_lines", 0))
                if complete != displayed or next_line <= total or truncated:
                    banner += f" Next {unit} line: {next_line}."
                return f"{heading}\n{banner}\n{warning}{complete}", error
            if archive:
                extra["recall_excerpt"] = ""
            return (
                f"{heading}\n{banner} Line {start} exceeds the preview budget; only its prefix is shown. "
                f"Next {unit} line: {start + 1}.\n{warning}{fragment}", error,
            )

        banner += f" Use recall_output with {extra['evidence_id']}."
        room -= cls.rough(f" Use recall_output with {extra['evidence_id']}.")
        terms = context_terms(task)
        errors, matches = [], []
        for number, line in enumerate(text.splitlines(), 1):
            if re.search(r"\b(error|failed|failure|exception|traceback)\b", line, re.I):
                errors.append(line)
            covering = terms.intersection(_TERM.findall(line.casefold()))
            if len(covering) >= 2:
                folded = line.casefold()
                offset = max(0, min(folded.index(term) for term in covering) - 24)
                matches.append((-len(covering), number, line[offset:offset + 200]))
        best = sorted(matches)[:3]
        relevant = [f"Archived line {number}: {line}" for _, number, line in best]
        highlights = cls.fit_text("\n".join([*relevant, *errors]), room // 3)
        visible_highlights = set(highlights.splitlines())
        if excerpts := [
            {"id": extra["evidence_id"], "line": number, "text": line}
            for (_, number, line), entry in zip(best, relevant) if entry in visible_highlights
        ]:
            extra["evidence_excerpts"] = excerpts
        edge = (room - cls.rough(highlights)) // 2
        pieces = [heading, banner, cls.fit_text(text, edge)]
        if highlights:
            pieces.append(f"[Relevant lines and errors]\n{highlights}")
        pieces.append(f"[End of output]\n{cls.fit_text(text, edge, tail=True)}")
        return "\n".join(pieces), error

    @classmethod
    def text_tokens(cls, text: str) -> int:
        return cls.rough(prompt.data_message(text))

    @classmethod
    def limit_workspace(cls, prefix: prompt.PromptPrefix, tokens: int, factor: float = 1.0) -> prompt.PromptPrefix:
        room = math.floor(tokens / factor) - cls.text_tokens("")
        return replace(prefix, workspace=cls.fit_text(prefix.workspace, room) if room >= 32 else "")

    def fit_lines(self, heading: str, lines: Iterable[str], limit: int, *, count: int | None = None) -> str:
        selected = [heading]
        for line in lines:
            candidate = "\n".join([*selected, line])
            if math.ceil(self.factor * self.text_tokens(candidate)) <= limit:
                selected.append(line)
                if count and len(selected) > count:
                    break
        return "\n".join(selected) if len(selected) > 1 else ""

    def resume_notice(self, notice: str) -> str:
        if not notice or self.text_tokens(notice) * self.factor <= self.config.task_state_tokens:
            return notice
        # Protect the original request, uncertain actions and source changes.
        header, actions, tail = notice.partition("\nRecorded actions:\n")
        if not actions:
            return notice
        completed, critical = [], []
        for line in tail.splitlines():
            (completed if line.startswith("- completed") else critical).append(line)
        base = header + actions + "\n".join(critical)
        return self.fit_lines(base, reversed(completed), self.config.task_state_tokens) or base

    def select_prefix(self, runtime: prompt.PromptPrefix, task: str) -> prompt.PromptPrefix:
        terms = project_memory_terms(task)
        rules = runtime.rules
        limit = self.config.repository_tokens
        if rules and self.factor * self.text_tokens(rules) > limit:
            heading, _, body = rules.partition("\n")
            required, optional = [], []
            blocks = re.split(r"(?m)(?=^#{1,6} )", body)
            for block in blocks if len(blocks) > 1 else body.splitlines():
                if not block.strip():
                    continue
                title = block.splitlines()[0]
                protected = re.search(
                    r"must|never|required|do not|forbid|mandatory|always|禁止|不得|必须|务必|严禁|不可|不要|不允许", block, re.I,
                ) or re.search(r"security|safety|rules|test|style|安全|规范|规则|测试", title, re.I)
                if protected:
                    required.append(block.strip())
                elif terms & project_memory_terms(block):
                    optional.append(block.strip())
            base = "\n".join([heading + " [selected sections]", *required])
            rules = self.fit_lines(base, optional, limit) or (base if required else heading + " Read applicable sections before editing.")
        memory = runtime.user_memory
        if runtime.entries:
            kept = tuple(item for item in runtime.entries if item[1] == "rule")
            for item in runtime.entries:
                _, kind, text = item
                if kind != "preference" or item in kept:
                    continue
                general = re.search(r"回答|回复|中文|英文|简洁|语言|语气|concise|answer|respond|language|brief", text, re.I)
                if not general and not terms & project_memory_terms(text):
                    continue
                if self.factor * self.text_tokens(prompt.user_block((*kept, item))) <= self.config.user_memory_tokens:
                    kept = (*kept, item)
            memory = prompt.user_block(kept)
        return replace(runtime, rules=rules, user_memory=memory, workspace=runtime.workspace if needs_workspace(task) else "")

    def task_evidence(
        self, history: list[dict], lookup: Callable[[str], dict | None],
    ) -> tuple[list[tuple[str | None, str]], list[tuple[str, str]]]:
        commands, files, notes = {}, {}, {}
        seen_commands = set()
        for message in reversed(history):
            extra = message.get("extra", {})
            if message.get("role") != "tool" or not (id := extra.get("evidence_id")):
                continue
            if path := extra.get("path"):
                path = Path(path).as_posix()
                if path in files or len(files) >= 4 or extra.get("returncode", 0) != 0:
                    continue
                if "end_line" not in extra:
                    files[path] = id, f"Applied a patch to {path} ({id}). Read current contents before editing again."
                elif (source := lookup(id)) and source["status"] != "current":
                    files[path] = None, f"{path} changed or is unavailable ({id}). Read current contents."
                elif source:
                    raw = source_excerpt(message)
                    body = raw[:480].rstrip() + ("…" if len(raw) > 480 else "")
                    files[path] = (
                        id,
                        f"Read {path} lines {extra['start_line']}–{extra['end_line']} ({id}); "
                        f"SHA-256 {extra['sha256']}." + (f"\nSource excerpt:\n{body}" if body else "")
                    )
            elif extra.get("tool_name") == "bash" and extra.get("purpose") == "command":
                command, state = extra["label"], extra.get("action_state")
                if command not in seen_commands and state in {"completed", "failed", "declined", "cancelled"}:
                    seen_commands.add(command)
                    entries = commands if state == "completed" else notes
                    if len(entries) < 4:
                        entries.setdefault(command, (id, f"Command {state} ({id}, exit {extra['returncode']}): {command[:160]}"))
        verification = self.verification() if self.verification else {}
        facts = []
        if verification.get("status") not in {None, "unconfigured"}:
            reference = f" ({verification['evidence']})" if verification.get("evidence") else ""
            facts.append((None, f"Workspace verification: {verification['status']}{reference}."))
        return [*facts, *commands.values(), *files.values()], list(notes.values())

    def recall_project(self, task: str, limit: int, visible: Collection[dict] = ()) -> str:
        if limit <= 0 or not self.project_facts or not self.check_project_source:
            return ""
        ranked = ranked_project_facts(task, self.project_facts(), self.check_project_source, visible)
        return self.fit_lines(prompt.PROJECT_MEMORY, (prompt.project_line(*hit) for hit in ranked), limit, count=3)

    def prior_task_evidence(
        self, history: list[dict], task_index: int, visible: set[str], visible_requests: Collection[int],
        lookup: Callable[[str], dict | None], limit: int,
    ) -> str:
        if limit <= 0:
            return ""
        task = history[task_index]
        text = task["extra"].get("task_text", task["content"])
        terms = context_terms(text)
        completed = [
            (index, message) for index, message in enumerate(history[:task_index])
            if message.get("extra", {}).get("completion") and message["extra"].get("context_category") == "task"
        ][-3:]
        candidates, prior_rules = [], []
        known_rules = {constraint.quote for constraint in self.constraints}
        for index, request in reversed(completed):
            extra = request["extra"]
            prior = extra.get("task_text", request["content"])
            task_overlap = len(terms & context_terms(prior))
            follow_up = index == completed[-1][0] and _FOLLOW_UP.search(text)
            if index not in visible_requests and (task_overlap or follow_up):
                prior_rules.extend(
                    f"Earlier user instruction (task {index}): {line}"
                    for line in re.split(r"(?<=[.!?。！？])\s+|\n+", prior)
                    if len(line) <= 240 and _CONSTRAINT.search(line) and line not in known_rules
                )
            for message in reversed(history[index + 1 : min(extra["completion"]["end"] + 1, task_index)]):
                details = message.get("extra", {})
                id = details.get("evidence_id")
                if not id or message["role"] != "tool" or not details.get("path") or "end_line" not in details:
                    continue
                if details.get("returncode", 0) or details["end_line"] < details["start_line"]:
                    continue
                excerpt = source_excerpt(message)
                overlap = len(terms & context_terms(f"{details['path']} {excerpt}"))
                if overlap or task_overlap or follow_up:
                    candidates.append((overlap + task_overlap, index, id, details, excerpt))
        visible_ranges = {}
        for message in history:
            extra = message.get("extra", {})
            if extra.get("evidence_id") not in visible or not extra.get("path") or "end_line" not in extra:
                continue
            key = (Path(extra["path"]).as_posix(), extra.get("sha256"))
            visible_ranges.setdefault(key, []).append((extra["start_line"], extra["end_line"]))
        lines, seen, stale = [], set(), set()
        for _, _, id, details, excerpt in sorted(candidates, key=lambda candidate: -candidate[0]):
            key = (Path(details["path"]).as_posix(), details["start_line"], details["end_line"])
            if key in seen or not (source := lookup(id)):
                continue
            if source["status"] != "current":
                if key[0] not in stale and id not in visible:
                    lines.append(f"{key[0]} ({id}) changed or is unavailable. Use read_file to verify the current contents.")
                    stale.add(key[0])
                continue
            seen.add(key)
            if id in visible or any(
                start <= key[1] <= key[2] <= end for start, end in visible_ranges.get((key[0], details.get("sha256")), [])
            ):
                continue
            fact = f"{key[0]} lines {key[1]}–{key[2]} ({id}, archived lines 1–{key[2] - key[1] + 1})."
            if sha := details.get("sha256"):
                fact += f" SHA-256 {sha}."
            if excerpt:
                fact += " " + " / ".join(excerpt.splitlines())[:260]
            lines.append(fact)
            if len(lines) >= 4:
                break
        return self.fit_lines(
            prompt.PRIOR_EVIDENCE,
            [*dict.fromkeys(prior_rules[:2]), *lines[:4]][:4], limit,
        )

    def remember_file(self, evidence: str, source: dict, output: str) -> None:
        if not self.config.file_memory_tokens:
            return
        path = self.storage / "file-memory.json"
        rows = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
        lines = output.splitlines()
        if source.get("read_truncated"):
            lines = lines[:max(0, source["end_line"] - source["start_line"])]
        excerpt = []
        for line in lines[:3]:
            if self.rough("\n".join([*excerpt, line])) > 100:
                break
            excerpt.append(line)
        if not excerpt or not any(line.strip() for line in excerpt):
            return
        entry = {key: source[key] for key in ("path", "sha256", "start_line")}
        entry |= {"evidence": evidence, "excerpt": "\n".join(excerpt),
                  "end_line": source["start_line"] + len(excerpt) - 1}
        key = entry["path"], entry["start_line"]
        rows = [row for row in rows if (row["path"], row["start_line"]) != key]
        write_json(path, [*rows[-23:], entry])

    def reusable_file_memory(
        self, task: str, visible: set[str], lookup: Callable[[str], dict | None], limit: int,
    ) -> tuple[str, set[str]]:
        path = self.storage / "file-memory.json"
        limit = min(limit, self.config.file_memory_tokens)
        if limit <= 0 or not path.is_file():
            return "", set()
        terms = project_memory_terms(task)
        ranked = []
        for entry in reversed(json.loads(path.read_text(encoding="utf-8"))):
            if entry["evidence"] in visible:
                continue
            filename = Path(entry["path"]).name
            exact = bool(re.search(rf"(?<![\w.]){re.escape(filename)}(?![\w.])", task, re.I))
            overlap = len(terms & project_memory_terms(f"{entry['path']} {entry['excerpt']}"))
            if exact or overlap:
                ranked.append(((exact, overlap), entry))
        heading = prompt.FILE_EXCERPTS
        lines, refs = [], set()
        for _, entry in sorted(ranked, key=lambda item: item[0], reverse=True):
            id = entry["evidence"]
            source = lookup(id)
            if not source or source["status"] != "current" or source["sha256"] != entry["sha256"]:
                continue
            text = f"{entry['path']} lines {entry['start_line']}–{entry['end_line']} ({id}): {entry['excerpt']}"
            candidate = self.fit_lines(heading, [*lines, text], limit)
            if candidate.endswith(text):
                lines.append(text)
                refs.add(id)
            if len(lines) == 3:
                break
        return self.fit_lines(heading, lines, limit), refs

    def retained_evidence(
        self, history: list[dict], task_index: int, remaining: int, lookup: Callable[[str], dict | None],
    ) -> tuple[str, list[dict]]:
        limit = min(self.config.active_evidence_tokens, remaining)
        if limit <= 0:
            return "", []
        task = history[task_index]
        terms = set(_TERM.findall(task["extra"].get("task_text", task["content"]).casefold()))
        direct, ranked = [], []
        for index in sorted(self.removed | self.shortened.keys(), reverse=True):
            if index <= task_index:
                break
            extra = history[index].get("extra", {})
            direct.extend(extra.get("evidence_excerpts", []))
            if not (id := extra.get("recalled")) or extra.get("derived_recall"):
                continue
            raw = extra.get("recall_excerpt", extra.get("raw_output", "").partition("\n")[2])
            raw = raw.removeprefix(extra.get("source_warning", ""))
            lines = [(number, line) for number, line in enumerate(raw.splitlines(), extra["start_line"])
                     if line.strip() and line != "[Preview truncated]"]
            if len(lines) <= 8 and len(raw) <= 600:
                direct.extend({"id": id, "line": number, "text": line} for number, line in lines)
                continue
            scores = [
                (len(terms.intersection(_TERM.findall(line.casefold()))), number, line)
                for number, line in lines
            ]
            for score, number, line in sorted(scores, key=lambda item: -item[0])[:3]:
                if score:
                    ranked.append((score, {"id": id, "line": number, "text": line[:240]}))

        message = ""
        lines = [prompt.ARCHIVE]
        references = []
        seen = set()
        for entry in [*direct, *(item for _, item in sorted(ranked, key=lambda item: -item[0]))]:
            id, number, snippet = entry["id"], entry["line"], entry["text"]
            key = (id, number)
            if key in seen or ((source := lookup(id)) and source["status"] != "current"):
                continue
            line = f"{id}, archived line {number}: {snippet}"
            candidate = "\n".join([*lines, line])
            if math.ceil(self.factor * self.text_tokens(candidate)) > limit:
                continue
            message = candidate
            lines.append(line)
            seen.add(key)
            references.append({"id": id, "line": number})
        return message, references

    @staticmethod
    def memory_message(progress: str, constraints: list[Constraint]) -> str:
        return prompt.completed_history(progress, [f"- Task {item.task}: {item.quote}" for item in constraints])

    def summary_excerpt(self, progress: str, task: str, limit: int, note_limit: int) -> str:
        terms = context_terms(task)
        scores = [(len(terms & context_terms(line)), line) for line in reversed(progress.splitlines())]
        include_recent = not task or _FOLLOW_UP.search(task)
        ranked = [line for score, line in sorted(scores, key=lambda entry: -entry[0]) if score or include_recent]
        notes = list(dict.fromkeys(line[:320] for line in ranked if line.strip()))[:3]
        quotes = [f"- Task {item.task}: {item.quote}" for item in self.constraints]
        while notes or quotes:
            message = prompt.completed_history("\n".join(notes), quotes)
            size = math.ceil(self.factor * self.text_tokens(message))
            if size <= (min(limit, note_limit) if notes else limit):
                return message
            if notes:
                notes.pop()
            else:
                quotes.pop(0)
        return ""

    def history_note(self, history: list[dict], folded_tasks: set[int], limit: int) -> str:
        if limit <= 0:
            return ""
        references = {}
        snippets = []
        summary_refs = set(_EVIDENCE_ID.findall(self.progress))
        for index in sorted(self.removed | folded_tasks, reverse=True):
            message = history[index]
            extra = message.get("extra", {})
            if "search_sources" in extra or "recalled" in extra or extra.get("returncode", 0) != 0:
                continue
            if id := extra.get("evidence_id"):
                if id not in summary_refs:
                    label = " ".join(extra.get("label", "").split())[:70]
                    key = (Path(path).as_posix(), extra.get("start_line"), extra.get("end_line")) if (
                        path := extra.get("path")
                    ) else label or id
                    status = " · exit 0" if extra.get("returncode") == 0 else ""
                    references.setdefault(key, f"{id} ({label}){status}")
            elif len(snippets) < 4 and message.get("role") in {"user", "assistant"}:
                content = message.get("content")
                if isinstance(content, str) and content.strip():
                    label = "completed earlier request" if extra.get("completion") else message["role"]
                    snippets.append(f"{label}: " + " ".join(content.split())[:160])
        entries = list(reversed(references.values()))
        if len(entries) > 40:
            entries = [*entries[:20], *entries[-20:]]
        return self.fit_lines(prompt.HISTORY, [*entries, *reversed(snippets)], limit)

    def _summary_request_excerpt(self, request: str, current_terms: set[str], limit: int) -> str:
        if self.rough(request) <= limit:
            return request
        head = self.fit_text(request, min(64, limit // 4))
        fragments = re.split(r"(?<=[.!?。！？])\s+|\n+", request)
        ranked = sorted(
            enumerate(fragments),
            key=lambda item: (not bool(_CONSTRAINT.search(item[1])), -len(current_terms & context_terms(item[1])), item[0]),
        )
        pieces, remaining = {}, limit - self.rough(head) - 4
        for index, fragment in ranked:
            marker = _CONSTRAINT.search(fragment)
            piece_limit = min(160, remaining - 4)
            offset = max(0, marker.start() - 24) if marker and self.rough(fragment) > piece_limit else 0
            piece = self.fit_text(fragment[offset:], piece_limit)
            if piece and piece not in head:
                pieces[index] = piece
                remaining -= self.rough(piece) + 4
            if remaining <= 4:
                break
        return "\n[…]\n".join([head, *(pieces[i] for i in sorted(pieces))])

    def _summarize_batch(
        self, history: list[dict], selected: dict[int, dict], summarize: Callable[[list[dict], int], str],
        lookup: Callable[[str], dict | None], *, must_fit: bool,
    ) -> bool:
        tasks = [i for i, message in enumerate(history) if message.get("extra", {}).get("context_category") == "task"]
        if not tasks:
            return False
        current = tasks[-1]
        if self.summary_turn != current:
            self.summary_turn, self.summary_failures = current, 0
            self.skipped_summary = ()
        if self.summary_failures >= 2:
            return False

        batch: list[dict] = []
        summary_messages: list[dict] = []
        reserve = min(self.config.output_reserve, 512)
        input_limit = min(self.input_limit, self.config.summary_input_tokens)
        candidates = {
            index: self.message_tokens(selected[index]) for index in tasks[:-1]
            if index in selected and history[index]["extra"].get("completion")
        }
        current_text = history[current]["extra"].get("task_text", history[current]["content"])
        current_terms = context_terms(current_text)
        for index in sorted(candidates, key=candidates.__getitem__, reverse=True):
            task_extra = history[index]["extra"]
            completion = task_extra["completion"]
            request = task_extra.get("task_text", history[index]["content"])
            submission = completion["submission"]
            if candidates[index] >= _MIN_SUMMARY_INPUT and not (
                must_fit or current_terms & context_terms(f"{request} {submission}")
                or _FOLLOW_UP.search(current_text)
            ):
                continue
            evidence = []
            for message in reversed(history[index + 1 : completion["end"] + 1]):
                extra = message.get("extra", {})
                if not (id := extra.get("evidence_id")) or extra.get("returncode", 0):
                    continue
                source = lookup(id)
                if source and source["status"] != "current":
                    continue
                entry = {"id": id, "label": extra.get("label", "")[:100]}
                if source:
                    entry["excerpt"] = source_excerpt(message)[:160]
                evidence.append(entry)
                if len(evidence) == 4:
                    break
            task = {
                "task": index,
                "request": self._summary_request_excerpt(request, current_terms, min(320, input_limit // 3)),
                "submission": self.fit_text(submission, 120),
                "verification_evidence": completion.get("verification"),
                "evidence": list(reversed(evidence)),
            }
            candidate = prompt.summary_prompt([*batch, task])
            size = math.ceil(self.factor * self.rough(candidate))
            if size > input_limit:
                continue
            batch.append(task)
            summary_messages = candidate
            if len(batch) == 4:
                break
        if not batch:
            return False

        originals = {task["task"]: task["request"] for task in batch}
        source_tokens = sum(candidates[index] for index in originals)
        min_tokens = max(_MIN_SUMMARY_INPUT, self.rough(summary_messages))
        if source_tokens < min_tokens:
            skipped = tuple(sorted(originals))
            if skipped != self.skipped_summary:
                self.skipped_summary = skipped
                self.emit(
                    "summary", status="skipped", tasks=list(skipped),
                    input_tokens=source_tokens, min_tokens=min_tokens,
                )
            return False
        self.summary_requests += 1
        try:
            write_json(self.storage / f"summary-request-{self.summary_requests:04}.json", {
                "tasks": sorted(originals), "messages": summary_messages, "output_reserve": reserve,
                "estimated_input": math.ceil(self.factor * self.rough(summary_messages)), "input_limit": input_limit,
            })
            summary = TaskSummary.model_validate_json(summarize(summary_messages, reserve))
            if set(summary.tasks) != originals.keys() or not summary.progress.strip():
                raise ValueError("The summary did not cover the complete batch.")
            if any(
                item.task not in originals or not item.quote.strip() or item.quote not in originals[item.task]
                for item in summary.constraints
            ):
                raise ValueError("The summary did not quote constraints from their source requests.")
            ids = {entry["id"] for task in batch for entry in task["evidence"]}
            verification_ids = {task["verification_evidence"] for task in batch if task["verification_evidence"]}
            ids.update(verification_ids)
            citations = set(_EVIDENCE_ID.findall(summary.progress))
            if citations - ids or verification_ids - citations:
                raise ValueError("The summary cited unknown evidence or omitted a verification reference.")
            distinct = {item.quote: item for item in [*self.constraints, *summary.constraints]}
            constraints = sorted(distinct.values(), key=lambda item: item.task)
            progress = "\n".join(dict.fromkeys([*self.progress.splitlines(), *summary.progress.splitlines()]))
            old_size = source_tokens + self.text_tokens(self.memory_message(self.progress, self.constraints))
            if self.text_tokens(self.memory_message(progress, constraints)) >= old_size:
                raise ValueError("The summary did not reduce the request.")
            summarized = self.summarized | originals.keys()
            write_json(self.storage / "task-summary.json", {
                "tasks": sorted(summarized), "progress": progress,
                "constraints": [item.model_dump() for item in constraints],
            })
        except (ValueError, OpenAIError, OSError) as exc:
            self.summary_failures += 1
            self.emit("summary", status="failed", tasks=sorted(originals), error=str(exc)[:300])
            return False
        self.progress, self.constraints, self.summarized = progress, constraints, set(summarized)
        for index in originals:
            del selected[index]
        self.emit(
            "summary", status="saved", tasks=sorted(originals), progress=self.progress,
            constraints=[item.model_dump() for item in self.constraints],
        )
        return True

    def select(
        self, history: list[dict], tools: list[dict], summarize: Callable | None, runtime: prompt.PromptPrefix | None,
    ) -> tuple[prompt.PromptParts, dict]:
        # Preserve original indexes for saved summaries and tool evidence in older sessions.
        selected = {
            i: message for i, message in enumerate(history)
            if runtime is None or message.get("extra", {}).get("context_category") != "project_rules"
        }
        source_checks: dict[str, dict | None] = {}

        def lookup(evidence: str) -> dict | None:
            if evidence not in source_checks:
                source_checks[evidence] = self.check_source(evidence) if self.check_source else None
            return source_checks[evidence]

        def recheck_message(ids: list[str]) -> str:
            sources = [f"{lookup(id)['path']} ({id})" for id in ids]
            return "Archived source needs recheck: " + ", ".join(sources) + ". Use read_file for the current content."

        def check_progress(progress: str) -> str:
            lines = []
            for line in progress.splitlines():
                stale = [
                    id for id in dict.fromkeys(_EVIDENCE_ID.findall(line))
                    if (source := lookup(id)) and source["status"] != "current"
                ]
                lines.append(recheck_message(stale) if stale else line)
            return "\n".join(lines)

        groups: list[list[int]] = []
        categories = {}
        group = None
        for index, message in selected.items():
            role = message.get("role")
            category = message.get("extra", {}).get("context_category")
            if category is not None or role == "system":
                categories[index] = category or "instructions"
                group = None
                continue
            categories[index] = "observations" if role == "tool" else "history"
            if role == "assistant" or group is None:
                group = []
                groups.append(group)
            group.append(index)

        prefix = self.rough(tools) + 12
        use_summary = self.config.strategy == "evidence"
        task_index = next((i for i in reversed(categories) if categories[i] == "task"), None)
        task = history[task_index] if task_index is not None else {}
        task_text = task.get("extra", {}).get("task_text", task.get("content") or "")
        if runtime:
            runtime = self.select_prefix(runtime, task_text)
            prefix += sum(self.text_tokens(text) for text in (runtime.rules, runtime.user_memory) if text)
        progress = check_progress(self.progress) if use_summary else ""

        def estimate() -> int:
            size = prefix + sum(self.message_tokens(message) for message in selected.values())
            return math.ceil(self.factor * size)

        before = estimate()
        # Once compacted, keep the resulting prefix stable across requests.
        selected.update(self.shortened)
        summarized = self.summarized if use_summary else set()
        for index in self.removed | summarized:
            selected.pop(index, None)
        older = groups[:-self.config.recent_groups]
        soft = math.ceil(self.input_limit * self.config.soft_threshold)
        hard = math.ceil(self.input_limit * self.config.hard_threshold)
        summary_limit = math.ceil(self.input_limit * self.config.summary_threshold)

        def shorten(index: int) -> bool:
            message = selected.get(index)
            if message is None or index in self.shortened or message.get("role") != "tool":
                return False
            content = message.get("content")
            if not message.get("extra", {}).get("evidence_id") or not isinstance(content, str):
                return False
            if len(content) <= self.config.preview_chars + 100:
                return False
            selected[index] = self.shortened[index] = self.preview(message)
            return True

        def remove_group(group: list[int]) -> None:
            self.removed.update(group)
            for index in group:
                selected.pop(index, None)
                self.shortened.pop(index, None)

        def history_tokens() -> int:
            return math.ceil(self.factor * sum(
                self.message_tokens(message) for index, message in selected.items()
                if index != task_index and categories[index] not in {"instructions", "project_rules"}
            ))

        if use_summary:
            ranges: dict[tuple[str, str], list[tuple[int, int]]] = {}
            for group in reversed(groups):
                if len(group) != 2 or history[group[1]].get("role") != "tool":
                    continue
                extra = history[group[1]].get("extra", {})
                if "end_line" not in extra or not extra.get("path") or not extra.get("sha256") or extra.get("returncode", 0):
                    continue
                path = Path(extra["path"]).as_posix()
                key = (path, extra["sha256"])
                start, end = extra["start_line"], extra["end_line"]
                if group in older and any(low <= start <= end <= high for low, high in ranges.get(key, [])):
                    remove_group(group)
                if group[1] in selected and group[1] not in self.shortened and not (
                    extra.get("output_limited") or extra.get("read_truncated")
                ):
                    ranges.setdefault(key, []).append((start, end))

        if use_summary and (estimate() >= soft or history_tokens() > self.config.history_threshold):
            for group in older:
                for index in group:
                    shorten(index)
                if estimate() < soft and history_tokens() <= self.config.history_threshold:
                    break

        if self.config.strategy != "original":
            for group in older:
                if estimate() < hard and (not use_summary or history_tokens() <= self.config.history_threshold):
                    break
                remove_group(group)

        if (
            summarize is not None and use_summary and self.config.summary_input_tokens and estimate() >= summary_limit
            and self._summarize_batch(history, selected, summarize, lookup, must_fit=estimate() > self.input_limit)
        ):
            progress = check_progress(self.progress)
            summarized = self.summarized

        if use_summary and task_index is not None:
            for index, message in list(selected.items()):
                completion = message.get("extra", {}).get("completion")
                if index < task_index and completion and self.message_tokens(message) < _MIN_SUMMARY_INPUT:
                    if self.removed.intersection(range(index + 1, completion["end"])):
                        remove_group([index])

        if use_summary:
            for index, message in selected.items():
                extra = message.get("extra", {})
                if message.get("role") != "tool":
                    continue
                ids = extra.get("search_sources", [])
                if (id := extra.get("evidence_id")) and "end_line" in extra:
                    ids = [id]
                elif extra.get("recalled"):
                    ids = [extra["recalled"]]
                stale = [id for id in ids if (source := lookup(id)) and source["status"] != "current"]
                if stale:
                    selected[index] = message | {"content": recheck_message(stale)}
                elif extra.get("recalled") and (id := extra.get("evidence_id")) and "archive_lines" not in extra:
                    content = message.get("content")
                    if isinstance(content, str):
                        selected[index] = message | {"content": content.replace(f"Evidence {id}", recall_heading(extra), 1)}

        emergency_shortened = []
        retained_refs = []
        carried_refs = []
        history_notes = []
        project = ""

        def visible_evidence() -> set[str]:
            return {
                message["extra"]["evidence_id"] for index, message in selected.items()
                if index not in self.shortened and message["role"] == "tool"
                and "evidence_id" in message.get("extra", {})
                and not (message["extra"].get("output_limited") or message["extra"].get("read_truncated"))
            }

        if use_summary:
            def tokens(*texts: str) -> int:
                return math.ceil(self.factor * sum(self.text_tokens(text) for text in texts if text))

            target = self.input_limit * 1_600 // 12_000
            facts, notes = self.task_evidence(history[task_index + 1:], lookup) if task_index is not None else ([], [])

            def hidden_evidence(limit: int) -> tuple[list[str], list[dict], set[str]]:
                if task_index is None:
                    return [], [], set()
                visible = visible_evidence()
                retained, refs = self.retained_evidence(history, task_index, limit, lookup)
                room = limit - tokens(retained)
                files, file_refs = "", set()
                if self.config.auto_recall:
                    files, file_refs = self.reusable_file_memory(task_text, visible, lookup, room)
                room -= tokens(files)
                state = self.fit_lines(
                    prompt.TOOL_RESULTS,
                    [text for id, text in facts if id not in visible | file_refs], room,
                )
                process = self.fit_lines(
                    prompt.FAILED_COMMANDS,
                    [text for id, text in notes if id not in visible], min(self.config.task_state_tokens, room - tokens(state)),
                )
                return [part for part in (files, state, process, retained) if part], refs, file_refs

            work, _, _ = hidden_evidence(target)
            folded_tasks = set()
            for index in sorted(selected):
                if estimate() + tokens(*work) <= self.input_limit and history_tokens() <= self.config.history_threshold:
                    break
                if index != task_index and categories[index] == "task":
                    selected.pop(index)
                    folded_tasks.add(index)
            if estimate() + tokens(*work) > self.input_limit:
                recent_tools = [
                    index for group in groups[-self.config.recent_groups:] for index in group
                    if index in selected and selected[index].get("role") == "tool"
                ]
                for index in sorted(recent_tools, key=lambda i: self.message_tokens(selected[i]), reverse=True):
                    if shorten(index):
                        emergency_shortened.append(index)
                    if estimate() + tokens(*work) <= self.input_limit:
                        break

            spare = self.input_limit - estimate()
            work, retained_refs, file_refs = hidden_evidence(min(target, spare))
            spare -= tokens(*work)
            history_limit = min(spare, self.config.history_threshold - history_tokens())
            note = self.history_note(history, folded_tasks, history_limit)
            spare -= tokens(note)
            related_limit = min(spare, self.input_limit // 10) if self.config.auto_recall else 0
            prior = self.prior_task_evidence(
                history, task_index, visible_evidence() | file_refs, selected.keys(), lookup,
                min(self.config.cross_turn_memory_tokens, related_limit),
            ) if task_index is not None else ""
            if prior:
                carried_refs = _EVIDENCE_ID.findall(prior)
            prior_cost = tokens(prior)
            soft_spare = soft - (self.input_limit - spare) - prior_cost
            related = self.summary_excerpt(progress, task_text, related_limit - prior_cost, soft_spare)
            history_notes = [part for part in (*work, prior, related, note) if part]

        spare = self.input_limit - estimate() - math.ceil(self.factor * sum(map(self.text_tokens, history_notes)))
        if self.config.auto_recall and task_index is not None and self.config.project_memory_tokens:
            visible = visible_evidence()
            sources = [
                extra for message in selected.values() if (extra := message.get("extra", {})).get("evidence_id") in visible
                and {"path", "sha256", "start_line", "end_line"} <= extra.keys()
            ]
            project = self.recall_project(task_text, min(spare, self.config.project_memory_tokens), sources)

        if runtime:
            if project:
                spare -= math.ceil(self.factor * self.text_tokens(project))
            runtime = self.limit_workspace(runtime, min(self.config.workspace_tokens, spare), self.factor)

        parts = prompt.PromptParts.from_history([selected[i] for i in sorted(selected)], runtime)
        parts.history_notes = history_notes
        parts.project_memory = project
        return parts, {
            "strategy": self.config.strategy, "before": before,
            "limit": self.input_limit, "output_reserve": self.config.output_reserve,
            "section_budgets": {
                "system": self.config.system_tokens, "repository": self.config.repository_tokens,
                "user_memory": self.config.user_memory_tokens, "task_state": self.config.task_state_tokens,
                "workspace": self.config.workspace_tokens, "project_memory": self.config.project_memory_tokens,
            },
            "shortened": sorted(self.shortened), "removed": sorted(self.removed), "selected": list(selected),
            "emergency_shortened": emergency_shortened,
            "limited_outputs": [
                message["extra"]["evidence_id"] for message in selected.values()
                if message.get("extra", {}).get("output_limited")
            ],
            "source_checks": [source | {"evidence": id} for id, source in source_checks.items() if source],
            "retained_evidence": retained_refs,
            "carried_evidence": list(dict.fromkeys(carried_refs)),
            "summarized": sorted(summarized), "thresholds": [soft, hard, summary_limit],
        }

    def prepare(
        self, history: list[dict], tools: list[dict], to_wire: Callable,
        summarize: Callable[[list[dict], int], str] | None = None, *, runtime: prompt.PromptPrefix | None = None,
    ) -> list[dict]:
        parts, report = self.select(history, tools, summarize, runtime)
        layers, wire = parts.assemble(to_wire)
        sections = list(layers)
        current = len(parts.history) - parts.current_start()
        if current:
            sections[-current:] = ["current_request"] * current
        sections = ["system" if message["role"] == "system" else "repository" if section == "instructions" else section
                    for section, message in zip(sections, wire, strict=True)]
        report["sections"] = sections
        sizes = dict.fromkeys(("system", "repository", "workspace", "user_memory", "history", "project_memory", "current_request"), 0)
        for section, message in zip(sections, wire, strict=True):
            sizes[section] += self.rough(message)
        sizes["tools"] = self.rough(tools) + 12
        report["section_tokens"] = {key: math.ceil(size * self.factor) for key, size in sizes.items()}
        report["protected_over_budget"] = [
            key for key in ("system", "repository", "user_memory")
            if report["section_tokens"][key] > report["section_budgets"][key]
        ]
        buckets = sizes.copy()
        buckets["instructions"] = buckets.pop("system") + buckets.pop("repository")
        buckets["history"] += buckets.pop("current_request")
        self.last_base_estimate = sum(buckets.values())
        estimated = math.ceil(self.factor * self.last_base_estimate)
        self.requests += 1
        report.update(
            request=self.requests, estimated=estimated,
            history_counts={
                role: sum(m.get("role") == role for m in parts.history) for role in ("user", "assistant", "tool")
            } | {"notes": len(parts.history_notes)},
            memory={layer: message["content"] for layer, message in zip(layers, wire)
                    if layer in {"project_memory", "user_memory"}},
            categories={key: math.ceil(value * self.factor) for key, value in buckets.items()},
        )
        blocked = self.config.strategy != "original" and estimated > self.input_limit
        self.emit("context", **report, blocked=blocked)
        write_json(self.storage / f"request-{self.requests:04}.json", report | {
            "messages": wire, "layers": layers, "tools": tools, "sent": not blocked,
        })
        if blocked:
            raise ContextBudgetExceeded({
                "role": "exit", "content": "Protected messages exceed the input budget.",
                "extra": {"exit_status": "ContextBudgetExceeded", "submission": ""},
            })
        return wire

    def record_usage(self, message: dict, *, summary: bool = False, purpose: str = "summary") -> None:
        extra = message.get("extra", {})
        raw = extra.get("response")
        usage = (raw.get("usage") or {}) if isinstance(raw, dict) else {}
        actual = usage.get("prompt_tokens", usage.get("input_tokens"))
        details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
        cached = usage.get("prompt_cache_hit_tokens", details.get("cached_tokens"))
        if not summary and isinstance(actual, int) and self.last_base_estimate:
            ratio = min(3.0, max(0.35, actual / self.last_base_estimate))
            self.factor = self.factor * 0.7 + ratio * 0.3
        uncached = actual - cached if isinstance(actual, int) and isinstance(cached, int) else None
        self.emit(
            "usage", request=None if summary else self.requests, purpose=purpose if summary else "agent",
            input=actual, cached=cached,
            uncached=usage.get("prompt_cache_miss_tokens", uncached),
            reported_cost=extra.get("cost"), calibration=round(self.factor, 3),
        )


class WorkbenchModel(LitellmModel):
    abort_exceptions = [*LitellmModel.abort_exceptions, TurnCancelled]
    cancel_event: Event
    context: ContextBudget
    get_prefix: Callable[[], prompt.PromptPrefix] | None = None
    summarize_tasks: Callable[[list[dict], int], str] | None = None
    tool_definitions: Callable[[], list[dict]]
    tool_permitted: Callable[[str], bool] | None = None
    redact: Callable | None = None

    @property
    def tools(self) -> list[dict]:
        return [tool for tool in self.available_tools
                if self.tool_permitted is None or self.tool_permitted(tool["function"]["name"])]

    @property
    def available_tools(self) -> list[dict]:
        return self.tool_definitions()

    def prepare_request(self, messages: list[dict]) -> list[dict]:
        return self._prepare_messages_for_api(messages)

    def _prepare_messages_for_api(self, messages: list[dict]) -> list[dict]:
        prepared = super()._prepare_messages_for_api
        return self.context.prepare(
            messages, self.tools, lambda history: self.redact(prepared(history)) if self.redact else prepared(history),
            self.summarize_tasks, runtime=self.get_prefix() if self.get_prefix else None,
        )

    def _completion(self, messages: list[dict[str, str]], **params):
        return wait_for_model(
            lambda: litellm.acompletion(model=self.config.model_name, messages=messages, **params),
            self.cancel_event,
        )

    def _retry(self):
        attempts = super()._retry()
        attempts.sleep = self.cancel_event.wait
        return attempts

    def summarize(self, messages: list[dict], reserve: int, *, purpose: str = "summary") -> tuple[str, float]:
        excluded = {"tools", "tool_choice", "parallel_tool_calls", "max_tokens", "max_completion_tokens", "stream"}
        params = {
            key: value for key, value in self.config.model_kwargs.items()
            if key not in excluded
        }
        limit_key = "max_completion_tokens" if "max_completion_tokens" in self.config.model_kwargs else "max_tokens"
        params.update({limit_key: reserve, "response_format": {"type": "json_object"}, "stream": False})
        params.setdefault("timeout", 45)
        response = self._completion(messages, **params)
        cost = self._calculate_cost(response)["cost"]
        GLOBAL_MODEL_STATS.add(cost)
        self.context.record_usage({"extra": {"response": response.model_dump(), "cost": cost}}, summary=True, purpose=purpose)
        choice = response.choices[0] if response.choices else None
        text = choice.message.content if choice is not None and choice.finish_reason != "length" else ""
        return text or "", cost

    def _query(self, messages: list[dict[str, str]], **kwargs):
        params = self.config.model_kwargs | kwargs
        limit_key = "max_completion_tokens" if "max_completion_tokens" in params else "max_tokens"
        reserve = self.context.config.output_reserve
        kwargs[limit_key] = min(params.get(limit_key) or reserve, reserve)
        return super()._query(messages, **kwargs)

    def query_prepared(self, messages: list[dict], **kwargs) -> dict:
        try:
            message = super().query_prepared(messages, **kwargs)
        except FormatError as exc:
            self.context.record_usage(exc.messages[0])
            raise
        self.context.record_usage(message)
        return message

    def _parse_actions(self, response) -> list[dict]:
        choice = response.choices[0]
        if not choice.message.tool_calls and choice.finish_reason == "stop":
            if isinstance(choice.message.content, str) and choice.message.content.strip():
                return []
        try:
            return parse_toolcall_actions(
                choice.message.tool_calls or [],
                format_error_template=self.config.format_error_template,
                template_kwargs={"finish_reason": choice.finish_reason},
                extra_tools=tuple(tool["function"]["name"] for tool in self.available_tools if tool["function"]["name"] != "bash"),
            )
        except FormatError as exc:
            if choice.message.tool_calls:
                self.context.emit("tool_protocol_error", error_code="invalid_call_format", text=exc.messages[0]["content"])
            raise
