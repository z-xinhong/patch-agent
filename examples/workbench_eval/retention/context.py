import argparse
import json
from itertools import product
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from minisweagent.run.utilities.workbench_context import FILE_TOOLS, ContextBudget, ContextConfig
from minisweagent.run.utilities.workbench_workspace import EvidenceStore, WorkbenchConfig, Workspace

FILLER_LINE = "filler line that only exists to make this file long enough to be clipped"


class RetainAll(ContextConfig):
    @property
    def history_threshold(self) -> int:
        return self.input_limit


def wire(messages):
    return [{key: value for key, value in message.items() if key != "extra"} for message in messages]


def run(count, filler_lines=40, long_request=False):
    with TemporaryDirectory() as directory:
        storage = Path(directory)
        root = storage / "project"
        root.mkdir()
        archive = EvidenceStore(storage / "evidence")
        workspace = Workspace(root, WorkbenchConfig(storage_dir=storage), {}, {})
        history = [
            {"role": "system", "content": "Use tools to investigate the workspace."},
            {
                "role": "user",
                "content": "Read every file in this repo.",
                "extra": {
                    "context_category": "task",
                    "completion": {"end": 2 * count + 2, "submission": "Read everything"},
                },
            },
        ]
        facts = []
        for i in range(count):
            file = f"file{i:02d}.txt"
            head = f"head-fact-{i:02d} port is {8000 + i}"
            middle = f"middle-fact-{i:02d} timeout is {30 + i}"
            tail = f"tail-fact-{i:02d} owner is team-{i}"
            (root / file).write_text(
                "\n".join(
                    [
                        head,
                        *([FILLER_LINE] * (filler_lines // 2)),
                        middle,
                        *([FILLER_LINE] * (filler_lines - filler_lines // 2)),
                        tail,
                    ]
                )
                + "\n"
            )
            result = workspace.read_file(file)
            id = archive.save("read_file " + file, result)
            history.extend(
                [
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": id,
                                "type": "function",
                                "function": {"name": "read_file", "arguments": json.dumps({"path": file})},
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "content": result["output"],
                        "tool_call_id": id,
                        "extra": result["extra"]
                        | {"evidence_id": id, "raw_output": result["output"], "label": "read_file " + file},
                    },
                ]
            )
            facts.append((head, middle, tail))
        request = "Summarize what each file told us."
        if long_request:
            request += " Keep each file separate, preserve distinctions between head, middle and tail, and flag missing information."
        history.extend(
            [
                {"role": "assistant", "content": "Read everything."},
                {"role": "user", "content": request, "extra": {"context_category": "task"}},
            ]
        )

        def check(id):
            source = archive.source(id)
            return source | {"status": workspace.check_source(source)} if source else None

        runs = {}
        for arm, config in {
            "full": RetainAll(
                context_window=65536, output_reserve=4096, soft_threshold=1, hard_threshold=1,
                summary_threshold=1, recent_groups=100,
            ),
            "default": ContextConfig(),
            **{f"{k}k": ContextConfig(context_window=k * 1024, output_reserve=4096) for k in (12, 14, 16, 20, 24, 32)},
        }.items():
            folder = storage / arm
            folder.mkdir()
            budget = ContextBudget(config, folder, lambda *args, **kwargs: None)
            budget.check_source = check
            messages = budget.prepare(history, FILE_TOOLS, wire)
            saved = json.loads((folder / "request-0001.json").read_text())
            serialized = json.dumps(messages, ensure_ascii=False, separators=(",", ":"))
            hits = [
                {"file": i, "head": head in serialized, "middle": middle in serialized, "tail": tail in serialized}
                for i, (head, middle, tail) in enumerate(facts)
            ]
            assert messages[-1]["content"] == request
            runs[arm] = dict(
                chars=len(serialized),
                estimated_input=saved["estimated"],
                head_kept=sum(row["head"] for row in hits),
                mid_kept=sum(row["middle"] for row in hits),
                tail_kept=sum(row["tail"] for row in hits),
                shortened=len(saved["shortened"]),
                removed=len(saved["removed"]),
                facts=hits,
            )
        assert runs["full"]["head_kept"] == runs["full"]["tail_kept"] == count
        for arm in runs.keys() - {"full"}:
            runs[arm]["char_reduction_pct"] = round(100 * (1 - runs[arm]["chars"] / runs["full"]["chars"]), 2)
        return {"files": count, "filler_lines": filler_lines, "long_request": long_request, "arms": runs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--matrix", action="store_true")
    args = parser.parse_args()
    rows = (
        [run(*case) for case in product((4, 12, 24), (20, 40), (False, True))]
        if args.matrix
        else [run(count) for count in (4, 8, 16, 24)]
    )
    summaries = {}
    for name in ("default", "16k", "20k"):
        compact = [row["arms"][name] for row in rows]
        summaries[f"summary_{name}"] = {
            "configurations": len(rows),
            "average_full_chars": round(mean(row["arms"]["full"]["chars"] for row in rows), 2),
            "average_compacted_chars": round(mean(arm["chars"] for arm in compact), 2),
            "average_row_reduction_pct": round(mean(arm["char_reduction_pct"] for arm in compact), 2),
            "maximum_row_reduction_pct": max(arm["char_reduction_pct"] for arm in compact),
            "direct_facts": sum(arm[key] for arm in compact for key in ("head_kept", "mid_kept", "tail_kept")),
            "total_facts": sum(row["files"] * 3 for row in rows),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "protocol": "Pico retention-style fixtures with an extra fact in the middle. Archived real reads; current Patch Agent prompt builder; one deterministic sample per configuration. Full baseline keeps history; no provider calls. Characters are compact JSON message serialization; tokens are estimates.",
                "rows": rows,
                **summaries,
            },
            indent=2,
        )
        + "\n"
    )
