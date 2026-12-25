import argparse
import json
from hashlib import sha256
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("runs", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
p = args.runs.resolve()
out = args.output
out.parent.mkdir(parents=True, exist_ok=True)


def read(path):
    return json.loads(path.read_text())


fixtures = read(Path(__file__).with_name("memory-fixtures.json"))
data = {}
for arm in ("related", "off", "irrelevant"):
    rows = [read(f) for f in sorted((p / arm).glob("*/result.json"))]
    assert len(rows) == 12
    for row in rows:
        archive = Path(row.pop("archive"))
        request = read(archive / "request-0001.json")
        row["first_related_memory"] = [
            m["content"] for section, m in zip(request["layers"], request["messages"]) if section in {"project_memory", "relevant_memory"}
        ]
        without = {
            "messages": [
                m for section, m in zip(request["layers"], request["messages"]) if section not in {"project_memory", "relevant_memory"}
            ],
            "tools": request["tools"],
        }
        workspace = p / arm / Path(row["case"]).stem / "workspace"
        value = json.dumps(without, sort_keys=True).replace(str(workspace), "<WORKSPACE>")
        row["first_nonmemory_sha256"] = sha256(value.encode()).hexdigest()
        assert request["sent"] and row["has_first_request"] and not row["leak"]
        assert row["hit"] == (arm == "related") and row["decoy_hit"] == (arm == "irrelevant")
    data[arm] = {
        "rows": rows,
        "summary": {
            key: sum(row[key] for row in rows)
            for key in ("correct", "hit", "decoy_hit", "repeat_reads", "tools", "executed", "search", "recall", "input")
        },
    }
for row in data["related"]["rows"]:
    assert (
        len({r["first_nonmemory_sha256"] for group in data.values() for r in group["rows"] if r["case"] == row["case"]})
        == 1
    )
related = {r["case"]: r for r in data["related"]["rows"]}
matched = {}
for arm in ("off", "irrelevant"):
    pairs = [(related[r["case"]], r) for r in data[arm]["rows"] if r["correct"] and related[r["case"]]["correct"]]
    matched[arm] = {"joint_pass": len(pairs)}
    for key in ("repeat_reads", "tools", "input"):
        matched[arm][key] = {"related": sum(a[key] for a, b in pairs), "control": sum(b[key] for a, b in pairs)}
report = {
    "protocol": {
        "model": "deepseek-flash",
        "cases": 12,
        "repetitions": 1,
        "limit": 6,
        "tools": ["read_file", "search_evidence", "recall_output"],
        "design": "The same files and historical evidence in all three arms. Related arm uses production project-memory recall; off has no project memory; irrelevant inserts comparable unrelated content in the same section. Transcript and task summary hidden. Nonmemory bytes checked equal after workspace normalization.",
        "scope": "Short read-only synthetic tasks. First-round archived reads seeded deterministically. Outcome based on exact final sentence. This does not measure cross-task edits or all memory channels.",
    },
    "fixtures": fixtures,
    "arms": data,
    "paired_success": matched,
}
out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
for arm, group in data.items():
    print(arm, group["summary"])
print(matched)
