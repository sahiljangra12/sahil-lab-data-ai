"""Score a model on InfiAgent-DABench: 257 questions with checkable answers.

    python -m sahil_lab_ai.dabench --model qwen3:4b --base-url http://localhost:11434/v1 --out results/base.jsonl
    python -m sahil_lab_ai.dabench --score results/base.jsonl
"""
import argparse
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

from .agent import solve_stream

REPO = "https://github.com/InfiAgent/InfiAgent"
COMMIT = "3d6c4a70198e0a41fadf539f5b43c88b8c1a2d9c"
DATA = "examples/DA-Agent/data"


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def download(folder="data/dabench"):
    """Fetch the benchmark at a fixed commit, so scores stay comparable over time."""
    folder = Path(folder)
    if not (folder / DATA).exists():
        folder.mkdir(parents=True, exist_ok=True)
        for args in (["init", "-q"], ["fetch", "-q", "--depth", "1", REPO, COMMIT],
                     ["checkout", "-q", "FETCH_HEAD"]):
            subprocess.run(["git", "-C", str(folder), *args], check=True)
    return folder / DATA


def load(data, limit=None):
    data = Path(data)
    labels = {r["id"]: dict(r["common_answers"]) for r in read_jsonl(data / "da-dev-labels.jsonl")}
    rows = read_jsonl(data / "da-dev-questions.jsonl")
    if limit and limit < len(rows):  # an even spread over the file, same rows every time
        rows = [rows[int(i * len(rows) / limit)] for i in range(limit)]
    return [{"id": r["id"], "level": r["level"], "concepts": r["concepts"], "labels": labels[r["id"]],
             "files": [data / "da-dev-tables" / r["file_name"]],
             "question": f"{r['question']}\n\nConstraints: {r['constraints']}\n\n"
                         f"Give the final answer in this format: {r['format']}"} for r in rows]


def same(got, want):
    """The official rule: identical text, or numbers within 1e-6."""
    if got == want:
        return True
    try:
        return abs(float(got) - float(want)) < 1e-6
    except (TypeError, ValueError):
        return False


def grade(answer, labels):
    found = dict(re.findall(r"@(\w+)\[(.*?)\]", answer))
    return {k: same(found.get(k), v) for k, v in labels.items()}


def score(records):
    """Every question asked counts. (The official script skips empty replies, which flatters
    a model that gives up; the two agree when every question got a reply.)"""
    if not records:
        raise ValueError("no records to score")
    right = [all(r["parts"].values()) for r in records]
    by_level = defaultdict(list)
    for r, ok in zip(records, right):
        by_level[r["level"]].append(ok)
    parts = [p for r in records for p in r["parts"].values()]
    return {
        "questions": len(records),
        "accuracy": sum(right) / len(right),
        "accuracy_by_part": sum(parts) / len(parts),
        "by_level": {k: sum(v) / len(v) for k, v in sorted(by_level.items())},
        "no_final_answer": sum(not r["answer"] for r in records) / len(records),
        "code_errors_per_question": sum(r["errors"] for r in records) / len(records),
    }


def evaluate(generate, tasks, out, batch=16, max_turns=6, timeout=60):
    """Run the tasks and append to `out`; running it again continues where it stopped."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    wanted = {t["id"] for t in tasks}
    done = {r["id"] for r in read_jsonl(out)} if out.exists() else set()
    todo = [t for t in tasks if t["id"] not in done]
    runs = solve_stream(todo, generate, width=batch, max_turns=max_turns, timeout=timeout)
    for n, (i, r) in enumerate(runs, 1):
        t = todo[i]
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"id": t["id"], "level": t["level"], "concepts": t["concepts"],
                                "parts": grade(r["answer"], t["labels"]), **r}) + "\n")
        if n % 10 == 0 or n == len(todo):
            print(f"{n}/{len(todo)} done", flush=True)
    return score([r for r in read_jsonl(out) if r["id"] in wanted])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--score", metavar="FILE", help="only score a finished run")
    p.add_argument("--model")
    p.add_argument("--base-url", default="http://localhost:11434/v1", help="OpenAI-style server")
    p.add_argument("--out", default="results/run.jsonl")
    p.add_argument("--limit", type=int, help="score a fixed, evenly spread subset")
    a = p.parse_args()
    if a.score:
        result = score(read_jsonl(a.score))
    else:
        if not a.model:
            p.error("--model is required")
        from .models import server
        result = evaluate(server(a.model, a.base_url), load(download(), a.limit), a.out, batch=1)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
