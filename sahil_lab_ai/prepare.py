"""Build the training file.

    python -m sahil_lab_ai.prepare --synthetic 1500 --traces 1500 --out data/train.jsonl
"""
import argparse
import json
import os
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import traces
from .synth import make_example


def synthetic(n, seed=0):
    # threads are enough: the work happens in the sandbox processes
    with ThreadPoolExecutor(os.cpu_count() or 2) as pool:
        return list(pool.map(make_example, range(seed * 10**6, seed * 10**6 + n)))


def from_traces(n, seed=0):
    from huggingface_hub import hf_hub_download

    out, seen = [], Counter()
    for name in traces.FILES:
        path = hf_hub_download(traces.REPO, name, repo_type="dataset")
        records = json.loads(Path(path).read_text(encoding="utf-8"))
        seen["read"] += len(records)
        for r in filter(traces.usable, records):
            msgs = traces.convert(r)
            if msgs:
                out.append({"messages": msgs, "task": "trace", "kind": "trace", "seed": None})
    print(f"traces: {seen['read']} read, {len(out)} usable")
    if not out:
        raise RuntimeError("no usable traces: the dataset format may have changed; use --traces 0")
    random.Random(seed).shuffle(out)
    return out[:n]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--synthetic", type=int, default=1500)
    p.add_argument("--traces", type=int, default=1500)
    p.add_argument("--extra", help="your own conversations, JSONL with a 'messages' list per line")
    p.add_argument("--extra-limit", type=int, help="use only the first N of them")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/train.jsonl")
    a = p.parse_args()
    rows = synthetic(a.synthetic, a.seed) if a.synthetic else []
    if a.traces:
        rows += from_traces(a.traces, a.seed)
    if a.extra:
        rows += [json.loads(x) for x in Path(a.extra).read_text(encoding="utf-8").splitlines() if x.strip()][:a.extra_limit]
    random.Random(a.seed).shuffle(rows)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} conversations -> {out}")
    print(dict(Counter(r.get("task", "extra") for r in rows).most_common()))


if __name__ == "__main__":
    main()
