"""Did training help? A paired comparison of two scored runs on the same questions.

    python -m sahil_lab_ai.compare results/before.jsonl results/after.jsonl
"""
import json
import random
import sys
from math import comb

from .dabench import read_jsonl


def compare(before, after, draws=10000, seed=0):
    a = {r["id"]: all(r["parts"].values()) for r in before}
    b = {r["id"]: all(r["parts"].values()) for r in after}
    ids = sorted(a.keys() & b.keys())
    if not ids:
        raise ValueError("the two runs share no questions")
    fixed = sum(b[i] and not a[i] for i in ids)
    broken = sum(a[i] and not b[i] for i in ids)
    n = fixed + broken
    # exact McNemar test: if training did nothing, fixed and broken are a coin flip
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(fixed, broken) + 1)) / 2**n) if n else 1.0
    rng, gaps = random.Random(seed), [b[i] - a[i] for i in ids]
    boot = sorted(sum(rng.choices(gaps, k=len(gaps))) / len(gaps) for _ in range(draws))
    low, high = boot[int(0.025 * draws)], boot[int(0.975 * draws) - 1]
    gain = sum(gaps) / len(ids)
    if p < 0.05:
        verdict = "better" if gain > 0 else "worse"
    else:
        verdict = "no clear difference"
    return {"questions": len(ids), "before": sum(a[i] for i in ids) / len(ids),
            "after": sum(b[i] for i in ids) / len(ids), "gain": gain, "gain_95ci": [low, high],
            "fixed": fixed, "broken": broken, "p_value": p, "verdict": verdict}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    print(json.dumps(compare(read_jsonl(sys.argv[1]), read_jsonl(sys.argv[2])), indent=2))
