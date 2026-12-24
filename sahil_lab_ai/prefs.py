"""Preference pairs: the same conversation with a better and a worse next message, for the DPO step (dpo.py).

Nobody's opinion and no other AI decides which is better. Each pair is kept only when a check passes:

    wrong_method   both codes were run on the same table; the worse one gives a clearly different figure
    broken_code    the better code runs, the worse one raises an error
    wrong_number   every number in the better answer was printed; the changed one in the worse answer was not
    overclaim      the worse answer drops the caveat and says the result is proven
    invented       the file lacks what is needed; the better answer says so, the worse one makes up a figure

    python -m sahil_lab_ai.prefs --n 900 --out data/preferences_v1.jsonl
"""
import argparse
import hashlib
import json
import os
import random
import re
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .chat import extract_code, output_message, start
from .econ import TASKS, make_panel
from .sandbox import Sandbox
from .synth import LOOK, values

NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w]|\.\d)")
FREE = {"10", "0.0001", "5"}                       # rules of thumb the answers name, not results

# the common shortcut instead of a difference-in-differences
DID_NAIVE = ("d = df.dropna(subset=['{y}'])\nt = d[d['{tr}'] == 1]\na, b = t[t['after'] == 1]['{y}'], t[t['after'] == 0]['{y}']\n"
             "print('effect =', float(f'{{a.mean() - b.mean():.4g}}'))\nprint('se =', float(f'{{(a.var() / len(a) + b.var() / len(b)) ** .5:.4g}}'))")
# task -> (what the mistake is, the change to the right code, the printed figure it spoils)
MISTAKES = {
    "e_did": ("compares treated before and after, with no comparison group",
              lambda code, c: DID_NAIVE.format(**c), "effect"),
    "e_iv": ("takes the second-stage residuals from the fitted values", lambda code, c: re.sub(r"y - np\.column_stack\(\[one, x\]\) @ b.*", "y - Xh @ b", code), "se"),
    "e_fe": ("leaves the fixed effects out", lambda code, c: re.sub(r"w = d(\[\[.*?\]\]) - .*", r"w = d\1 - d\1.mean()", code), "within"),
    "e_robust": ("treats every row as its own cluster", lambda code, c: code.replace(f"d['{c['unit']}'].to_numpy())", "np.arange(len(d)))"), "se_clustered"),
}
CAVEAT = re.compile(r"(?: I would not read it as| It is the effect of| It is causal only if| ?Fixed effects remove| A better fit does not).*$", re.S)

# several wordings each, so a phrase is not enough to tell the worse answer
PROOF = ["This proves that {x} causes the change in {y}.", "So {x} is the cause of the change in {y}.", "The effect of {x} on {y} is therefore certain.", "Changing {x} will change {y} by exactly this much."]
MADE_UP = ["The estimated effect on {y} is {v} (p = 0.01).", "I estimate an effect of {v} on {y}, using the columns that are there.", "The effect on {y} is {v}. The usual assumptions hold.", "{y} changes by {v}, which is statistically significant."]


def printed(msgs):
    return set(NUM.findall(" ".join(m["content"] for m in msgs[1:] if m["role"] == "user")))


def honest(text, msgs):
    return all(x in printed(msgs) or x in FREE for x in NUM.findall(text))


def wrong_number(rng, answer, msgs):
    seen = printed(msgs)
    spots = [m for m in NUM.finditer(answer) if m.group() not in FREE and "." in m.group() and float(m.group())]
    rng.shuffle(spots)
    for m in spots:
        x, k = float(m.group()), len(m.group().split(".")[1])
        for f in rng.sample([.1, 10, -1, 1.4, .6], 5):
            new = f"{x * f:.{k}f}"
            if new not in seen and new not in FREE and float(new) and abs(float(new) - x) > .2 * abs(x):
                return answer[:m.start()] + new + answer[m.end():], f"{m.group()} was printed; {new} was not"
    return None


def make_pairs(seed):
    rng = random.Random(seed)
    file, df, c = make_panel(rng)
    task = rng.choice(TASKS)
    question, plan, code, answer = task(rng, c)
    pairs = []

    def add(kind, prompt, good, bad, why):
        assert good.strip() != bad.strip()
        pairs.append({"prompt": prompt, "chosen": good, "rejected": bad, "kind": kind, "task": task.__name__[2:], "why": why, "seed": seed})

    look = rng.choice(LOOK).format(f=file)
    say = lambda text, src: f"{text}\n\n```python\n{src}\n```"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / file
        df.to_csv(path, index=False)
        with Sandbox([path]) as box:
            msgs = start(question, [file])
            ok, out = box.run(look)
            assert ok, out
            msgs += [{"role": "assistant", "content": say("I will look at the data first.", look)}, output_message(out)]
            ok, right = box.run(code)
            if not ok:
                raise RuntimeError(f"seed {seed}: {right}")
            v, good = values(right), say(plan, code)
            if task.__name__ in MISTAKES:
                what, change, key = MISTAKES[task.__name__]
                bad = change(code, c)
                ok, out = box.run(bad)
                w = values(out) if ok else {}
                if bad != code and key in w and abs(float(w[key]) - float(v[key])) > .1 * abs(float(v[key])):
                    add("wrong_method", list(msgs), good, say(plan, bad), f"{what}: {key} {w[key]} instead of {v[key]}")
            col = rng.choice([c["y"], c["x"]] if f"'{c['x']}'" in code else [c["y"]])
            bad = code.replace(f"'{col}'", f"'{col.title()}'")
            ok, out = box.run(bad)
            if not ok and "Error" in out:
                add("broken_code", list(msgs), good, say(plan, bad), out.strip().splitlines()[-1][:120])
        after = msgs + [{"role": "assistant", "content": good}, output_message(right)]
        final = answer(v)
        if honest(final, after):
            if (hit := wrong_number(rng, final, after)):
                add("wrong_number", after, final, *hit)
            cut = CAVEAT.sub("", final)
            if cut != final:
                cause = c["tr"] if task.__name__ == "e_did" else c["x"]
                add("overclaim", after, final, cut + " " + rng.choice(PROOF).format(x=cause, y=c["y"]), "a causal claim the file cannot support")
        lost, need = ("after", TASKS[0]) if rng.random() < .5 else (c["z"], TASKS[1])
        gone = df.drop(columns=[lost] + (["year"] if lost == "after" else []))
        q2 = need(rng, c)[0]
        gone.to_csv(path, index=False)
        with Sandbox([path]) as box:
            ok, out = box.run("import pandas as pd\ndf = pd.read_csv('" + file + "')\nprint(df.shape)\nprint(list(df.columns))")
            assert ok and lost not in gone.columns
            m2 = start(q2, [file]) + [{"role": "assistant", "content": say("I will look at the data first.", "import pandas as pd\ndf = pd.read_csv('" + file + "')\nprint(df.shape)\nprint(list(df.columns))")}, output_message(out)]
        cols = ", ".join(gone.columns)
        good = (f"This file cannot support a difference-in-differences: nothing in it says which rows come before the change and which after. The columns are {cols}. With a date, or a column marking the period after the change, I can estimate it." if lost == "after" else
                f"This file cannot support that estimate: it has no {lost} column to use as an instrument. The columns are {cols}. An ordinary regression is possible, but it would show an association, not an effect.")
        fake = f"{rng.uniform(.3, 6):.2f}"
        if fake not in printed(m2):
            add("invented", m2, good, rng.choice(MADE_UP).format(y=c["y"], v=fake), f"there is no {lost} column, and {fake} was never printed")
    return pairs


def check(p):
    """What can be checked from the pair alone. Used by the tests and before training."""
    if p["chosen"] == p["rejected"] or p["prompt"][-1]["role"] != "user":
        return False
    if p["kind"] in ("wrong_number", "invented"):
        return honest(p["chosen"], p["prompt"]) and not honest(p["rejected"], p["prompt"])
    if p["kind"] == "overclaim":
        return any(re.search(re.escape(x).replace(r"\{x\}", r"\w+").replace(r"\{y\}", r"\w+"), p["rejected"]) for x in PROOF) and p["rejected"][:40] == p["chosen"][:40]
    return bool(extract_code(p["chosen"])) and extract_code(p["chosen"]) != extract_code(p["rejected"])


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--n", type=int, default=900, help="tables to make; each gives up to five pairs")
    a.add_argument("--seed", type=int, default=21)
    a.add_argument("--out", default="data/preferences_v1.jsonl")
    o = a.parse_args()
    first = o.seed * 10**6
    with ThreadPoolExecutor(os.cpu_count() or 2) as pool:
        rows = [p for r in pool.map(make_pairs, range(first, first + o.n)) for p in r]
    failed = [p for p in rows if not check(p)]
    rows = [p for p in rows if check(p)]
    for p in rows:                                  # whole tables are held out, so no test pair shares a table with training
        p["split"] = "test" if p["seed"] % 10 == 0 else "train"
    body = "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in rows)
    Path(o.out).write_text(body, encoding="utf-8")
    man = {"file": Path(o.out).name, "version": "v1", "pairs": len(rows), "dropped_by_checks": len(failed), "split": dict(Counter(p["split"] for p in rows)), "kinds": dict(sorted(Counter(p["kind"] for p in rows).items())),
           "sha256": hashlib.sha256(body.encode()).hexdigest(), "seeds": [first, first + o.n - 1], "provenance": "Invented tables; code was run; the worse message is a planted mistake. No text from another company's AI.",
           "personal_data": "none", "licence": "MIT", "used_in_training_so_far": False}
    Path(o.out).with_suffix(".manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
