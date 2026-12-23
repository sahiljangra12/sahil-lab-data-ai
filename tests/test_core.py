import json
import re

import pandas as pd
import pytest

from sahil_lab_ai import chat, dabench, synth, traces
from sahil_lab_ai.agent import solve_batch
from sahil_lab_ai.compare import compare
from sahil_lab_ai.sandbox import Sandbox


def test_sandbox_keeps_variables_and_reports_errors():
    with Sandbox(timeout=20) as box:
        assert box.run("x = 20\nx + 1") == (True, "21\n")
        ok, out = box.run("y = 1\nprint(x)\n1/0")
        assert not ok and out.startswith("20\n") and "ZeroDivisionError (line 3)" in out
        assert box.run("print(y)") == (True, "1\n")


def test_sandbox_survives_loops_and_crashes_and_hides_secrets(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "secret")
    with Sandbox(timeout=2) as box:
        assert "TimeoutError" in box.run("while True: pass")[1]
        assert "crashed" in box.run("import os; os._exit(1)")[1]
        assert box.run("import os; print(os.environ.get('HF_TOKEN'))")[1] == "None\n"


def test_extract_code():
    assert chat.extract_code("Look:\n```python\nprint(1)\n```") == "print(1)"
    assert chat.extract_code("The answer is 3.") is None


def test_agent_loop_fixes_an_error(tmp_path):
    f = tmp_path / "a.csv"
    pd.DataFrame({"v": [1, 2, 6]}).to_csv(f, index=False)
    script = ["```python\nimport pandas as pd\ndf = pd.read_csv('a.csv')\ndf['V'].mean()\n```",
              "```python\nprint(df['v'].mean())\n```", "The mean is 3.0. @mean[3.0]"]

    def fake(conversations):
        return [script[sum(m["role"] == "assistant" for m in c)] for c in conversations]

    run, = solve_batch([{"question": "mean of v?", "files": [f]}], fake)
    assert run["answer"].endswith("@mean[3.0]") and run["errors"] == 1 and run["turns"] == 3
    assert "KeyError" in run["messages"][3]["content"] and "3.0" in run["messages"][5]["content"]


@pytest.mark.parametrize("seed", range(40))
def test_synthetic_answers_only_use_printed_numbers(seed):
    ex = synth.make_example(seed)
    msgs = ex["messages"]
    assert [m["role"] for m in msgs[:3]] == ["system", "user", "assistant"] and msgs[-1]["role"] == "assistant"
    seen = " ".join(m["content"] for m in msgs[1:-1] if m["role"] == "user")
    fixed = {"5", "95", "3", "80", "20", "1", "0.0001", "2"}  # test levels and names, not results
    for num in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?", msgs[-1]["content"]):
        assert num in seen or num in fixed, (num, msgs[-1]["content"])


def test_requested_formats_are_followed_and_varied():
    asked = [m for m in (synth.make_example(s)["messages"] for s in range(60)) if "_here" in m[1]["content"]]
    assert 25 <= len(asked) <= 50
    for m in asked:
        assert "_here" not in m[-1]["content"] and "@" not in m[1]["content"]
    code = "print('mean =', 1)\nprint('sd =', 2)"
    import random
    layouts = {synth.pick_format(random.Random(s), code)[1]({"mean": "1", "sd": "2"}) for s in range(300)}
    assert len(layouts) > 40


def test_synthetic_is_repeatable_and_not_benchmark_formatted():
    assert synth.make_example(5) == synth.make_example(5)
    assert "@" not in synth.make_example(5)["messages"][-1]["content"]


TRACE = ("<Analyze>\nLoad it.\n</Analyze>\n<Code>\n```python\nprint(2)\n```\n</Code>\n<Execute>\n2\n</Execute>\n"
         "<Understand>\nIt is 2.\n</Understand>\n<Answer>\nThe value is 2.\n</Answer>")


def rec(text):
    return {"messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": text}]}


def test_trace_outputs_become_their_own_messages():
    msgs = traces.convert(rec(TRACE))
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant"]
    assert msgs[3]["content"] == "Output:\n2" and msgs[4]["content"] == "The value is 2."
    assert all("<Execute>" not in m["content"] for m in msgs)
    assert traces.convert(rec("<Execute>\nmade up\n</Execute>")) is None
    assert traces.convert(rec("<Code>\nprint(1)\n</Code>\n<Answer>\n1\n</Answer>")) is None


def test_grading_matches_the_official_rule():
    labels = {"mean": "34.65", "name": "Hisar"}
    assert all(dabench.grade("@mean[34.650] and @name[Hisar]", labels).values())
    assert dabench.grade("@mean[34.7] @name[Hisar]", labels) == {"mean": False, "name": True}
    assert not any(dabench.grade("", labels).values())


def test_compare():
    def runs(bits):
        return [{"id": i, "parts": {"a": bool(b)}} for i, b in enumerate(bits)]

    r = compare(runs([0] * 20 + [1] * 20), runs([1] * 12 + [0] * 8 + [1] * 20), draws=500)
    assert r["fixed"] == 12 and r["broken"] == 0 and r["verdict"] == "better"
    assert r["p_value"] == pytest.approx(2 / 2**12) and r["gain"] == pytest.approx(0.3)
    assert compare(runs([0, 1]), runs([1, 0]), draws=100)["verdict"] == "no clear difference"


def test_evaluate_resumes(tmp_path):
    f = tmp_path / "a.csv"
    f.write_text("v\n1\n")
    tasks = [{"id": i, "level": "easy", "concepts": [], "labels": {"x": "1"}, "files": [f], "question": "q"} for i in range(3)]
    calls = []

    def gen(cs):
        calls.append(len(cs))
        return ["@x[1]"] * len(cs)

    out = tmp_path / "r.jsonl"
    assert dabench.evaluate(gen, tasks[:2], out)["accuracy"] == 1
    assert dabench.evaluate(gen, tasks, out)["questions"] == 3 and sum(calls) == 3
    assert len([json.loads(x) for x in out.read_text().splitlines()]) == 3


def test_slots_are_refilled_and_every_task_finishes(tmp_path):
    f = tmp_path / "a.csv"
    f.write_text("v\n1\n")
    sizes = []

    def gen(cs):  # task k writes code k times, then answers
        sizes.append(len(cs))
        return ["```python\n1\n```" if sum(m["role"] == "assistant" for m in c) < int(c[1]["content"][1]) else "done"
                for c in cs]

    runs = solve_batch([{"question": f"q{k}", "files": [f]} for k in (3, 0, 0, 1, 9)], gen, width=2, max_turns=4)
    assert [r["turns"] for r in runs] == [4, 1, 1, 2, 4] and [r["answer"] for r in runs] == ["done"] * 4 + [""]
    assert max(sizes) == 2 and sizes[:4] == [2, 2, 2, 2]
