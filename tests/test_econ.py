"""The causal and panel practice examples: answers use printed numbers only, and the printed numbers match independent libraries."""
import io
import random
import re

import numpy as np
import pandas as pd
import pytest

from sahil_lab_ai import econ
from sahil_lab_ai.synth import values

sm = pytest.importorskip("statsmodels.formula.api")


@pytest.mark.parametrize("seed", range(20))
def test_answers_only_use_printed_numbers(seed):
    m = econ.make_example(seed)["messages"]
    assert m[-1]["role"] == "assistant"
    seen = " ".join(x["content"] for x in m[1:-1] if x["role"] == "user")
    for num in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?", m[-1]["content"]):
        assert num in seen or num in {"10", "0.0001", "5"}, (num, m[-1]["content"])


def run(task, seed, monkeypatch):
    rng = random.Random(seed)
    _, df, c = econ.make_panel(rng)
    out = io.StringIO()
    exec(task(rng, c)[2], {"df": df, "print": lambda *a: print(*a, file=out)})
    return df, c, {k: float(v) for k, v in values(out.getvalue()).items()}


near = lambda a, b: abs(a - b) <= 1.2e-3 * max(abs(b), 1e-2)


@pytest.mark.parametrize("seed", range(6))
def test_against_statsmodels_and_linearmodels(seed, monkeypatch):
    df, c, v = run(econ.e_did, seed, monkeypatch)
    r = sm.ols(f"{c['y']} ~ {c['tr']} * after", df).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df[c["unit"]])[0]})
    assert near(v["effect"], r.params[f"{c['tr']}:after"]) and near(v["se"], r.bse[f"{c['tr']}:after"])
    df, c, v = run(econ.e_fe, seed, monkeypatch)
    assert near(v["within"], sm.ols(f"{c['y']} ~ {c['x']} + C({c['unit']})", df).fit().params[c["x"]])
    iv = pytest.importorskip("linearmodels.iv")
    df, c, v = run(econ.e_iv, seed, monkeypatch)
    r = iv.IV2SLS.from_formula(f"{c['y']} ~ 1 + [{c['x']} ~ {c['z']}]", df).fit(cov_type="unadjusted", debiased=True)
    assert near(v["iv"], r.params[c["x"]]) and near(v["se"], r.std_errors[c["x"]])
