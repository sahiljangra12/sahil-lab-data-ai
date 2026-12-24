"""Practice analyses for causal and panel methods, true by construction like synth.py: the code runs, and the answer only uses
numbers it printed. Every example says what the result rests on, and some cannot be answered from the file.

    python -m sahil_lab_ai.econ --n 600 --out data/econometrics_v1.jsonl
"""
import argparse
import hashlib
import json
import os
import random
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .chat import output_message, start
from .sandbox import Sandbox
from .synth import LOOK, _say, pv, values

# file, unit, outcome, treatment story, driver, instrument, control
WORLDS = [
    ("village_yields.csv", "village", "yield_t_ha", "irrigation_scheme", "fertilizer_kg", "distance_to_depot_km", "rainfall_mm"),
    ("city_air.csv", "city", "pm25", "low_emission_zone", "traffic_index", "fuel_tax_cents", "wind_speed"),
    ("school_scores.csv", "school", "exam_score", "meal_programme", "attendance_rate", "bus_route_km", "class_size"),
    ("clinic_waits.csv", "clinic", "wait_minutes", "online_booking", "staff_hours", "recruitment_grant", "patients_per_day"),
    ("factory_energy.csv", "factory", "energy_mwh", "audit_programme", "output_units", "order_shock", "outdoor_temp_c"),
    ("store_panel.csv", "store", "weekly_sales", "loyalty_card", "ad_spend", "ad_price_index", "footfall"),
    ("district_health.csv", "district", "vaccination_rate", "mobile_clinics", "health_spend", "budget_formula_score", "literacy_rate"),
]


def make_panel(rng):
    file, unit, y, tr, x, z, w = rng.choice(WORLDS)
    g = np.random.default_rng(rng.randrange(2**32))
    units, years = rng.randint(16, 60), rng.randint(6, 12)
    first = rng.randint(2008, 2016)
    cut = first + rng.randint(3, years - 2)
    id_, yr = np.repeat(np.arange(units), years), np.tile(np.arange(first, first + years), units)
    treated = (g.permutation(units) < units * g.uniform(.35, .6)).astype(int)[id_]
    post = (yr >= cut).astype(int)
    base, common = g.normal(0, 4, units)[id_], g.normal(0, 1, years)[yr - first]
    hidden = g.normal(size=len(id_))
    zv = g.normal(20, 5, len(id_))
    wv = g.normal(50, 10, len(id_))
    xv = 30 + g.uniform(.3, 1.0) * zv + .1 * wv + g.uniform(1, 3) * hidden + g.normal(0, 2, len(id_))
    drift = g.choice([0, 0, 0, .8]) * treated * (yr - first)       # sometimes the groups were already moving apart
    yv = 60 + base + common + g.uniform(-1, 1) * xv + .1 * wv + g.uniform(-4, 4) * treated * post + g.uniform(1, 3) * hidden + drift + g.normal(0, 2, len(id_))
    df = pd.DataFrame({unit: [f"{unit[0].upper()}{i + 1:02d}" for i in id_], "year": yr, y: yv.round(2), tr: treated, "after": post, x: xv.round(2), z: zv.round(2), w: wv.round(2)})
    if rng.random() < .35:
        df.loc[g.random(len(df)) < .02, w] = np.nan
    return file, df, dict(unit=unit, y=y, tr=tr, x=x, z=z, w=w, cut=cut)


CLUSTER = ("def ols(X, y, g):\n    b = np.linalg.lstsq(X, y, rcond=None)[0]\n    e = y - X @ b\n    inv = np.linalg.inv(X.T @ X)\n    G = len(np.unique(g))\n    n, k = X.shape\n"
           "    S = np.array([X[g == i].T @ e[g == i] for i in np.unique(g)])\n    V = inv @ (S.T @ S) @ inv * G / (G - 1) * (n - 1) / (n - k)\n    return b, np.sqrt(np.diag(V)), G\n")
HEAD = "import numpy as np\nfrom scipy import stats\n"


def sig4(name, expr):
    return f"print('{name} =', float(f'{{{expr}:.4g}}'))"


def e_did(r, c):
    q = r.choice([f"Did {c['tr']} change {c['y']}? Use a difference-in-differences.", f"Estimate the effect of {c['tr']} on {c['y']} by difference-in-differences and say whether I can trust it."])
    code = (HEAD + CLUSTER + f"d = df.dropna(subset=['{c['y']}'])\nT, P = d['{c['tr']}'].to_numpy(float), d['after'].to_numpy(float)\ny, g = d['{c['y']}'].to_numpy(), d['{c['unit']}'].to_numpy()\n"
            "b, se, G = ols(np.column_stack([np.ones(len(d)), T, P, T * P]), y, g)\n" + sig4("effect", "b[3]") + "\n" + sig4("se", "se[3]") + "\nprint('p =', round(2 * stats.t.sf(abs(b[3] / se[3]), G - 1), 4))\nprint('clusters =', G)\n"
            "pre = d[d['after'] == 0]\nt0 = pre['year'].to_numpy(float) - pre['year'].min()\nTp = pre['" + c["tr"] + "'].to_numpy(float)\n"
            f"b2, s2, G2 = ols(np.column_stack([np.ones(len(pre)), Tp, t0, Tp * t0]), pre['{c['y']}'].to_numpy(), pre['{c['unit']}'].to_numpy())\n" + sig4("pre_trend", "b2[3]") + "\nprint('pre_trend_p =', round(2 * stats.t.sf(abs(b2[3] / s2[3]), G2 - 1), 4))")

    def say(v):
        bad = float(v["pre_trend_p"]) < .05
        return (f"The difference-in-differences estimate is {v['effect']} on {c['y']} (standard error {v['se']}, {pv(v['p'])}, clustered by {c['unit']}, {v['clusters']} clusters). " +
                (f"I would not read it as the effect of {c['tr']}: before the change the groups were already moving apart (slope difference {v['pre_trend']} per year, {pv(v['pre_trend_p'])}), which breaks the parallel-trends assumption."
                 if bad else f"It is the effect of {c['tr']} only if both groups would otherwise have moved in parallel. The years before the change do not contradict that (slope difference {v['pre_trend']} per year, {pv(v['pre_trend_p'])}), though they cannot prove it."))
    return q, f"I will compare the change in treated and untreated {c['unit']}s, cluster the errors by {c['unit']}, and check the trends before the change.", code, say


def e_iv(r, c):
    q = r.choice([f"Use {c['z']} as an instrument to estimate the effect of {c['x']} on {c['y']}.", f"Estimate the effect of {c['x']} on {c['y']} by two-stage least squares, instrumenting with {c['z']}."])
    code = (HEAD + f"d = df[['{c['y']}', '{c['x']}', '{c['z']}']].dropna()\ny, x, z = (d[k].to_numpy(float) for k in d.columns)\nn = len(d)\none = np.ones(n)\nZ = np.column_stack([one, z])\ng = np.linalg.lstsq(Z, x, rcond=None)[0]\nu = x - Z @ g\n"
            "F = (g[1] ** 2) / (u @ u / (n - 2) * np.linalg.inv(Z.T @ Z)[1, 1])\nXh = np.column_stack([one, Z @ g])\nb = np.linalg.lstsq(Xh, y, rcond=None)[0]\ne = y - np.column_stack([one, x]) @ b   # residuals use the real x, not the fitted one\n"
            "se = np.sqrt(e @ e / (n - 2) * np.linalg.inv(Xh.T @ Xh)[1, 1])\nols = np.linalg.lstsq(np.column_stack([one, x]), y, rcond=None)[0][1]\nprint('n =', n)\n" + sig4("iv", "b[1]") + "\n" + sig4("se", "se") + "\nprint('p =', round(2 * stats.t.sf(abs(b[1] / se), n - 2), 4))\n" + sig4("ols", "ols") + "\nprint('first_stage_F =', round(F, 1))")
    return q, "I will run both stages, check how strong the first stage is, and compare with ordinary regression.", code, lambda v: (
        f"One more unit of {c['x']} changes {c['y']} by {v['iv']} by two-stage least squares (standard error {v['se']}, {pv(v['p'])}, n = {v['n']}); ordinary regression gives {v['ols']}. The first-stage F is {v['first_stage_F']}, " +
        ("which is weak (below 10), so this estimate is unreliable." if float(v["first_stage_F"]) < 10 else "so the instrument is not weak by the usual rule of 10.") + f" It is causal only if {c['z']} affects {c['y']} through {c['x']} alone, which the data cannot show.")


def e_fe(r, c):
    q = r.choice([f"Does {c['x']} go with {c['y']} within the same {c['unit']} over time?", f"Regress {c['y']} on {c['x']} with {c['unit']} fixed effects, and compare with no fixed effects."])
    code = (HEAD + f"d = df[['{c['unit']}', '{c['y']}', '{c['x']}']].dropna()\nw = d[['{c['y']}', '{c['x']}']] - d.groupby('{c['unit']}')[['{c['y']}', '{c['x']}']].transform('mean')\ny, x = w['{c['y']}'].to_numpy(), w['{c['x']}'].to_numpy()\nb = (x @ y) / (x @ x)\ne = y - b * x\n"
            f"g = d['{c['unit']}'].to_numpy()\nunits = np.unique(g)\nG, n = len(units), len(d)\nS = np.array([x[g == i] @ e[g == i] for i in units])\nse = np.sqrt(S @ S * G / (G - 1) * (n - 1) / (n - 2)) / (x @ x)\npooled = np.polyfit(d['{c['x']}'], d['{c['y']}'], 1)[0]\n"
            + sig4("within", "b") + "\n" + sig4("se", "se") + "\nprint('p =', round(2 * stats.t.sf(abs(b / se), G - 1), 4))\n" + sig4("pooled", "pooled") + "\nprint('units =', G)")
    return q, f"I will subtract each {c['unit']}'s own average, so only changes within a {c['unit']} count.", code, lambda v: (
        f"Within the same {c['unit']}, one more unit of {c['x']} goes with a change of {v['within']} in {c['y']} (standard error {v['se']}, {pv(v['p'])}, clustered over {v['units']} {c['unit']}s). Without fixed effects the slope is {v['pooled']}. "
        f"Fixed effects remove everything constant about a {c['unit']}, but not influences that change over time, so this is still an association.")


def e_robust(r, c):
    q = r.choice([f"Regress {c['y']} on {c['x']} and tell me whether the standard errors should be clustered.", f"How much do the standard errors for {c['x']} change if I cluster by {c['unit']}?"])
    code = (HEAD + CLUSTER + f"d = df[['{c['unit']}', '{c['y']}', '{c['x']}']].dropna()\nX = np.column_stack([np.ones(len(d)), d['{c['x']}']])\ny = d['{c['y']}'].to_numpy()\nb, se, G = ols(X, y, d['{c['unit']}'].to_numpy())\ne = y - X @ b\nplain = np.sqrt(e @ e / (len(d) - 2) * np.linalg.inv(X.T @ X)[1, 1])\n"
            + sig4("coef", "b[1]") + "\n" + sig4("se_plain", "plain") + "\n" + sig4("se_clustered", "se[1]") + "\nprint('ratio =', round(se[1] / plain, 2))\nprint('rows_per_unit =', round(len(d) / G, 1))")
    return q, f"I will fit it once and compute the errors both ways.", code, lambda v: (
        f"The coefficient on {c['x']} is {v['coef']} either way. Its standard error is {v['se_plain']} if rows are treated as independent and {v['se_clustered']} clustered by {c['unit']} ({v['ratio']} times as large). Each {c['unit']} appears about {v['rows_per_unit']} times, so its rows are not independent: report the clustered one.")


def e_ovb(r, c):
    q = r.choice([f"Does the link between {c['x']} and {c['y']} hold once I control for {c['w']}?", f"Compare a regression of {c['y']} on {c['x']} with and without {c['w']}."])
    code = (HEAD + f"d = df[['{c['y']}', '{c['x']}', '{c['w']}']].dropna()      # the same rows in both models\none = np.ones(len(d))\ny = d['{c['y']}'].to_numpy()\nfit = lambda X: np.linalg.lstsq(X, y, rcond=None)[0]\nA, B = np.column_stack([one, d['{c['x']}']]), np.column_stack([one, d['{c['x']}'], d['{c['w']}']])\n"
            "adj = lambda X: 1 - ((y - X @ fit(X)) ** 2).sum() / (len(y) - X.shape[1]) / (((y - y.mean()) ** 2).sum() / (len(y) - 1))\nprint('n =', len(d))\n" + sig4("without", "fit(A)[1]") + "\n" + sig4("with_control", "fit(B)[1]") + "\nprint('adj_r2_without =', round(adj(A), 3))\nprint('adj_r2_with =', round(adj(B), 3))")
    return q, "I will fit both models on the same complete rows, so they can be compared.", code, lambda v: (
        f"The coefficient on {c['x']} is {v['without']} without {c['w']} and {v['with_control']} with it, on the same {v['n']} rows. Adjusted R² goes from {v['adj_r2_without']} to {v['adj_r2_with']}. A better fit does not make the coefficient causal: other causes may still be left out.")


TASKS = [e_did, e_iv, e_fe, e_robust, e_ovb]


def make_example(seed):
    rng = random.Random(seed)
    file, df, c = make_panel(rng)
    task = rng.choice(TASKS)
    question, plan, code, answer = task(rng, c)
    lost = None
    if rng.random() < .1:                                           # the file lacks what the method needs
        task, lost = (e_did, "after") if rng.random() < .5 else (e_iv, c["z"])
        question = task(rng, c)[0]
        df = df.drop(columns=[lost] + (["year"] if lost == "after" else []))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / file
        df.to_csv(path, index=False)
        with Sandbox([path]) as box:
            msgs = start(question, [file])

            def step(text, src):
                ok, out = box.run(src)
                if not ok:
                    raise RuntimeError(f"seed {seed} {task.__name__}: {out}")
                _say(msgs, text, src)
                msgs.append(output_message(out))
                return out
            step("I will look at the data first.", rng.choice(LOOK).format(f=file))
            if lost:
                step("I will check every column before choosing a method.", "print(list(df.columns))")
                final = ((f"This file cannot support a difference-in-differences: nothing in it says which rows come before the change and which after. The columns are {', '.join(df.columns)}. With a date, or a column marking the period after the change, I can estimate it." if lost == "after" else
                          f"This file cannot support that estimate: it has no {lost} column to use as an instrument. The columns are {', '.join(df.columns)}. An ordinary regression is possible, but it would show an association, not an effect."))
            else:
                final = answer(values(step(plan, code)))
            msgs.append({"role": "assistant", "content": final})
    return {"messages": msgs, "task": "econ_absent" if lost else "econ_" + task.__name__[2:], "kind": "absent" if lost else "plain", "seed": seed}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=600)
    p.add_argument("--seed", type=int, default=9)
    p.add_argument("--out", default="data/econometrics_v1.jsonl")
    a = p.parse_args()
    with ThreadPoolExecutor(os.cpu_count() or 2) as pool:
        rows = list(pool.map(make_example, range(a.seed * 10**6, a.seed * 10**6 + a.n)))
    seen, keep = set(), []
    for r in rows:
        k = r["messages"][1]["content"] + r["messages"][-1]["content"]
        if k not in seen:
            seen.add(k)
            keep.append(r)
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep)
    Path(a.out).write_text(body, encoding="utf-8")
    man = {"file": Path(a.out).name, "version": "v1", "rows": len(keep), "duplicates_removed": len(rows) - len(keep), "sha256": hashlib.sha256(body.encode()).hexdigest(), "seeds": [a.seed * 10**6, a.seed * 10**6 + a.n - 1],
           "tasks": dict(sorted(Counter(r["task"] for r in keep).items())), "provenance": "Invented tables; every output was printed by code that ran; no text from another company's AI.", "personal_data": "none", "licence": "MIT",
           "used_in_training_so_far": False}
    Path(a.out).with_suffix(".manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
