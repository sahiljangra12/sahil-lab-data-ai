"""Make practice analyses with answers that are true by construction.

Each example invents a small messy table, asks a question about it, and runs real code on
it. The outputs in the conversation are what Python printed, and the final answer only
uses numbers read back from those outputs. Nothing is written by another AI.
"""
import random
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .chat import output_message, start
from .sandbox import Sandbox

# file, category column + values, two-level column + values, numeric columns (name, mean, spread)
DOMAINS = [
    ("household_energy.csv", "region", ["North", "South", "East", "West"], "has_solar", ["yes", "no"],
     [("monthly_kwh", 620, 140), ("home_size_sqft", 1700, 420), ("bill_usd", 118, 27)]),
    ("air_quality.csv", "station", ["Harbor", "Downtown", "Airport", "Park"], "day_type", ["weekday", "weekend"],
     [("pm25", 11.5, 3.2), ("temperature_c", 17, 6), ("traffic_count", 4200, 900)]),
    ("crop_yield.csv", "district", ["Hisar", "Karnal", "Sirsa", "Rohtak"], "irrigated", ["yes", "no"],
     [("yield_t_ha", 4.1, 0.8), ("rainfall_mm", 510, 120), ("fertilizer_kg_ha", 145, 30)]),
    ("store_sales.csv", "store", ["A12", "B07", "C31", "D19", "E02"], "promotion", ["on", "off"],
     [("revenue", 5400, 1300), ("visitors", 310, 80), ("avg_basket", 23, 5)]),
    ("clinic_visits.csv", "department", ["Cardiology", "Pediatrics", "Orthopedics"], "insured", ["insured", "uninsured"],
     [("wait_minutes", 34, 11), ("patient_age", 46, 15), ("visit_cost", 210, 60)]),
    ("student_scores.csv", "school", ["Lincoln", "Roosevelt", "Douglass", "Tubman"], "tutoring", ["tutored", "not tutored"],
     [("exam_score", 71, 11), ("study_hours", 6.5, 2.1), ("absences", 5, 2)]),
    ("housing.csv", "neighborhood", ["Hampden", "Canton", "Remington", "Waverly"], "renovated", ["yes", "no"],
     [("sale_price", 312000, 68000), ("living_area", 1450, 350), ("house_age", 74, 21)]),
    ("web_experiment.csv", "channel", ["email", "search", "social"], "variant", ["control", "treatment"],
     [("session_seconds", 182, 55), ("pages_viewed", 5.4, 1.6), ("order_value", 48, 14)]),
    ("bus_trips.csv", "route", ["Red", "Blue", "Green", "Silver"], "peak", ["peak", "off-peak"],
     [("delay_minutes", 6.2, 2.4), ("passengers", 38, 12), ("trip_km", 14, 3.5)]),
]


def make_table(rng):
    name, cat, cats, two, levels, nums = rng.choice(DOMAINS)
    g = np.random.default_rng(rng.randrange(2**32))
    n = rng.randint(80, 400)
    base = g.normal(size=n)
    group = g.choice(levels, n)
    df = pd.DataFrame({"date": pd.Timestamp("2025-01-01") + pd.to_timedelta(np.sort(g.integers(0, 365, n)), "D"),
                       cat: g.choice(cats, n, p=g.dirichlet(np.full(len(cats), 8))), two: group})
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    for i, (col, mean, sd) in enumerate(nums):
        r = [1, g.uniform(-.9, .9), g.uniform(-.6, .6)][i]
        z = r * base + np.sqrt(1 - r * r) * g.normal(size=n)
        z = z + (group == levels[0]) * g.choice([0, 0, .3, .7])
        if g.random() < .25:
            z = np.exp(z / 2) - 1
        df[col] = np.round(np.maximum(mean + sd * z, mean * .02), 2)
    nums = [c for c, _, _ in nums]
    for col in rng.sample(nums, rng.randint(0, 2)):
        df.loc[g.random(n) < g.uniform(.01, .08), col] = np.nan
    if rng.random() < .3:
        df = pd.concat([df, df.sample(rng.randint(2, 6), random_state=rng.randrange(10**6))], ignore_index=True)
    return name, df, {"cat": cat, "two": two, "levels": levels, "nums": nums}


# Each task returns (question, plan, code, answer). `code` prints "name = value" lines and
# `answer` turns the printed values into plain words.

def t_mean(r, c):
    x = r.choice(c["nums"])
    return (r.choice([f"What is the average {x}, and how spread out is it?", f"Summarise {x}: mean, median and standard deviation."]),
            f"I will summarise `{x}`, ignoring missing values.",
            f"s = df['{x}'].dropna()\nprint('n =', len(s))\nprint('mean =', round(s.mean(), 2))\nprint('median =', round(s.median(), 2))\nprint('sd =', round(s.std(), 2))",
            lambda v: f"The average {x} is {v['mean']}, with a median of {v['median']} and a standard deviation of {v['sd']}, from {v['n']} non-missing rows.")


def t_group(r, c):
    x, k = r.choice(c["nums"]), c["cat"]
    return (r.choice([f"Which {k} has the highest average {x}?", f"Compare {x} across {k}. Who comes out on top and at the bottom?"]),
            f"I will average `{x}` within each `{k}` and sort.",
            f"m = df.groupby('{k}')['{x}'].agg(['mean', 'count']).sort_values('mean', ascending=False).round(2)\nprint(m)\nprint('top =', m.index[0])\nprint('top_mean =', m['mean'].iloc[0])\nprint('bottom =', m.index[-1])\nprint('bottom_mean =', m['mean'].iloc[-1])",
            lambda v: f"{v['top']} has the highest average {x} ({v['top_mean']}) and {v['bottom']} the lowest ({v['bottom_mean']}). These are raw averages; I have not tested whether the gap could be chance.")


def t_corr(r, c):
    x, y = r.sample(c["nums"], 2)
    return (r.choice([f"Is {x} related to {y}?", f"What is the Pearson correlation between {x} and {y}, and is it significant at the 5% level?"]),
            "I will use rows where both columns are present and compute Pearson's r with its p-value.",
            f"from scipy import stats\nd = df[['{x}', '{y}']].dropna()\nr, p = stats.pearsonr(d['{x}'], d['{y}'])\nprint('n =', len(d))\nprint('r =', round(r, 2))\nprint('p =', round(p, 4))\nprint('significant =', bool(p < 0.05))",
            lambda v: f"The Pearson correlation between {x} and {y} is {v['r']} ({pv(v['p'])}, n = {v['n']}). " +
            ("That is significant at the 5% level, but it does not show that one causes the other." if v["significant"] == "True" else "That is not significant at the 5% level, so the data do not show a linear relationship."))


def t_missing(r, c):
    return (r.choice(["Which column has the most missing values?", "How complete is this dataset?"]),
            "I will count missing values per column and as a share of rows.",
            "miss = df.isna().sum().sort_values(ascending=False)\nprint(miss)\nprint('total =', int(miss.sum()))\nprint('rows =', len(df))\nprint('worst =', miss.index[0])\nprint('worst_count =', int(miss.iloc[0]))\nprint('worst_pct =', round(100 * miss.iloc[0] / len(df), 1))",
            lambda v: "There are no missing values in any column." if v["total"] == "0" else
            f"{v['worst']} has the most missing values: {v['worst_count']} of {v['rows']} rows ({v['worst_pct']}%). Across all columns, {v['total']} values are missing.")


def t_outlier(r, c):
    x = r.choice(c["nums"])
    if r.random() < .5:
        return (f"How many outliers does {x} have under the 1.5 x IQR rule?", "I will build the IQR fences and count what falls outside.",
                f"s = df['{x}'].dropna()\nq1, q3 = s.quantile([0.25, 0.75])\nlow, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)\nprint('low =', round(low, 2))\nprint('high =', round(high, 2))\nprint('outliers =', int(((s < low) | (s > high)).sum()))",
                lambda v: f"Outliers in {x}: {v['outliers']}. The fences run from {v['low']} to {v['high']}, and anything beyond them counts.")
    return (f"Count the values of {x} more than 3 standard deviations from the mean.", "I will compute z-scores with the sample standard deviation.",
            f"s = df['{x}'].dropna()\nz = (s - s.mean()) / s.std()\nprint('n =', len(s))\nprint('outliers =', int((z.abs() > 3).sum()))",
            lambda v: f"Values of {x} more than 3 standard deviations from the mean: {v['outliers']} out of {v['n']}.")


def t_ttest(r, c):
    x, k, (a, b) = r.choice(c["nums"]), c["two"], c["levels"]
    return (r.choice([f"Does {x} differ between {k} = {a} and {k} = {b}?", f"Is there a real difference in {x} by {k}?"]),
            "I will compare the two means with Welch's t-test, which does not assume equal variances.",
            f"from scipy import stats\na = df.loc[df['{k}'] == '{a}', '{x}'].dropna()\nb = df.loc[df['{k}'] == '{b}', '{x}'].dropna()\nt, p = stats.ttest_ind(a, b, equal_var=False)\nprint('mean_a =', round(a.mean(), 2))\nprint('mean_b =', round(b.mean(), 2))\nprint('diff =', round(a.mean() - b.mean(), 2))\nprint('t =', round(t, 2))\nprint('p =', round(p, 4))\nprint('significant =', bool(p < 0.05))",
            lambda v: f"Average {x} is {v['mean_a']} for {a} and {v['mean_b']} for {b}, a difference of {v['diff']} (Welch t = {v['t']}, {pv(v['p'])}). " +
            ("The difference is significant at the 5% level." if v["significant"] == "True" else "That is not significant at the 5% level, so it could be chance."))


def t_chi(r, c):
    k, g = c["cat"], c["two"]
    return (r.choice([f"Are {k} and {g} independent?", f"Does the share of {g} vary by {k}? Test it."]),
            "Both columns are categories, so I will use a chi-square test and check the expected counts.",
            f"from scipy import stats\ntab = pd.crosstab(df['{k}'], df['{g}'])\nprint(tab)\nchi2, p, dof, exp = stats.chi2_contingency(tab)\nprint('chi2 =', round(chi2, 2))\nprint('dof =', dof)\nprint('p =', round(p, 4))\nprint('min_expected =', round(exp.min(), 1))\nprint('significant =', bool(p < 0.05))",
            lambda v: f"Chi-square = {v['chi2']} with {v['dof']} degrees of freedom, {pv(v['p'])}. " +
            (f"The two are associated at the 5% level. " if v["significant"] == "True" else f"There is no significant evidence that {g} varies by {k}. ") + f"The smallest expected count is {v['min_expected']}.")


def t_anova(r, c):
    x, k = r.choice(c["nums"]), c["cat"]
    return (f"Do average values of {x} differ across {k}? Use a one-way ANOVA.", "I will run a one-way ANOVA on the non-missing values.",
            f"from scipy import stats\ngroups = [g.dropna() for _, g in df.groupby('{k}')['{x}']]\nF, p = stats.f_oneway(*groups)\nprint('groups =', len(groups))\nprint('F =', round(F, 2))\nprint('p =', round(p, 4))\nprint('significant =', bool(p < 0.05))",
            lambda v: f"Across {v['groups']} groups, F = {v['F']} and {pv(v['p'])}. " +
            (f"At least one {k} has a different average {x}; the test does not say which." if v["significant"] == "True" else f"There is no significant difference in {x} between the groups."))


def t_ols(r, c):
    y, x, z = r.sample(c["nums"], 3)
    return (r.choice([f"How does {y} change with {x}, holding {z} fixed?", f"Regress {y} on {x} and {z}. Interpret the {x} coefficient."]),
            "I will fit an ordinary least squares regression on complete rows.",
            f"import numpy as np\nfrom scipy import stats\nd = df[['{y}', '{x}', '{z}']].dropna()\nX = np.column_stack([np.ones(len(d)), d['{x}'], d['{z}']])\nyv = d['{y}'].to_numpy()\nb = np.linalg.lstsq(X, yv, rcond=None)[0]\nres = yv - X @ b\ndof = len(d) - 3\nse = np.sqrt(np.diag(res @ res / dof * np.linalg.inv(X.T @ X)))\np = 2 * stats.t.sf(abs(b[1] / se[1]), dof)\nr2 = 1 - res @ res / ((yv - yv.mean()) ** 2).sum()\nprint('n =', len(d))\nprint('coef =', float(f'{{b[1]:.4g}}'))\nprint('se =', float(f'{{se[1]:.3g}}'))\nprint('p =', round(p, 4))\nprint('r2 =', round(r2, 3))\nprint('significant =', bool(p < 0.05))",
            lambda v: f"Holding {z} fixed, one more unit of {x} goes with a change of {v['coef']} in {y} (standard error {v['se']}, {pv(v['p'])}, n = {v['n']}). " +
            ("The coefficient is significant at the 5% level. " if v["significant"] == "True" else "The coefficient is not significant at the 5% level. ") + f"The model explains R² = {v['r2']} of the variation. This is an association, not proof of cause.")


def t_predict(r, c):
    y, x, z = r.sample(c["nums"], 3)
    s = r.choice([0, 7, 42])
    return (f"Train a linear regression to predict {y} from {x} and {z}. Use an 80/20 split with random_state={s} and report test error.",
            "I will drop incomplete rows, split, fit on the training part only, and compare with always guessing the training mean.",
            f"from sklearn.linear_model import LinearRegression\nfrom sklearn.metrics import mean_squared_error, r2_score\nfrom sklearn.model_selection import train_test_split\nd = df[['{x}', '{z}', '{y}']].dropna()\nXtr, Xte, ytr, yte = train_test_split(d[['{x}', '{z}']], d['{y}'], test_size=0.2, random_state={s})\npred = LinearRegression().fit(Xtr, ytr).predict(Xte)\nrmse = mean_squared_error(yte, pred) ** 0.5\nbase = ((yte - ytr.mean()) ** 2).mean() ** 0.5\nprint('test_rows =', len(yte))\nprint('rmse =', round(rmse, 2))\nprint('baseline_rmse =', round(base, 2))\nprint('r2 =', round(r2_score(yte, pred), 3))\nprint('beats_baseline =', bool(rmse < base))",
            lambda v: f"On {v['test_rows']} held-out rows the model's RMSE is {v['rmse']} and its R² is {v['r2']}. Always guessing the average gives an RMSE of {v['baseline_rmse']}, so the model " +
            ("does better than that simple guess." if v["beats_baseline"] == "True" else "does not beat that simple guess and I would not rely on it."))


def t_month(r, c):
    x = r.choice(c["nums"])
    return (r.choice([f"Which month had the highest average {x}?", f"Show the monthly trend in {x} and name the peak month."]),
            "I will parse the dates and average each calendar month, keeping the row counts in view.",
            f"m = df.assign(month=pd.to_datetime(df['date']).dt.to_period('M')).groupby('month')['{x}'].agg(['mean', 'count']).round(2)\nprint(m)\nprint('peak =', m['mean'].idxmax())\nprint('peak_mean =', m['mean'].max())\nprint('peak_rows =', m.loc[m['mean'].idxmax(), 'count'].astype(int))\nprint('low =', m['mean'].idxmin())\nprint('low_mean =', m['mean'].min())",
            lambda v: f"Average {x} was highest in {v['peak']} at {v['peak_mean']} and lowest in {v['low']} at {v['low_mean']}. The peak month rests on {v['peak_rows']} rows, so treat it with care if that is few.")


def t_shape(r, c):
    x = r.choice(c["nums"])
    return (r.choice([f"Is {x} normally distributed?", f"Check the skewness of {x} and test it for normality."]),
            "I will look at skewness and run a Shapiro-Wilk test.",
            f"from scipy import stats\ns = df['{x}'].dropna()\nw, p = stats.shapiro(s)\nprint('skew =', round(s.skew(), 2))\nprint('W =', round(w, 3))\nprint('p =', round(p, 4))\nprint('normal_rejected =', bool(p < 0.05))",
            lambda v: f"{x} has a skewness of {v['skew']}; Shapiro-Wilk gives W = {v['W']}, {pv(v['p'])}. " +
            ("Normality is rejected at the 5% level." if v["normal_rejected"] == "True" else "The test does not reject normality at the 5% level."))


def t_dupes(r, c):
    x = r.choice(c["nums"])
    return (f"Remove exact duplicate rows, then give me the mean of {x} before and after.", "I will count exact duplicates, drop them, and compare the means.",
            f"clean = df.drop_duplicates()\nprint('removed =', len(df) - len(clean))\nprint('rows_left =', len(clean))\nprint('before =', round(df['{x}'].mean(), 3))\nprint('after =', round(clean['{x}'].mean(), 3))",
            lambda v: f"Duplicate rows removed: {v['removed']}, leaving {v['rows_left']} rows. The mean of {x} was {v['before']} before and {v['after']} after.")


def t_ratio(r, c):
    x, y = r.sample(c["nums"], 2)
    k = c["cat"]
    return (f"Create a column for {x} per unit of {y}, then find which {k} has the highest median of it.",
            "I will make the ratio row by row and take the median in each group.",
            f"df['ratio'] = df['{x}'] / df['{y}']\nm = df.groupby('{k}')['ratio'].median().sort_values(ascending=False).round(4)\nprint(m)\nprint('top =', m.index[0])\nprint('top_median =', m.iloc[0])",
            lambda v: f"{v['top']} has the highest median {x} per unit of {y}, at {v['top_median']}.")


def t_filter(r, c):
    x, k, a = r.choice(c["nums"]), c["two"], c["levels"][0]
    return (f"Among rows where {k} is {a}, what share have {x} above the overall median?",
            f"I will take the median of `{x}` over all rows, then look only at the {a} rows with a value.",
            f"med = df['{x}'].median()\nsub = df.loc[df['{k}'] == '{a}', '{x}'].dropna()\nprint('median =', round(med, 2))\nprint('rows =', len(sub))\nprint('above =', int((sub > med).sum()))\nprint('pct =', round(100 * (sub > med).mean(), 1))",
            lambda v: f"{v['above']} of {v['rows']} rows, or {v['pct']}%, are above the overall median of {v['median']}.")


TASKS = [t_mean, t_group, t_corr, t_missing, t_outlier, t_ttest, t_chi, t_anova, t_ols, t_predict,
         t_month, t_shape, t_dupes, t_ratio, t_filter]
ABSENT = ["customer_satisfaction", "profit_margin", "co2_emissions", "household_income", "staff_count", "blood_pressure"]
LOOK = ["import pandas as pd\ndf = pd.read_csv('{f}')\nprint(df.shape)\nprint(df.head(3))\nprint(df.isna().sum())",
        "import pandas as pd\ndf = pd.read_csv('{f}')\nprint(df.head())\ndf.info()"]


# What each printed value means, so a question can ask for it by name.
MEANING = {
    "mean": "the mean", "median": "the median", "sd": "the standard deviation", "n": "the number of rows used",
    "top": "the group with the highest value", "top_mean": "that group's average", "bottom": "the group with the lowest value",
    "r": "the correlation coefficient", "p": "the p-value", "significant": "True if p is below 0.05, else False",
    "worst": "the column with the most missing values", "worst_count": "how many it has", "total": "missing values in all columns",
    "low": "the lower limit or lowest month", "high": "the upper limit", "outliers": "the number of outliers",
    "diff": "first group's mean minus the second's", "t": "the t statistic", "chi2": "the chi-square statistic",
    "dof": "the degrees of freedom", "F": "the F statistic", "coef": "the coefficient", "se": "its standard error",
    "r2": "R squared", "rmse": "the test RMSE", "baseline_rmse": "the RMSE of always guessing the mean",
    "peak": "the highest month", "peak_mean": "its average", "skew": "the skewness", "W": "the Shapiro-Wilk statistic",
    "normal_rejected": "True if normality is rejected at 5%, else False", "removed": "duplicate rows removed",
    "before": "the mean before", "after": "the mean after", "top_median": "that group's median",
    "above": "the number of rows above it", "pct": "the percentage above it",
}
# Many ways to lay out an answer, so the lesson is "use the format you are given" and not any
# one format. The benchmark's own @name[value] style is left out on purpose.
STYLES = [
    lambda kv: "{" + ", ".join(f'"{k}": "{v}"' for k, v in kv) + "}",
    lambda kv: "\n".join(f"{k}: {v}" for k, v in kv),
    lambda kv: "; ".join(f"{k}={v}" for k, v in kv),
    lambda kv: "".join(f"<{k}>{v}</{k}>" for k, v in kv),
    lambda kv: " | ".join(f"{k} -> {v}" for k, v in kv),
    lambda kv: ", ".join(f"#{k}({v})" for k, v in kv),
    lambda kv: "\n".join(f"- **{k}**: {v}" for k, v in kv),
    lambda kv: " ".join(f"[[{k}:{v}]]" for k, v in kv),
    lambda kv: "RESULT " + ",".join(str(v) for _, v in kv),
    lambda kv: " ".join(f"${k}{{{v}}}" for k, v in kv),
]
ASK = ["Give the final answer in this format: {f}\nwhere {w}.", "Answer in exactly this format:\n{f}\n({w})",
       "Your last message must contain: {f}\nHere {w}."]


def pick_format(rng, code):
    """Choose 1 to 4 values the code prints and a layout for them: (request, function to fill it in)."""
    keys = [k for k in re.findall(r"print\('(\w+) ='", code) if k in MEANING]
    keys = [k for k in keys if k in set(rng.sample(keys, rng.randint(1, min(4, len(keys)))))]
    # the name in the request is often longer than the name in the code, as in real requests
    names = {k: rng.choice([k, k, f"{k}_value", f"answer_{k}", k.upper()]) for k in keys}
    style = rng.choice(STYLES)
    request = rng.choice(ASK).format(f=style([(names[k], f"{k}_here") for k in keys]),
                                     w="; ".join(f"{k}_here is {MEANING[k]}" for k in keys))
    return request, lambda v: style([(names[k], v[k]) for k in keys])


def pv(p):
    return "p < 0.0001" if float(p) == 0 else f"p = {p}"


def values(printed):
    return dict(re.findall(r"^(\w+) = (.+?)\s*$", printed, re.M))


def _say(messages, text, code):
    messages.append({"role": "assistant", "content": f"{text}\n\n```python\n{code}\n```"})


def make_example(seed):
    """One verified conversation, plus what it was made from. Same seed, same example."""
    rng = random.Random(seed)
    file, df, cols = make_table(rng)
    kind = rng.choices(["plain", "recover", "absent"], [82, 10, 8])[0]
    task = rng.choice(TASKS)
    question, plan, code, answer = task(rng, cols)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / file
        df.to_csv(path, index=False)
        with Sandbox([path]) as box:
            def step(text, src, expect_ok=True):
                ok, out = box.run(src)
                if ok != expect_ok:
                    raise RuntimeError(f"seed {seed} {task.__name__}: {out}")
                _say(msgs, text, src)
                msgs.append(output_message(out))
                return out

            fill = None
            if kind != "absent" and rng.random() < .65:
                request, fill = pick_format(rng, code)
                question += "\n\n" + request
            if kind == "absent":
                gone = rng.choice(ABSENT)
                question = rng.choice([f"What is the average {gone} by {cols['cat']}?", f"Is {gone} related to {cols['nums'][0]}?"])
            msgs = start(question, [file])
            step("I will look at the data first.", rng.choice(LOOK).format(f=file))
            if kind == "absent":
                step(f"I do not see a `{gone}` column. I will list every column to be sure.", "print(list(df.columns))")
                final = (f"This file cannot answer that: it has no {gone} column. The columns are {', '.join(df.columns)}. "
                         f"If you can add {gone}, I can run the analysis.")
            else:
                col = next((c for c in cols["nums"] + [cols["cat"], cols["two"]] if f"'{c}'" in code), None)
                if kind == "recover" and not col:
                    kind = "plain"  # this task names no column, so there is nothing to mistype
                if kind == "recover":
                    wrong = col.title() if col != col.title() else col.upper()
                    step(plan, code.replace(f"'{col}'", f"'{wrong}'"), expect_ok=False)
                    plan = f"The column is called `{col}`, not `{wrong}`. I will fix that and run it again."
                got = values(step(plan, code))
                final = answer(got)
                if fill:  # the format alone, or after the explanation
                    final = fill(got) if rng.random() < .6 else f"{final}\n\n{fill(got)}"
            msgs.append({"role": "assistant", "content": final})
    return {"messages": msgs, "task": "absent" if kind == "absent" else task.__name__[2:], "kind": kind, "seed": seed}
