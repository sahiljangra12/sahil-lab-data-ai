# Sahil Lab Data AI

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sahiljangra12/sahil-lab-data-ai/blob/main/notebooks/train_colab.ipynb)
[![tests](https://github.com/sahiljangra12/sahil-lab-data-ai/actions/workflows/tests.yml/badge.svg)](https://github.com/sahiljangra12/sahil-lab-data-ai/actions/workflows/tests.yml)

Train a small open model to analyse data, on a free GPU, and find out whether the training worked.

The model does not do arithmetic in its head. It writes Python, the code runs, it reads the real output, and only then does it answer.

## Results so far

**No trained model beats the untrained one yet.** Only two short rehearsals (30 training steps, 40 questions, 23 December 2026) have been run. The full training has not.

| Qwen3-4B-Instruct-2507 | Before | After | 95% interval for the change | Verdict |
|---|---|---|---|---|
| Rehearsal 1 | 50.0% | 17.5% | -50.0 to -15.0 points | worse |
| Rehearsal 2 | 50.0% | 42.5% | -25.0 to +10.0 points | no clear difference |
| Full run, 257 questions | not run | not run | – | – |

In rehearsal 1 the model often had the right number but stopped using the answer format it was asked for, because no practice example asked for one. The practice data now does. That fix came from reading answers to those 40 questions, so the full 257 are the fairer test.

## How this differs from the studio's own model

[Data AI Studio](https://github.com/sahiljangra12/data-ai-studio) already has a 1.5B model, also called Sahil Lab Data AI, in its `tools/sahil-lab-data-ai` folder. It calls four fixed tools and runs inside the browser. The model here is larger, writes its own Python, and is meant for questions those four tools cannot answer. The two are trained and scored separately, and nothing here changes the studio.

## Train it

1. Click **Open in Colab** above.
2. Choose Runtime → Change runtime type → **T4 GPU**.
3. Choose Runtime → **Run all**. The first run is a short rehearsal.
4. Set `QUICK = False` and run all again for the real training. Expect about 4 hours on a T4, most of it scoring. This is an estimate from the rehearsals.

Progress is saved to your Google Drive. If Colab disconnects, run all again and it continues.

## What it learns from

| Source | What it is | Used by default |
|---|---|---|
| [`data/synthetic_v1.jsonl`](data/synthetic_v1.jsonl) | 1,500 practice analyses on invented tables. Every output came from running the code, and every answer uses only printed numbers. | 600 |
| [DataScience-Instruct-500K](https://huggingface.co/datasets/RUC-DataLab/DataScience-Instruct-500K) | Real analysis traces, MIT licence | 400 |
| [`data/econometrics_v1.jsonl`](data/econometrics_v1.jsonl) | 567 practice analyses for difference-in-differences, instrumental variables, fixed effects, clustered errors and omitted variables, made the same way. Add with `--extra data/econometrics_v1.jsonl`. Not used in any training run yet. | 0 |
| [`data/preferences_v1.jsonl`](data/preferences_v1.jsonl) | 1,669 preference pairs (1,502 for training, 167 held out by table) for the DPO step below. Not used in any training run yet. | 0 |
| Your own | One JSON object per line with a `messages` list, passed with `--extra` | – |

The practice set covers averages, group comparisons, correlation, missing data, outliers, t-tests, chi-square, ANOVA, regression, prediction, monthly trends, normality, duplicates, ratios and filters. It also includes failed code that gets fixed, and questions the file cannot answer, where the right reply is to say so. More than half ask for the answer in a set format, in ten different layouts.

Code outputs are hidden from the training loss. The model learns to write code and read results, never to invent results.

```bash
pip install -r requirements.txt
python -m sahil_lab_ai.prepare --synthetic 1500 --traces 1500 --out data/train.jsonl
```

## Preference training (DPO)

After fine-tuning, the model can be shown a better and a worse version of the same message. A pair is kept only when a check passes, not because someone preferred it:

| Kind | Pairs | Why the worse one is worse |
|---|---|---|
| `wrong_method` | 158 | Both codes were run on the same table; the worse one gives a clearly different figure (no comparison group, fixed effects left out, errors not clustered, wrong residuals) |
| `broken_code` | 400 | It was run and raised an error |
| `wrong_number` | 400 | It states a figure that was never printed |
| `overclaim` | 311 | It drops the caveat and claims proof |
| `invented` | 400 | The file lacks the column needed, and it makes up a result |

```bash
python -m sahil_lab_ai.prefs --n 400
python -m sahil_lab_ai.dpo --base Qwen/Qwen2.5-1.5B-Instruct --adapter path/to/adapter --out results/dpo      # needs a GPU
```

**No model has been trained with this yet.** The script has only been rehearsed on a tiny random model (`tests/test_prefs.py`), where the loss starts at log 2 and falls. Its result is a candidate that must still pass the usual exam.
Known weakness: in the `overclaim`, `invented` and `wrong_method` pairs the better message is always the longer one, so watch for longer answers after training.

## How it is scored

[InfiAgent-DABench](https://github.com/InfiAgent/InfiAgent) has 257 questions over real CSV files, each with a checkable answer. The model is scored before and after training on the same questions with the same prompt. An exact McNemar test then says *better*, *worse* or *no clear difference*.

- A question counts only if every value in the answer is right.
- A question left unanswered counts as wrong. The official script skips those; otherwise the two gave the same accuracy when checked.
- Benchmark questions and tables are never trained on, and neither is the benchmark's answer format.

You can score any model behind an OpenAI-style server, such as Ollama:

```bash
python -m sahil_lab_ai.dabench --model qwen3:4b --out results/qwen3.jsonl
python -m sahil_lab_ai.compare results/qwen3.jsonl results/other.jsonl
```

## Limits

- A 4B model will still pick wrong methods and misread questions. Check anything that matters.
- The practice tables are clean and simple next to real files, so gains on them may not carry over.
- The benchmark tests closed questions with one right answer. It says nothing about report writing, charts or open-ended research.
- The sandbox stops runaway code and hides your passwords and keys, but it is not a security barrier. Run models you do not trust only on Colab or in a container.

## Layout

| File | Job |
|---|---|
| `notebooks/train_colab.ipynb` | The whole process, start to finish |
| `sahil_lab_ai/synth.py` | Makes the verified practice analyses |
| `sahil_lab_ai/econ.py` | Makes the causal and panel practice analyses |
| `sahil_lab_ai/prefs.py`, `dpo.py` | Makes the checked preference pairs; trains on them |
| `sahil_lab_ai/traces.py` | Converts DataScience-Instruct-500K |
| `sahil_lab_ai/prepare.py` | Builds the training file |
| `sahil_lab_ai/train.py` | LoRA training with resume |
| `sahil_lab_ai/agent.py`, `sandbox.py` | The write code → run → read loop |
| `sahil_lab_ai/dabench.py`, `compare.py` | Scoring and the before/after test |

## Credits

Training uses [Unsloth](https://github.com/unslothai/unsloth) and Qwen3 from Alibaba. Traces are from [DeepAnalyze](https://github.com/ruc-datalab/DeepAnalyze) (Zhang et al., 2025). The benchmark is InfiAgent-DABench (Hu et al., 2024). This repo's code and practice data are under the MIT licence; the model, traces and benchmark keep their own.
