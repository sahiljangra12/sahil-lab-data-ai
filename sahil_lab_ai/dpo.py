"""Direct preference optimisation on the checked pairs from prefs.py, starting from an already fine-tuned LoRA adapter.

    python -m sahil_lab_ai.dpo --base Qwen/Qwen2.5-1.5B-Instruct --adapter sft/ --data data/preferences_v1.jsonl --out dpo/

Needs a GPU (a free Kaggle or Colab one is enough for the 0.5B and 1.5B). It writes dpo/report.json. The result is a candidate
only: it still has to pass the same exam as every other version, because preferring better answers can cost skill elsewhere.

The loss is -log sigmoid(beta * margin), where the margin is how much more the model has come to prefer the better message than
the starting model did. The starting model's side is computed once, before training, so no second model sits in memory.
"""
import argparse
import json
import random
from pathlib import Path

from .chat import render
from .prefs import check


def load(path, split):
    rows = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
    bad = [p for p in rows if not check(p)]
    if bad:
        raise ValueError(f"{len(bad)} pairs fail their check; the first has seed {bad[0]['seed']}")
    train, test = ({p["seed"] for p in rows if p["split"] == s} for s in ("train", "test"))
    if train & test:
        raise ValueError("training and test pairs share tables")
    return [p for p in rows if p["split"] == split]


def encode(pair, tokenizer, max_tokens):
    """(chosen, rejected), each as (ids, where the answer starts); None when either is too long."""
    head = tokenizer.encode(render(pair["prompt"], add_generation_prompt=True), add_special_tokens=False)
    out = [(head + tokenizer.encode(pair[k] + "<|im_end|>", add_special_tokens=False), len(head)) for k in ("chosen", "rejected")]
    return out if max(len(x[0]) for x in out) <= max_tokens else None


def logp(model, seqs, pad):
    """The log-probability of each answer, summed over its own tokens; the prompt does not count."""
    import torch
    n = max(len(ids) for ids, _ in seqs)
    dev = next(model.parameters()).device
    ids = torch.tensor([x + [pad] * (n - len(x)) for x, _ in seqs], device=dev)
    mask = torch.tensor([[1] * len(x) + [0] * (n - len(x)) for x, _ in seqs], device=dev)
    own = torch.tensor([[float(s <= i < len(x)) for i in range(n)] for x, s in seqs], device=dev)[:, 1:]
    lp = torch.log_softmax(model(input_ids=ids, attention_mask=mask).logits[:, :-1].float(), -1)
    return (lp.gather(-1, ids[:, 1:, None])[..., 0] * own).sum(-1)


def reference(model, pairs, pad):
    import torch
    model.eval()
    with torch.no_grad():
        return [logp(model, p, pad).tolist() for p in pairs]


def score(model, pairs, ref, kinds, pad):
    """On held-out pairs: how often the better message is the likelier one per token, and how far the margin moved."""
    now = reference(model, pairs, pad)
    per = [c / (len(p[0][0]) - p[0][1]) > r / (len(p[1][0]) - p[1][1]) for (c, r), p in zip(now, pairs)]
    rise = [(c - r) - (c0 - r0) for (c, r), (c0, r0) in zip(now, ref)]
    by = {k: [per[i] for i in range(len(per)) if kinds[i] == k] for k in sorted(set(kinds))}
    n = max(len(per), 1)
    return {"pairs": len(per), "prefers_better": sum(per) / n, "margin_rise": sum(rise) / n, "by_kind": {k: {"n": len(v), "prefers_better": sum(v) / len(v)} for k, v in by.items()}}


def fit(model, pairs, ref, pad, steps, lr=2e-5, beta=.1, accumulate=4, seed=3407):
    import torch
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("no trainable weights: load the adapter with is_trainable=True")
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0)
    rng, order, losses = random.Random(seed), [], []
    model.eval()                                    # no dropout: the starting side was measured without it, and gradients still flow
    for step in range(steps):
        total = 0.
        for _ in range(accumulate):
            if not order:
                order = rng.sample(range(len(pairs)), len(pairs))
            i = order.pop()
            c, r = logp(model, pairs[i], pad)
            loss = -torch.nn.functional.logsigmoid(beta * ((c - r) - (ref[i][0] - ref[i][1]))) / accumulate
            if not torch.isfinite(loss):
                raise FloatingPointError(f"the loss is not a number at step {step + 1}")
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(params, 1.)
        for g in opt.param_groups:
            g["lr"] = lr * min(1, (step + 1) / 5) * (1 - step / steps)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(total)
    return losses


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--base", required=True)
    a.add_argument("--adapter", required=True, help="the fine-tuned LoRA adapter to start from")
    a.add_argument("--data", default="data/preferences_v1.jsonl")
    a.add_argument("--out", required=True)
    a.add_argument("--steps", type=int, default=300)
    a.add_argument("--lr", type=float, default=2e-5)
    a.add_argument("--beta", type=float, default=.1)
    a.add_argument("--max-tokens", type=int, default=2560)
    o = a.parse_args()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise SystemExit("There is no GPU here. Use a free Kaggle or Colab GPU session.")
    tok = AutoTokenizer.from_pretrained(o.base)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(o.base, dtype=torch.float16).cuda()
    model.enable_input_require_grads()
    model = PeftModel.from_pretrained(model, o.adapter, is_trainable=True)
    for p in model.parameters():                    # the weights being trained in full precision, the rest in half
        if p.requires_grad:
            p.data = p.data.float()
    sets = {}
    for split in ("train", "test"):
        rows = [(e, p["kind"]) for p in load(o.data, split) if (e := encode(p, tok, o.max_tokens))]
        sets[split] = [e for e, _ in rows], [k for _, k in rows]
        print(f"{split}: {len(rows)} pairs fit in {o.max_tokens} tokens")
    with torch.autocast("cuda", dtype=torch.float16):
        ref, ref_test = reference(model, sets["train"][0], pad), reference(model, sets["test"][0], pad)
        before = score(model, sets["test"][0], ref_test, sets["test"][1], pad)
        losses = fit(model, sets["train"][0], ref, pad, o.steps, o.lr, o.beta)
        after = score(model, sets["test"][0], ref_test, sets["test"][1], pad)
    model.save_pretrained(o.out)
    report = {"base": o.base, "adapter": o.adapter, "steps": o.steps, "lr": o.lr, "beta": o.beta, "loss_first": losses[0], "loss_last": losses[-1], "held_out_before": before, "held_out_after": after,
              "status": "candidate: not released until it passes the exam"}
    (Path(o.out) / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
