"""Preference pairs: the better message is better for a reason that was checked. The DPO step is rehearsed on a tiny random model."""
import pytest

from sahil_lab_ai import prefs
from sahil_lab_ai.prefs import check, make_pairs


@pytest.fixture(scope="module")
def pairs():
    return [p for s in range(24) for p in make_pairs(s)]


def test_every_pair_passes_its_check(pairs):
    assert {p["kind"] for p in pairs} == {"wrong_method", "broken_code", "wrong_number", "overclaim", "invented"}
    assert all(check(p) for p in pairs)
    assert not any(check(dict(p, chosen=p["rejected"], rejected=p["chosen"])) for p in pairs if p["kind"] in ("wrong_number", "invented", "overclaim"))


def test_a_pair_is_reproducible():
    assert make_pairs(5) == make_pairs(5)


def test_no_phrase_gives_the_worse_answer_away(pairs):
    for kind in ("overclaim", "invented"):
        assert len({p["rejected"][-22:] for p in pairs if p["kind"] == kind}) > 3


def test_dpo_rehearsal(pairs):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    from sahil_lab_ai import dpo
    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    t.train_from_iterator([p["chosen"] for p in pairs[:20]], trainers.BpeTrainer(vocab_size=600, special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=t, pad_token="<|endoftext|>", eos_token="<|im_end|>")
    torch.manual_seed(0)
    m = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, head_dim=16, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)).eval()
    some = [p for p in pairs if p["kind"] in ("invented", "overclaim")][:10]
    enc = [dpo.encode(p, tok, 10**5) for p in some]
    assert dpo.encode(some[0], tok, 50) is None
    ids, s = enc[0][0]
    assert tok.decode(ids[s:], clean_up_tokenization_spaces=False) == some[0]["chosen"] + "<|im_end|>"      # only the answer counts
    alone = torch.cat([dpo.logp(m, [x], 0) for x in enc[0]])
    assert torch.allclose(dpo.logp(m, enc[0], 0), alone, atol=1e-2)                                        # padding changes nothing
    ref = dpo.reference(m, enc, 0)
    kinds = [p["kind"] for p in some]
    assert abs(dpo.score(m, enc, ref, kinds, 0)["margin_rise"]) < 1e-3
    loss = dpo.fit(m, enc, ref, 0, steps=25, lr=2e-3, accumulate=2)
    assert abs(loss[0] - 0.6931) < 1e-3 and sum(loss[-5:]) / 5 < .5                                         # starts at log 2, then falls
    assert dpo.score(m, enc, ref, kinds, 0)["margin_rise"] > 1


def test_loading_refuses_a_bad_file(tmp_path, pairs):
    import json

    from sahil_lab_ai import dpo
    f = tmp_path / "p.jsonl"
    p = next(p for p in pairs if p["kind"] == "invented")
    f.write_text("\n".join(json.dumps(x) for x in [dict(p, split="train"), dict(p, split="test")]))
    with pytest.raises(ValueError, match="share tables"):
        dpo.load(f, "train")
    f.write_text(json.dumps(dict(p, split="train", chosen=p["rejected"], rejected=p["chosen"])))
    with pytest.raises(ValueError, match="fail their check"):
        dpo.load(f, "train")
