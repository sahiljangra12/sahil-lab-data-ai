"""A full rehearsal on a tiny random model: checks the plumbing, not the quality."""
import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from sahil_lab_ai import dabench
from sahil_lab_ai.chat import encode_for_training
from sahil_lab_ai.models import local
from sahil_lab_ai.synth import make_example
from sahil_lab_ai.train import encode_file, fit


@pytest.fixture(scope="module")
def tok():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    text = [m["content"] for s in range(5) for m in make_example(s)["messages"]]
    t.train_from_iterator(text, trainers.BpeTrainer(
        vocab_size=800, special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    return PreTrainedTokenizerFast(tokenizer_object=t, pad_token="<|endoftext|>", eos_token="<|im_end|>")


def tiny(tok):
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    m = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, head_dim=16,
                                     num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2))
    return get_peft_model(m, LoraConfig(r=16, target_modules=["q_proj", "v_proj", "up_proj", "down_proj"],
                                        modules_to_save=["lm_head", "embed_tokens"], task_type="CAUSAL_LM"))


def test_only_assistant_text_is_trained_on(tok):
    msgs = make_example(1)["messages"]
    e = encode_for_training(msgs, tok, 10**6)
    learned = tok.decode([t for t in e["labels"] if t != -100], clean_up_tokenization_spaces=False)
    assert learned == "".join(m["content"] + "<|im_end|>" for m in msgs if m["role"] == "assistant")
    short = encode_for_training(msgs, tok, len(e["input_ids"]) - 5)
    assert short["labels"][-2] == tok.convert_tokens_to_ids("<|im_end|>") and len(short["labels"]) < len(e["labels"])
    assert encode_for_training(msgs, tok, 50) is None


def test_train_save_resume_generate_score(tok, tmp_path):
    data = tmp_path / "t.jsonl"
    data.write_text("\n".join(json.dumps(make_example(s)) for s in range(8)))
    ex = encode_file(data, tok, 4000)
    model = tiny(tok)
    kw = dict(batch=2, accumulate=1, lr=5e-3, optim="adamw_torch", save_steps=10)
    loss = fit(model, tok, ex, tmp_path / "ck", max_steps=20, **kw)
    assert loss[-1] < loss[0] * 0.9
    assert len(fit(model, tok, ex, tmp_path / "ck", max_steps=30, **kw)) >= len(loss)  # resumed, not restarted
    model.eval()
    gen = local(model, tok, max_new_tokens=12, batch_size=2)
    chats = [make_example(s)["messages"][:2] for s in range(3)]
    together, alone = gen(chats), [gen([c])[0] for c in chats]
    assert together == alone  # padding does not change the answers
    real, sizes = model.generate, []

    def cramped(input_ids, **kw):  # pretend the GPU only fits one conversation
        sizes.append(len(input_ids))
        if len(input_ids) > 1:
            raise torch.cuda.OutOfMemoryError("full")
        return real(input_ids=input_ids, **kw)

    model.generate = cramped
    assert local(model, tok, max_new_tokens=12, batch_size=3)(chats) == alone and sizes == [3, 1, 2, 1, 1]
    model.generate = real
    f = tmp_path / "a.csv"
    f.write_text("v\n1\n")
    tasks = [{"id": i, "level": "easy", "concepts": [], "labels": {"x": "1"}, "files": [f], "question": "q"} for i in range(3)]
    assert dabench.evaluate(gen, tasks, tmp_path / "r.jsonl", max_turns=2)["questions"] == 3
