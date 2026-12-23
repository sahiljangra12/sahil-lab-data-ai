"""Fine-tune with LoRA. Used by the notebook; the model is loaded there."""
import json
from pathlib import Path

from .chat import encode_for_training


def encode_file(path, tokenizer, max_tokens=3072):
    rows = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
    enc = [e for r in rows if (e := encode_for_training(r["messages"], tokenizer, max_tokens))]
    learn = sum(sum(t != -100 for t in e["labels"]) for e in enc)
    total = sum(len(e["input_ids"]) for e in enc)
    print(f"{len(enc)} of {len(rows)} conversations fit; {total:,} tokens, {learn:,} of them trained on")
    if not enc:
        raise ValueError("nothing to train on: raise max_tokens or check the data")
    return enc


def fit(model, tokenizer, examples, out, epochs=1, max_steps=-1, lr=2e-4, batch=2, accumulate=4,
        optim="adamw_8bit", save_steps=50, seed=3407):
    """Train, saving checkpoints to `out`. Running it again resumes from the last one."""
    import torch
    from datasets import Dataset
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = "<|im_end|>"
    gpu = torch.cuda.is_available()
    bf16 = gpu and torch.cuda.is_bf16_supported()
    trainer = Trainer(
        model=model,
        train_dataset=Dataset.from_list(examples),
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
        args=TrainingArguments(
            output_dir=str(out), per_device_train_batch_size=batch, gradient_accumulation_steps=accumulate,
            num_train_epochs=epochs, max_steps=max_steps, learning_rate=lr, warmup_steps=5,
            lr_scheduler_type="linear", weight_decay=0.001, optim=optim, logging_steps=5,
            save_steps=save_steps, save_total_limit=1, seed=seed, report_to="none",
            fp16=gpu and not bf16, bf16=bf16, remove_unused_columns=False),
    )
    trainer.train(resume_from_checkpoint=any(Path(out).glob("checkpoint-*")))
    return [h["loss"] for h in trainer.state.log_history if "loss" in h]
