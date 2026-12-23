"""Two ways to get replies: a model in this process, or any OpenAI-style server."""
import os
import time

from .chat import render


def _free_gpu(model):
    """Drop the buffers Unsloth keeps from the last generation, then empty the cache."""
    import gc

    import torch

    for m in model.modules():
        for name in [n for n in vars(m) if n.startswith("paged_attention")]:
            delattr(m, name)
    gc.collect()
    torch.cuda.empty_cache()


def local(model, tokenizer, max_new_tokens=768, max_context=8192, batch_size=8):
    """Greedy batched generation with a transformers or Unsloth model.

    If the GPU runs out of memory, the batch is halved and tried again.
    """
    import torch

    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else end

    def one_batch(rows):
        width = max(map(len, rows))
        ids = torch.tensor([[pad] * (width - len(r)) + r for r in rows], device=model.device)
        mask = torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in rows], device=model.device)
        try:
            with torch.inference_mode():
                out = model.generate(input_ids=ids, attention_mask=mask, do_sample=False,
                                     temperature=None, top_p=None, top_k=None,
                                     max_new_tokens=max_new_tokens, eos_token_id=end, pad_token_id=pad)
            return [t.strip() for t in tokenizer.batch_decode(out[:, width:], skip_special_tokens=True,
                                                              clean_up_tokenization_spaces=False)]
        except torch.cuda.OutOfMemoryError:
            if len(rows) == 1:
                raise
        # outside the except block, so the failed attempt's memory can be released
        _free_gpu(model)
        half = len(rows) // 2
        print(f"GPU memory ran out with {len(rows)} at once; trying {half}", flush=True)
        return one_batch(rows[:half]) + one_batch(rows[half:])

    def generate(conversations):
        rows = [tokenizer.encode(render(c, True), add_special_tokens=False)[-max_context:] for c in conversations]
        return [r for s in range(0, len(rows), batch_size) for r in one_batch(rows[s:s + batch_size])]

    return generate


def server(model, base_url, api_key=None, max_new_tokens=768, retries=6):
    """Ollama, LM Studio, vLLM, Groq, OpenRouter: anything that speaks the OpenAI chat API."""
    from openai import APIConnectionError, InternalServerError, OpenAI, RateLimitError

    client = OpenAI(base_url=base_url, api_key=api_key or os.environ.get("OPENAI_API_KEY", "none"))

    def one(messages):
        for attempt in range(retries):
            try:
                r = client.chat.completions.create(model=model, messages=messages, temperature=0,
                                                   max_tokens=max_new_tokens)
                return (r.choices[0].message.content or "").strip()
            except (RateLimitError, APIConnectionError, InternalServerError):
                if attempt == retries - 1:
                    raise
                time.sleep(2 ** attempt)

    return lambda conversations: [one(c) for c in conversations]
