"""The one conversation format used for training, scoring and serving.

A conversation is a list of {"role", "content"} messages:

    system     how to behave
    user       the question and the file name
    assistant  short reasoning + one ```python block   -> we run it
    user       "Output:" + what the code really printed
    assistant  the final answer (no code block)        -> we stop
"""
import re

SYSTEM = (
    "You are Sahil Lab Data AI, a careful data analyst. "
    "Work by writing Python. Put code in one ```python block per message and print what you need; "
    "it will be run and the output sent back to you. Variables persist between blocks. "
    "Look at the data before you compute. If code fails, read the error and fix it. "
    "Never state a number that did not appear in an output. "
    "If the data cannot answer the question, say so. "
    "When you are finished, reply with the final answer and no code block."
)
OUTPUT_PREFIX = "Output:\n"
MAX_OUTPUT_CHARS = 2000
_CODE = re.compile(r"```(?:python|py)[ \t]*\n(.*?)```", re.S | re.I)


def extract_code(text):
    """Return the code in the reply, or None when the reply is a final answer."""
    blocks = [b.strip() for b in _CODE.findall(text) if b.strip()]
    return "\n\n".join(blocks) or None


def output_message(text):
    text = text.rstrip().lstrip("\n") or "(no output: remember to print the result)"
    if len(text) > MAX_OUTPUT_CHARS:
        half = MAX_OUTPUT_CHARS // 2
        text = text[:half] + "\n... [cut] ...\n" + text[-half:]
    return {"role": "user", "content": OUTPUT_PREFIX + text}


def start(question, file_names):
    files = ", ".join(file_names)
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"{question.strip()}\n\nFiles in the working folder: {files}"},
    ]


def render(messages, add_generation_prompt=False):
    """ChatML, the template Qwen instruct models use."""
    text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    return text + ("<|im_start|>assistant\n" if add_generation_prompt else "")


def encode_for_training(messages, tokenizer, max_tokens):
    """Tokenise a conversation, with loss only on what the assistant wrote.

    Code outputs are visible to the model but masked (label -100), so it is never
    trained to make up results. A conversation that is too long is cut at the last
    assistant message that fits, never in the middle of one.
    Returns None if fewer than one assistant message fits.
    """
    ids, labels, keep = [], [], 0
    for m in messages:
        head = tokenizer.encode(f"<|im_start|>{m['role']}\n", add_special_tokens=False)
        body = tokenizer.encode(f"{m['content']}<|im_end|>", add_special_tokens=False)
        tail = tokenizer.encode("\n", add_special_tokens=False)
        ids += head + body + tail
        own = m["role"] == "assistant"
        labels += [-100] * len(head) + (body if own else [-100] * len(body)) + [-100] * len(tail)
        if len(ids) > max_tokens:
            break
        if own:
            keep = len(ids)
    if not keep:
        return None
    return {"input_ids": ids[:keep], "attention_mask": [1] * keep, "labels": labels[:keep]}
