"""Turn DataScience-Instruct-500K analysis traces into our conversation format.

Source: RUC-DataLab/DataScience-Instruct-500K on Hugging Face (MIT). Each record has one
long assistant message with <Analyze>, <Code>, <Execute> and <Answer> sections inside it.
We split it into turns, so that <Execute> (what the computer printed) becomes a separate
message the model reads but is never trained to write.
"""
import re

from .chat import SYSTEM, output_message

REPO = "RUC-DataLab/DataScience-Instruct-500K"
FILES = ("interation/data_analysis_3936.json", "interation/data_cleaning_1616.json",
         "interation/data_preparation_3311.json")
_SECTION = re.compile(r"<(Analyze|Understand|Code|Execute|Answer|File)>(.*?)</\1>", re.S)
_FENCE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)


def convert(record):
    """Return a conversation, or None if the trace is malformed or teaches nothing useful."""
    msgs = record.get("messages") or []
    if len(msgs) != 2 or msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
        return None
    out = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": msgs[0]["content"].strip()}]
    prose, code = [], None
    for kind, body in _SECTION.findall(msgs[1]["content"]):
        body = body.strip()
        if kind in ("Analyze", "Understand"):
            if code is not None:
                return None  # code whose output is missing
            prose.append(body)
        elif kind == "Code":
            if code is not None:
                return None
            m = _FENCE.search(body)
            code = (m.group(1) if m else body).strip()
        elif kind == "Execute":
            if not code:
                return None  # output that no code produced
            out.append({"role": "assistant", "content": "\n\n".join(prose + [f"```python\n{code}\n```"])})
            out.append(output_message(body))
            prose, code = [], None
        elif kind == "Answer":
            if code is not None or "```python" in body:
                return None
            out.append({"role": "assistant", "content": body})
            break
    while out[-1]["role"] != "assistant":  # drop a trailing output nobody read
        out.pop()
        if len(out) < 3:
            return None
    return out


def usable(record, min_quality=4):
    quality = (record.get("evaluation") or {}).get("quality")
    return quality is None or quality >= min_quality
