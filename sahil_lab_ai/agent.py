"""The analyst loop: the model writes code, we run it, the model reads the output."""
from .chat import extract_code, output_message, start
from .sandbox import Sandbox


def solve_batch(tasks, generate, max_turns=6, timeout=60):
    """Solve several tasks side by side so a GPU can generate them as one batch.

    tasks:    [{"question": str, "files": [paths]}]
    generate: function(list of conversations) -> list of replies
    Returns one {"messages", "answer", "turns", "errors"} per task. "answer" is ""
    if the model never stopped writing code.
    """
    boxes = [Sandbox(t["files"], timeout=timeout) for t in tasks]
    runs = [{"messages": start(t["question"], [str(f).split("/")[-1] for f in t["files"]]),
             "answer": "", "turns": 0, "errors": 0} for t in tasks]
    live = list(range(len(tasks)))
    try:
        for _ in range(max_turns):
            if not live:
                break
            replies = generate([runs[i]["messages"] for i in live])
            still = []
            for i, reply in zip(live, replies):
                run = runs[i]
                run["turns"] += 1
                run["messages"].append({"role": "assistant", "content": reply})
                code = extract_code(reply)
                if code is None:
                    run["answer"] = reply
                    continue
                ok, out = boxes[i].run(code)
                run["errors"] += not ok
                run["messages"].append(output_message(out))
                still.append(i)
            live = still
    finally:
        for b in boxes:
            b.close()
    return runs
