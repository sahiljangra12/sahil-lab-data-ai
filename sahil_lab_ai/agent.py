"""The analyst loop: the model writes code, we run it, the model reads the output."""
from .chat import extract_code, output_message, start
from .sandbox import Sandbox


def solve_stream(tasks, generate, width=8, max_turns=6, timeout=60):
    """Solve tasks side by side, yielding (task number, run) as each one finishes.

    A finished task is replaced at once by the next, so the GPU always has a full batch.

    tasks:    [{"question": str, "files": [paths]}]
    generate: function(list of conversations) -> list of replies
    Each run is {"messages", "answer", "turns", "errors"}. "answer" is "" if the model
    never stopped writing code.
    """
    waiting, live = list(enumerate(tasks))[::-1], []
    try:
        while waiting or live:
            while waiting and len(live) < width:
                i, t = waiting.pop()
                run = {"messages": start(t["question"], [str(f).split("/")[-1] for f in t["files"]]),
                       "answer": "", "turns": 0, "errors": 0}
                live.append((i, run, Sandbox(t["files"], timeout=timeout)))
            finished = []
            for slot, reply in zip(live, generate([run["messages"] for _, run, _ in live])):
                _, run, box = slot
                run["turns"] += 1
                run["messages"].append({"role": "assistant", "content": reply})
                code = extract_code(reply)
                if code is None:
                    run["answer"] = reply
                    finished.append(slot)
                    continue
                ok, out = box.run(code)
                run["errors"] += not ok
                run["messages"].append(output_message(out))
                if run["turns"] == max_turns:
                    finished.append(slot)
            for slot in finished:
                live.remove(slot)
                slot[2].close()
                yield slot[0], slot[1]
    finally:
        for _, _, box in live:
            box.close()


def solve_batch(tasks, generate, **options):
    """Solve every task and return the runs in the same order."""
    done = dict(solve_stream(tasks, generate, **options))
    return [done[i] for i in range(len(tasks))]
