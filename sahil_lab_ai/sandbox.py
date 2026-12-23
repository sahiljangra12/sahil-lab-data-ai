"""Run model-written Python in a separate process that keeps its variables.

This contains accidents (crashes, endless loops, huge memory use) and hides your
environment variables. It is NOT a security boundary: run untrusted models only on
a throwaway machine such as Colab, or inside a container.
"""
import json
import os
import resource
import select
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_WORKER = r'''
import ast, contextlib, io, json, os, sys, traceback, warnings
warnings.filterwarnings("ignore")
os.environ["MPLBACKEND"] = "Agg"
channel = os.fdopen(int(sys.argv[1]), "w")
space = {"__name__": "__main__"}
for line in sys.stdin:
    code = json.loads(line)
    out, ok = io.StringIO(), True
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            tree = ast.parse(code)
            last = None
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                last = ast.Expression(tree.body.pop().value)
            exec(compile(tree, "<code>", "exec"), space)
            if last is not None:
                value = eval(compile(last, "<code>", "eval"), space)
                if value is not None:
                    print(value)
        except BaseException as e:
            ok = False
            spot = [f.lineno for f in traceback.extract_tb(e.__traceback__) if f.filename == "<code>"]
            where = f" (line {spot[-1]})" if spot else ""
            print(f"{type(e).__name__}{where}: {e}")
    channel.write(json.dumps({"ok": ok, "out": out.getvalue()[:200000]}) + "\n")
    channel.flush()
'''


class Sandbox:
    def __init__(self, files=(), timeout=60, memory_gb=4):
        self.timeout, self.memory = timeout, int(memory_gb * 1024**3)
        self.dir = Path(tempfile.mkdtemp(prefix="sldai_"))
        for f in files:
            shutil.copy(f, self.dir / Path(f).name)
        self.proc = None

    def _start(self):
        r, w = os.pipe()
        env = {"PATH": os.environ.get("PATH", ""), "HOME": str(self.dir), "LANG": "C.UTF-8",
               "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}

        def limit():
            try:
                resource.setrlimit(resource.RLIMIT_AS, (self.memory, self.memory))
            except (ValueError, OSError):
                pass  # macOS does not support this limit

        self.proc = subprocess.Popen(
            [sys.executable, "-c", _WORKER, str(w)], cwd=self.dir, env=env, text=True,
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            pass_fds=[w], preexec_fn=limit, start_new_session=True)
        os.close(w)
        self.read = r

    def run(self, code):
        """Return (ok, printed text). Variables survive until a timeout or crash."""
        if self.proc is None:
            self._start()
        try:
            self.proc.stdin.write(json.dumps(code) + "\n")
            self.proc.stdin.flush()
        except BrokenPipeError:
            self._stop()
            return False, "The Python session crashed and was restarted; variables are lost."
        buf, end = b"", time.time() + self.timeout
        while not buf.endswith(b"\n"):
            ready, _, _ = select.select([self.read], [], [], max(0, end - time.time()))
            if not ready:
                self._stop()
                return False, f"TimeoutError: stopped after {self.timeout} s; variables are lost."
            chunk = os.read(self.read, 65536)
            if not chunk:
                self._stop()
                return False, "The Python session crashed and was restarted; variables are lost."
            buf += chunk
        res = json.loads(buf)
        return res["ok"], res["out"]

    def _stop(self):
        if self.proc is not None:
            try:
                os.killpg(self.proc.pid, 9)
            except (ProcessLookupError, PermissionError):
                pass
            self.proc.wait()
            self.proc.stdin.close()
            os.close(self.read)
            self.proc = None

    def close(self):
        self._stop()
        shutil.rmtree(self.dir, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
