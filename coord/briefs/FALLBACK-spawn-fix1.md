# Brief: CPU fallback worker, fix round 1 (Tier: CRITICAL)

## Problem
`multiprocessing`'s spawn start method re-executes the launching script in the worker (as `__mp_main__`). The new
test `test_worker_never_re_runs_the_launching_script` shows this. On the Space, the launcher is `app.py` or Gradio's
runner, so the worker could rebuild the app or start a second server. The `__name__ != "__mp_main__"` guard only
covers one launcher.

Goal: all tests in `tests/test_app_cpu_fallback.py` pass, including the new one, and everything else stays green. The
rules are the same as `coord/briefs/FALLBACK-spawn.md`: no test, SPEC, config or protected-file edits; no scripts;
no commit.

## Change `src/tradelens/cpu_worker.py`
Replace the `ProcessPoolExecutor` with a plain child process that starts from this module only:
- `subprocess.Popen([sys.executable, "-m", "tradelens.cpu_worker"], stdin=PIPE, stdout=PIPE, stderr=None,
  env=os.environ | {"PYTHONPATH": os.pathsep.join(p for p in sys.path if p)})`.
  - Start it lazily, on the first `answer`, under the lock.
  - Inheriting the parent's `sys.path` keeps the staged Space's vendored `tradelens/` and the repo `tests` package
    importable.
- **Protocol:** length-prefixed pickles (`struct` `>I` + `pickle.dumps`) on stdin/stdout.
  - Request: `(factory, kwargs, question, unavailable)`.
  - Reply: `("ok", AskResult)` or `("error", exception type name)`.
- **Worker main** (`if __name__ == "__main__":`, run via `-m`): a loop that
  - reads a request;
  - builds the pipeline once with the factory (cached);
  - answers, and writes the reply;
  - on an exception, replies `("error", type(exc).__name__)` and never sends the message;
  - exits cleanly on EOF.
  - The worker must write nothing else to stdout: redirect `sys.stdout` to `sys.stderr` inside the worker before
    importing anything, and keep the real stdout buffer for replies.
- **Timeout:** wait for the reply at most `timeout_s`, e.g. a reader thread or `selectors` on the stdout pipe. On a
  timeout, an error reply, EOF or a broken pipe:
  - log with `ask.log_exception("cpu_fallback", exc)`;
  - return None;
  - on timeout, EOF or a broken pipe, kill the child and clear it, so the next call starts a fresh one.
  - An `("error", …)` reply keeps the child alive, but return None.
- Keep `START_METHOD = "spawn"` (meaning a fresh interpreter, never a fork), `.factory`, `.started`, `close()` (which
  terminates the child) and the signature.
- One request at a time: hold the lock for the whole request and reply.

## `app/app.py`
Remove the `__name__ != "__mp_main__"` guard; it's no longer needed.

Done = `PYTHONPATH=$PWD/src HF_HUB_OFFLINE=1 /home/neelsabharwal/projects/tradelens-ai/.venv/bin/python -m pytest -q -m "not slow" -p no:cacheprovider` passes and `ruff check .` is clean.
