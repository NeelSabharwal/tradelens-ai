"""Owner Q9 option A (5 Dec 2026): when the GPU call fails (quota or error), the fallback runs the same classifier and
dense retrieval on CPU with the same τ, so refusals match the GPU path. Only generation needs the GPU.

Live 6 Dec 2026: after one quota fallback had run those CPU models in the Space's main process, every later ZeroGPU
call failed in `worker_init` ("No CUDA GPUs are available"), the same failure as the 4 Dec smoke app. So on the gpu
backend, the CPU fallback runs in a separate *spawned* worker process (`tradelens.cpu_worker.CpuFallback`), started
lazily at the first fallback, and the main process never builds or runs a torch model.
If the worker cannot build its models or answer, the keyword fallback (Q5, pure Python) still answers.
Fakes only (subprocess, like tests/test_app.py; the worker builds `tests.fake_cpu_fallback`), except the `slow`
dev-set check.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tradelens import cpu_worker
from tradelens.config import load_config

REPO = Path(__file__).resolve().parents[1]
CFG = load_config()
TAU = CFG["retrieval"]["tau"]

# GPU-side models raise a ZeroGPU-style quota error. Any model build in the main process is logged; the CPU
# fallback must not build any there.
_PRELUDE = """
import sys; sys.path.insert(0, 'app')
from tradelens import ask, cpu_worker, llm
Quota = type('ZeroGPUQuotaExceeded', (Exception,), {})
BUILT = []
SCORE = float(sys.argv[1])
LOG = sys.argv[2]
def make_classifier(cfg, device="cpu"):
    BUILT.append(("classifier", device))
    def classify(q): raise Quota("quota")
    return classify, "fake-ft"
def make_retriever(cfg, device="cpu"):
    BUILT.append(("retriever", device))
    return lambda q, k: []
llm.make_classifier = make_classifier
llm.make_retriever = make_retriever
llm.make_generate = lambda *a, **k: None
import app
assert app.CPU_FALLBACK is not None and not app.CPU_FALLBACK.started  # lazy: no worker process at start-up
def use_fake(**kwargs):
    app.CPU_FALLBACK = cpu_worker.CpuFallback(
        "tests.fake_cpu_fallback:build", {"score": SCORE, "log_path": LOG, **kwargs}
    )
use_fake()
"""


def _run(body: str, score: float, tmp_path: Path) -> subprocess.CompletedProcess:
    env = dict(os.environ, TRADELENS_LLM_BACKEND="gpu", GRADIO_ANALYTICS_ENABLED="False")
    return subprocess.run(
        [sys.executable, "-c", _PRELUDE + body, str(score), str(tmp_path / "builds.log")],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


def _last(out: subprocess.CompletedProcess) -> str:
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stdout.strip().splitlines()[-1]


def test_quota_fallback_applies_tau_and_refuses_a_weak_match(tmp_path):
    out = _run(
        "r = app.PIPELINE.answer('What funding rate did BTCUSDT perpetual futures pay?')\nprint(r.mode)",
        TAU - 0.1,
        tmp_path,
    )
    assert _last(out) == "refused"


def test_quota_fallback_answers_a_strong_match_with_the_quota_header(tmp_path):
    body = (
        "r = app.PIPELINE.answer('How can I test mean reversion without look-ahead bias?')\n"
        "print(r.mode, r.reason, r.answer.startswith(ask.QUOTA_HEADER), r.tau)"
    )
    out = _run(body, TAU + 0.1, tmp_path)
    assert _last(out) == f"extractive gpu_quota True {TAU}"


def test_cpu_models_never_load_in_the_main_process(tmp_path):
    body = (
        "app.PIPELINE.answer('How can I test mean reversion without look-ahead bias?')\n"
        "app.PIPELINE.answer('How do Donchian channels define a breakout?')\n"
        "print(sorted(set(m[1] for m in BUILT)), app.CPU_FALLBACK.started, 'torch' in sys.modules)"
    )
    out = _run(body, TAU + 0.1, tmp_path)
    assert _last(out) == "['cuda'] True False"  # GPU-side builds only; no torch import in main
    assert (tmp_path / "builds.log").read_text(encoding="utf-8") == "built\n"  # built once, in the worker


def test_worker_failure_still_uses_the_keyword_fallback(tmp_path):
    body = (
        "use_fake(fail=True)\n"
        "r = app.PIPELINE.answer('How can I test mean reversion without look-ahead bias?')\n"
        "print(r.mode, r.reason, r.tau)"
    )
    out = _run(body, TAU + 0.1, tmp_path)
    assert _last(out) == "extractive gpu_quota None"  # keyword fallback (tau None), still labelled as quota
    assert "model files missing" not in out.stderr  # exception messages are never logged


def test_worker_uses_spawn_and_returns_none_on_failure(tmp_path):
    assert cpu_worker.START_METHOD == "spawn"  # a forked child would share the main process's state
    fallback = cpu_worker.CpuFallback("tests.fake_cpu_fallback:build", {"score": 1.0, "fail": True})
    assert fallback.answer("How do Donchian channels define a breakout?", "gpu_quota") is None
    ok = cpu_worker.CpuFallback("tests.fake_cpu_fallback:build", {"score": TAU + 0.1})
    result = ok.answer("How do Donchian channels define a breakout?", "gpu_quota")
    assert result is not None and result.mode == "extractive" and result.reason == "gpu_quota"
    ok.close()


def test_default_worker_builds_the_real_cpu_pipeline_with_the_tool():
    src = (REPO / "src/tradelens/cpu_worker.py").read_text(encoding="utf-8")
    assert 'device="cpu"' in src and "make_tool(" in src
    assert cpu_worker.CpuFallback().factory == "tradelens.cpu_worker:build_pipeline"


@pytest.mark.slow
def test_dev_unanswerables_refused_by_the_cpu_fallback_match_the_main_pipeline():
    """Real models on CPU: the fallback refuses exactly the dev questions the τ pipeline refuses (dev set only)."""
    code = (
        "import sys, json, yaml; sys.path.insert(0, 'app')\n"
        "from tradelens import ask, llm\n"
        "from tradelens.config import load_config\n"
        "cfg = load_config()\n"
        "from tradelens import tool\n"
        "main = ask.Pipeline(cfg, llm.make_classifier(cfg)[0], llm.make_retriever(cfg), generate=None, "
        "tool=tool.make_tool(cfg))\n"  # the app pipelines carry the tool (#40); DU07 asks about 2019
        "Quota = type('ZeroGPUQuotaExceeded', (Exception,), {})\n"
        "def gpu_classifier(cfg, device='cpu'):\n"
        "    def classify(q): raise Quota('quota')\n"
        "    return classify, 'gpu'\n"
        "real_classifier = llm.make_classifier\n"
        "llm.make_classifier = lambda cfg, device='cpu': gpu_classifier(cfg) if device == 'cuda' "
        "else real_classifier(cfg, device)\n"
        "real_retriever = llm.make_retriever\n"
        "llm.make_retriever = lambda cfg, device='cpu': real_retriever(cfg, 'cpu')\n"
        "llm.make_generate = lambda *a, **k: None\n"
        "import app\n"
        "qs = yaml.safe_load(open('eval/rag_dev.yaml'))['questions']\n"
        "a = {q['id']: main.answer(q['question']).mode == 'refused' for q in qs}\n"
        "b = {q['id']: app.PIPELINE.answer(q['question']).mode == 'refused' for q in qs}\n"
        "print(json.dumps([a, b]))"
    )
    env = dict(os.environ, TRADELENS_LLM_BACKEND="gpu", GRADIO_ANALYTICS_ENABLED="False")
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stderr[-2000:]
    import json

    main, fallback = json.loads(out.stdout.strip().splitlines()[-1])
    assert fallback == main
    dev = yaml.safe_load((REPO / "eval/rag_dev.yaml").read_text(encoding="utf-8"))["questions"]
    unanswerable = [q["id"] for q in dev if not q["answerable"]]
    assert sum(fallback[i] for i in unanswerable) >= 5  # the GPU path refuses 5 of 7 on dev


def test_worker_never_re_runs_the_launching_script(tmp_path):
    """The Space launches `app.py` as a script. A spawn-based multiprocessing worker re-executes the main script
    (as `__mp_main__`), which would rebuild the app or even start a second server inside the worker. The worker
    must start from `tradelens.cpu_worker` alone."""
    log = tmp_path / "main.log"
    script = tmp_path / "launcher.py"
    script.write_text(
        "import sys\n"
        f"sys.path[:0] = [{str(REPO)!r}, {str(REPO / 'src')!r}]\n"
        f"open({str(log)!r}, 'a').write('main ran\\n')\n"
        "from tradelens import cpu_worker\n"
        "if __name__ == '__main__':\n"
        "    fb = cpu_worker.CpuFallback('tests.fake_cpu_fallback:build', {'score': 9.0})\n"
        "    r = fb.answer('How do Donchian channels define a breakout?', 'gpu_quota')\n"
        "    print(r.mode if r is not None else None)\n"
        "    fb.close()\n",
        encoding="utf-8",
    )
    out = subprocess.run([sys.executable, str(script)], cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "extractive"
    assert log.read_text(encoding="utf-8") == "main ran\n"  # once: the worker did not re-run the launcher
