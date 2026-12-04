"""AC1.10: the ZeroGPU smoke app imports and answers in extractive mode without `spaces` or model downloads."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "space_smoke"


def _import_smoke(monkeypatch, backend="extractive"):
    monkeypatch.setenv("TRADELENS_LLM_BACKEND", backend)
    monkeypatch.delenv("SPACES_ZERO_GPU", raising=False)
    monkeypatch.setitem(sys.modules, "spaces", None)  # simulate `spaces` not installed
    monkeypatch.syspath_prepend(str(SMOKE))
    sys.modules.pop("app", None)
    return importlib.import_module("app")


class FakeEmbedder:
    """Bag-of-words embedder so retrieval runs without downloading MiniLM."""

    def __init__(self, vocab):
        self.vocab = {w: i for i, w in enumerate(vocab)}

    def encode(self, texts, normalize_embeddings=True, **kwargs):
        out = np.zeros((len(texts), len(self.vocab)), dtype="float32")
        for i, t in enumerate(texts):
            for w in t.lower().replace(".", " ").replace(",", " ").split():
                if w in self.vocab:
                    out[i, self.vocab[w]] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


def test_imports_without_spaces_and_loads_no_model(monkeypatch):
    app = _import_smoke(monkeypatch)
    assert app.BACKEND == "extractive"
    assert app.HAS_SPACES is False
    assert len(app.DOCS) == 10
    assert all({"id", "title", "text"} <= set(d) for d in app.DOCS)


@pytest.mark.parametrize(
    "setting,cuda,zerogpu,expected",
    [
        ("extractive", True, True, "extractive"),
        ("cpu", True, False, "cpu"),
        ("gpu", False, False, "gpu"),
        ("auto", False, False, "cpu"),
        ("auto", True, False, "gpu"),
        ("auto", False, True, "gpu"),
    ],
)
def test_resolve_backend(monkeypatch, setting, cuda, zerogpu, expected):
    app = _import_smoke(monkeypatch)
    assert app.resolve_backend(setting, cuda_available=cuda, zero_gpu=zerogpu) == expected


def test_resolve_backend_rejects_unknown(monkeypatch):
    app = _import_smoke(monkeypatch)
    with pytest.raises(ValueError):
        app.resolve_backend("tpu", cuda_available=False, zero_gpu=False)


def test_extractive_answer_cites_retrieved_doc(monkeypatch):
    app = _import_smoke(monkeypatch)
    vocab = sorted({w for d in app.DOCS for w in d["text"].lower().replace(".", " ").replace(",", " ").split()})
    app.set_embedder(FakeEmbedder(vocab))
    doc = app.DOCS[3]
    answer, mode = app.answer(doc["text"])
    assert mode == "extractive"
    assert f"[{doc['id']}]" in answer


def test_gpu_errors_fall_back_to_extractive(monkeypatch):
    app = _import_smoke(monkeypatch)
    vocab = sorted({w for d in app.DOCS for w in d["text"].lower().replace(".", " ").replace(",", " ").split()})
    app.set_embedder(FakeEmbedder(vocab))

    def boom(prompt):
        raise RuntimeError("ZeroGPU quota exceeded")

    monkeypatch.setattr(app, "BACKEND", "cpu")
    monkeypatch.setattr(app, "generate", boom)
    answer, mode = app.answer(app.DOCS[0]["text"])
    assert mode == "extractive"
    assert "Traceback" not in answer


def test_build_demo_returns_blocks(monkeypatch):
    import gradio as gr

    app = _import_smoke(monkeypatch)
    assert isinstance(app.build_demo(), gr.Blocks)


def test_requirements_pin_zerogpu_minimums():
    req = (SMOKE / "requirements.txt").read_text()
    assert "torch==2.13.0" in req.splitlines()  # newest ZeroGPU-supported torch (DECISIONS 2026-12-04)
    assert "gradio>=4" in req.replace(" ", "") or "gradio==" in req
    readme = (SMOKE / "README.md").read_text()
    assert "sdk: gradio" in readme and "python_version" in readme and "app_file: app.py" in readme


def test_deploy_workflow_is_manual_dispatch_only():
    import yaml

    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "deploy-space.yml").read_text())
    triggers = wf.get("on", wf.get(True))  # PyYAML parses the key `on` as True
    assert set(triggers) == {"workflow_dispatch"}
    text = (ROOT / ".github" / "workflows" / "deploy-space.yml").read_text()
    assert "secrets.HF_TOKEN" in text and "NeelSabharwal/tradelens-ai" in text


def test_llm_error_is_logged_and_shown_under_extractive_answer(monkeypatch, capsys):
    """T1.11 follow-up: on the Space, generate() raised and the error was invisible."""
    app = _import_smoke(monkeypatch)
    vocab = sorted({w for d in app.DOCS for w in d["text"].lower().replace(".", " ").replace(",", " ").split()})
    app.set_embedder(FakeEmbedder(vocab))

    def boom(prompt):
        raise RuntimeError("ZeroGPU quota exceeded\nsecond line not shown")

    monkeypatch.setattr(app, "BACKEND", "gpu")
    monkeypatch.setattr(app, "generate", boom)
    answer, mode = app.answer(app.DOCS[0]["text"])

    assert mode == "extractive"
    assert f"[{app.DOCS[0]['id']}]" in answer  # extractive fallback kept
    assert answer.rstrip().endswith("LLM error: RuntimeError: ZeroGPU quota exceeded")
    assert "Traceback" not in answer and "second line" not in answer
    err = capsys.readouterr().err
    assert "Traceback (most recent call last)" in err and "ZeroGPU quota exceeded" in err


def test_llm_error_line_redacts_secrets(monkeypatch):
    """The visitor-facing LLM error line never shows tokens or URL credentials (CLAUDE.md: never print tokens)."""
    app = _import_smoke(monkeypatch)
    vocab = sorted({w for d in app.DOCS for w in d["text"].lower().replace(".", " ").replace(",", " ").split()})
    app.set_embedder(FakeEmbedder(vocab))

    def boom(prompt):
        raise RuntimeError("401 for https://user:s3cret@hub.example/x token=abc123 used hf_AbCdEfGh12345678")

    monkeypatch.setattr(app, "BACKEND", "gpu")
    monkeypatch.setattr(app, "generate", boom)
    answer, _ = app.answer(app.DOCS[0]["text"])
    line = answer.rstrip().splitlines()[-1]
    # The message mentions credentials, so the whole message is hidden (type stays visible).
    assert line == "LLM error: RuntimeError: [redacted: message mentions credentials; see the Space logs]"
    for secret in ["s3cret", "abc123", "hf_AbCdEfGh12345678", "user:"]:
        assert secret not in line, secret


@pytest.mark.parametrize(
    "raw,secret",
    [
        ("Authorization: Bearer abc.def-ghi", "abc.def-ghi"),
        ('{"access_token": "tok123xyz"}', "tok123xyz"),
        ("GET https://hub.example/api?sig=QWERTY9&expires=1 failed", "QWERTY9"),
        ("https://user:p4ss@hub.example/x", "p4ss"),
        ("X-Api-Key=k3y-value", "k3y-value"),
        ("password: hunter2", "hunter2"),
        ("Basic dXNlcjpwYXNz", "dXNlcjpwYXNz"),
        ("jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abc", "eyJhbGciOiJIUzI1NiJ9"),
        ("hf_short1", "hf_short1"),
        ("secret 0123456789abcdef0123456789abcdef", "0123456789abcdef0123456789abcdef"),
        ("password hunter2", "hunter2"),
        ("token abc123", "abc123"),
        ("password=p,a;s&s", "p,a;s&s"),
        ("password: p,a;s", "a;s"),
        ('{"password": "two words, here"}', "two words"),
        ("PWD=x9", "x9"),
        ("passwd: letmein", "letmein"),
        (r'{"password": "ab\\"cd\\"ef"}', "cd"),
        (r'{"password": "ab\\"cd\\"ef"}', "ef"),
        ("password='it''s' tail", "tail"),
        ("Set-Cookie: session=xyz1; Path=/", "xyz1"),
        ("api key is k-9 ok", "k-9"),
        ("access_key=AKIA9", "AKIA9"),
        ("privateKey: zz9", "zz9"),
        ("x-api-key=v1", "v1"),
        ("aws_secret_access_key abc", "abc"),
        ("passphrase: open sesame", "sesame"),
        ("x-amz-signature=d34d", "d34d"),
        ("refresh_token: r1", "r1"),
        ("clientCredentials=c1", "c1"),
        ("sessionid=s1", "s1"),
        ("proxy_basic=dXNlcjpw", "dXNlcjpw"),
        ("HTTPBasic dXNlcjpw", "dXNlcjpw"),
        ("Proxy-Authorization-Basic: u1:p1", "p1"),
        ("https://u:pa/ss@host/x", "pa/ss"),
        ("u1:p4@host failed", "p4"),
        ("averyveryverylongschemename+x://u:p9@host", "p9"),
        ("ftp://u:p 8@host", "p 8"),
        ("Basic-dXNlcjpw", "dXNlcjpw"),
        ("token_abc123 rejected", "abc123"),
        ("key-0x9f expired", "0x9f"),
        ("Bearer-eyJhbGci", "eyJhbGci"),
        ("dXNlcjpw is not a valid token", "dXNlcjpw"),
        ("p4ss was rejected as password", "p4ss"),
        ("value s3cr3t for api_key", "s3cr3t"),
    ],
)
def test_redact_removes_credentials(monkeypatch, raw, secret):
    app = _import_smoke(monkeypatch)
    assert secret not in app.redact(raw)


def test_redact_keeps_plain_error_text(monkeypatch):
    app = _import_smoke(monkeypatch)
    msg = "CUDA error: no kernel image is available for execution on the device"
    assert app.redact(msg) == msg


def test_llm_error_line_checks_labels_on_later_lines(monkeypatch):
    """A credential on line 1 with its label on a later line must not be shown."""
    app = _import_smoke(monkeypatch)
    vocab = sorted({w for d in app.DOCS for w in d["text"].lower().replace(".", " ").replace(",", " ").split()})
    app.set_embedder(FakeEmbedder(vocab))

    def boom(prompt):
        raise RuntimeError("dXNlcjpw\nis not a valid token")

    monkeypatch.setattr(app, "BACKEND", "gpu")
    monkeypatch.setattr(app, "generate", boom)
    answer, _ = app.answer(app.DOCS[0]["text"])
    assert "dXNlcjpw" not in answer
    expected = "LLM error: RuntimeError: [redacted: message mentions credentials; see the Space logs]"
    assert answer.rstrip().endswith(expected)


@pytest.mark.parametrize(
    "raw",
    ["a" * 200_000, "x1" * 100_000, "-" * 200_000 + "!", ("word " * 40_000), "https://" + "a" * 200_000],
    ids=["letters", "alnum", "dashes", "words", "url"],
)
def test_redact_is_fast_on_long_messages(monkeypatch, raw):
    """A huge exception message must not stall the extractive fallback."""
    import time

    app = _import_smoke(monkeypatch)
    t0 = time.perf_counter()
    out = app.redact(raw)
    assert time.perf_counter() - t0 < 0.5
    assert out == "[redacted: long message; see the Space logs]"


def test_redact_linear_patterns_fast_below_cap(monkeypatch):
    import time

    app = _import_smoke(monkeypatch)
    raw = "x" * 1990 + "1"
    t0 = time.perf_counter()
    app.redact(raw)
    assert time.perf_counter() - t0 < 0.1


# ---- ZeroGPU worker_init "No CUDA GPUs are available" (T1.11, 4 Dec 2026) ----
# Space logs: every @spaces.GPU call failed in worker_init (torch.Tensor([0]).cuda() -> RuntimeError: No CUDA GPUs
# are available) after the first request had run MiniLM (torch) in the main process. Rule: on the gpu backend the
# main process never runs torch compute; retrieval + generation run together inside the GPU function, and the
# fallback retrieval in the main process is pure Python.


class ExplodingEmbedder:
    def encode(self, *args, **kwargs):
        raise AssertionError("torch embedder used in the main process on the gpu backend")


def test_gpu_backend_runs_retrieval_inside_gpu_function(monkeypatch):
    app = _import_smoke(monkeypatch)
    app.set_embedder(ExplodingEmbedder())
    calls = []

    def fake_pipeline(question):
        calls.append(question)
        return "Look-ahead bias uses future data [S01]."

    monkeypatch.setattr(app, "BACKEND", "gpu")
    monkeypatch.setattr(app, "gpu_pipeline", fake_pipeline)
    answer, mode = app.answer("What is look-ahead bias?")
    assert mode == "llm-gpu"
    assert answer == "Look-ahead bias uses future data [S01]."
    assert calls == ["What is look-ahead bias?"]


def test_gpu_failure_falls_back_without_torch_in_main_process(monkeypatch, capsys):
    app = _import_smoke(monkeypatch)
    app.set_embedder(ExplodingEmbedder())

    def boom(question):
        raise RuntimeError("No CUDA GPUs are available")

    monkeypatch.setattr(app, "BACKEND", "gpu")
    monkeypatch.setattr(app, "gpu_pipeline", boom)
    answer, mode = app.answer("What is look-ahead bias?")
    assert mode == "extractive"
    assert "[S01]" in answer
    assert answer.rstrip().endswith("LLM error: RuntimeError: No CUDA GPUs are available")
    assert "Traceback (most recent call last)" in capsys.readouterr().err


def test_keyword_retrieve_is_pure_python_and_ranks_relevant_doc(monkeypatch):
    app = _import_smoke(monkeypatch)
    app.set_embedder(ExplodingEmbedder())
    hits = app.keyword_retrieve("What is look-ahead bias?", k=2)
    assert hits[0][0]["id"] == "S01"
    assert len(hits) == 2
    assert app.keyword_retrieve("How is the hourly Sharpe ratio annualised?", k=1)[0][0]["id"] == "S09"
    assert len(app.keyword_retrieve("zzz qqq", k=2)) == 2  # always returns k passages


def test_pipeline_retrieves_then_generates(monkeypatch):
    """Undecorated pipeline (CI has no `spaces`): retrieve + prompt + generate in one call."""
    app = _import_smoke(monkeypatch)
    vocab = sorted({w for d in app.DOCS for w in d["text"].lower().replace(".", " ").replace(",", " ").split()})
    app.set_embedder(FakeEmbedder(vocab))
    seen = {}

    def fake_generate(prompt):
        seen["prompt"] = prompt
        return "answer [S04]"

    monkeypatch.setattr(app, "generate", fake_generate)
    assert app.gpu_pipeline(app.DOCS[3]["text"]) == "answer [S04]"
    assert "[S04]" in seen["prompt"] and "Question:" in seen["prompt"]


def test_zero_gpu_never_queries_cuda_in_main_process(monkeypatch):
    app = _import_smoke(monkeypatch)

    class Boom:
        @staticmethod
        def is_available():
            raise AssertionError("torch.cuda queried in the main process on ZeroGPU")

    monkeypatch.setattr(app.torch, "cuda", Boom)
    assert app.cuda_available({"SPACES_ZERO_GPU": "true"}) is False
