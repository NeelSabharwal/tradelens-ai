"""T6.4–T6.5 / AC6.7–AC6.8 — Gradio app: tabs, examples, badge, sources table, footer, prepared files only.

Fakes only: no model downloads, no LLM, no network.
"""

from __future__ import annotations

import ast
import json
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from tradelens import ask, results
from tradelens.config import load_config

REPO = Path(__file__).resolve().parents[1]
CFG = load_config()
FOOTER = (
    "Historical research only. Not investment advice. Market data: Binance Vision, CC BY-NC-SA 4.0, non-commercial."
)
P1 = "Does momentum perform differently in trending and volatile BTC markets?"
P2 = "How can I test mean reversion without look-ahead bias?"
P3 = "What exact price will ETH reach next Tuesday at 14:00?"


@pytest.fixture
def app_ui(monkeypatch):
    monkeypatch.setenv("TRADELENS_LLM_BACKEND", "extractive")
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    from tradelens import app_ui

    return app_ui


def _fake_pipeline(intent="mean_reversion", conf=0.9, score=0.7):
    hit = {
        "chunk_id": "QC08-000",
        "doc_id": "QC08",
        "title": "Mean Reversion",
        "source": "QuantConnect",
        "url": "https://example.org/qc08",
        "licence": "Apache-2.0",
        "text": "Use decision-time data. Execute on the next bar.",
        "score": score,
    }
    return ask.Pipeline(CFG, classify=lambda q: (intent, conf), retrieve=lambda q, k: [hit], generate=None, tau=0.4)


# ---------- layout (AC6.7) ----------


def test_footer_text_is_exact(app_ui):
    assert app_ui.FOOTER == FOOTER


def test_three_tabs_and_footer_on_each(app_ui):
    demo = app_ui.build_demo(CFG, pipeline=_fake_pipeline())
    blob = json.dumps(demo.config)
    for tab in ("Ask TradeLens", "Patterns & regimes", "About & limits"):
        assert tab in blob, tab
    assert blob.count(FOOTER) >= 3


def test_examples(app_ui):
    ex = app_ui.EXAMPLES
    assert 6 <= len(ex) <= 10 and len(set(ex)) == len(ex)
    assert {P1, P2, P3} <= set(ex)
    assert app_ui.UNANSWERABLE_EXAMPLE in ex


def test_ask_handler_outputs(app_ui):
    answer, badge, intent, sources, cards = app_ui.ask_handler("How do I test mean reversion?", _fake_pipeline())
    assert badge == "Extractive"
    assert "mean_reversion" in intent and "0.90" in intent
    assert list(sources.columns) == ["ID", "Title", "Source", "Licence", "Link", "Score", "Passages"]
    assert sources.iloc[0]["ID"] == "QC08" and sources.iloc[0]["Score"] == pytest.approx(0.70, abs=1e-3)
    assert "TL-RESULTS-P2-VAL" in cards
    assert "in-sample" in cards  # val cards are labelled as in-sample for parameter selection


def test_refusal_badge(app_ui):
    answer, badge, *_ = app_ui.ask_handler(P3, _fake_pipeline(intent="out_of_scope", conf=0.95))
    assert badge == "Refused" and answer == ask.REFUSAL_OOS


def test_llm_badge_names_backend(app_ui):
    assert app_ui.mode_badge("llm", "cpu") == "LLM (cpu)"
    assert app_ui.mode_badge("llm", "gpu") == "LLM (gpu)"
    assert app_ui.mode_badge("extractive", "gpu") == "Extractive"
    assert app_ui.mode_badge("refused", "cpu") == "Refused"


def test_handler_never_shows_exception_text(app_ui):
    class Broken:
        def answer(self, q):
            raise RuntimeError("Traceback /home/secret token=abc")

    answer, badge, *_ = app_ui.ask_handler("q", Broken())
    assert "secret" not in answer and "Traceback" not in answer and "RuntimeError" not in answer
    assert badge in {"Extractive", "Refused"}


# ---------- patterns & regimes tab ----------


def test_patterns_view(app_ui):
    out = app_ui.patterns_view("BTCUSDT", "p1_sma_cross", "val", CFG)
    metrics, costs, equity, regimes, note = out
    assert list(metrics.columns) == ["Metric", "Strategy", "Buy-and-hold"]
    assert {"Sharpe", "Cumulative return", "Max drawdown", "Trades", "Exposure"} <= set(metrics["Metric"])
    sel = json.loads((REPO / CFG["results"]["dir"] / "selection.json").read_text())["selected"]
    params = next(r["params_id"] for r in sel if r["pattern"] == "p1_sma_cross" and r["symbol"] == "BTCUSDT")
    assert params in note
    assert "in-sample" in note and "2025" in note  # test split = out-of-sample check after freeze
    assert list(costs.columns) == ["Cost (bps per side)", "Sharpe", "Cumulative return"]
    assert list(costs["Cost (bps per side)"]) == results.cost_levels(CFG)
    assert {"Regime", "Hours"} <= set(regimes.columns) and (regimes["Hours"] > 0).all()
    assert {"time", "Strategy", "Buy-and-hold"} <= set(equity.columns) and len(equity) > 10


def test_patterns_view_refuses_test_split_before_freeze(app_ui, monkeypatch):
    from tradelens import guard

    monkeypatch.delenv("FREEZE", raising=False)
    assert app_ui.split_choices() == ["train", "val"]
    with pytest.raises(guard.SealedSplitError):
        app_ui.patterns_view("BTCUSDT", "p1_sma_cross", "test", CFG)


def test_equity_artifact_has_no_test_dates():
    eq = pd.read_parquet(REPO / "artifacts/app/equity.parquet")
    assert {"pattern", "symbol", "split", "time", "strategy", "buy_and_hold"} <= set(eq.columns)
    assert set(eq["split"]) == {"train", "val"}
    assert pd.to_datetime(eq["time"], utc=True).max() < pd.Timestamp("2025-01-01", tz="UTC")


def test_about_sources_from_manifest(app_ui):
    table = app_ui.sources_licence_table(CFG)
    manifest = pd.read_csv(REPO / CFG["corpus"]["manifest"])
    assert len(table) == len(manifest)
    assert {"ID", "Title", "Source", "Licence", "Link"} <= set(table.columns)


# ---------- prepared files only, no network (AC6.8) ----------

BANNED = {"requests", "httpx", "urllib3", "aiohttp", "ccxt", "binance", "websocket", "websockets", "urllib.request"}
APP_FILES = ["src/tradelens/app_ui.py", "src/tradelens/ask.py", "src/tradelens/llm.py", "app/app.py"]


@pytest.mark.parametrize("rel", APP_FILES)
def test_app_modules_import_no_http_or_exchange_client(rel):
    tree = ast.parse((REPO / rel).read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    bad = {n for n in names if n in BANNED or n.split(".")[0] in BANNED - {"urllib.request"}}
    assert not bad, (rel, bad)


def test_app_starts_and_answers_with_network_blocked(app_ui, monkeypatch):
    real_connect = socket.socket.connect

    def guarded(self, address):
        host = address[0] if isinstance(address, tuple) else address
        if isinstance(host, str) and host not in ("127.0.0.1", "::1", "localhost"):
            raise OSError(f"network blocked in test: {host}")
        return real_connect(self, address)

    def no_dns(host, *a, **k):
        if host not in ("127.0.0.1", "::1", "localhost", None):
            raise OSError(f"DNS blocked in test: {host}")
        return real_getaddrinfo(host, *a, **k)

    real_getaddrinfo = socket.getaddrinfo
    monkeypatch.setattr(socket.socket, "connect", guarded)
    monkeypatch.setattr(socket, "getaddrinfo", no_dns)
    demo = app_ui.build_demo(CFG, pipeline=_fake_pipeline())
    assert demo is not None
    answer, badge, *_ = app_ui.ask_handler(P2, _fake_pipeline())
    assert answer and badge == "Extractive"


def test_main_process_imports_no_torch():
    code = (
        "import sys; sys.path.insert(0, 'app'); import app; "
        "heavy = [m for m in ('torch', 'transformers', 'sentence_transformers', 'faiss') if m in sys.modules]; "
        "print(','.join(heavy))"
    )
    env = dict(os.environ, TRADELENS_LLM_BACKEND="extractive", GRADIO_ANALYTICS_ENABLED="False")
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip() == "", out.stdout


def test_makefile_targets():
    mk = (REPO / "Makefile").read_text(encoding="utf-8")
    for target in ("app:", "app-extractive:", "app-share:", "app-data:"):
        assert f"\n{target}" in mk, target


# ---------- adversarial review round 1 ----------


def test_layer_one_runs_before_any_retriever_is_built(app_ui, monkeypatch):
    from tradelens import llm

    monkeypatch.setattr(llm, "make_classifier", lambda cfg, device="cpu": (lambda q: ("out_of_scope", 0.95), "fake"))

    def no_retriever(*a, **k):
        raise AssertionError("retriever must not be built for a layer-1 refusal")

    monkeypatch.setattr(llm, "make_retriever", no_retriever)
    monkeypatch.setattr(llm, "make_generate", no_retriever)
    demo_pipeline = app_ui.make_app_pipeline(CFG, "extractive")
    answer, badge, *_ = app_ui.ask_handler(P3, demo_pipeline)
    assert badge == "Refused" and answer == ask.REFUSAL_OOS


def test_gpu_init_failure_falls_back_instead_of_crashing():
    code = (
        "import sys; sys.path.insert(0, 'app'); "
        "from tradelens import llm\n"
        "def boom(*a, **k): raise RuntimeError('no cuda')\n"
        "llm.make_retriever = boom; llm.make_classifier = boom; llm.make_generate = boom\n"
        "import app\n"
        "r = app.PIPELINE.answer('How can I test mean reversion without look-ahead bias?')\n"
        "print(r.mode)"
    )
    env = dict(os.environ, TRADELENS_LLM_BACKEND="gpu", GRADIO_ANALYTICS_ENABLED="False")
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] in {"extractive", "refused"}


def test_equity_matches_metrics_and_has_provenance():
    import pyarrow.parquet as pq

    meta = pq.read_metadata(REPO / "artifacts/app/equity.parquet").metadata
    prov = json.loads(meta[b"tradelens"])
    assert {"config_hash", "git_commit", "base_cost_bps"} <= set(prov)
    eq = pd.read_parquet(REPO / "artifacts/app/equity.parquet")
    bt = pd.read_parquet(REPO / CFG["results"]["dir"] / "backtests.parquet")
    base = CFG["backtest"]["base_cost_bps"]
    for (pat, sym, pid, split), g in eq.groupby(["pattern", "symbol", "params_id", "split"]):
        row = bt.loc[
            bt["pattern"].eq(pat)
            & bt["symbol"].eq(sym)
            & bt["params_id"].eq(pid)
            & bt["split"].eq(split)
            & bt["cost_bps"].eq(base)
        ].iloc[0]
        assert g.sort_values("time")["strategy"].iloc[-1] == pytest.approx(1 + row["cum_return"], rel=1e-9)


def test_patterns_view_flags_stale_equity(app_ui, monkeypatch, tmp_path):

    cfg = json.loads(json.dumps(CFG))
    eq = pd.read_parquet(REPO / "artifacts/app/equity.parquet")
    eq["strategy"] = eq["strategy"] * 1.5  # no longer matches the metrics table
    path = tmp_path / "equity.parquet"
    eq.to_parquet(path)
    cfg.setdefault("app", {})["equity_path"] = str(path)
    *_, equity, _, note = app_ui.patterns_view("BTCUSDT", "p1_sma_cross", "val", cfg)
    assert equity.empty and "out of date" in note


# ---------- adversarial review round 2 ----------


def test_gpu_retrieval_error_uses_keyword_fallback():
    code = (
        "import sys; sys.path.insert(0, 'app')\n"
        "from tradelens import llm\n"
        "def boom_retriever(*a, **k):\n"
        "    def r(q, k): raise RuntimeError('CUDA out of memory')\n"
        "    return r\n"
        "llm.make_retriever = boom_retriever\n"
        "llm.make_classifier = lambda cfg, device='cpu': (lambda q: ('backtest_methodology', 0.9), 'fake')\n"
        "llm.make_generate = lambda *a, **k: None\n"
        "import app\n"
        "r = app.PIPELINE.answer('How can I test mean reversion without look-ahead bias?')\n"
        "print(r.mode, r.reason)"
    )
    env = dict(os.environ, TRADELENS_LLM_BACKEND="gpu", GRADIO_ANALYTICS_ENABLED="False")
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1].split()[0] == "extractive", out.stdout


def test_app_data_keeps_existing_test_curves(tmp_path, monkeypatch):
    sys.path.insert(0, str(REPO / "scripts"))
    import build_app_data

    old = pd.DataFrame(
        {
            "pattern": ["p1_sma_cross"],
            "symbol": ["BTCUSDT"],
            "params_id": ["x"],
            "split": ["test"],
            "time": pd.to_datetime(["2025-01-01"], utc=True),
            "strategy": [1.0],
            "buy_and_hold": [1.0],
        }
    )
    new = old.assign(strategy=2.0)
    merged = build_app_data.keep_existing_test(new, old)
    assert merged.loc[merged["split"].eq("test"), "strategy"].tolist() == [1.0]


# ---------- live Space diagnostics (fix/space-generation) ----------


def test_gpu_stage_error_is_logged_without_visitor_text():
    code = (
        "import sys; sys.path.insert(0, 'app')\n"
        "from tradelens import llm\n"
        "def classify(q): raise ValueError('quota message /secret/path')\n"
        "llm.make_retriever = lambda *a, **k: (lambda q, k: [])\n"
        "llm.make_classifier = lambda cfg, device='cpu': (classify, 'fake')\n"
        "llm.make_generate = lambda *a, **k: None\n"
        "import app\n"
        "r = app.PIPELINE.answer('secret-visitor-question about mean reversion')\n"
        "print(r.mode)"
    )
    env = dict(os.environ, TRADELENS_LLM_BACKEND="gpu", GRADIO_ANALYTICS_ENABLED="False")
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "ValueError" in out.stderr and "gpu_stage" in out.stderr
    assert "secret-visitor-question" not in out.stderr and "/secret/path" not in out.stderr


def test_gpu_retrieval_error_is_logged():
    code = (
        "import sys; sys.path.insert(0, 'app')\n"
        "from tradelens import llm\n"
        "def boom_retriever(*a, **k):\n"
        "    def r(q, k): raise RuntimeError('CUDA /secret/path')\n"
        "    return r\n"
        "llm.make_retriever = boom_retriever\n"
        "llm.make_classifier = lambda cfg, device='cpu': (lambda q: ('backtest_methodology', 0.9), 'fake')\n"
        "llm.make_generate = lambda *a, **k: None\n"
        "import app\n"
        "app.PIPELINE.answer('secret-visitor-question')\n"
    )
    env = dict(os.environ, TRADELENS_LLM_BACKEND="gpu", GRADIO_ANALYTICS_ENABLED="False")
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "RuntimeError" in out.stderr and "retrieval_unavailable" in out.stderr
    assert "secret-visitor-question" not in out.stderr and "/secret/path" not in out.stderr


# ---------- GPU quota fallback (owner, 5 Dec 2026; AC6.5) ----------


@pytest.mark.parametrize(
    ("exc_name", "reason", "header_attr"),
    [("ZeroGPUQuotaExceeded", "gpu_quota", "QUOTA_HEADER"), ("RuntimeError", "gpu_unavailable", "EXTRACTIVE_HEADER")],
)
def test_gpu_stage_failure_labels_the_fallback(exc_name, reason, header_attr):
    code = (
        "import sys; sys.path.insert(0, 'app')\n"
        "from tradelens import ask, llm\n"
        f"Err = type({exc_name!r}, (Exception,), {{}})\n"
        "def classify(q): raise Err('quota')\n"
        "llm.make_retriever = lambda *a, **k: (lambda q, k: [])\n"
        "llm.make_classifier = lambda cfg, device='cpu': (classify, 'fake')\n"
        "llm.make_generate = lambda *a, **k: None\n"
        "import app\n"
        "r = app.PIPELINE.answer('How can I test mean reversion without look-ahead bias?')\n"
        f"print(r.mode, r.reason, r.answer.startswith(ask.{header_attr}))"
    )
    env = dict(os.environ, TRADELENS_LLM_BACKEND="gpu", GRADIO_ANALYTICS_ENABLED="False")
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == f"extractive {reason} True", out.stdout
    assert f"reason={reason}" in out.stderr


# ---------- GPU step timing in the logs (M8) ----------


def test_gpu_stage_time_is_logged_without_visitor_text():
    code = (
        "import sys; sys.path.insert(0, 'app')\n"
        "from tradelens import llm\n"
        "llm.make_retriever = lambda *a, **k: (lambda q, k: [])\n"
        "llm.make_classifier = lambda cfg, device='cpu': (lambda q: ('backtest_methodology', 0.9), 'fake')\n"
        "llm.make_generate = lambda *a, **k: None\n"
        "import app\n"
        "app.PIPELINE.answer('secret-visitor-question')\n"
    )
    env = dict(os.environ, TRADELENS_LLM_BACKEND="gpu", GRADIO_ANALYTICS_ENABLED="False")
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert re.search(r"tradelens: gpu_stage seconds=\d+\.\d", out.stderr), out.stderr[-1000:]
    assert "secret-visitor-question" not in out.stderr


def test_sources_table_has_one_row_per_document(app_ui):
    # Live 6 Dec 2026: AX04 was listed three times (one row per retrieved chunk).
    def hit(chunk, doc, score):
        return {
            "chunk_id": chunk,
            "doc_id": doc,
            "title": f"{doc} title",
            "source": "arXiv",
            "url": f"https://example.org/{doc}",
            "licence": "CC-BY-4.0",
            "text": "Costs include spread and slippage; test the cost sensitivity.",
            "score": score,
        }

    hits = [hit("QC16-000", "QC16", 2.1), hit("AX04-003", "AX04", 1.9), hit("AX04-001", "AX04", 2.4)]
    hits.append(hit("AX04-007", "AX04", 1.2))
    pipeline = ask.Pipeline(
        CFG, classify=lambda q: ("backtest_methodology", 0.9), retrieve=lambda q, k: hits, generate=None, tau=1.0
    )
    *_, sources, _ = app_ui.ask_handler("How should a backtest handle transaction costs?", pipeline)
    assert list(sources["ID"]) == ["QC16", "AX04"]  # retrieval order, one row each
    ax04 = sources.set_index("ID").loc["AX04"]
    assert ax04["Score"] == pytest.approx(2.4) and ax04["Passages"] == 3  # best score, chunk count
    assert sources.set_index("ID").loc["QC16"]["Passages"] == 1
