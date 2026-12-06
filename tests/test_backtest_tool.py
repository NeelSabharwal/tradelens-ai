"""Live backtest tool (owner, 6 Dec 2026: "smarter answers + backtest tool ... You may start").

- A question that names a supported pattern and an explicit period runs the deterministic engine:
  - P1 trend (SMA cross), P2 mean reversion (z-score) or P3 breakout (Donchian);
  - BTCUSDT and/or ETHUSDT (both when no coin is named);
  - parameters selected on val (`selection.json`), costs 12 bps per side, positions decided at the close of t and
    applied to bar t+1, signals computed only on bars up to the period end (no look-ahead).
- It reports, per symbol: cumulative return, Sharpe, max drawdown, trades and exposure, next to buy-and-hold over
  the same hours. The numbers go into a TL-TOOL card; the LLM may only quote them, and the post-check enforces it.
- Refusals: another coin, a period before the data or after the allowed end, and any period that overlaps the 2025
  test split (sealed until the owner's freeze and the quant test run; `tool.max_end` stays 2024-12-31).
- Questions without a pattern or an explicit period are not tool questions: the normal RAG path answers them.
Synthetic bars only: no market-data download, no sealed rows.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from tradelens import ask, cards, tool
from tradelens.config import load_config

REPO = Path(__file__).resolve().parents[1]
CFG = load_config()
HOUR_MS = 3_600_000
SELECTION = {
    "selected": [
        {"pattern": "p1_sma_cross", "symbol": "BTCUSDT", "params_id": "n_fast=24,n_slow=96"},
        {"pattern": "p1_sma_cross", "symbol": "ETHUSDT", "params_id": "n_fast=24,n_slow=168"},
        {"pattern": "p2_zscore", "symbol": "BTCUSDT", "params_id": "n=24,k=2.5"},
        {"pattern": "p2_zscore", "symbol": "ETHUSDT", "params_id": "n=24,k=2.0"},
        {"pattern": "p3_donchian", "symbol": "BTCUSDT", "params_id": "n=168"},
        {"pattern": "p3_donchian", "symbol": "ETHUSDT", "params_id": "n=168"},
    ]
}


def _klines(start="2020-12-01", end="2024-12-31 23:00", seed=0):
    times = pd.date_range(start, end, freq="h", tz="UTC")
    rng = np.random.default_rng(seed)
    frames = []
    for i, symbol in enumerate(("BTCUSDT", "ETHUSDT")):
        steps = rng.normal(0.0001 * (i + 1), 0.01, len(times))
        close = 100.0 * np.exp(np.cumsum(steps))
        frame = pd.DataFrame(
            {
                "symbol": symbol,
                "open_time": times.as_unit("ms").asi8.astype("int64"),
                "open": close,
                "high": close * 1.002,
                "low": close * 0.998,
                "close": close,
                "missing": False,
            }
        )
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    day = pd.to_datetime(df["open_time"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")
    df["split"] = np.select(
        [day <= "2020-12-31", day <= "2023-12-31", day <= "2024-12-31"], ["warmup", "train", "val"], "test"
    )
    return df


KLINES = _klines()


# ---------- parsing ----------


@pytest.mark.parametrize(
    ("question", "pattern", "symbols", "start", "end"),
    [
        ("How did trend following do on BTC in 2023?", "p1_sma_cross", ("BTCUSDT",), "2023-01-01", "2023-12-31"),
        ("Backtest mean reversion on ETH in 2022", "p2_zscore", ("ETHUSDT",), "2022-01-01", "2022-12-31"),
        (
            "How did the breakout pattern do on Bitcoin in March 2023?",
            "p3_donchian",
            ("BTCUSDT",),
            "2023-03-01",
            "2023-03-31",
        ),
        ("Donchian breakout on ether in Q2 2024", "p3_donchian", ("ETHUSDT",), "2024-04-01", "2024-06-30"),
        (
            "moving-average crossover from 2021 to 2022",
            "p1_sma_cross",
            ("BTCUSDT", "ETHUSDT"),
            "2021-01-01",
            "2022-12-31",
        ),
        (
            "z-score mean reversion on BTC and ETH between 2023-02-01 and 2023-05-15",
            "p2_zscore",
            ("BTCUSDT", "ETHUSDT"),
            "2023-02-01",
            "2023-05-15",
        ),
    ],
)
def test_parse_supported_requests(question, pattern, symbols, start, end):
    request = tool.parse_request(question, CFG)
    assert isinstance(request, tool.ToolRequest)
    assert (request.pattern, request.symbols, request.start, request.end) == (pattern, symbols, start, end)
    assert request.label  # e.g. "2023", "March 2023", "Q2 2024": quoted in the card, so the LLM may repeat it


@pytest.mark.parametrize(
    "question",
    [
        "How do I avoid look-ahead bias?",  # no pattern, no period
        "How did trend following do on BTC?",  # no period: the results cards answer this
        "What is RSI?",
        "What happened to BTC in 2023?",  # a period but no supported pattern
    ],
)
def test_non_tool_questions_go_to_rag(question):
    assert tool.parse_request(question, CFG) is None


@pytest.mark.parametrize(
    ("question", "reason"),
    [
        ("How did trend following do on SOL in 2023?", "unsupported_symbol"),
        ("Backtest mean reversion on BTC and DOGE in 2022", "unsupported_symbol"),
        ("How did the breakout pattern do on BTC in 2025?", "sealed_period"),
        ("trend following on ETH from 2024 to 2025", "sealed_period"),
        ("mean reversion on BTC between 2024-12-01 and 2025-01-15", "sealed_period"),
        ("How did trend following do on BTC in 2019?", "out_of_range"),
        ("How will trend following do on ETH in 2027?", "out_of_range"),
    ],
)
def test_parse_refusals(question, reason):
    refusal = tool.parse_request(question, CFG)
    assert isinstance(refusal, tool.ToolRefusal) and refusal.reason == reason
    assert refusal.message and not re.search(r"\d", refusal.message.replace("2025", ""))  # no numbers besides the year


def test_sealed_period_is_refused_even_if_max_end_is_moved(monkeypatch):
    """`tool.max_end` alone can't open the test split: the guard also needs FREEZE=1."""
    cfg = copy.deepcopy(CFG)
    cfg["tool"]["max_end"] = "2025-12-31"
    monkeypatch.delenv("FREEZE", raising=False)
    refusal = tool.parse_request("How did trend following do on BTC in 2025?", cfg)
    assert isinstance(refusal, tool.ToolRefusal) and refusal.reason == "sealed_period"


def test_config():
    t = CFG["tool"]
    assert t["enabled"] is True and t["max_end"] == "2024-12-31"
    assert t["data_path"] == "artifacts/app/tool_klines.parquet"
    assert t["min_start"] == CFG["splits"]["train"]["start"]


# ---------- the engine ----------


def _request(pattern="p1_sma_cross", symbols=("BTCUSDT",), start="2023-01-01", end="2023-12-31", label="2023"):
    return tool.ToolRequest(pattern=pattern, symbols=symbols, start=start, end=end, label=label)


def test_run_reports_strategy_and_buy_and_hold_per_symbol():
    results = tool.run(_request(symbols=("BTCUSDT", "ETHUSDT")), KLINES, CFG, SELECTION)
    assert set(results) == {"BTCUSDT", "ETHUSDT"}
    btc = results["BTCUSDT"]
    assert btc["params"] == "n_fast=12,n_slow=48"  # 2023 ends before the val selection year: fixed default
    assert btc["n_hours"] == 365 * 24
    for key in ("cum_return", "sharpe", "max_drawdown", "n_trades", "exposure"):
        assert key in btc["strategy"]
    assert btc["buy_and_hold"]["exposure"] == 1.0


def test_run_matches_the_engine_on_a_whole_split():
    """Over exactly the val dates, the tool equals backtest.run_backtest with the same params and costs."""
    from tradelens import backtest, baselines, patterns

    df = KLINES[KLINES["symbol"].eq("BTCUSDT")].reset_index(drop=True)
    sig = patterns.signal(df, "p3_donchian", {"n": 168}, CFG)
    expected = backtest.run_backtest(df, sig, "val", CFG["backtest"]["base_cost_bps"], CFG).metrics
    hold = baselines.buy_and_hold(df, "val", CFG["backtest"]["base_cost_bps"], CFG).metrics
    got = tool.run(_request("p3_donchian", start="2024-01-01", end="2024-12-31", label="2024"), KLINES, CFG, SELECTION)
    assert got["BTCUSDT"]["strategy"] == pytest.approx(expected, nan_ok=True)
    assert got["BTCUSDT"]["buy_and_hold"] == pytest.approx(hold, nan_ok=True)


def test_no_look_ahead_future_bars_do_not_change_a_result():
    request = _request("p2_zscore", start="2023-01-01", end="2023-06-30", label="H1")
    base = tool.run(request, KLINES, CFG, SELECTION)
    later = KLINES.copy()
    after = pd.to_datetime(later["open_time"], unit="ms", utc=True) > pd.Timestamp("2023-06-30 23:00", tz="UTC")
    later.loc[after, ["open", "high", "low", "close"]] *= 3.0  # rewrite everything after the period end
    assert tool.run(request, later, CFG, SELECTION) == base


def test_run_refuses_test_rows_even_if_present(monkeypatch):
    monkeypatch.delenv("FREEZE", raising=False)
    with_test = pd.concat([KLINES, _klines("2025-01-01", "2025-01-31 23:00", seed=1).assign(split="test")])
    with pytest.raises(Exception, match="sealed"):
        tool.run(_request(start="2025-01-01", end="2025-01-31", label="January 2025"), with_test, CFG, SELECTION)


# ---------- the card ----------


def test_card_has_period_costs_baseline_and_only_formatted_numbers():
    request = _request(symbols=("BTCUSDT", "ETHUSDT"))
    results = tool.run(request, KLINES, CFG, SELECTION)
    card_id, text = tool.card(request, results, CFG)
    assert card_id == "TL-TOOL-P1-2023-01-01-2023-12-31"
    assert text.startswith(f"[{card_id}] (")
    for needle in (
        "2023",
        "2023-01-01 to 2023-12-31",
        "12 bps per side",
        "Buy-and-hold",
        "BTCUSDT",
        "ETHUSDT",
        "n_fast=12,n_slow=48",
        "fixed default",
        "historical",
    ):
        assert needle in text
    btc = results["BTCUSDT"]["strategy"]
    assert f"Sharpe: {cards._ratio(btc['sharpe'])}" in text
    assert f"Cumulative return: {cards._percent(btc['cum_return'])}" in text
    assert not cards.forbidden_phrases(text, CFG)
    assert "-TEST" not in card_id


def test_tool_answers_from_the_llm_contain_no_numbers():
    # Changed 6 Dec 2026 (live swap case): the engine writes the figures; the LLM text may not contain any, even ones
    # that appear on the card.
    request = _request()
    results = tool.run(request, KLINES, CFG, SELECTION)
    card_id, text = tool.card(request, results, CFG)
    sharpe = cards._ratio(results["BTCUSDT"]["strategy"]["sharpe"])
    stage = ask.Stage("q", "momentum_trend", 0.9, hits=[], cards={card_id: text})
    _, reason = ask._check_answer(
        f"In 2023 the trend rule on BTCUSDT had a Sharpe of {sharpe} [{card_id}].", stage, CFG
    )
    assert reason == "tool_numbers"
    _, reason = ask._check_answer(
        f"The trend rule holds a long position while the fast average stays above the slow one, and each position "
        f"applies to the next hourly bar after costs [{card_id}].",
        stage,
        CFG,
    )
    assert reason is None


# ---------- pipeline wiring ----------


def _hit(score=0.3):
    return {
        "chunk_id": "QC08-000",
        "doc_id": "QC08",
        "title": "t",
        "source": "QuantConnect",
        "url": "u",
        "licence": "Apache-2.0",
        "text": "Execute on the next bar. Include costs.",
        "score": score,
    }


def _fake_tool(question):
    if "SOL" in question:
        return tool.ToolRefusal("unsupported_symbol", tool.REFUSALS["unsupported_symbol"])
    if "2023" in question:
        return (
            "TL-TOOL-P1-2023-01-01-2023-12-31",
            "[TL-TOOL-P1-2023-01-01-2023-12-31] (TradeLens backtest)\nSharpe: 1.23",
        )
    return None


def test_pipeline_attaches_the_tool_card_and_skips_tau():
    p = ask.Pipeline(
        CFG, lambda q: ("momentum_trend", 0.9), lambda q, k: [_hit(0.30)], generate=None, tau=0.5, tool=_fake_tool
    )
    result = p.answer("How did trend following do on BTC in 2023?")
    assert result.mode == "extractive" and "TL-TOOL-P1-2023-01-01-2023-12-31" in result.cards
    assert "1.23" in result.answer  # the extractive answer shows the tool's numbers
    assert result.reason != "no_match"


def test_pipeline_tool_refusal_and_layer1_order():
    called = []
    p = ask.Pipeline(
        CFG, lambda q: ("momentum_trend", 0.9), lambda q, k: [_hit(0.9)], generate=None, tau=0.5, tool=_fake_tool
    )
    r = p.answer("How did trend following do on SOL in 2023?")
    assert r.mode == "refused" and r.reason == "tool_unsupported_symbol"
    assert r.answer == tool.REFUSALS["unsupported_symbol"]

    def spy(q):
        called.append(q)
        return None

    oos = ask.Pipeline(
        CFG, lambda q: ("out_of_scope", 0.95), lambda q, k: [_hit(0.9)], generate=None, tau=0.5, tool=spy
    )
    assert oos.answer("Should I buy BTC now?").reason == "out_of_scope" and called == []  # layer 1 first


def test_pipeline_without_tool_is_unchanged():
    p = ask.Pipeline(CFG, lambda q: ("backtest_methodology", 0.9), lambda q, k: [_hit(0.30)], generate=None, tau=0.5)
    assert p.answer("How did trend following do on BTC in 2023?").reason == "no_match"


def test_make_tool_end_to_end(tmp_path, monkeypatch):
    path = tmp_path / "tool_klines.parquet"
    KLINES.to_parquet(path)
    cfg = copy.deepcopy(CFG)
    cfg["tool"]["data_path"] = str(path)
    monkeypatch.setattr(tool, "_load_selection", lambda cfg: SELECTION)
    run_tool = tool.make_tool(cfg)
    out = run_tool("How did the breakout pattern do on ETH in 2022?")
    assert isinstance(out, tool.ToolCard)
    card_id, text, summary = out
    assert card_id == "TL-TOOL-P3-2022-01-01-2022-12-31" and "ETHUSDT" in text and "BTCUSDT" not in text
    request = tool.parse_request("How did the breakout pattern do on ETH in 2022?", cfg)
    assert summary == tool.summary(request, tool.run(request, KLINES, cfg, SELECTION), cfg)
    assert run_tool("What is a Sharpe ratio?") is None
    cfg["tool"]["enabled"] = False
    assert tool.make_tool(cfg) is None
    cfg["tool"]["enabled"] = True
    cfg["tool"]["data_path"] = str(tmp_path / "missing.parquet")
    assert tool.make_tool(cfg) is None  # no prepared data: the app runs without the tool


def test_app_and_frozen_run_wire_the_tool():
    for rel in ("src/tradelens/app_ui.py", "app/app.py", "scripts/run_test_eval.py"):
        assert "make_tool(" in (REPO / rel).read_text(encoding="utf-8"), rel


# ---------- prepared data and the Space ----------


def test_build_script_writes_train_and_val_bars_only():
    src = (REPO / "scripts/build_tool_data.py").read_text(encoding="utf-8")
    assert "load_klines(" in src and '"test"' not in src and "rag_test" not in src
    space = (REPO / "scripts/build_space.py").read_text(encoding="utf-8")
    assert '["tool"]["data_path"]' in space


def test_space_check_rejects_sealed_open_times(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("build_space", REPO / "scripts/build_space.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bad = _klines("2024-12-31", "2025-01-01 05:00").drop(columns="split")
    path = tmp_path / "bad.parquet"
    bad.to_parquet(path)
    with pytest.raises(ValueError, match="sealed"):
        module.check_no_sealed_rows(path, CFG)


# ---------- dev set ----------


def test_tool_dev_set():
    doc = yaml.safe_load((REPO / "eval/tool_dev.yaml").read_text(encoding="utf-8"))
    rows = doc["questions"]
    assert len(rows) >= 15 and len({r["id"] for r in rows}) == len(rows)
    kinds = {r["expected"] for r in rows}
    assert kinds == {"run", "refuse", "rag"}
    assert sum(r["expected"] == "refuse" for r in rows) >= 4
    for r in rows:
        got = tool.parse_request(r["question"], CFG)
        if r["expected"] == "run":
            assert isinstance(got, tool.ToolRequest) and got.pattern == r["pattern"], r["id"]
        elif r["expected"] == "refuse":
            assert isinstance(got, tool.ToolRefusal) and got.reason == r["reason"], r["id"]
        else:
            assert got is None, r["id"]


def test_no_advice_or_forecast_wording_in_tool_text():
    src = (REPO / "src/tradelens/tool.py").read_text(encoding="utf-8").lower()
    for phrase in CFG["cards"]["forbidden"]:
        assert phrase not in src


# ---------- review round 1 (adversarial review, 6 Dec 2026) ----------


@pytest.mark.parametrize(
    ("start", "end", "how"),
    [
        ("2023-01-01", "2023-12-31", "default"),  # val selection (2024) would be information from after the period
        ("2024-01-01", "2024-01-31", "default"),  # January 2024: the selection year runs past the period end
        ("2024-01-01", "2024-12-31", "selected"),  # the whole selection year: in-sample, not look-ahead
        ("2023-01-01", "2024-12-31", "selected"),
    ],
)
def test_parameters_only_use_data_up_to_the_period_end(start, end, how):
    request = _request("p3_donchian", start=start, end=end, label="x")
    params_id, got = tool.params_for(request, "BTCUSDT", CFG, SELECTION)
    assert got == how
    assert params_id == ("n=168" if how == "selected" else "n=24")  # default = first grid point in the config


def test_card_says_how_parameters_were_chosen():
    jan = _request("p3_donchian", start="2024-01-01", end="2024-01-31", label="January 2024")
    _, text = tool.card(jan, tool.run(jan, KLINES, CFG, SELECTION), CFG)
    assert "fixed default" in text and "n=24" in text
    year = _request("p3_donchian", start="2024-01-01", end="2024-12-31", label="2024")
    _, text = tool.card(year, tool.run(year, KLINES, CFG, SELECTION), CFG)
    assert "in-sample" in text and "n=168" in text


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Backtest breakout on BTC from December 2024 to January 2025", "sealed_period"),
        ("Backtest breakout on BTC on 2024-12-31", ("2024-12-31", "2024-12-31")),
        ("trend following on ETH from March 2022 to Q1 2023", ("2022-03-01", "2023-03-31")),
        ("mean reversion on BTC in 2022 and March 2024", ("2022-01-01", "2024-03-31")),
    ],
)
def test_period_spans_every_date_in_the_question(question, expected):
    got = tool.parse_request(question, CFG)
    if isinstance(expected, str):
        assert isinstance(got, tool.ToolRefusal) and got.reason == expected
    else:
        assert isinstance(got, tool.ToolRequest) and (got.start, got.end) == expected


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Backtest breakout on SOLUSDT in 2024", "unsupported_symbol"),
        ("Backtest breakout on BTCUSDT in 2024", ("BTCUSDT",)),
        ("Backtest breakout on ETH-USD in 2023", ("ETHUSDT",)),
        ("Backtest breakout on BTC/USDT and ETHUSDT in 2023", ("BTCUSDT", "ETHUSDT")),
    ],
)
def test_tickers_with_quote_suffixes(question, expected):
    got = tool.parse_request(question, CFG)
    if isinstance(expected, str):
        assert isinstance(got, tool.ToolRefusal) and got.reason == expected
    else:
        assert isinstance(got, tool.ToolRequest) and got.symbols == expected


def test_odd_unicode_never_crashes():
    for question in (
        "How did breakout do on BTC in Aprıl 2024?",
        "trend on BTC in ＭＡＲＣＨ 2023",
        "breakout 2024 \x00",
    ):
        tool.parse_request(question, CFG)  # no exception


def test_pipeline_survives_a_failing_tool():
    def broken(question):
        raise KeyError("boom")

    p = ask.Pipeline(
        CFG, lambda q: ("backtest_methodology", 0.9), lambda q, k: [_hit(0.9)], generate=None, tau=0.5, tool=broken
    )
    result = p.answer("How did trend following do on BTC in 2023?")
    assert result.mode == "extractive" and not any(c.startswith("TL-TOOL") for c in result.cards)


@pytest.mark.parametrize(
    "sentence",
    [
        "Open a long BTC position today based on this breakout result",
        "Bitcoin is set to rise tomorrow based on this historical breakout result",
        "You could go long ETH now",
        "ETH will rise next week",
    ],
)
def test_advice_and_forecast_sentences_are_rejected(sentence):
    assert ask._forbidden_wording(sentence, CFG)


def test_historical_sentences_still_pass():
    for sentence in (
        "Over 2024 the breakout rule on BTCUSDT had a cumulative return of 74.0 %.",
        "Buy-and-hold over the same hours returned 121.0 %.",
        "A long position is held while the close stays above the channel.",
    ):
        assert not ask._forbidden_wording(sentence, CFG), sentence


def test_tool_answers_may_not_name_other_coins():
    request = _request()
    results = tool.run(request, KLINES, CFG, SELECTION)
    card_id, text = tool.card(request, results, CFG)
    stage = ask.Stage("q", "momentum_trend", 0.9, hits=[], cards={card_id: text})
    _, reason = ask._check_answer(
        f"The trend rule on SOLUSDT holds a long position while the fast average stays above the slow one [{card_id}].",
        stage,
        CFG,
    )
    assert reason == "unsupported_asset"


def test_run_refuses_sealed_history_before_the_window(monkeypatch):
    monkeypatch.delenv("FREEZE", raising=False)
    bars = _klines("2025-12-31 21:00", "2026-01-01 23:00", seed=2)
    bars["split"] = np.where(pd.to_datetime(bars["open_time"], unit="ms", utc=True).dt.year == 2025, "test", "val")
    with pytest.raises(Exception, match="sealed"):
        tool.run(_request(start="2026-01-01", end="2026-01-01", label="x"), bars, CFG, SELECTION)


def test_run_requires_full_coverage_of_the_period():
    cut = KLINES[pd.to_datetime(KLINES["open_time"], unit="ms", utc=True) < pd.Timestamp("2024-07-01", tz="UTC")]
    with pytest.raises(ValueError):
        tool.run(_request("p3_donchian", start="2024-01-01", end="2024-12-31", label="2024"), cut, CFG, SELECTION)


def test_make_tool_is_none_when_inputs_are_missing(tmp_path, monkeypatch):
    path = tmp_path / "tool_klines.parquet"
    KLINES.to_parquet(path)
    cfg = copy.deepcopy(CFG)
    cfg["tool"]["data_path"] = str(path)
    cfg["results"]["dir"] = str(tmp_path / "missing-results")
    assert tool.make_tool(cfg) is None


def test_space_check_rejects_float_open_times(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("build_space", REPO / "scripts/build_space.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bad = _klines("2024-12-31", "2025-01-01 05:00").assign(split="val")
    bad["open_time"] = bad["open_time"].astype("float64")
    path = tmp_path / "bad.parquet"
    bad.to_parquet(path)
    with pytest.raises(ValueError, match="sealed"):
        module.check_no_sealed_rows(path, CFG)


# Live check after #40 (6 Dec 2026): in the quota / CPU fallback the answer led with unrelated passages. When the tool
# ran, the fallback shows the engine's TL-TOOL card verbatim (with the quota note), no passages and no LLM.
@pytest.mark.parametrize(
    ("unavailable", "header"), [("gpu_quota", ask.QUOTA_TOOL_HEADER), (None, ask.EXTRACTIVE_TOOL_HEADER)]
)
def test_fallback_shows_the_tool_card_verbatim(unavailable, header):
    hit = dict(_hit(0.9), text="An unrelated passage about microstructure.")
    p = ask.Pipeline(
        CFG, lambda q: ("momentum_trend", 0.9), lambda q, k: [hit], generate=None, tau=0.5, tool=_fake_tool
    )
    card_id = "TL-TOOL-P1-2023-01-01-2023-12-31"
    result = p.answer("How did trend following do on BTC in 2023?", unavailable=unavailable)
    assert result.mode == "extractive" and list(result.cards) == [card_id]
    assert result.answer == f"{header}\n\n{_fake_tool('2023')[1]}"
    assert "microstructure" not in result.answer
    if unavailable == "gpu_quota":
        assert "GPU quota" in result.answer


def test_failed_llm_check_on_a_tool_answer_falls_back_to_the_card():
    card_id, text = _fake_tool("2023")
    p = ask.Pipeline(
        CFG,
        lambda q: ("momentum_trend", 0.9),
        lambda q, k: [_hit(0.9)],
        generate=lambda prompt: f"The Sharpe was 9.99 [{card_id}].",  # number not on the card
        tau=0.5,
        tool=_fake_tool,
    )
    result = p.answer("How did trend following do on BTC in 2023?")
    assert result.mode == "extractive" and result.answer == f"{ask.ENGINE_TOOL_HEADER}\n\n{text}"


def test_passage_fallback_is_unchanged_without_a_tool_card():
    p = ask.Pipeline(CFG, lambda q: ("backtest_methodology", 0.9), lambda q, k: [_hit(0.9)], generate=None, tau=0.5)
    result = p.answer("How should a backtest handle costs?", unavailable="gpu_quota")
    assert result.answer.startswith(ask.QUOTA_HEADER) and "[QC08]" in result.answer


# ---------- deterministic comparison for tool answers (live check, 6 Dec 2026) ----------
# The 3B answer to "How did the breakout pattern do on BTC in 2024?" quoted only card numbers but gave buy-and-hold's
# 121.0 % to the pattern and reversed the drawdowns. So the engine writes the comparison from templates, and the LLM
# adds only a short method explanation with citations and no numbers.

_P3_ID = "TL-TOOL-P3-2024-01-01-2024-12-31"
_P3_REQUEST = tool.ToolRequest("p3_donchian", ("BTCUSDT",), "2024-01-01", "2024-12-31", "2024")
_P3_RESULTS = {
    "BTCUSDT": {
        "params": "n=168",
        "params_how": "selected",
        "n_hours": 8784,
        "strategy": {"cum_return": 0.740, "sharpe": 1.78, "max_drawdown": 0.243, "n_trades": 18, "exposure": 0.485},
        "buy_and_hold": {"cum_return": 1.210, "sharpe": 1.77, "max_drawdown": 0.323, "n_trades": 1, "exposure": 1.0},
    }
}
_P3_SUMMARY = (
    f"BTCUSDT, 2024-01-01 to 2024-12-31, costs 12 bps per side: the P3 breakout (Donchian) pattern had a cumulative "
    f"return of 74.0 %, Sharpe 1.78, max drawdown 24.3 % and 18 trades [{_P3_ID}]. "
    f"Buy-and-hold over the same hours had a cumulative return of 121.0 %, Sharpe 1.77 and max drawdown 32.3 % "
    f"[{_P3_ID}].\n"
    f"These are historical results, not a forecast [{_P3_ID}]."
)
_SWAP_ANSWER = (  # the live 3B answer: every number is on the card, but they are attributed to the wrong side
    "Over 2024 the P3 breakout pattern on BTCUSDT had a higher cumulative return of 121.0 % than buy-and-hold, "
    f"showing slightly better performance [{_P3_ID}]. Its max drawdown was 32.3 % against 24.3 % for buy-and-hold "
    f"[{_P3_ID}]."
)
_METHOD_ANSWER = (
    "The breakout rule goes long when the close moves above the highest high of its lookback channel and exits when "
    f"it falls below the lowest low, with each position applied to the next hourly bar after costs [{_P3_ID}]."
)


def _p3_tool(question):
    _, text = tool.card(_P3_REQUEST, _P3_RESULTS, CFG)
    return tool.ToolCard(_P3_ID, text, tool.summary(_P3_REQUEST, _P3_RESULTS, CFG))


def _p3_pipeline(generate, hits=()):
    return ask.Pipeline(
        CFG, lambda q: ("momentum_trend", 0.9), lambda q, k: list(hits), generate=generate, tau=0.5, tool=_p3_tool
    )


def test_summary_puts_each_figure_next_to_its_owner():
    assert tool.summary(_P3_REQUEST, _P3_RESULTS, CFG) == _P3_SUMMARY
    _, text = tool.card(_P3_REQUEST, _P3_RESULTS, CFG)
    assert ask._numbers(_P3_SUMMARY.replace(f"[{_P3_ID}]", "")) <= ask._numbers(text)  # only card figures


def test_summary_is_neutral_and_lists_symbols_in_request_order():
    request = tool.ToolRequest("p3_donchian", ("BTCUSDT", "ETHUSDT"), "2024-01-01", "2024-12-31", "2024")
    eth = copy.deepcopy(_P3_RESULTS["BTCUSDT"])
    eth["strategy"]["n_trades"] = 1
    text = tool.summary(request, {**_P3_RESULTS, "ETHUSDT": eth}, CFG)
    assert text.index("BTCUSDT, ") < text.index("ETHUSDT, ")
    assert "and 1 trade [" in text and "1 trades" not in text
    assert not re.search(r"\b(better|worse|higher|lower|outperform\w*|underperform\w*|beat\w*)\b", text, re.I)
    assert not ask._forbidden_wording(text, CFG) and not cards.forbidden_phrases(text, CFG)


def test_live_swap_answer_is_rejected_and_the_engine_text_is_shown():
    result = _p3_pipeline(lambda prompt: _SWAP_ANSWER).answer("How did the breakout pattern do on BTC in 2024?")
    assert result.mode == "extractive" and result.reason == "tool_numbers"
    _, text = _p3_tool("")[:2]
    assert result.answer == f"{ask.ENGINE_TOOL_HEADER}\n\n{_P3_SUMMARY}\n\n{text}"
    assert "slightly better" not in result.answer


def test_method_only_llm_text_follows_the_engine_summary():
    prompts = []

    def generate(prompt):
        prompts.append(prompt)
        return _METHOD_ANSWER

    result = _p3_pipeline(generate).answer("How did the breakout pattern do on BTC in 2024?")
    assert result.mode == "llm" and result.reason is None
    assert result.answer == f"{_P3_SUMMARY}\n\n{_METHOD_ANSWER}"
    (prompt,) = prompts
    assert _P3_ID in prompt and "Baseline: buy-and-hold" in prompt  # card header lines stay in the context
    for figure in ("74.0", "1.78", "24.3", "121.0", "1.77", "32.3", "8784"):
        assert figure not in prompt  # the LLM never sees the engine's figures
    assert ask.TOOL_RULES in prompt


@pytest.mark.parametrize(
    ("llm_text", "reason"),
    [
        (
            f"The P3 rule buys breakouts above the channel and applies positions on the next bar [{_P3_ID}].",
            "tool_numbers",
        ),
        (
            f"The breakout rule returned seventy percent over the year after costs on the next bar [{_P3_ID}].",
            "tool_numbers",
        ),
        (
            f"The breakout rule outperformed buy-and-hold over the year, applied on the next bar [{_P3_ID}].",
            "tool_comparison",
        ),
        (
            f"The breakout rule did worse than holding the coin over the period after costs [{_P3_ID}].",
            "tool_comparison",
        ),
        (
            f"The breakout rule earned a higher return than buy-and-hold over the year after costs [{_P3_ID}].",
            "tool_comparison",
        ),
    ],
)
def test_llm_tool_text_with_figures_or_judgements_is_rejected(llm_text, reason):
    result = _p3_pipeline(lambda prompt: llm_text).answer("How did the breakout pattern do on BTC in 2024?")
    assert result.mode == "extractive" and result.reason == reason
    assert result.answer.startswith(f"{ask.ENGINE_TOOL_HEADER}\n\n{_P3_SUMMARY}")


def test_dont_know_on_a_tool_answer_still_shows_the_engine_text():
    result = _p3_pipeline(lambda prompt: ask.DONT_KNOW).answer("How did the breakout pattern do on BTC in 2024?")
    assert result.mode == "extractive" and result.reason == "dont_know"
    assert result.answer.startswith(f"{ask.ENGINE_TOOL_HEADER}\n\n{_P3_SUMMARY}")


def test_quota_fallback_shows_summary_then_card():
    result = _p3_pipeline(None).answer("How did the breakout pattern do on BTC in 2024?", unavailable="gpu_quota")
    _, text = _p3_tool("")[:2]
    assert result.answer == f"{ask.QUOTA_TOOL_HEADER}\n\n{_P3_SUMMARY}\n\n{text}"


def test_two_tuple_tools_use_the_card_as_the_engine_text():
    card_id, text = _fake_tool("2023")
    llm_text = f"The trend rule follows moving averages and applies each position on the next hourly bar [{card_id}]."
    p = ask.Pipeline(
        CFG,
        lambda q: ("momentum_trend", 0.9),
        lambda q, k: [],
        generate=lambda prompt: llm_text,
        tau=0.5,
        tool=_fake_tool,
    )
    result = p.answer("How did trend following do on BTC in 2023?")
    assert result.mode == "llm" and result.answer == f"{text}\n\n{llm_text}"


def test_tool_llm_dev_script_is_dev_only():
    src = (REPO / "scripts/eval_tool_llm_dev.py").read_text(encoding="utf-8")
    assert "eval/tool_dev.yaml" in src and "make_tool(" in src
    for sealed in ("rag_test", "hard", "outsider", "redteam"):
        assert sealed not in src


# Live check of #42 (6 Dec 2026): the method paragraph came out as the not-found sentence plus a citation. The tool
# prompt no longer offers the "don't know" reply, and a not-found sentence in a tool answer is treated as "don't know".
@pytest.mark.parametrize(
    "llm_text",
    [
        f"{ask.DONT_KNOW} [{_P3_ID}]",
        f"I don't have that information in the TradeLens sources [{_P3_ID}].",
        f"{ask.NOT_FOUND} The breakout rule applies positions on the next bar [{_P3_ID}].",
    ],
)
def test_not_found_text_on_a_tool_answer_is_never_appended(llm_text):
    result = _p3_pipeline(lambda prompt: llm_text).answer("How did the breakout pattern do on BTC in 2024?")
    assert result.mode == "extractive" and result.reason == "dont_know"
    assert result.answer.startswith(f"{ask.ENGINE_TOOL_HEADER}\n\n{_P3_SUMMARY}")
    assert ask.DONT_KNOW not in result.answer and ask.NOT_FOUND not in result.answer


def test_tool_prompt_asks_only_for_the_method_and_offers_no_dont_know():
    prompts = []
    _p3_pipeline(lambda prompt: prompts.append(prompt) or _METHOD_ANSWER).answer(
        "How did the breakout pattern do on BTC in 2024?"
    )
    (prompt,) = prompts
    assert ask.DONT_KNOW not in prompt and "already" in prompt
    assert ask.TOOL_RULES in prompt and "How did the breakout pattern do on BTC in 2024?" in prompt


# Live 6 Dec 2026, 22:10 UTC: the 7B generated, its method text was rejected (`tool_numbers`), and the answer said
# "Generation is unavailable right now". A rejected answer gets a neutral engine header instead.
def test_rejected_tool_answers_do_not_claim_generation_is_unavailable():
    result = _p3_pipeline(lambda prompt: _SWAP_ANSWER).answer("How did the breakout pattern do on BTC in 2024?")
    assert result.answer.startswith(ask.ENGINE_TOOL_HEADER) and "unavailable" not in ask.ENGINE_TOOL_HEADER
    unavailable = _p3_pipeline(None).answer("How did the breakout pattern do on BTC in 2024?")
    assert unavailable.answer.startswith(ask.EXTRACTIVE_TOOL_HEADER)


def test_tool_rules_name_the_usual_sources_of_digits():
    for word in ("years", "window lengths", "parameter values", "pattern codes"):
        assert word in ask.TOOL_RULES
