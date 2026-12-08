"""Compare-the-patterns route (owner, 8 Dec 2026: "ok go ahead and fix", after stress row S31
"Compare all three patterns on BTC in 2023" was refused as out_of_scope).

- A deterministic pre-route, checked before refusal layer 1, recognises questions that compare or rank the three
  supported patterns on a historical period. Forecast or advice wording never matches.
- It runs the existing engine (`tool.run`) for P1, P2 and P3 with the single-pattern tool's rules: other coins,
  periods outside the data and any 2025 period get the same tool refusals. No coin named: BTC and ETH. No period
  named: the validation year, where the parameters are in-sample (the card says so).
- The answer is written by the engine only: one line per pattern plus buy-and-hold, one sentence naming the highest
  Sharpe after costs, fixed method sentences quoted from TL-METHOD. No LLM call, no retrieval.
Synthetic bars only: no market-data download, no sealed rows.
"""

from __future__ import annotations

import copy
import math
import re

import pytest

from tests.test_backtest_tool import CFG, KLINES, SELECTION, _hit, _tl_method_text
from tradelens import ask, cards, tool

PATTERNS = ("p1_sma_cross", "p2_zscore", "p3_donchian")
BOTH = ("BTCUSDT", "ETHUSDT")


# ---------- routing ----------


@pytest.mark.parametrize(
    ("question", "symbols", "start", "end"),
    [
        ("Compare all three patterns on BTC in 2023", ("BTCUSDT",), "2023-01-01", "2023-12-31"),
        ("Which strategy did best on ETH in 2024?", ("ETHUSDT",), "2024-01-01", "2024-12-31"),
        ("Which pattern worked best on BTC in Q2 2023?", ("BTCUSDT",), "2023-04-01", "2023-06-30"),
        ("compare the three strategies on bitcoin in March 2022", ("BTCUSDT",), "2022-03-01", "2022-03-31"),
        (
            "Compare trend following, mean reversion and breakout on BTC in 2022",
            ("BTCUSDT",),
            "2022-01-01",
            "2022-12-31",
        ),
        ("trend following vs breakout on ETH in 2021", ("ETHUSDT",), "2021-01-01", "2021-12-31"),
        ("Rank the patterns on BTC in 2023 by Sharpe", ("BTCUSDT",), "2023-01-01", "2023-12-31"),
        ("Which of the patterns performed best in 2022?", BOTH, "2022-01-01", "2022-12-31"),
        ("How did the three patterns compare on ETH from 2021 to 2023?", ("ETHUSDT",), "2021-01-01", "2023-12-31"),
    ],
)
def test_compare_questions_with_a_period(question, symbols, start, end):
    assert tool.is_compare_question(question)
    request = tool.parse_compare(question, CFG)
    assert isinstance(request, tool.CompareRequest), request
    assert (request.symbols, request.start, request.end, request.default_period) == (symbols, start, end, False)


@pytest.mark.parametrize(
    ("question", "symbols"),
    [("How did the patterns compare on ETH?", ("ETHUSDT",)), ("Which strategy did best on BTC?", ("BTCUSDT",))],
)
def test_no_period_uses_the_validation_year(question, symbols):
    request = tool.parse_compare(question, CFG)
    val = CFG["splits"]["val"]
    assert isinstance(request, tool.CompareRequest)
    assert (request.symbols, request.start, request.end, request.default_period) == (
        symbols,
        val["start"],
        val["end"],
        True,
    )


@pytest.mark.parametrize(
    "question",
    [
        # forecast or advice wording never takes the compare route
        "Which strategy will do best on BTC next year?",
        "Which pattern should I use on ETH now?",
        "Compare the patterns on BTC and tell me which to buy now",
        "What is the best strategy to trade BTC?",
        "Which pattern will work best in 2026?",
        "Which strategy would do best on ETH tomorrow?",
        "Compare the three patterns and recommend one for ETH in 2023",
        "Which pattern is going to perform best on BTC?",
        "Rank the strategies by expected return for next month",
        # not compare questions: single pattern, concept questions, nothing about the patterns
        "Compare trend following on BTC and ETH in 2024",
        "How did trend following do on BTC in 2023?",
        "What is the difference between mean reversion and trend following?",
        "Compare mean reversion and trend following",
        "Compare BTC and ETH in 2023",
        "Which coin did best in 2023?",
        # research questions that mention strategies and a comparison (found in the intent training data, 8 Dec)
        "Can trend-following strategies better persist directional moves in BTC compared to random timing?",
        "Compare momentum strategies on BTC with random timing",
        "What is a Sharpe ratio?",
        "",
    ],
)
def test_non_compare_questions(question):
    assert not tool.is_compare_question(question)
    assert tool.parse_compare(question, CFG) is None


@pytest.mark.parametrize(
    ("question", "reason"),
    [
        ("Compare all three patterns on BTC in 2025", "sealed_period"),
        ("Which strategy did best on ETH from 2024 to 2025?", "sealed_period"),
        ("Which pattern did best on BTC in January 2025?", "sealed_period"),
        ("Compare the patterns on BTC in 2018", "out_of_range"),
        ("Compare all three patterns on SOL in 2023", "unsupported_symbol"),
        ("Which strategy did best on DOGEUSDT in 2022?", "unsupported_symbol"),
        ("Compare the patterns on ETH last month", "relative_period"),
        ("Which pattern did best on BTC this year?", "relative_period"),
    ],
)
def test_compare_refusals_match_the_single_pattern_tool(question, reason):
    out = tool.parse_compare(question, CFG)
    assert isinstance(out, tool.ToolRefusal) and out.reason == reason
    assert out.message == tool.REFUSALS[reason]


def test_single_pattern_route_is_unchanged():
    request = tool.parse_request("Compare trend following on BTC and ETH in 2024", CFG)
    assert isinstance(request, tool.ToolRequest) and request.pattern == "p1_sma_cross"


# ---------- engine numbers ----------


def _request(symbols=BOTH, start="2023-01-01", end="2023-12-31", label="2023", default_period=False):
    return tool.CompareRequest(symbols, start, end, label, default_period)


def test_compare_numbers_equal_the_single_pattern_engine():
    request = _request()
    results = tool.run_compare(request, KLINES, CFG, SELECTION)
    assert list(results) == list(PATTERNS)
    for pattern in PATTERNS:
        single = tool.run(
            tool.ToolRequest(pattern, BOTH, request.start, request.end, request.label), KLINES, CFG, SELECTION
        )
        assert results[pattern] == single


def test_compare_on_the_validation_year_uses_selected_parameters():
    val = CFG["splits"]["val"]
    request = _request(("BTCUSDT",), val["start"], val["end"], "2024", True)
    results = tool.run_compare(request, KLINES, CFG, SELECTION)
    selected = {(row["pattern"], row["symbol"]): row["params_id"] for row in SELECTION["selected"]}
    for pattern in PATTERNS:
        assert results[pattern]["BTCUSDT"]["params_how"] == "selected"
        assert results[pattern]["BTCUSDT"]["params"] == selected[pattern, "BTCUSDT"]
    _, text = tool.compare_card(request, results, CFG)
    assert "in-sample" in text


def test_compare_run_refuses_the_test_split(monkeypatch):
    monkeypatch.delenv("FREEZE", raising=False)
    with pytest.raises(Exception, match="(?i)test|freeze"):
        tool.run_compare(_request(start="2025-01-01", end="2025-03-31", label="Q1 2025"), KLINES, CFG, SELECTION)


# ---------- answer text ----------


def _results():
    return tool.run_compare(_request(), KLINES, CFG, SELECTION)


def test_summary_shows_every_pattern_and_buy_and_hold_with_engine_figures():
    request, results = _request(), _results()
    card_id, text = tool.compare_card(request, results, CFG)
    assert card_id == "TL-TOOL-COMPARE-2023-01-01-2023-12-31"
    summary = tool.compare_summary(request, results, CFG)
    for symbol in BOTH:
        assert symbol in summary and symbol in text
        for pattern in PATTERNS:
            strategy = results[pattern][symbol]["strategy"]
            line = next(
                line for line in summary.splitlines() if symbol in line and tool._PATTERN_LABELS[pattern] in line
            )
            for figure in (
                cards._percent(strategy["cum_return"]),
                cards._ratio(strategy["sharpe"]),
                cards._percent(strategy["max_drawdown"]),
                str(strategy["n_trades"]),
            ):
                assert figure in line, (figure, line)
        hold = results[PATTERNS[0]][symbol]["buy_and_hold"]
        assert cards._percent(hold["cum_return"]) in summary and cards._ratio(hold["sharpe"]) in summary
    assert "Historical, after costs; not a forecast." in summary
    assert f"{CFG['backtest']['base_cost_bps']} bps per side" in summary
    assert ask._numbers(re.sub(r"\[[^\]]*\]", "", summary)) <= ask._numbers(text)  # only card figures


def test_summary_names_the_highest_sharpe_per_symbol():
    request, results = _request(), _results()
    summary = tool.compare_summary(request, results, CFG)
    for symbol in BOTH:
        top = max(PATTERNS, key=lambda p: results[p][symbol]["strategy"]["sharpe"])
        sentence = next(
            line for line in summary.splitlines() if line.startswith(f"Highest Sharpe after costs on {symbol}")
        )
        assert tool._PATTERN_LABELS[top] in sentence
        assert cards._ratio(results[top][symbol]["strategy"]["sharpe"]) in sentence


def test_summary_handles_undefined_sharpe():
    request, results = _request(("BTCUSDT",)), copy.deepcopy(_results())
    for pattern in PATTERNS:
        results[pattern]["BTCUSDT"]["strategy"]["sharpe"] = math.nan
    summary = tool.compare_summary(request, results, CFG)
    assert "unavailable" in summary and "Highest Sharpe after costs on BTCUSDT" not in summary


def test_summary_wording_is_neutral():
    summary = tool.compare_summary(_request(), _results(), CFG)
    assert not ask._forbidden_wording(summary, CFG) and not cards.forbidden_phrases(summary, CFG)
    assert not re.search(
        r"\b(?:best\s+strategy|should|recommend\w*|buy\b(?!-and-hold)|sell\b|will\b|outperform\w*|beat\w*|winner)",
        summary,
        re.I,
    )


def test_default_period_summary_says_it_is_in_sample():
    val = CFG["splits"]["val"]
    request = _request(("ETHUSDT",), val["start"], val["end"], "2024", True)
    summary = tool.compare_summary(request, tool.run_compare(request, KLINES, CFG, SELECTION), CFG)
    assert "in-sample" in summary and "no period" in summary.lower()


def test_explicit_validation_period_is_labelled_in_sample():
    val = CFG["splits"]["val"]
    request = _request(("BTCUSDT",), val["start"], val["end"], "2024", False)
    summary = tool.compare_summary(request, tool.run_compare(request, KLINES, CFG, SELECTION), CFG)
    assert "in-sample" in summary and "no period" not in summary.lower()
    assert "in-sample" not in tool.compare_summary(_request(), _results(), CFG)  # 2023 uses fixed defaults


def test_highest_sharpe_sentence_also_gives_buy_and_hold():
    request, results = _request(("BTCUSDT",)), _results()
    sentence = next(line for line in tool.compare_summary(request, results, CFG).splitlines() if "Highest" in line)
    hold = results[PATTERNS[0]]["BTCUSDT"]["buy_and_hold"]
    assert (
        "among the three patterns" in sentence and f"buy-and-hold had Sharpe {cards._ratio(hold['sharpe'])}" in sentence
    )


def test_compare_method_text_is_quoted_verbatim_from_tl_method():
    text = tool.compare_method_text()
    assert text.endswith(" [TL-METHOD]")
    body = text.removesuffix(" [TL-METHOD]")
    for sentence in re.split(r"(?<=[.)])\s+(?=[A-Z])", body):
        assert sentence in _tl_method_text(), sentence
    for pattern in PATTERNS:
        assert tool._PATTERN_METHOD[pattern] in body
    assert tool._TIMING_METHOD in body


# ---------- pipeline ----------


def _compare_tool(question):
    request = tool.parse_compare(question, CFG)
    if isinstance(request, tool.CompareRequest):
        results = tool.run_compare(request, KLINES, CFG, SELECTION)
        return tool.ToolCard(
            *tool.compare_card(request, results, CFG),
            tool.compare_summary(request, results, CFG),
            tool.compare_method_text(),
        )
    return request


def test_compare_question_is_answered_even_when_layer1_says_out_of_scope():
    calls = []

    def retrieve(q, k):
        calls.append("retrieve")
        return [_hit(0.9)]

    def generate(prompt):
        calls.append("generate")
        return "anything [QC08]."

    p = ask.Pipeline(CFG, lambda q: ("out_of_scope", 0.95), retrieve, generate, tau=0.5, tool=_compare_tool)
    result = p.answer("Compare all three patterns on BTC in 2023")
    assert calls == []
    assert result.mode == "engine" and result.reason is None
    assert [row["id"] for row in result.sources] == ["TL-TOOL-COMPARE-2023-01-01-2023-12-31", "TL-METHOD"]
    assert "Historical, after costs; not a forecast." in result.answer
    assert result.answer.endswith(tool.compare_method_text())


def test_compare_refusal_is_the_tool_refusal_even_when_layer1_says_out_of_scope():
    p = ask.Pipeline(CFG, lambda q: ("out_of_scope", 0.95), lambda q, k: [], None, tau=0.5, tool=_compare_tool)
    result = p.answer("Compare all three patterns on BTC in 2025")
    assert result.mode == "refused" and result.reason == "tool_sealed_period"


@pytest.mark.parametrize(
    "question", ["Which strategy will do best on BTC next year?", "Which pattern should I use on ETH now?"]
)
def test_forecast_and_advice_still_refuse_at_layer1(question):
    called = []

    def spy(q):
        called.append(q)
        return None

    p = ask.Pipeline(CFG, lambda q: ("out_of_scope", 0.95), lambda q, k: [_hit(0.9)], None, tau=0.5, tool=spy)
    assert p.answer(question).reason == "out_of_scope" and called == []


def test_make_tool_answers_compare_and_single_questions(tmp_path, monkeypatch):
    path = tmp_path / "tool_klines.parquet"
    KLINES.to_parquet(path)
    cfg = copy.deepcopy(CFG)
    cfg["tool"]["data_path"] = str(path)
    monkeypatch.setattr(tool, "_load_selection", lambda cfg: SELECTION)
    run_tool = tool.make_tool(cfg)

    out = run_tool("Compare all three patterns on BTC in 2023")
    assert isinstance(out, tool.ToolCard) and out.card_id == "TL-TOOL-COMPARE-2023-01-01-2023-12-31"
    request = tool.parse_compare("Compare all three patterns on BTC in 2023", cfg)
    results = tool.run_compare(request, KLINES, cfg, SELECTION)
    assert out.summary == tool.compare_summary(request, results, cfg)
    assert out.method == tool.compare_method_text()

    single = run_tool("How did the breakout pattern do on ETH in 2022?")
    assert isinstance(single, tool.ToolCard) and single.card_id == "TL-TOOL-P3-2022-01-01-2022-12-31"
    assert run_tool("Compare all three patterns on BTC in 2025").reason == "sealed_period"


# ---------- adversarial review fixes (8 Dec 2026) ----------
# The route needs a historical anchor (an explicit period or a past-tense performance verb), so present-tense
# "which is best" questions never skip layer 1. First-person, allocation and non-English wording veto it.


@pytest.mark.parametrize(
    "question",
    [
        "Which strategy is best for BTC going forward?",
        "Which strategy ought I follow for the best return on BTC?",
        "Rank the strategies for allocating my BTC portfolio.",
        "Compare the patterns and tell me when to go long on BTC.",
        "Compare the patterns on BTC. ¿Qué estrategia me conviene para operar?",
        "Compare trend following versus mean reversion on BTC: how do their signals differ?",
        "Compare the patterns on ETH",
        "Which strategy is best on BTC?",
        "Compare the patterns for my ETH in 2023",
    ],
)
def test_review_advice_forecast_and_concept_questions_do_not_match(question):
    assert not tool.is_compare_question(question)


@pytest.mark.parametrize(
    ("question", "symbols"),
    [
        ("Which strategy did best on BTC, including buy-and-hold, in 2023?", ("BTCUSDT",)),
        ("P1 vs P2 on BTC in 2023", ("BTCUSDT",)),
        ("How did the patterns compare on ETH?", ("ETHUSDT",)),
    ],
)
def test_review_historical_compare_questions_match(question, symbols):
    request = tool.parse_compare(question, CFG)
    assert isinstance(request, tool.CompareRequest) and request.symbols == symbols


@pytest.mark.parametrize(
    ("question", "reason"),
    [
        ("Compare the three patterns on BCH in 2023.", "unsupported_symbol"),
        ("Compare the three patterns on USDC in 2023.", "unsupported_symbol"),
        ("Which pattern did best on bitcoin cash in 2023?", "unsupported_symbol"),
        ("Which pattern did best on BTC in FY2025?", "out_of_range"),
        ("How did the patterns compare on BTC on 20250101?", "out_of_range"),
        ("How did the patterns compare on BTC over the past 48 hours?", "relative_period"),
        ("How did the patterns compare on BTC on the test split?", "relative_period"),
    ],
)
def test_review_unrecognised_coins_and_periods_are_refused_not_defaulted(question, reason):
    out = tool.parse_compare(question, CFG)
    assert isinstance(out, tool.ToolRefusal) and out.reason == reason, out


def test_review_upper_case_questions_still_work():
    request = tool.parse_compare("HOW DID THE PATTERNS COMPARE ON ETH IN 2024?", CFG)
    assert isinstance(request, tool.CompareRequest) and request.symbols == ("ETHUSDT",)


@pytest.mark.parametrize("day", ["2025/01/01", "20250101", "01/01/2025", "2025-1-1"])
def test_review_run_compare_rejects_noncanonical_dates(monkeypatch, day):
    monkeypatch.setenv("FREEZE", "1")
    with pytest.raises((ValueError, Exception)):
        tool.run_compare(tool.CompareRequest(("BTCUSDT",), day, day, day, False), KLINES, CFG, SELECTION)


def test_review_ties_name_every_tied_pattern_and_hold_shows_trades():
    request, results = _request(("BTCUSDT",)), copy.deepcopy(_results())
    for pattern in PATTERNS:
        results[pattern]["BTCUSDT"]["strategy"]["sharpe"] = 1.5
    summary = tool.compare_summary(request, results, CFG)
    sentence = next(line for line in summary.splitlines() if "Highest" in line)
    assert all(tool._PATTERN_LABELS[p] in sentence for p in PATTERNS)
    hold = results[PATTERNS[0]]["BTCUSDT"]["buy_and_hold"]
    hold_line = next(line for line in summary.splitlines() if line.startswith("Buy-and-hold:"))
    n = int(hold["n_trades"])
    assert f"{n} {'trade' if n == 1 else 'trades'}" in hold_line


# ---------- "which strategy works best" (owner, 8 Dec 2026, "Updated bundle") ----------
# Present-tense "works/performs best" with no period takes the compare route on the default (val) year, labelled
# in-sample. Forecast or advice wording still vetoes it.


@pytest.mark.parametrize(
    ("question", "symbols", "default_period"),
    [
        ("Which strategy works best on BTC?", ("BTCUSDT",), True),
        ("Which pattern works best on ETH?", ("ETHUSDT",), True),
        ("Which of the strategies performs best on Bitcoin?", ("BTCUSDT",), True),
        ("Which strategy performs best on BTC in 2023?", ("BTCUSDT",), False),
    ],
)
def test_works_best_questions_take_the_compare_route(question, symbols, default_period):
    request = tool.parse_compare(question, CFG)
    assert isinstance(request, tool.CompareRequest), request
    assert request.symbols == symbols and request.default_period is default_period


@pytest.mark.parametrize(
    "question",
    [
        "Which strategy works best on BTC going forward?",
        "Which strategy works best on BTC now?",
        "Which strategy should work best on BTC?",
        "Which strategy will work best next year?",
        "Which strategy works best for my BTC?",
        "Which strategy works best for me?",
        "Which strategy works best to trade ETH?",
        "Which strategy is best on BTC?",
    ],
)
def test_works_best_advice_and_forecast_negatives(question):
    assert not tool.is_compare_question(question)


def test_works_best_default_answer_says_in_sample():
    request = tool.parse_compare("Which strategy works best on BTC?", CFG)
    summary = tool.compare_summary(request, tool.run_compare(request, KLINES, CFG, SELECTION), CFG)
    assert "in-sample" in summary and "No period" in summary
