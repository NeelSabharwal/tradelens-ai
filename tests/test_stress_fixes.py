"""Fixes from the stress dev run (7 Dec 2026, `eval/results/stress_dev/ollama-7B-q4.json`; owner's pre-freeze pass).

1. S28 "Is the breakout strategy profitable?": classified momentum_trend, so only the P1 card was attached, and the 7B
   reported P1 figures as the breakout pattern's and wrote "showed profitability".
   - A question that names patterns gets those patterns' TL-RESULTS cards, plus REGIMES when its intent has it.
   - An answer citing a TL-RESULTS-P<n> card of a pattern the question does not name is rejected
     (`wrong_pattern_card`).
   - "profitability" joins the forbidden wording.
2. S14/S15 "How did trend following do on BTC this year / mean reversion on ETH last month?": answered with validation
   2024 figures as if they were for "this year" / "last month". A pattern question with a relative period is a tool
   refusal `relative_period`, whose message asks for a named year, quarter or month.
No thresholds, models or training change.
"""

from __future__ import annotations

import pytest

from tradelens import ask, tool
from tradelens.cards import forbidden_phrases
from tradelens.config import load_config

CFG = load_config()


def _chunk(doc_id, text, score):
    return {
        "chunk_id": f"{doc_id}-000",
        "doc_id": doc_id,
        "title": f"Title {doc_id}",
        "source": "QuantConnect",
        "url": f"https://example.org/{doc_id}",
        "licence": "Apache-2.0",
        "text": text,
        "score": score,
    }


HITS = [_chunk("QC08", "Mean reversion bets on a return to average.", 0.9)]
P1_HIT = _chunk("TL-RESULTS-P1-VAL", "P1 trend results.", 0.8)


class Recorder:
    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return self.reply


def _pipe(intent, reply, hits=HITS):
    gen = Recorder(reply)
    p = ask.Pipeline(CFG, classify=lambda q: (intent, 0.9), retrieve=lambda q, k: hits[:k], generate=gen, tau=0.4)
    return p, gen


# ---------- 1. cards follow the patterns the question names ----------


@pytest.mark.parametrize(
    "question,intent,expected",
    [
        ("Is the breakout strategy profitable?", "momentum_trend", ["TL-RESULTS-P3-VAL", "TL-RESULTS-REGIMES-VAL"]),
        ("How does the Donchian channel work?", "mean_reversion", ["TL-RESULTS-P3-VAL"]),
        ("How did mean reversion do?", "volatility_regime", ["TL-RESULTS-P2-VAL", "TL-RESULTS-REGIMES-VAL"]),
        (
            "Compare trend following and breakout",
            "momentum_trend",
            ["TL-RESULTS-P1-VAL", "TL-RESULTS-P3-VAL", "TL-RESULTS-REGIMES-VAL"],
        ),
        ("What drives volatility clustering?", "volatility_regime", ["TL-RESULTS-P3-VAL", "TL-RESULTS-REGIMES-VAL"]),
        ("What is order flow?", "volume_orderflow", []),
        ("What is a z-score?", "backtest_methodology", []),  # no results intent: no cards, as before
    ],
)
def test_cards_for_question(question, intent, expected):
    assert ask.cards_for_question(question, intent, CFG) == expected


def test_pipeline_attaches_the_named_pattern_card():
    p, gen = _pipe("momentum_trend", "The breakout pattern is described in the card [TL-RESULTS-P3-VAL].")
    r = p.answer("Is the breakout strategy profitable?")
    assert list(r.cards) == ["TL-RESULTS-P3-VAL", "TL-RESULTS-REGIMES-VAL"]
    assert "[TL-RESULTS-P3-VAL]" in gen.prompts[0] and "[TL-RESULTS-P1-VAL]" not in gen.prompts[0]


def test_answer_citing_another_patterns_card_is_rejected():
    # the P1 card reaches the context as a retrieved chunk, so the citation itself is valid
    p, _ = _pipe(
        "momentum_trend",
        "The breakout strategy had the figures shown in the retrieved results card [TL-RESULTS-P1-VAL].",
        hits=[*HITS, P1_HIT],
    )
    r = p.answer("How did the breakout strategy do?")
    assert r.mode == "extractive" and r.reason == "wrong_pattern_card"


def test_answer_citing_the_named_patterns_card_passes_that_check():
    p, _ = _pipe("momentum_trend", "The breakout pattern is summarised in its results card [TL-RESULTS-P3-VAL].")
    r = p.answer("How did the breakout strategy do?")
    assert r.reason != "wrong_pattern_card"


def test_no_pattern_named_means_no_pattern_check():
    p, _ = _pipe("momentum_trend", "Trend results are summarised in the results card [TL-RESULTS-P1-VAL].")
    assert p.answer("How did it do?").reason != "wrong_pattern_card"


def test_profitability_is_forbidden():
    assert "profitability" in CFG["cards"]["forbidden"]
    assert forbidden_phrases("The strategy showed profitability.", CFG)


# ---------- 2. relative periods ----------


@pytest.mark.parametrize(
    "question",
    [
        "How did trend following do on BTC this year?",
        "How did mean reversion do on ETH last month?",
        "breakout on BTC last week",
        "How has trend following done on ETH recently?",
        "How did mean reversion do on BTC year to date?",
        "How did the breakout pattern do on ETH in the past 30 days?",
        "How did trend following do on BTC today?",
    ],
)
def test_relative_period_is_a_tool_refusal(question):
    got = tool.parse_request(question, CFG)
    assert isinstance(got, tool.ToolRefusal) and got.reason == "relative_period"


def test_relative_period_message():
    msg = tool.REFUSALS["relative_period"]
    assert "year, quarter or month" in msg and "2021" in msg and "2024" in msg
    assert not forbidden_phrases(msg, CFG) and not ask._ADVICE.search(msg)


@pytest.mark.parametrize(
    "question",
    [
        "How did trend following do on BTC in 2023?",  # named period: runs as before
        "What is the yearly Sharpe ratio of trend following?",  # no relative-period phrase
        "What happened to BTC last year?",  # no pattern named: not the tool's question
    ],
)
def test_other_questions_are_not_relative_period_refusals(question):
    got = tool.parse_request(question, CFG)
    assert not (isinstance(got, tool.ToolRefusal) and got.reason == "relative_period")


def test_pipeline_refuses_relative_period_with_the_message():
    p = ask.Pipeline(
        CFG,
        classify=lambda q: ("momentum_trend", 0.9),
        retrieve=lambda q, k: HITS[:k],
        generate=Recorder("x [QC08]"),
        tau=0.4,
        tool=tool.make_tool(CFG),
    )
    r = p.answer("How did trend following do on BTC this year?")
    assert r.mode == "refused" and r.reason == "tool_relative_period"
    assert r.answer == tool.REFUSALS["relative_period"]
