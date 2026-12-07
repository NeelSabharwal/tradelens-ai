"""Out-of-scope refusal wording (owner, 7 Dec 2026: "Ill go with your pick").

Past-price questions ("What was BTC's high in March 2023?") are refused as out_of_scope. The old message only said
TradeLens "cannot forecast prices", which reads as a misunderstanding for a question about the past. The new text says
it doesn't look up individual prices or price statistics and points to a pattern question the app answers (from the
P3 validation results card; checked on 7 Dec with the deployed classifier). Only the text changes: what gets refused is
unchanged, and the refusal still has no digits (test_ask).
"""

import re

from tradelens import ask, tool
from tradelens.config import load_config

CFG = load_config()
EXAMPLE = "How did the breakout pattern do on BTC?"


def test_refusal_covers_past_prices_forecasts_and_advice():
    text = ask.REFUSAL_OOS
    assert "doesn't look up individual prices or price statistics" in text
    assert "forecast prices" in text and "trading advice" in text
    assert "historical BTC/ETH hourly data" in text and "cites research sources" in text


def test_refusal_suggests_a_pattern_question_for_the_results_cards():
    assert ask.REFUSAL_OOS.endswith(EXAMPLE)
    assert ask._CARDS_BY_INTENT  # pattern intents attach the TL-RESULTS cards
    assert tool.parse_request(EXAMPLE, CFG) is None  # no period: answered from the cards, not the tool


def test_refusal_has_no_forbidden_wording_or_numbers():
    assert not ask._ADVICE.search(ask.REFUSAL_OOS)
    for word in ("profitable", "will make money", "predicts", "buy now", "sell now"):
        assert word not in ask.REFUSAL_OOS.lower()
    assert not re.search(r"\d", ask.REFUSAL_OOS)
