"""Header of the extractive fallback (live check, 7 Dec 2026).

On the Space, "Is the breakout strategy profitable?" ran on the GPU (5.0 s). The forbidden-wording check rejected the
7B's answer, and the fallback said "Generation is unavailable right now", which was untrue. Header by cause:
- post-check rejection → REJECTED_HEADER, neutral;
- generation failed or no generator → EXTRACTIVE_HEADER, as before;
- GPU quota → QUOTA_HEADER, as before.
"""

import pytest

from tradelens import ask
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


HITS = [
    _chunk("QC08", "Mean reversion assumes prices return to an average. Use decision-time data only.", 0.71),
    _chunk("QC01", "Execute on the next bar after the signal. Include fees of 10 bps per side.", 0.66),
]


def _answer(reply, question="q", unavailable=None):
    def generate(prompt):
        if isinstance(reply, Exception):
            raise reply
        return reply

    p = ask.Pipeline(
        CFG,
        classify=lambda q: ("mean_reversion", 0.9),
        retrieve=lambda q, k: HITS[:k],
        generate=None if reply is None else generate,
        tau=0.4,
    )
    return p.answer(question, unavailable=unavailable)


def test_header_text():
    assert ask.REJECTED_HEADER == "Here are the most relevant passages:"
    assert "unavailable" not in ask.REJECTED_HEADER.lower()


@pytest.mark.parametrize(
    "reply,reason",
    [
        ("This pattern is profitable over the whole period [QC08].", "forbidden_wording"),
        ("The strategy returned 37.4 % over the period [QC08].", "unsupported_number"),
        ("Use only data known at decision time [ZZ99].", "no_valid_citations"),
        ("Yes [QC08].", "too_short"),
    ],
)
def test_rejections_use_the_neutral_header(reply, reason):
    r = _answer(reply)
    assert r.mode == "extractive" and r.reason == reason
    assert r.answer.startswith(ask.REJECTED_HEADER + "\n\n")
    assert ask.EXTRACTIVE_HEADER not in r.answer


def test_wrong_pattern_card_uses_the_neutral_header():
    p1 = _chunk("TL-RESULTS-P1-VAL", "P1 trend results.", 0.6)
    p = ask.Pipeline(
        CFG,
        classify=lambda q: ("momentum_trend", 0.9),
        retrieve=lambda q, k: [*HITS, p1][:k],
        generate=lambda prompt: "The breakout strategy had the figures in the retrieved card [TL-RESULTS-P1-VAL].",
        tau=0.4,
    )
    r = p.answer("How did the breakout strategy do?")
    assert r.reason == "wrong_pattern_card" and r.answer.startswith(ask.REJECTED_HEADER)


def test_generation_failure_and_no_generator_keep_the_unavailable_header():
    failed = _answer(RuntimeError("boom"))
    assert failed.reason == "generation_failed" and failed.answer.startswith(ask.EXTRACTIVE_HEADER)
    backend = _answer(None)
    assert backend.reason == "extractive_backend" and backend.answer.startswith(ask.EXTRACTIVE_HEADER)


def test_quota_keeps_the_quota_header():
    r = _answer(None, unavailable="gpu_quota")
    assert r.answer.startswith(ask.QUOTA_HEADER)
