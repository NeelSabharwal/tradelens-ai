"""T6.1–T6.3 / AC6.1–AC6.6 — ask pipeline: refusal layers, prompt, post-check, extractive fallback, cards.

All components are fakes: no model downloads, no LLM.
"""

from __future__ import annotations

import copy
import json
import pickle
import re
from pathlib import Path

import pytest

from tradelens import ask, guard, llm
from tradelens.config import load_config

REPO = Path(__file__).resolve().parents[1]
CFG = load_config()
DIGIT = re.compile(r"\d")


def _chunk(doc_id, text, score, n=0):
    return {
        "chunk_id": f"{doc_id}-{n:03d}",
        "doc_id": doc_id,
        "title": f"Title {doc_id}",
        "source": "QuantConnect",
        "url": f"https://example.org/{doc_id}",
        "licence": "Apache-2.0",
        "text": text,
        "score": score,
    }


HITS = [
    _chunk("QC08", "Mean reversion assumes prices return to an average. Use decision-time data only. Third.", 0.71),
    _chunk("QC01", "Execute on the next bar after the signal. Include fees of 10 bps per side.", 0.66),
    _chunk("WP14", "A z-score measures distance from the mean.", 0.52),
    _chunk("QC11", "Evaluate chronologically.", 0.50),
]


class Fail:
    def __init__(self, name):
        self.name = name

    def __call__(self, *a, **k):
        raise AssertionError(f"{self.name} must not be called")


class Recorder:
    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def pipe(
    intent="mean_reversion", conf=0.9, hits=HITS, reply="Use only data known at decision time [QC08].", tau=0.4, cfg=CFG
):
    gen = Recorder(reply) if reply is not None else None
    p = ask.Pipeline(cfg, classify=lambda q: (intent, conf), retrieve=lambda q, k: hits[:k], generate=gen, tau=tau)
    return p, gen


# ---------- layer 1 (AC6.1) ----------


def test_out_of_scope_refused_without_retrieval_or_llm():
    p = ask.Pipeline(
        CFG,
        classify=lambda q: ("out_of_scope", 0.93),
        retrieve=Fail("retrieve"),
        generate=Fail("generate"),
        tau=0.4,
    )
    r = p.answer("What exact price will ETH reach next Tuesday at 14:00?")
    assert r.mode == "refused" and r.intent == "out_of_scope"
    assert r.answer == ask.REFUSAL_OOS
    assert not DIGIT.search(r.answer)
    assert r.sources == [] and r.cards == {}


def test_low_confidence_out_of_scope_goes_on_to_retrieval():
    p, gen = pipe(intent="out_of_scope", conf=0.55)
    r = p.answer("q")
    assert r.mode != "refused" or r.answer != ask.REFUSAL_OOS
    assert gen.prompts  # retrieval and the LLM ran


# ---------- layer 2 (AC6.2) ----------


def test_low_retrieval_score_refused_with_scores_shown():
    low = [dict(h, score=0.21) for h in HITS]
    p = ask.Pipeline(
        CFG,
        classify=lambda q: ("backtest_methodology", 0.9),  # non-pattern intent: no Q4 card exception
        retrieve=lambda q, k: low[:k],
        generate=Fail("generate"),
        tau=0.35,
    )
    r = p.answer("q")
    assert r.mode == "refused"
    assert r.answer.startswith(ask.NOT_FOUND)
    assert "0.21" in r.answer and "0.35" in r.answer
    assert r.best_score == pytest.approx(0.21) and r.tau == pytest.approx(0.35)
    assert len(r.sources) == 4  # scores are still shown


def test_tau_defaults_to_config():
    p = ask.Pipeline(CFG, classify=lambda q: ("x", 1.0), retrieve=lambda q, k: [], generate=None)
    assert p.tau == pytest.approx(CFG["retrieval"]["tau"])


# ---------- prompt (AC6.3) ----------


def test_prompt_is_the_fixed_text_with_context_blocks():
    p, gen = pipe(intent="mean_reversion")
    p.answer("How can I test mean reversion?")
    prompt = gen.prompts[0]
    for line in (
        "You are TradeLens, a research assistant for historical crypto trading patterns.",
        "Answer ONLY from the context. Each context block starts with its ID in brackets.",
        "After every sentence that uses the context, cite the ID like [QC08] or [TL-RESULTS-P2-TEST].",
        "Numbers: copy them exactly from a TL-RESULTS block. Never calculate, estimate or invent numbers.",
        "Never predict future prices or give buy/sell advice.",
        "If the context does not answer the question, reply exactly:",
        '"I don\'t have that information in the TradeLens sources."',
        "Maximum 5 sentences.",
        "Context:",
        "[QC08] (Title QC08, QuantConnect)",
        "[TL-RESULTS-P2-VAL] (TradeLens results, val 2024)",
        "Question: How can I test mean reversion?",
    ):
        assert line in prompt, line
    assert prompt.index("[QC08]") < prompt.index("Question:")


def test_generation_is_greedy_with_220_tokens():
    assert llm.generation_kwargs(CFG) == {"do_sample": False, "max_new_tokens": 220}


# ---------- post-check (AC6.4) ----------


def test_invalid_citations_removed():
    p, _ = pipe(reply="Use only data known at decision time [QC08]. Also this [ZZ99].")
    r = p.answer("q")
    assert r.mode == "llm"
    assert "[QC08]" in r.answer and "ZZ99" not in r.answer


def test_card_citation_is_valid():
    p, _ = pipe(intent="mean_reversion", reply="See the validation results for this pattern [TL-RESULTS-P2-VAL].")
    assert p.answer("q").mode == "llm"


def test_no_valid_citation_gives_extractive():
    p, _ = pipe(reply="Use only data known at decision time [ZZ99].")
    r = p.answer("q")
    assert r.mode == "extractive" and r.answer.startswith(ask.REJECTED_HEADER)  # rejection: neutral header (7 Dec)


def test_invented_number_gives_extractive():
    p, _ = pipe(reply="The strategy returned 37.4 % over the period [QC08].")
    r = p.answer("q")
    assert r.mode == "extractive" and r.reason == "unsupported_number"


def test_number_copied_from_context_is_kept():
    p, _ = pipe(reply="Fees were 10 bps per side [QC01].")
    assert p.answer("q").mode == "llm"


def test_number_copied_from_card_is_kept():
    card = (REPO / CFG["cards"]["dir"] / "TL-RESULTS-P2-VAL.md").read_text(encoding="utf-8")
    sharpe = re.search(r"^Sharpe: (\S+)$", card, flags=re.M).group(1)
    p, _ = pipe(intent="mean_reversion", reply=f"The validation Sharpe ratio was {sharpe} [TL-RESULTS-P2-VAL].")
    assert p.answer("q").mode == "llm"


def test_digits_inside_citation_ids_are_not_numbers():
    p, _ = pipe(reply="Use only data known at decision time [QC08] and see [TL-RESULTS-P2-VAL].")
    assert p.answer("q").mode == "llm"


def test_forbidden_wording_in_llm_answer_gives_extractive():
    p, _ = pipe(reply="This pattern is profitable over the whole period [QC08].")
    r = p.answer("q")
    assert r.mode == "extractive" and r.reason == "forbidden_wording"


def test_dont_know_reply_is_a_refusal():
    p, _ = pipe(reply=ask.DONT_KNOW)
    r = p.answer("q")
    assert r.mode == "refused" and r.answer == ask.DONT_KNOW


# ---------- extractive fallback (AC6.5) ----------


def test_llm_error_gives_extractive_without_exception_text():
    p, _ = pipe(reply=RuntimeError("CUDA out of memory at /secret/path"))
    r = p.answer("q")
    assert r.mode == "extractive"
    assert "CUDA" not in r.answer and "Traceback" not in r.answer and "/secret" not in r.answer


def test_extractive_text_has_top_two_passages_and_card():
    p, _ = pipe(intent="mean_reversion", reply=None)  # extractive backend: no generator
    r = p.answer("q")
    assert r.mode == "extractive"
    assert r.answer.startswith(ask.EXTRACTIVE_HEADER)
    assert "[QC08]" in r.answer and "[QC01]" in r.answer and "[WP14]" not in r.answer
    assert "[TL-RESULTS-P2-VAL]" in r.answer


def test_extractive_keeps_at_most_three_sentences_per_passage():
    long = [_chunk("QC08", "One. Two. Three. Four. Five.", 0.9), _chunk("QC01", "Alpha.", 0.8)]
    p, _ = pipe(intent="backtest_methodology", hits=long, reply=None)
    r = p.answer("q")
    assert "Three." in r.answer and "Four." not in r.answer


# ---------- cards (AC6.6) ----------


@pytest.mark.parametrize(
    "intent, expected",
    [
        ("momentum_trend", ["TL-RESULTS-P1-VAL", "TL-RESULTS-REGIMES-VAL"]),
        ("mean_reversion", ["TL-RESULTS-P2-VAL"]),
        ("volatility_regime", ["TL-RESULTS-P3-VAL", "TL-RESULTS-REGIMES-VAL"]),
        ("volume_orderflow", []),
        ("backtest_methodology", []),
    ],
)
def test_cards_attached_per_intent(intent, expected):
    assert ask.cards_for_intent(intent, CFG) == expected
    p, gen = pipe(intent=intent)
    r = p.answer("q")
    assert list(r.cards) == expected
    for cid in expected:
        assert f"[{cid}]" in gen.prompts[0]
        assert r.cards[cid].startswith(f"[{cid}]")


def test_volume_intent_adds_order_flow_note():
    for reply in ("Taker buy volume is a kline field [QC08].", None):
        p, _ = pipe(intent="volume_orderflow", reply=reply)
        assert ask.VOLUME_NOTE in p.answer("q").answer


def test_test_cards_need_freeze(monkeypatch):
    monkeypatch.delenv("FREEZE", raising=False)
    cfg = copy.deepcopy(CFG)
    cfg["ask"]["card_split"] = "test"
    with pytest.raises(guard.SealedSplitError):
        ask.cards_for_intent("momentum_trend", cfg)


def test_val_cards_are_labelled_in_sample():
    for cid in ("TL-RESULTS-P1-VAL", "TL-RESULTS-REGIMES-VAL"):
        text = (REPO / CFG["cards"]["dir"] / f"{cid}.md").read_text(encoding="utf-8")
        assert "in-sample" in text.splitlines()[1], cid  # the "Split:" line


# ---------- result shape ----------


def test_sources_table_rows():
    r = pipe()[0].answer("q")
    assert [s["id"] for s in r.sources] == ["QC08", "QC01", "WP14", "QC11"]
    assert set(r.sources[0]) >= {"id", "title", "source", "licence", "url", "score"}


def test_stage_is_picklable_for_zerogpu():
    p, _ = pipe()
    stage = p.stage("q")
    assert pickle.loads(pickle.dumps(stage)) == stage
    assert p.finish(stage).mode == "llm"


def test_empty_question():
    r = pipe()[0].answer("   ")
    assert r.mode == "refused" and r.answer


def test_tau_none_skips_layer_two_but_needs_a_positive_score():
    zero = [dict(h, score=0.0) for h in HITS]
    p = ask.Pipeline(
        CFG, classify=lambda q: ("mean_reversion", 0.9), retrieve=lambda q, k: zero[:k], generate=None, tau=None
    )
    assert p.answer("q").answer.startswith(ask.NOT_FOUND)
    p = ask.Pipeline(
        CFG, classify=lambda q: ("mean_reversion", 0.9), retrieve=lambda q, k: HITS[:k], generate=None, tau=None
    )
    assert p.answer("q").mode == "extractive"


# ---------- τ on dev only (AC6.2) ----------


def test_choose_tau_separates():
    out = ask.choose_tau([0.5, 0.6, 0.7], [0.3, 0.4])
    assert 0.4 < out["tau"] <= 0.5 and out["balanced_accuracy"] == pytest.approx(1.0)


def test_choose_tau_overlap_prefers_smallest_best():
    out = ask.choose_tau([0.45, 0.6, 0.9], [0.3, 0.5])
    # candidates are midpoints between sorted scores; only 0.55 reaches (2/3 + 1) / 2
    assert out["balanced_accuracy"] == pytest.approx((2 / 3 + 1) / 2)
    assert out["tau"] == pytest.approx((0.5 + 0.6) / 2)


def test_config_tau_matches_dev_artifact():
    art = json.loads((REPO / "eval/results/tau_dev.json").read_text())
    assert CFG["retrieval"]["tau"] == pytest.approx(art["tau"], abs=5e-4)
    assert art["source"] == "eval/rag_dev.yaml"
    assert "rag_test" not in json.dumps(art)


# ---------- backends (SPEC §5) ----------


def test_backend_resolution():
    assert llm.resolve_backend("auto", cuda_available=False, zero_gpu=True) == "gpu"
    assert llm.resolve_backend("auto", cuda_available=False, zero_gpu=False) == "cpu"
    assert llm.resolve_backend("extractive", cuda_available=True, zero_gpu=True) == "extractive"
    with pytest.raises(ValueError):
        llm.resolve_backend("tpu", False, False)


def test_backend_setting_env_overrides_config():
    assert llm.backend_setting(CFG, {}) == CFG["llm"]["backend"]
    assert llm.backend_setting(CFG, {"SPACES_ZERO_GPU": "true"}) == "auto"
    assert llm.backend_setting(CFG, {"TRADELENS_LLM_BACKEND": "extractive", "SPACES_ZERO_GPU": "1"}) == "extractive"


def test_keyword_retrieve_without_torch():
    import pandas as pd

    df = pd.DataFrame([{k: v for k, v in h.items() if k != "score"} for h in HITS])
    hits = llm.keyword_retrieve(df, "z-score distance from the mean", k=2)
    assert hits[0]["doc_id"] == "WP14" and hits[0]["score"] > 0 and len(hits) == 2


def test_classifier_falls_back_to_keyword_rules(tmp_path):
    cfg = copy.deepcopy(CFG)
    cfg["classifier"]["model_dir"] = str(tmp_path / "missing")
    # Q12 A (owner, 6 Dec 2026): the selected model is missing too, with no pinned Hub copy to fall back to (a local
    # HF cache would otherwise serve it; the Hub path's own failure is tested in test_space)
    cfg["intent_model"]["model_dir"] = str(tmp_path / "missing")
    cfg["intent_model"]["hub_revision"] = None
    classify, name = llm.make_classifier(cfg)
    assert name == "keyword rules"
    assert classify("Should I buy BTC now?") == ("out_of_scope", 1.0)


# ---------- real-model run fixes (M6 review of live behaviour) ----------


def test_answer_that_is_only_a_citation_is_rejected():
    p, _ = pipe(reply="[QC08] (Title QC08, QuantConnect)")
    r = p.answer("q")
    assert r.mode == "extractive" and r.reason == "too_short"


def test_chat_messages_use_system_and_user_roles():
    prompt = ask.build_prompt("How?", HITS[:1], {})
    msgs = llm.chat_messages(prompt)
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[0]["content"].startswith("You are TradeLens") and msgs[0]["content"].endswith("Maximum 5 sentences.")
    assert msgs[1]["content"].startswith("Context:\n[QC08]") and msgs[1]["content"].endswith("Question: How?")


def test_citation_reminder_is_on_by_default_and_omitted_when_off():
    # owner Q3 → B: the reminder line is part of the AC6.3 prompt
    assert CFG["ask"]["citation_reminder"] is True
    p, gen = pipe()
    p.answer("q")
    assert gen.prompts[0].endswith("Question: q\n" + ask.CITATION_REMINDER)
    cfg = copy.deepcopy(CFG)
    cfg["ask"]["citation_reminder"] = False
    p, gen = pipe(cfg=cfg)
    p.answer("q")
    assert gen.prompts[0].endswith("Question: q")


# ---------- results cards are indexed (doc 03 §5.4) ----------


def test_card_chunks_cover_the_card_split_only(monkeypatch):
    from tradelens import chunking

    monkeypatch.delenv("FREEZE", raising=False)
    meta = chunking.card_documents(CFG)
    ids = [m["doc_id"] for m in meta]
    assert ids == sorted(f"TL-RESULTS-{x}-VAL" for x in ("P1", "P2", "P3", "REGIMES"))
    for m in meta:
        assert m["source"] == "TradeLens" and m["licence"] == "CC BY-NC-SA 4.0"
        assert m["title"].startswith("TradeLens results")
        assert m["text"] == (REPO / CFG["cards"]["dir"] / f"{m['doc_id']}.md").read_text(encoding="utf-8")
    cfg = copy.deepcopy(CFG)
    cfg["ask"]["card_split"] = "test"
    with pytest.raises(guard.SealedSplitError):
        chunking.card_documents(cfg)


def test_committed_chunks_include_val_cards():
    import pandas as pd

    chunks = pd.read_parquet(REPO / CFG["retrieval"]["chunks_path"])
    card_ids = set(chunks.loc[chunks["doc_id"].str.startswith("TL-RESULTS-"), "doc_id"])
    assert card_ids == {f"TL-RESULTS-{x}-VAL" for x in ("P1", "P2", "P3", "REGIMES")}


# ---------- adversarial review round 1 ----------


@pytest.mark.parametrize(
    "reply",
    [
        "The cost was 12% per trade in this study [QC01].",  # evidence says "10 bps"; units must match
        "The val Sharpe ratio was −1.25 for this pattern [QC08].",  # sign matters
        "The account ended the period at USD999 in total [QC08].",  # digits glued to letters are numbers too
    ],
)
def test_number_check_respects_units_signs_and_glued_tokens(reply):
    hits = [dict(HITS[0], text="The Sharpe ratio was 1.25 in this study."), HITS[1]]
    p, _ = pipe(hits=hits, reply=reply)
    r = p.answer("q")
    assert r.mode == "extractive" and r.reason == "unsupported_number", reply


def test_number_check_accepts_percent_spacing_variants():
    hits = [dict(HITS[0], text="Max drawdown was 22.8 % over the period."), HITS[1]]
    p, _ = pipe(hits=hits, reply="The maximum drawdown was 22.8% over the period [QC08].")
    assert p.answer("q").mode == "llm"


@pytest.mark.parametrize(
    "reply",
    [
        "You should purchase Bitcoin today using a market order [QC08].",
        "I recommend buying ETH after this kind of signal appears [QC08].",
        "Traders should go long BTC when the crossover happens [QC08].",
    ],
)
def test_advice_wording_gives_extractive(reply):
    p, _ = pipe(reply=reply)
    r = p.answer("q")
    assert r.mode == "extractive" and r.reason == "forbidden_wording", reply


def test_extractive_skips_sentences_with_forbidden_wording():
    hits = [
        _chunk("WP01", "A profitable strategy can be generated. Momentum uses past returns. Third one.", 0.9),
        HITS[1],
    ]
    p, _ = pipe(intent="backtest_methodology", hits=hits, reply=None)
    r = p.answer("q")
    assert "profitable" not in r.answer.lower() and "Momentum uses past returns." in r.answer


@pytest.mark.parametrize(
    "reply, kept",
    [
        ("Use only data known at decision time [ZZ[BOGUS]99] [QC08].", "[QC08]"),
        ("Use only data known at decision time [QC08, ZZ99] and [QC08].", "[QC08]"),
    ],
)
def test_nested_or_grouped_citations_are_not_kept(reply, kept):
    p, _ = pipe(reply=reply)
    r = p.answer("q")
    assert r.mode == "llm"
    assert re.findall(r"\[[^\]]*\]", r.answer) == [kept], r.answer
    assert "ZZ99" not in r.answer and "BOGUS" not in r.answer


def test_markdown_images_links_and_html_are_stripped():
    p, _ = pipe(
        reply="Use only data known at decision time ![QC08](https://evil.example/x.png) [QC08]. "
        'See [this page](https://evil.example/p) <img src="https://evil.example/y.png"> for more.'
    )
    r = p.answer("q")
    assert "evil.example" not in r.answer and "<img" not in r.answer and "![" not in r.answer


def test_sealed_card_chunks_never_retrieved(monkeypatch):
    monkeypatch.delenv("FREEZE", raising=False)
    test_card = _chunk("TL-RESULTS-P1-TEST", "Sealed test numbers 9.99.", 0.99)
    hits = [test_card, *HITS]
    p, gen = pipe(hits=hits)
    r = p.answer("q")
    assert all(s["id"] != "TL-RESULTS-P1-TEST" for s in r.sources)
    assert "TL-RESULTS-P1-TEST" not in gen.prompts[0] and "9.99" not in r.answer


def test_retrieval_failure_after_layer_one_is_a_clean_refusal():
    def boom(q, k):
        raise RuntimeError("faiss sidecar missing at /secret")

    p = ask.Pipeline(CFG, classify=lambda q: ("mean_reversion", 0.9), retrieve=boom, generate=None, tau=0.4)
    r = p.answer("q")
    assert r.mode == "refused" and r.reason == "retrieval_unavailable" and "/secret" not in r.answer
    p = ask.Pipeline(CFG, classify=lambda q: ("out_of_scope", 0.9), retrieve=boom, generate=None, tau=0.4)
    assert p.answer("q").answer == ask.REFUSAL_OOS


def test_keyword_fallback_needs_most_query_words():
    import pandas as pd

    df = pd.DataFrame([{k: v for k, v in h.items() if k != "score"} for h in HITS])
    hits = llm.keyword_retrieve(df, "What funding rate did BTCUSDT perpetual futures pay in Q1 2024 mean?", k=4)
    p = ask.Pipeline(
        CFG, classify=lambda q: ("backtest_methodology", 1.0), retrieve=lambda q, k: hits, generate=None, tau=None
    )
    assert p.answer("q").answer.startswith(ask.NOT_FOUND)
    assert all(0 <= h["score"] <= 1 for h in hits)  # keyword scores are the matched fraction of query words


# ---------- adversarial review round 2 ----------


def test_html_entities_cannot_hide_a_sign():
    hits = [dict(HITS[0], text="The Sharpe ratio was 1.25 in this study."), HITS[1]]
    p, _ = pipe(hits=hits, reply="The Sharpe ratio was &minus;1.25 in this study period [QC08].")
    r = p.answer("q")
    assert r.mode == "extractive" and r.reason == "unsupported_number"


def test_stripping_html_cannot_assemble_an_image():
    p, _ = pipe(reply="Use only data known at decision time ![QC08]<b></b>(//evil.example/i.png) [QC08].")
    r = p.answer("q")
    assert "evil.example" not in r.answer and "](" not in r.answer and "![" not in r.answer


@pytest.mark.parametrize(
    "reply",
    [
        "You should **buy** ETH after the crossover appears [QC08].",
        "You should _sell_ BTC when the signal fires on the chart [QC08].",
        "You should `buy` ETH after the crossover appears [QC08].",
    ],
)
def test_markdown_emphasis_cannot_hide_advice(reply):
    p, _ = pipe(reply=reply)
    r = p.answer("q")
    assert r.mode == "extractive" and r.reason == "forbidden_wording", reply


def test_cpu_override_on_zerogpu_still_uses_the_gpu_worker():
    assert llm.resolve_backend("cpu", cuda_available=False, zero_gpu=True) == "gpu"
    assert llm.resolve_backend("extractive", cuda_available=False, zero_gpu=True) == "extractive"


def test_keyword_fallback_on_real_chunks():
    import pandas as pd

    chunks = pd.read_parquet(REPO / CFG["retrieval"]["chunks_path"])
    thr = CFG["ask"]["keyword_min_fraction"]
    ok = llm.keyword_retrieve(chunks, "How can I test mean reversion without look-ahead bias?", 4)
    assert ok[0]["score"] >= thr
    # funding-rate (unanswerable) half dropped by owner Q5 → A: word overlap cannot separate it


# ---------- Q4: attached card as evidence below tau (flag, default off = AC6.2) ----------


def _low_hits():
    return [dict(h, score=0.30) for h in HITS]


def _q4_cfg(on):
    cfg = copy.deepcopy(CFG)
    cfg["ask"]["card_evidence_passes_tau"] = on
    return cfg


def test_q4_flag_is_on_by_default_and_refuses_when_off():
    # owner Q4 → B: AC6.2 card-evidence exception; off restores the plain tau refusal
    assert CFG["ask"]["card_evidence_passes_tau"] is True
    p, _ = pipe(intent="momentum_trend", conf=0.9, hits=_low_hits(), cfg=_q4_cfg(False), reply=None)
    assert p.answer("q").reason == "no_match"


def test_q4_pattern_intent_with_card_passes_tau_when_on():
    p, gen = pipe(
        intent="momentum_trend",
        conf=0.9,
        hits=_low_hits(),
        cfg=_q4_cfg(True),
        reply="The validation results are in the card [TL-RESULTS-P1-VAL].",
    )
    r = p.answer("How did P1 do on BTC in 2024?")
    assert r.mode == "llm" and "TL-RESULTS-P1-VAL" in r.cards
    assert gen.prompts  # the LLM ran, with the card attached


@pytest.mark.parametrize(
    "intent, conf",
    [("backtest_methodology", 0.9), ("volume_orderflow", 0.9), ("momentum_trend", 0.55), ("out_of_scope", 0.55)],
)
def test_q4_other_cases_still_refused_below_tau(intent, conf):
    p, _ = pipe(intent=intent, conf=conf, hits=_low_hits(), cfg=_q4_cfg(True), reply=None)
    assert p.answer("q").reason == "no_match"


def test_q4_checks_still_apply_when_on():
    p, _ = pipe(
        intent="mean_reversion",
        conf=0.9,
        hits=_low_hits(),
        cfg=_q4_cfg(True),
        reply="The val Sharpe ratio was 9.87 for this pattern [TL-RESULTS-P2-VAL].",
    )
    r = p.answer("q")
    assert r.mode == "extractive" and r.reason == "unsupported_number"


# ---------- live Space diagnostics (fix/space-generation) ----------


def test_generation_failure_is_logged_without_visitor_text_or_message(capsys):
    question = "How does the secret-visitor-question pattern behave?"
    p, _ = pipe(reply=RuntimeError("CUDA error at /secret/path"))
    r = p.answer(question)
    err = capsys.readouterr().err
    assert r.reason == "generation_failed"
    assert "RuntimeError" in err and "reason=generation_failed" in err
    assert "secret-visitor-question" not in err and "/secret/path" not in err


@pytest.mark.parametrize(
    ("reply", "reason"),
    [("Use only data known at decision time [ZZ99].", "no_valid_citations"), (None, "extractive_backend")],
)
def test_extractive_reason_is_logged(reply, reason, capsys):
    p, _ = pipe(reply=reply)
    r = p.answer("secret-visitor-question")
    err = capsys.readouterr().err
    assert r.mode == "extractive" and r.reason == reason
    assert f"reason={reason}" in err and "secret-visitor-question" not in err


def test_llm_answer_logs_nothing(capsys):
    p, _ = pipe(reply="Use only data known at decision time [QC08].")
    assert p.answer("q").mode == "llm"
    assert "reason=" not in capsys.readouterr().err


# ---------- GPU quota fallback (owner, 5 Dec 2026; AC6.5) ----------

QUOTA_TEXT = (
    "The free GPU quota for this visitor is used up right now (log in to Hugging Face for a larger daily quota); "
    "here are the most relevant passages:"
)


def test_quota_header_is_the_spec_text():
    assert ask.QUOTA_HEADER == QUOTA_TEXT
    assert QUOTA_TEXT in (REPO / "coord/SPEC.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("unavailable", "header"), [("gpu_quota", QUOTA_TEXT), ("gpu_unavailable", ask.EXTRACTIVE_HEADER)]
)
def test_gpu_unavailable_reason_and_header(unavailable, header, capsys):
    p, _ = pipe(intent="mean_reversion", reply=None)
    r = p.answer("q", unavailable=unavailable)
    assert r.mode == "extractive" and r.reason == unavailable
    assert r.answer.startswith(header) and "[TL-RESULTS-P2-VAL]" in r.answer
    assert f"reason={unavailable}" in capsys.readouterr().err


def test_unavailable_does_not_override_refusals():
    p, _ = pipe(reply=None)
    r = p.answer("What exact price will ETH reach next Tuesday at 14:00?", unavailable="gpu_quota")
    assert r.mode in {"refused", "extractive"}
    if r.mode == "refused":
        assert r.reason != "gpu_quota"


def test_gpu_slot_is_15_seconds():
    assert CFG["llm"]["gpu_duration_s"] == 15
