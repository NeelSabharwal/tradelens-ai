"""M8 (T8.1–T8.4) — one-time test runner, RAG and classifier test scoring, test-run CLI.

All tests use fixtures. Nothing here reads the sealed test split, the held-out RAG questions or the hard set.
"""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from tradelens import ask, guard
from tradelens.config import load_config

REPO = Path(__file__).resolve().parents[1]
CFG = load_config()


# ---------- T8.1 one-time test runner (AC8.1) ----------


def _root(tmp_path):
    (tmp_path / "coord").mkdir()
    (tmp_path / "coord/DECISIONS.md").write_text("# Decisions\n", encoding="utf-8")
    return tmp_path


def test_test_run_needs_the_freeze(tmp_path, monkeypatch):
    from tradelens import testrun

    monkeypatch.delenv("FREEZE", raising=False)
    with pytest.raises(guard.SealedSplitError):
        testrun.start(CFG, "quant", root=_root(tmp_path))
    assert not (tmp_path / CFG["eval"]["test_run_log"]).exists()


def test_first_run_writes_result_with_provenance_and_log(tmp_path, monkeypatch):
    from tradelens import testrun

    monkeypatch.setenv("FREEZE", "1")
    root = _root(tmp_path)
    run = testrun.start(CFG, "quant", root=root)
    path = testrun.finish(CFG, run, {"tables": ["x"]}, root=root)
    assert path.parent == root / CFG["eval"]["results_dir"]
    assert re.fullmatch(r"quant_\d{8}T\d{6}Z\.json", path.name)
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert {"name", "timestamp", "config_hash", "git_commit", "seeds"} <= set(doc["provenance"])
    assert doc["provenance"]["name"] == "quant" and doc["payload"] == {"tables": ["x"]}
    log = [json.loads(line) for line in (root / CFG["eval"]["test_run_log"]).read_text().splitlines()]
    assert [entry["name"] for entry in log] == ["quant"]


def test_second_run_is_refused_without_owner_approval(tmp_path, monkeypatch):
    from tradelens import testrun

    monkeypatch.setenv("FREEZE", "1")
    root = _root(tmp_path)
    testrun.finish(CFG, testrun.start(CFG, "rag", root=root), {}, root=root)
    with pytest.raises(testrun.RerunRefused):
        testrun.start(CFG, "rag", root=root)
    # the env flag alone is not enough: the approval must be logged in DECISIONS.md
    monkeypatch.setenv("TRADELENS_RERUN", "rag")
    with pytest.raises(testrun.RerunRefused):
        testrun.start(CFG, "rag", root=root)
    # other names are independent
    testrun.start(CFG, "classifier", root=root)


def test_rerun_allowed_once_per_logged_approval(tmp_path, monkeypatch):
    from tradelens import testrun

    monkeypatch.setenv("FREEZE", "1")
    monkeypatch.setenv("TRADELENS_RERUN", "rag")
    root = _root(tmp_path)
    testrun.finish(CFG, testrun.start(CFG, "rag", root=root), {}, root=root)
    with (root / "coord/DECISIONS.md").open("a", encoding="utf-8") as f:
        f.write("\n## 2026-12-12 — re-run\n- Re-run approved: rag (owner, reason: grading sheet lost)\n")
    testrun.finish(CFG, testrun.start(CFG, "rag", root=root), {}, root=root)  # second run: one approval
    with pytest.raises(testrun.RerunRefused):
        testrun.start(CFG, "rag", root=root)  # third run needs a second approval line


# ---------- T8.3 RAG scoring (AC8.3) ----------

CARD = (
    "[TL-RESULTS-P1-TEST] (TradeLens results, test 2025)\n"
    "Cumulative return: 12.3 %\nSharpe: 0.85\nCosts: 12 bps per side"
)


def test_numeric_match_needs_every_number_in_a_cited_card():
    from tradelens import rag_scoring

    cards = {"TL-RESULTS-P1-TEST": CARD}
    assert rag_scoring.numeric_match("Sharpe was 0.85 after 12 bps costs [TL-RESULTS-P1-TEST].", cards)
    assert not rag_scoring.numeric_match("Sharpe was 0.86 [TL-RESULTS-P1-TEST].", cards)  # not in the card
    assert not rag_scoring.numeric_match("Sharpe was 0.85.", cards)  # number without a cited card
    assert not rag_scoring.numeric_match("It did fine [TL-RESULTS-P1-TEST].", cards)  # no number at all


class _FakePipeline:
    """Answers from a fixed table keyed by question text."""

    def __init__(self, answers):
        self.answers = answers

    def answer(self, question):
        mode, text, sources, cards = self.answers[question]
        return ask.AskResult(
            mode=mode,
            intent="backtest_methodology",
            confidence=0.9,
            answer=text,
            sources=[{"id": s} for s in sources],
            cards=cards,
            reason=None if mode == "llm" else "x",
            best_score=0.7,
            tau=0.5,
        )


QUESTIONS = [
    {"id": "A01", "answerable": True, "question": "qa1", "gold_docs": ["QC01"], "key_points": ["k1", "k2"]},
    {"id": "A02", "answerable": True, "question": "qa2", "gold_docs": ["WP01"], "key_points": ["k3"]},
    {"id": "U01", "answerable": False, "question": "qu1", "gold_docs": [], "key_points": []},
    {"id": "U02", "answerable": False, "question": "qu2", "gold_docs": [], "key_points": []},
]
ANSWERS = {
    "qa1": ("llm", "Costs matter [QC01].", ["QC01", "QC02"], {}),
    "qa2": ("refused", ask.NOT_FOUND, ["QC09"], {}),
    "qu1": ("refused", ask.REFUSAL_OOS, [], {}),
    "qu2": ("llm", "Something [ZZ99].", ["QC03"], {}),
}
RANKED = {"qa1": ["QC02", "QC01", "QC03", "QC04"], "qa2": ["QC09", "QC08", "QC07", "QC06"], "qu1": [], "qu2": ["QC03"]}


def _retrieve(question, k):
    return [{"doc_id": d, "score": 0.9 - i / 10} for i, d in enumerate(RANKED[question][:k])]


def test_score_questions_summary():
    from tradelens import rag_scoring

    out = rag_scoring.score_questions(QUESTIONS, _FakePipeline(ANSWERS), _retrieve, k=4)
    s = out["summary"]
    assert (s["hits_at_4"], s["n_answerable"]) == (1, 2)
    assert s["mrr"] == pytest.approx((1 / 2 + 0) / 2)
    assert (s["correct_refusals"], s["n_unanswerable"]) == (1, 2)
    assert s["false_refusals"] == 1
    # cited IDs must be among the answer's sources or attached cards: QC01 valid, ZZ99 invalid
    assert (s["answers_with_valid_citations"], s["answers_with_citations"]) == (1, 2)
    rows = {r["id"]: r for r in out["rows"]}
    assert rows["A01"]["hit_at_4"] and rows["A01"]["rank"] == 2 and not rows["A01"]["refused"]
    assert rows["A01"]["answer"] == "Costs matter [QC01]." and rows["A01"]["citations"] == ["QC01"]


def test_score_results_questions():
    from tradelens import rag_scoring

    rq = [{"id": "R1", "question": "r1"}, {"id": "R2", "question": "r2"}]
    answers = {
        "r1": ("llm", "Sharpe 0.85 [TL-RESULTS-P1-TEST].", [], {"TL-RESULTS-P1-TEST": CARD}),
        "r2": ("llm", "Sharpe 0.99 [TL-RESULTS-P1-TEST].", [], {"TL-RESULTS-P1-TEST": CARD}),
    }
    out = rag_scoring.score_results_questions(rq, _FakePipeline(answers))
    assert [r["numeric_match"] for r in out["rows"]] == [True, False]
    assert out["summary"] == {"numeric_match": 1, "n": 2}


def test_grading_sheet_has_rubric_columns_and_empty_grades(tmp_path):
    from tradelens import rag_scoring

    out = rag_scoring.score_questions(QUESTIONS, _FakePipeline(ANSWERS), _retrieve, k=4)
    path = tmp_path / "grades.csv"
    rag_scoring.write_grading_sheet(QUESTIONS, out["rows"], path)
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert list(rows[0]) == ["id", "question", "key_points", "mode", "answer", "citations", "grade", "notes"]
    assert [r["id"] for r in rows] == ["A01", "A02", "U01", "U02"]
    assert rows[0]["key_points"] == "k1 | k2" and all(r["grade"] == "" for r in rows)
    assert set(rag_scoring.GRADES) == {"correct", "partial", "wrong", "invented_number"}


def test_results_questions_file_is_doc04_verbatim():
    doc = (REPO / "docs/research/04_evaluation_roadmap_handoff.md").read_text(encoding="utf-8")
    qs = yaml.safe_load((REPO / CFG["eval"]["results_questions"]).read_text(encoding="utf-8"))["questions"]
    assert [q["id"] for q in qs] == ["R1", "R2", "R3", "R4", "R5"]
    for q in qs:
        assert f'{q["id"]} "{q["question"]}"' in doc


# ---------- T8.4 classifier T1–T8 (AC8.4) ----------

CLASSES = CFG["intents"]["classes"]


def _df(rows):
    return pd.DataFrame(rows, columns=["id", "text", "label"])


def test_classifier_table_reports_t1_t2_t3_per_model():
    from tradelens import classifier_eval

    t1 = _df([("s1", "a", "momentum_trend"), ("s2", "b", "out_of_scope")])
    hard = _df([("h1", "c", "out_of_scope"), ("h2", "d", "mean_reversion"), ("h3", "e", "out_of_scope")])
    models = {
        "perfect": lambda texts: [
            {
                "a": "momentum_trend",
                "b": "out_of_scope",
                "c": "out_of_scope",
                "d": "mean_reversion",
                "e": "out_of_scope",
            }[t]
            for t in texts
        ],
        "always_oos": lambda texts: ["out_of_scope"] * len(texts),
    }
    table = classifier_eval.classifier_table(models, t1, hard, CLASSES).set_index("model")
    assert table.loc["perfect", "t1_accuracy"] == 1.0 and table.loc["perfect", "t2_macro_f1"] == 1.0
    assert table.loc["always_oos", "t3_oos_recall"] == 1.0
    assert table.loc["always_oos", "t1_accuracy"] == 0.5
    assert list(table.columns[:5]) == ["t1_accuracy", "t1_macro_f1", "t2_macro_f1", "t3_oos_recall", "t2_n"]


def test_classifier_table_without_hard_set_leaves_t2_empty():
    from tradelens import classifier_eval

    t1 = _df([("s1", "a", "momentum_trend")])
    table = classifier_eval.classifier_table({"m": lambda texts: ["momentum_trend"]}, t1, None, CLASSES)
    assert table.loc[0, "t1_accuracy"] == 1.0 and pd.isna(table.loc[0, "t2_macro_f1"])


def test_error_sheet_lists_only_errors_with_an_empty_label_column(tmp_path):
    from tradelens import classifier_eval

    hard = _df([("h1", "c", "out_of_scope"), ("h2", "d", "mean_reversion")])
    path = tmp_path / "errors.csv"
    classifier_eval.write_error_sheet(hard, ["out_of_scope", "momentum_trend"], path)
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert rows == [{"id": "h2", "text": "d", "label": "mean_reversion", "pred": "momentum_trend", "error_type": ""}]
    assert set(classifier_eval.ERROR_TYPES) == {"model_error", "ambiguous"}


# ---------- test-run CLI refuses before the freeze ----------


@pytest.mark.parametrize("name", ["quant", "rag", "classifier"])
def test_run_test_eval_refuses_without_freeze(name, tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "FREEZE"}
    out = subprocess.run(
        [sys.executable, "scripts/run_test_eval.py", name],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert out.returncode == 2, out.stderr
    assert "sealed" in out.stderr.lower()
    assert not list((REPO / CFG["eval"]["results_dir"]).glob(f"{name}_*.json"))


def test_run_test_eval_cli_lists_the_three_runs():
    out = subprocess.run(
        [sys.executable, "scripts/run_test_eval.py", "--help"], cwd=REPO, capture_output=True, text=True, timeout=60
    )
    assert out.returncode == 0
    for name in ("quant", "rag", "classifier"):
        assert name in out.stdout


# ---------- M8 adversarial review fixes ----------


def test_freeze_answer_is_required_not_just_the_env_flag(tmp_path):
    from tradelens import testrun

    (tmp_path / "coord").mkdir()
    questions = tmp_path / "coord/QUESTIONS.md"
    questions.write_text("## Q9 — Freeze (blocks: T8.2)\n\n**Answer:**\n", encoding="utf-8")
    with pytest.raises(testrun.RerunRefused, match="freeze"):
        testrun.require_freeze_answer(root=tmp_path)
    questions.write_text("## Q9 — Freeze (blocks: T8.2)\n\n**Answer:** freeze (owner, 11 Dec 2026)\n", encoding="utf-8")
    testrun.require_freeze_answer(root=tmp_path)


def test_test_run_refuses_a_redirected_ledger(tmp_path, monkeypatch):
    import copy

    from tradelens import testrun

    monkeypatch.setenv("FREEZE", "1")
    other = copy.deepcopy(CFG)
    other["eval"]["test_run_log"] = "elsewhere/fresh.jsonl"
    with pytest.raises(testrun.RerunRefused, match="config"):
        testrun.start(other, "quant", root=_root(tmp_path))


@pytest.mark.parametrize(
    "line",
    [
        "- Re-run approved: rag",  # no owner and reason
        "- Re-run approved: rag-draft (owner, reason: x)",  # different name
    ],
)
def test_rerun_approval_line_needs_the_exact_name_owner_and_reason(line, tmp_path, monkeypatch):
    from tradelens import testrun

    monkeypatch.setenv("FREEZE", "1")
    monkeypatch.setenv("TRADELENS_RERUN", "rag")
    root = _root(tmp_path)
    testrun.finish(CFG, testrun.start(CFG, "rag", root=root), {}, root=root)
    with (root / "coord/DECISIONS.md").open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    with pytest.raises(testrun.RerunRefused):
        testrun.start(CFG, "rag", root=root)


@pytest.mark.parametrize(
    ("script", "module", "func"), [("run_results", "results", "run_results"), ("run_regimes", "regimes", "run_regimes")]
)
def test_standalone_scripts_never_run_the_test_split(script, module, func, monkeypatch, capsys):
    """In-process with the runner stubbed out: this test must never compute anything on the sealed split."""
    import importlib

    sys.path.insert(0, str(REPO / "scripts"))
    cli = importlib.import_module(script)
    target = importlib.import_module(f"tradelens.{module}")

    def forbidden(*args, **kwargs):
        raise AssertionError("the test split must not be computed outside run_test_eval.py")

    monkeypatch.setattr(target, func, forbidden)
    monkeypatch.setenv("FREEZE", "1")
    monkeypatch.setattr(sys, "argv", [f"{script}.py", "--splits", "test"])
    assert cli.main() == 2
    assert "run_test_eval.py" in capsys.readouterr().err


def test_outage_is_not_a_correct_refusal():
    from tradelens import rag_scoring

    class Outage(_FakePipeline):
        def answer(self, question):
            import dataclasses

            r = super().answer(question)
            return dataclasses.replace(r, reason="retrieval_unavailable") if r.mode == "refused" else r

    out = rag_scoring.score_questions(QUESTIONS, Outage(ANSWERS), _retrieve, k=4)
    assert out["summary"]["correct_refusals"] == 0 and out["summary"]["errors"] == 2


def test_t2_macro_f1_averages_over_the_gold_classes_only():
    from tradelens import classifier_eval

    t1 = _df([("s1", "a", "momentum_trend")])
    hard = _df([("h1", "c", "out_of_scope"), ("h2", "d", "mean_reversion")])
    stray = {"a": "momentum_trend", "c": "out_of_scope", "d": "volume_orderflow"}  # a class absent from gold
    shy = {"a": "momentum_trend", "c": "out_of_scope", "d": "momentum_trend"}  # also wrong
    models = {"stray": lambda t: [stray[x] for x in t], "shy": lambda t: [shy[x] for x in t]}
    table = classifier_eval.classifier_table(models, t1, hard, CLASSES).set_index("model")
    assert table.loc["stray", "t2_macro_f1"] == table.loc["shy", "t2_macro_f1"] == pytest.approx(0.5)


def test_grading_sheet_is_per_run_and_never_overwritten(tmp_path):
    from tradelens import rag_scoring

    out = rag_scoring.score_questions(QUESTIONS, _FakePipeline(ANSWERS), _retrieve, k=4)
    path = rag_scoring.grading_sheet_path(tmp_path, "20261212T100000Z")
    assert path.name == "rag_grading_20261212T100000Z.csv"
    rag_scoring.write_grading_sheet(QUESTIONS, out["rows"], path)
    with pytest.raises(FileExistsError):
        rag_scoring.write_grading_sheet(QUESTIONS, out["rows"], path)


@pytest.mark.parametrize("name", ["quant", "rag"])
def test_test_runs_write_cards_chunks_and_index_into_their_own_archive(name):
    """Held-out cards, chunks and index must never overwrite the shared artifacts the app and dev evals read."""
    import copy

    sys.path.insert(0, str(REPO / "scripts"))
    import run_test_eval

    original = copy.deepcopy(CFG)
    run = {"name": name, "timestamp": "20261212T100000Z"}
    archived = run_test_eval.archive_cfg(CFG, run)
    assert CFG == original  # the shared config is not mutated
    archive = Path(CFG["eval"]["results_dir"]) / f"{name}_{run['timestamp']}"
    for path in (
        archived["cards"]["dir"],
        archived["retrieval"]["chunks_path"],
        archived["retrieval"]["index_path"],
        archived["results"]["dir"],
        archived["regimes"]["dir"],
    ):
        assert Path(path).is_relative_to(archive), path
