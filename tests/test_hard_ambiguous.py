"""Owner-approved (5 Dec 2026) ambiguous hard-set questions: sealed like the hard set, scored separately.

A question in `data/intents/hard_ambiguous.csv` has two acceptable labels. It counts as correct when the prediction is
either one, reported as its own accuracy (n = rows) next to the T2 metrics, never merged into T2 macro-F1.
Nothing here reads the sealed rows: fixtures only, plus the header bytes.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tradelens import classifier_eval, guard, intents
from tradelens.config import load_config

REPO = Path(__file__).resolve().parents[1]
CFG = load_config()
CLASSES = CFG["intents"]["classes"]


def test_config_names_the_ambiguous_file_and_columns():
    assert CFG["intents"]["hard_ambiguous"] == "data/intents/hard_ambiguous.csv"
    assert CFG["intents"]["hard_ambiguous_columns"] == ["id", "text", "label_a", "label_b"]


def test_ambiguous_file_header_matches_config():
    """Reads the header bytes only, never a row."""
    expected = ",".join(CFG["intents"]["hard_ambiguous_columns"]) + "\n"
    with open(REPO / CFG["intents"]["hard_ambiguous"], "rb", buffering=0) as f:
        header = f.read(len(expected.encode()))
    assert header.decode("utf-8") == expected


def test_ambiguous_loader_refuses_without_freeze(monkeypatch):
    monkeypatch.delenv("FREEZE", raising=False)
    with pytest.raises(guard.SealedSplitError):
        intents.load_held_out_ambiguous(CFG)


def test_only_intents_module_may_reference_the_ambiguous_set():
    """Training and tuning code cannot read it: no other module or script names the file or its config key."""
    offenders = []
    for path in list((REPO / "src").rglob("*.py")) + list((REPO / "scripts").rglob("*.py")):
        if path.name == "intents.py":
            continue
        src = path.read_text(encoding="utf-8")
        if "hard_ambiguous" in src or re.search(r"""\[["']hard_ambiguous["']\]""", src):
            offenders.append(str(path.relative_to(REPO)))
    assert offenders == [], offenders


def _df(rows, columns):
    return pd.DataFrame(rows, columns=columns)


T1 = _df([("s1", "a", "momentum_trend"), ("s2", "b", "out_of_scope")], ["id", "text", "label"])
HARD = _df([("h1", "c", "out_of_scope"), ("h2", "d", "mean_reversion")], ["id", "text", "label"])
AMBIG = _df(
    [
        ("x1", "e", "momentum_trend", "volatility_regime"),
        ("x2", "f", "volume_orderflow", "momentum_trend"),
        ("x3", "g", "mean_reversion", "backtest_methodology"),
    ],
    ["id", "text", "label_a", "label_b"],
)
PREDS = {"a": "momentum_trend", "b": "out_of_scope", "c": "out_of_scope", "d": "mean_reversion"}
PREDS |= {"e": "volatility_regime", "f": "volume_orderflow", "g": "out_of_scope"}  # x1 via label_b, x2 via label_a


def test_either_label_accuracy():
    preds = ["volatility_regime", "volume_orderflow", "out_of_scope"]
    assert classifier_eval.either_label_accuracy(AMBIG, preds) == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        classifier_eval.either_label_accuracy(AMBIG, preds[:2])


def test_table_reports_either_label_accuracy_separately_from_t2():
    model = {"m": lambda texts: [PREDS[t] for t in texts]}
    without = classifier_eval.classifier_table(model, T1, HARD, CLASSES).set_index("model")
    with_amb = classifier_eval.classifier_table(model, T1, HARD, CLASSES, ambiguous=AMBIG).set_index("model")
    assert with_amb.loc["m", "t2_either_accuracy"] == pytest.approx(2 / 3)
    assert with_amb.loc["m", "t2_either_n"] == 3
    # the headline T2 metrics are computed on the single-label hard set only
    for column in ("t1_accuracy", "t1_macro_f1", "t2_macro_f1", "t3_oos_recall", "t2_n"):
        assert with_amb.loc["m", column] == without.loc["m", column], column
    assert np.isnan(without.loc["m", "t2_either_accuracy"]) and without.loc["m", "t2_either_n"] == 0


def test_texts_are_scored_in_one_batch_in_fixed_order():
    """T1, then hard, then ambiguous, so the runner can slice the hard predictions for the T8 error sheet."""
    seen = []

    def model(texts):
        seen.append(list(texts))
        return [PREDS[t] for t in texts]

    classifier_eval.classifier_table({"m": model}, T1, HARD, CLASSES, ambiguous=AMBIG)
    assert seen == [["a", "b", "c", "d", "e", "f", "g"]]  # T1, then hard, then ambiguous: one batch, fixed order
