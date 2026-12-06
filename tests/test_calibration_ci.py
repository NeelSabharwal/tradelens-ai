"""EXT-F3 and EXT-M1 (owner, 5 Dec 2026; SPEC §1.1 E2 and the interval rule).

F3: a temperature fitted on val only (NLL), expected calibration error with 10 equal-width bins, a reliability table,
and a val-chosen out_of_scope threshold. The app loads the saved rule through llm.make_classifier only when
`classifier.calibration.apply` is true (owner, 6 Dec 2026); the pipeline and app entry point stay calibration-free.
M1: Wilson intervals for proportions, percentile bootstrap intervals for macro-F1, and McNemar's exact test.
Fixtures only: no model download, never a sealed file.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binomtest

from tradelens import calibration, significance
from tradelens.config import load_config

REPO = Path(__file__).resolve().parents[1]
CFG = load_config()
CLASSES = CFG["intents"]["classes"]


def test_config():
    c = CFG["classifier"]
    assert c["calibration"]["n_bins"] == 10 and c["calibration"]["oos_target_recall"] == 0.90
    assert c["significance"] == {"n_boot": 2000, "seed": 42, "level": 0.95}


# ---------- F3 calibration ----------


def test_softmax_with_temperature():
    logits = np.array([[2.0, 0.0], [0.0, 0.0]])
    p = calibration.softmax(logits, 2.0)
    np.testing.assert_allclose(p[0], np.exp([1.0, 0.0]) / np.exp([1.0, 0.0]).sum())
    np.testing.assert_allclose(p.sum(axis=1), 1.0)


def test_ece_hand_computed():
    probs = np.array([[0.95, 0.05], [0.95, 0.05], [0.55, 0.45], [0.55, 0.45]])
    labels = np.array([0, 1, 0, 0])
    # bin (0.9, 1.0]: conf 0.95, acc 0.5; bin (0.5, 0.6]: conf 0.55, acc 1.0
    expected = 0.5 * abs(0.95 - 0.5) + 0.5 * abs(0.55 - 1.0)
    assert calibration.ece(probs, labels, n_bins=10) == pytest.approx(expected)
    table = calibration.reliability_table(probs, labels, n_bins=10)
    assert list(table.columns) == ["bin", "lo", "hi", "n", "confidence", "accuracy"]
    assert table["n"].sum() == 4 and len(table) == 10


def test_fit_temperature_recovers_an_overconfident_model():
    rng = np.random.default_rng(0)
    n, k = 4000, 3
    true_logits = rng.normal(0, 1.5, (n, k))
    labels = np.array([rng.choice(k, p=calibration.softmax(row[None], 1.0)[0]) for row in true_logits])
    temperature = calibration.fit_temperature(true_logits * 3.0, labels, bounds=(0.05, 20.0))
    assert temperature == pytest.approx(3.0, rel=0.15)
    before = calibration.ece(calibration.softmax(true_logits * 3.0, 1.0), labels)
    after = calibration.ece(calibration.softmax(true_logits * 3.0, temperature), labels)
    assert after < before


def test_oos_threshold_meets_the_recall_target_on_val():
    oos = CLASSES.index("out_of_scope")
    probs = np.full((10, len(CLASSES)), 0.0)
    p_oos = np.array([0.9, 0.8, 0.7, 0.4, 0.3, 0.2, 0.6, 0.1, 0.05, 0.5])
    probs[:, oos] = p_oos
    probs[:, 0] = 1 - p_oos
    labels = np.array([oos, oos, oos, oos, 0, 0, 0, 0, 0, oos])  # OOS rows have p 0.9, 0.8, 0.7, 0.4, 0.5
    out = calibration.choose_oos_threshold(probs, labels, CLASSES, target_recall=0.8)
    # the largest threshold keeping >= 4/5 OOS rows is 0.5 (keeps 0.9, 0.8, 0.7, 0.5)
    assert out["threshold"] == pytest.approx(0.5) and out["recall"] == pytest.approx(0.8)
    assert out["precision"] == pytest.approx(4 / 5)  # 0.6 (a non-OOS row) is also flagged


def test_calibration_is_analysis_only():
    for path in [REPO / "app/app.py", REPO / "src/tradelens/ask.py"]:  # llm.py loads the rule (owner, 6 Dec 2026)
        assert "calibration" not in path.read_text(encoding="utf-8"), path


def test_intent_classifier_exposes_logits():
    from tradelens import intent_models

    assert hasattr(intent_models.IntentClassifier, "logits_batch")


# ---------- M1 intervals and tests ----------


def test_wilson_interval_known_values():
    lo, hi = significance.wilson_interval(16, 19, level=0.95)
    # standard Wilson score interval
    z = 1.959963984540054
    p, n = 16 / 19, 19
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    assert (lo, hi) == pytest.approx((centre - half, centre + half))
    assert significance.wilson_interval(0, 10)[0] == 0.0 and significance.wilson_interval(10, 10)[1] == 1.0
    with pytest.raises(ValueError):
        significance.wilson_interval(1, 0)


def test_bootstrap_macro_f1_interval():
    rng = np.random.default_rng(1)
    gold = rng.choice(CLASSES, 300)
    pred = np.where(rng.random(300) < 0.7, gold, rng.choice(CLASSES, 300))
    point, lo, hi = significance.bootstrap_macro_f1(gold, pred, sorted(set(gold)), n_boot=300, seed=42)
    assert lo < point < hi and hi - lo < 0.2
    assert significance.bootstrap_macro_f1(gold, pred, sorted(set(gold)), n_boot=300, seed=42) == (point, lo, hi)


def test_mcnemar_exact():
    gold = ["a"] * 20
    a = ["a"] * 15 + ["b"] * 5  # model A wrong on the last 5
    b = ["a"] * 10 + ["b"] * 8 + ["a"] * 2  # model B wrong on rows 10-17
    out = significance.mcnemar(gold, a, b)
    # discordant: A right & B wrong = rows 10-14 (5); A wrong & B right = rows 18-19 (2)
    assert out["a_only"] == 5 and out["b_only"] == 2
    assert out["p_value"] == pytest.approx(binomtest(2, 7, 0.5).pvalue)
    assert significance.mcnemar(gold, a, a)["p_value"] == 1.0


def test_interval_table_for_the_classifier_payload():
    gold = ["out_of_scope", "momentum_trend", "out_of_scope", "mean_reversion"]
    preds = {
        "FT 42": ["out_of_scope", "momentum_trend", "momentum_trend", "mean_reversion"],
        "B2": ["momentum_trend", "momentum_trend", "out_of_scope", "momentum_trend"],
    }
    table = significance.classifier_intervals(gold, preds, n_boot=200, seed=42, level=0.95, reference="FT 42")
    assert list(table.columns) == [
        "model",
        "macro_f1",
        "macro_f1_lo",
        "macro_f1_hi",
        "accuracy",
        "accuracy_lo",
        "accuracy_hi",
        "oos_recall",
        "oos_recall_lo",
        "oos_recall_hi",
        "oos_n",
        "mcnemar_vs_reference_p",
    ]
    row = table.set_index("model").loc["FT 42"]
    assert row["oos_n"] == 2 and row["oos_recall"] == pytest.approx(0.5)
    assert np.isnan(row["mcnemar_vs_reference_p"])  # the reference itself


def test_frozen_classifier_run_reports_intervals_and_calibration():
    src = (REPO / "scripts/run_test_eval.py").read_text(encoding="utf-8")
    assert "significance.classifier_intervals(" in src
    assert "calibration.ece(" in src and '"calibration"' in src


def test_target_e2():
    from tradelens import targets

    by_id = {t["id"]: t for t in targets.TARGETS}
    ok = {"summary": {"calibration": {"ece_raw": 0.12, "ece_temperature": 0.06, "temperature": 1.4}}}
    assert by_id["clf_ece"]["source"] == "classifier"
    assert by_id["clf_ece"]["check"](ok) is True
    worse = {"summary": {"calibration": {"ece_raw": 0.05, "ece_temperature": 0.07, "temperature": 0.9}}}
    assert by_id["clf_ece"]["check"](worse) is False
    assert by_id["clf_ece"]["check"]({"summary": {}}) is None


def test_target_e1_outsider():
    """SPEC §1.1 E1: FT seed mean on the outsider set, macro-F1 ≥ 0.70 and OOS recall ≥ 0.80."""
    from tradelens import targets

    by_id = {t["id"]: t for t in targets.TARGETS}
    assert by_id["clf_outsider"]["source"] == "classifier"

    def payload(f1s, recalls):
        rows = [
            {"model": f"FT seed {s}", "o_macro_f1": f, "o_oos_recall": r}
            for s, f, r in zip((42, 43, 44), f1s, recalls, strict=True)
        ]
        return {"table": [{"model": "B0", "o_macro_f1": 0.99, "o_oos_recall": 1.0}, *rows]}

    assert by_id["clf_outsider"]["check"](payload([0.72, 0.70, 0.71], [0.80, 0.85, 0.80])) is True
    assert by_id["clf_outsider"]["check"](payload([0.72, 0.60, 0.71], [0.90, 0.90, 0.90])) is False  # mean F1 0.677
    assert by_id["clf_outsider"]["check"](payload([0.90, 0.90, 0.90], [0.70, 0.80, 0.80])) is False  # mean recall 0.767
    assert by_id["clf_outsider"]["check"]({"table": []}) is None
