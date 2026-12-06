"""Confidence intervals and paired comparisons for classifier evaluation."""

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm
from sklearn.metrics import f1_score

_COLUMNS = [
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


def wilson_interval(k, n, level=0.95):
    """Return the two-sided Wilson score interval for k successes in n trials."""
    if n == 0:
        raise ValueError("A Wilson interval requires at least one trial")
    p = k / n
    z = norm.ppf((1 + level) / 2)
    denominator = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denominator
    half_width = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    lo = 0.0 if k == 0 else float(max(0.0, centre - half_width))
    hi = 1.0 if k == n else float(min(1.0, centre + half_width))
    return lo, hi


def bootstrap_macro_f1(gold, pred, labels, n_boot, seed, level=0.95):
    """Return macro-F1 and a percentile interval from paired row resamples."""
    gold, pred = np.asarray(gold), np.asarray(pred)
    rng = np.random.default_rng(seed)

    def score(y_true, y_pred):
        return f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)

    point = score(gold, pred)
    scores = np.empty(n_boot)
    for i in range(n_boot):
        rows = rng.integers(len(gold), size=len(gold))
        scores[i] = score(gold[rows], pred[rows])
    tail = (1 - level) / 2
    lo, hi = np.quantile(scores, [tail, 1 - tail])
    return float(point), float(lo), float(hi)


def mcnemar(gold, a, b):
    """Compare two models' correctness on the same rows with an exact test."""
    gold = np.asarray(gold)
    a_right = np.asarray(a) == gold
    b_right = np.asarray(b) == gold
    a_only = np.count_nonzero(a_right & ~b_right)
    b_only = np.count_nonzero(b_right & ~a_right)
    discordant = a_only + b_only
    p_value = binomtest(min(a_only, b_only), discordant, 0.5).pvalue if discordant else 1.0
    return {"a_only": a_only, "b_only": b_only, "p_value": p_value}


def classifier_intervals(gold, preds_by_model, n_boot, seed, level, reference):
    """Summarize hard-set uncertainty and compare models against the reference."""
    gold = np.asarray(gold)
    labels = sorted(set(gold))
    is_oos = gold == "out_of_scope"
    n_oos = np.count_nonzero(is_oos)
    reference_preds = preds_by_model[reference] if reference is not None else None
    rows = []
    for model, pred in preds_by_model.items():
        point, f1_lo, f1_hi = bootstrap_macro_f1(gold, pred, labels, n_boot, seed, level)
        correct = np.asarray(pred) == gold
        n_correct = np.count_nonzero(correct)
        acc_lo, acc_hi = wilson_interval(n_correct, len(gold), level)
        oos_correct = np.count_nonzero(correct & is_oos)
        oos_lo, oos_hi = wilson_interval(oos_correct, n_oos, level) if n_oos else (np.nan, np.nan)
        p_value = (
            mcnemar(gold, pred, reference_preds)["p_value"]
            if reference_preds is not None and model != reference
            else np.nan
        )
        rows.append(
            {
                "model": model,
                "macro_f1": point,
                "macro_f1_lo": f1_lo,
                "macro_f1_hi": f1_hi,
                "accuracy": n_correct / len(gold),
                "accuracy_lo": acc_lo,
                "accuracy_hi": acc_hi,
                "oos_recall": oos_correct / n_oos if n_oos else np.nan,
                "oos_recall_lo": oos_lo,
                "oos_recall_hi": oos_hi,
                "oos_n": n_oos,
                "mcnemar_vs_reference_p": p_value,
            }
        )
    return pd.DataFrame(rows, columns=_COLUMNS)
