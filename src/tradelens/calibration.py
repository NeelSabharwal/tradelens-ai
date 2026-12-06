"""Temperature scaling and reliability metrics for classifier evaluation."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp


def softmax(logits, temperature):
    """Convert logits to probabilities after scaling by a positive temperature."""
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    scores = np.exp(shifted / temperature)
    return scores / scores.sum(axis=-1, keepdims=True)


def _bin_stats(probs, labels, n_bins):
    probs = np.asarray(probs)
    edges = np.arange(n_bins + 1) / n_bins
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == np.asarray(labels)
    bins = np.searchsorted(edges[1:], confidence, side="left")
    counts = np.bincount(bins, minlength=n_bins)
    nonempty = counts > 0
    avg_confidence, accuracy = (
        np.divide(
            np.bincount(bins, weights=values, minlength=n_bins),
            counts,
            out=np.full(n_bins, np.nan),
            where=nonempty,
        )
        for values in (confidence, correct)
    )
    return edges, counts, avg_confidence, accuracy


def ece(probs, labels, n_bins=10):
    """Return expected calibration error with right-closed, equal-width bins."""
    _, counts, confidence, accuracy = _bin_stats(probs, labels, n_bins)
    n = counts.sum()
    return float(np.nansum(counts * np.abs(accuracy - confidence)) / n) if n else float("nan")


def reliability_table(probs, labels, n_bins):
    """Summarize confidence and accuracy for each bin, including empty bins."""
    import pandas as pd

    edges, counts, confidence, accuracy = _bin_stats(probs, labels, n_bins)
    return pd.DataFrame(
        {
            "bin": np.arange(1, n_bins + 1),
            "lo": edges[:-1],
            "hi": edges[1:],
            "n": counts,
            "confidence": confidence,
            "accuracy": accuracy,
        }
    )


def fit_temperature(logits, labels, bounds):
    """Fit a temperature by minimizing the mean negative log likelihood."""
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels)
    shifted = logits - logits.max(axis=1, keepdims=True)
    rows = np.arange(len(labels))

    def nll(log_temperature):
        scaled = shifted / np.exp(log_temperature)
        return (logsumexp(scaled, axis=1) - scaled[rows, labels]).mean()

    result = minimize_scalar(nll, bounds=np.log(bounds), method="bounded")
    if not result.success:
        raise ValueError(f"Temperature fit failed: {result.message}")
    return float(np.exp(result.x))


def choose_oos_threshold(probs, labels, classes, target_recall):
    """Choose the largest observed OOS score that meets the recall target."""
    oos = list(classes).index("out_of_scope")
    scores = np.asarray(probs)[:, oos]
    oos_scores = np.sort(scores[np.asarray(labels) == oos])
    n_oos = len(oos_scores)
    if not n_oos:
        raise ValueError("Threshold selection requires out_of_scope examples")
    if not 0 <= target_recall <= 1:
        raise ValueError("target_recall must be between 0 and 1")

    thresholds = np.unique(scores)
    true_positives = n_oos - np.searchsorted(oos_scores, thresholds, side="left")
    recalls = true_positives / n_oos
    selected = np.flatnonzero(recalls >= target_recall)[-1]
    threshold = thresholds[selected]
    return {
        "threshold": float(threshold),
        "recall": float(recalls[selected]),
        "precision": float(true_positives[selected] / np.count_nonzero(scores >= threshold)),
        "n_oos": n_oos,
    }


def reliability_plot(path, table_raw, table_temp):
    """Save a reliability diagram comparing raw and scaled probabilities."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(6, 6), layout="constrained")
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    for table, label in ((table_raw, "Raw"), (table_temp, "Temperature-scaled")):
        populated = table.loc[table["n"] > 0]
        ax.plot(populated["confidence"], populated["accuracy"], marker="o", label=label)
    ax.set(xlabel="Mean confidence", ylabel="Accuracy", xlim=(0, 1), ylim=(0, 1), aspect="equal")
    ax.legend()
    figure.savefig(path, format="png", dpi=150)
