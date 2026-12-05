"""Compare intent classifiers on supplied evaluation data."""

from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd

from tradelens import intent_models

ERROR_TYPES = ("model_error", "ambiguous")


def either_label_accuracy(ambiguous: pd.DataFrame, preds: Sequence[str]) -> float:
    """Return the fraction of predictions that match either accepted label."""
    if len(preds) != len(ambiguous):
        raise ValueError("The number of predictions must match the number of ambiguous questions")
    if not len(ambiguous):
        return float("nan")
    labels = zip(preds, ambiguous["label_a"], ambiguous["label_b"], strict=True)
    correct = sum(pred in (label_a, label_b) for pred, label_a, label_b in labels)
    return correct / len(ambiguous)


def classifier_table(
    models: dict[str, Callable[[list[str]], list[str]]],
    t1: pd.DataFrame,
    hard: pd.DataFrame | None,
    classes: Sequence[str],
    ambiguous: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Score each model, with either-label accuracy alongside single-label T2 metrics."""
    columns = [
        "model",
        "t1_accuracy",
        "t1_macro_f1",
        "t2_macro_f1",
        "t3_oos_recall",
        "t2_n",
        "t2_either_accuracy",
        "t2_either_n",
    ]
    per_class = [f"f1_{label}" for label in classes]
    t1_texts = t1["text"].tolist()
    hard_texts = [] if hard is None else hard["text"].tolist()
    ambiguous_texts = [] if ambiguous is None or ambiguous.empty else ambiguous["text"].tolist()
    texts = t1_texts + hard_texts + ambiguous_texts
    hard_end = len(t1_texts) + len(hard_texts)
    rows = []
    for name, predict in models.items():
        predictions = predict(texts)
        if len(predictions) != len(texts):
            raise ValueError(f"{name} returned a different number of predictions than texts")
        t1_scores = intent_models.metrics(t1["label"], predictions[: len(t1_texts)], classes)
        either_accuracy = (
            float("nan") if ambiguous is None else either_label_accuracy(ambiguous, predictions[hard_end:])
        )
        row = {
            "model": name,
            "t1_accuracy": t1_scores["accuracy"],
            "t1_macro_f1": t1_scores["macro_f1"],
            "t2_macro_f1": float("nan"),
            "t3_oos_recall": float("nan"),
            "t2_n": len(hard_texts),
            "t2_either_accuracy": either_accuracy,
            "t2_either_n": len(ambiguous_texts),
            **dict.fromkeys(per_class, float("nan")),
        }
        if hard_texts:
            hard_preds = predictions[len(t1_texts) : hard_end]
            gold = hard["label"]
            scores = intent_models.metrics(gold, hard_preds, sorted(set(gold)))
            row.update(t2_macro_f1=scores["macro_f1"], t3_oos_recall=scores["oos_recall"])
            row.update({f"f1_{label}": scores["per_class"].get(label, {}).get("f1", 0.0) for label in classes})
        rows.append(row)
    return pd.DataFrame(rows, columns=[*columns, *per_class])


def write_error_sheet(hard: pd.DataFrame, preds: Sequence[str], path: str | Path) -> None:
    """Write only misclassified rows, ready for the owner's T8 labels."""
    rows = hard[["id", "text", "label"]].assign(pred=list(preds), error_type="")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows.loc[rows["label"].ne(rows["pred"])].to_csv(path, index=False, lineterminator="\n", encoding="utf-8")
