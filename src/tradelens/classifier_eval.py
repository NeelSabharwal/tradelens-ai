"""Compare intent classifiers on supplied evaluation data."""

from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd

from tradelens import intent_models

ERROR_TYPES = ("model_error", "ambiguous")


def classifier_table(
    models: dict[str, Callable[[list[str]], list[str]]],
    t1: pd.DataFrame,
    hard: pd.DataFrame | None,
    classes: Sequence[str],
) -> pd.DataFrame:
    """Score T1, T2, and out-of-scope recall for each model."""
    columns = ["model", "t1_accuracy", "t1_macro_f1", "t2_macro_f1", "t3_oos_recall", "t2_n"]
    per_class = [f"f1_{label}" for label in classes]
    t1_texts = t1["text"].tolist()
    hard_texts = [] if hard is None else hard["text"].tolist()
    texts = t1_texts + hard_texts
    rows = []
    for name, predict in models.items():
        predictions = predict(texts)
        if len(predictions) != len(texts):
            raise ValueError(f"{name} returned a different number of predictions than texts")
        t1_scores = intent_models.metrics(t1["label"], predictions[: len(t1_texts)], classes)
        row = {
            "model": name,
            "t1_accuracy": t1_scores["accuracy"],
            "t1_macro_f1": t1_scores["macro_f1"],
            "t2_macro_f1": float("nan"),
            "t3_oos_recall": float("nan"),
            "t2_n": len(hard_texts),
            **dict.fromkeys(per_class, float("nan")),
        }
        if hard_texts:
            hard_preds = predictions[len(t1_texts) :]
            # Average over classes present in the labels or predictions.
            observed = set(hard["label"]).union(hard_preds)
            active = [label for label in classes if label in observed]
            scores = intent_models.metrics(hard["label"], hard_preds, active)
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
