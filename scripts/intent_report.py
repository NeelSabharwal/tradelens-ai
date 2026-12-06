"""Report validation confusion matrices, per-class scores, and the data-size curve."""

import json
import sys

from tradelens import intent_models as im
from tradelens.config import _REPO_ROOT, load_config


def _best_baseline(out_dir, provenance):
    path = out_dir / "baselines_val.json"
    if not path.is_file():
        raise FileNotFoundError("run `make intent-baselines` to produce the baseline scores")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if any(payload["provenance"][key] != provenance[key] for key in ("config_hash", "dataset_sha256")):
        raise ValueError("run `make intent-baselines` to refresh scores for the current config and dataset")
    return max((row for row in payload["rows"] if row["split"] == "val"), key=lambda row: row["macro_f1"])


def _plot_confusion(rows, classes, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import ConfusionMatrixDisplay

    fig, axes = plt.subplots(1, len(rows), figsize=(15, 6), layout="constrained")
    for row, ax in zip(rows, axes, strict=True):
        title = row["model"]
        if "prompt_model" in row:
            title += f" · {row['prompt_model']} · {row['shots_per_class']}-shot"
        matrix = np.asarray(row["confusion"])
        ConfusionMatrixDisplay(matrix, display_labels=classes).plot(
            ax=ax, cmap="Blues", colorbar=False, xticks_rotation=45
        )
        ax.set_title(title)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    cfg = load_config()
    try:
        train, val = im.load_validation_data(cfg)
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1

    settings = cfg["classifier"]
    classes = cfg["intents"]["classes"]
    out_dir = _REPO_ROOT / settings["out_dir"]
    model_dir = _REPO_ROOT / settings["model_dir"]
    try:
        provenance = im.results_provenance(cfg)
        baseline = _best_baseline(out_dir, provenance)
        if not (model_dir / "config.json").is_file():
            raise FileNotFoundError("run `make classifier` to produce the seed-42 model")
        im.check_checkpoint_meta(model_dir, cfg, provenance["dataset_sha256"])
    except (FileNotFoundError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1

    seed = im.CHECKPOINT_SEED
    classifier = im.IntentClassifier.load(model_dir)
    predictions, _ = classifier.predict_batch(val["text"])
    scores = im.metrics(val["label"], predictions, classes)
    comparison = [{"model": "FT", "seed": seed, "split": "val", **scores}, baseline]
    rows = [
        {"section": "comparison", **row, **{f"f1_{label}": score["f1"] for label, score in row["per_class"].items()}}
        for row in comparison
    ]

    for size in im.resolve_curve_sizes(settings["curve_sizes"], len(train)):
        sample = im.subsample_groups(train, size, seed)
        print(f"Scoring curve at {size} training rows ({len(sample)} after group sampling)", flush=True)
        tfidf = im.TfidfLR(seed).fit(sample["text"], sample["label"])
        tfidf_scores = im.metrics(val["label"], tfidf.predict(val["text"]), classes)
        result = im.finetune(sample, val, cfg, seed)
        common = {
            "section": "curve",
            "split": "val",
            "seed": seed,
            "curve_size": size,
            "train_rows": len(sample),
            "train_groups": sample["group_id"].nunique(),
        }
        rows.extend(
            [
                {"model": "B2", **common, **tfidf_scores},
                {"model": "FT", **common, "best_epoch": result["best_epoch"], **result["val_metrics"]},
            ]
        )

    path = im.write_results_table(rows, cfg, "report_val")
    _plot_confusion(comparison, classes, out_dir / "confusion_val.png")
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
