"""Fine-tune over configured seeds and time the seed-42 checkpoint on CPU."""

import json
import sys

from tradelens import intent_models as im
from tradelens.config import _REPO_ROOT, load_config


def main() -> int:
    cfg = load_config()
    try:
        train, val = im.load_validation_data(cfg)
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1

    settings = cfg["classifier"]
    model_dir = _REPO_ROOT / settings["model_dir"]
    rows = []
    for seed in settings["seeds"]:
        print(f"Fine-tuning seed {seed}", flush=True)
        result = im.finetune(train, val, cfg, seed, out_dir=model_dir if seed == 42 else None)
        rows.append(
            {
                "model": "FT",
                "split": "val",
                "seed": seed,
                "best_epoch": result["best_epoch"],
                "history": result["history"],
                **result["val_metrics"],
            }
        )

    summary = {"model": "FT", "split": "val", "summary": "mean ± sd"}
    for key in ("accuracy", "macro_f1", "oos_recall"):
        stats = im.mean_sd(rows, key)
        summary.update({f"{key}_mean": stats["mean"], f"{key}_sd": stats["sd"]})
    path = im.write_results_table([*rows, summary], cfg, "finetune_val")
    print(path)

    classifier = im.IntentClassifier.load(model_dir)
    texts = val["text"].head(50).tolist()
    classifier.predict(texts[0])  # Warm up the loaded model before timing.
    latency = im.measure_latency(classifier.predict, texts, repeats=1)
    latency.update({"device": "cpu", "seed": 42, "split": "val", "target_ms": settings["latency_target_ms"]})
    latency_path = path.with_name("latency.json")
    latency_path.write_text(json.dumps(latency, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(latency_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
