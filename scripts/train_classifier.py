"""Fine-tune over configured seeds and time the seed-42 checkpoint on CPU."""

import json
import sys

from tradelens import intent_models as im
from tradelens.config import _REPO_ROOT, load_config
from tradelens.data import sha256_file


def main() -> int:
    cfg = load_config()
    try:
        train, val = im.load_validation_data(cfg)
        dataset_sha256 = sha256_file(_REPO_ROOT / cfg["intents"]["dataset"])
        texts = im.latency_queries(val, 48, im.CHECKPOINT_SEED)
    except (FileNotFoundError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1

    settings = cfg["classifier"]
    model_dir = _REPO_ROOT / settings["model_dir"]
    rows = []
    for seed in settings["seeds"]:
        print(f"Fine-tuning seed {seed}", flush=True)
        out_dir = model_dir if seed == im.CHECKPOINT_SEED else None
        result = im.finetune(train, val, cfg, seed, out_dir=out_dir)
        if out_dir is not None:
            im.write_checkpoint_meta(out_dir, im.checkpoint_meta(cfg, dataset_sha256, seed))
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
    classifier.predict(texts[0])  # Warm up the loaded model before timing.
    latency = im.measure_latency(classifier.predict, texts, repeats=1)
    classes = cfg["intents"]["classes"]
    latency.update(
        {
            "device": "cpu",
            "seed": im.CHECKPOINT_SEED,
            "split": "val",
            "target_ms": settings["latency_target_ms"],
            "per_class_counts": dict.fromkeys(classes, len(texts) // len(classes)),
        }
    )
    latency_path = path.with_name("latency.json")
    latency_path.write_text(json.dumps(latency, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(latency_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
