"""Fine-tune over configured seeds and time the seed-42 checkpoint on CPU."""

import sys

import measure_latency

from tradelens import intent_models as im
from tradelens.config import _REPO_ROOT, load_config
from tradelens.data import sha256_file


def main() -> int:
    cfg = load_config()
    try:
        train, val = im.load_validation_data(cfg)
        dataset_sha256 = sha256_file(_REPO_ROOT / cfg["intents"]["dataset"])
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

    return measure_latency.main()


if __name__ == "__main__":
    raise SystemExit(main())
