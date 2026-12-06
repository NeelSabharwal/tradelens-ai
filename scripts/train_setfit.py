"""Train the SetFit (MiniLM) intent classifier on train only, for every configured seed, and score it on val."""

import sys
from time import perf_counter

from tradelens import intent_models as im
from tradelens import model_compare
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

    settings = cfg["intent_model"]
    base_dir = _REPO_ROOT / settings["model_dir"]
    classes = cfg["intents"]["classes"]
    rows = []
    for seed in cfg["classifier"]["seeds"]:
        print(f"Training SetFit seed {seed}", flush=True)
        start = perf_counter()
        model = model_compare.train_setfit(train, cfg, seed, settings["base"])
        train_s = perf_counter() - start
        out_dir = im.checkpoint_path(base_dir, seed)
        model.save_pretrained(str(out_dir))
        im.write_checkpoint_meta(out_dir, im.setfit_checkpoint_meta(cfg, dataset_sha256, seed))
        scores = im.metrics(val["label"], list(model.predict(val["text"].tolist())), classes)
        rows.append({"model": "SetFit", "split": "val", "seed": seed, "train_s": train_s, **scores})

    summary = {"model": "SetFit", "split": "val", "summary": "mean ± sd"}
    for key in ("accuracy", "macro_f1", "oos_recall"):
        stats = im.mean_sd(rows, key)
        summary.update({f"{key}_mean": stats["mean"], f"{key}_sd": stats["sd"]})
    print(im.write_results_table([*rows, summary], cfg, "setfit_val"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
