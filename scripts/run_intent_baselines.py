"""Fit the intent baselines and score them on validation questions."""

import argparse
import sys

from tradelens import intent_models as im
from tradelens.config import load_config


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prompt-run",
        action="append",
        metavar="MODEL:SHOTS",
        help="run only these prompt baselines (e.g. Qwen/Qwen2.5-1.5B-Instruct:1); default: every model, 0 and 1 shot",
    )
    args = parser.parse_args(argv)
    only = None if not args.prompt_run else {(m, int(n)) for m, n in (r.rsplit(":", 1) for r in args.prompt_run)}
    cfg = load_config()
    try:
        train, val = im.load_validation_data(cfg)
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1

    settings = cfg["classifier"]
    classes = cfg["intents"]["classes"]
    seed = cfg["intents"]["split"]["seed"]
    rows = []

    for name, model in im.fitted_baselines(cfg, train):
        scores = im.metrics(val["label"], model.predict(val["text"]), classes)
        rows.append({"model": name, "split": "val", "seed": seed, **scores})

    for model_name in settings["prompt_models"]:
        runs = [(n, s) for n, s in [(0, None), (1, train)] if only is None or (model_name, n) in only]
        if not runs:
            continue
        generate = im.qwen_generate_fn(model_name, cfg)
        for n_shots, shots in runs:
            model = im.PromptClassifier(generate, cfg, shots=shots)
            scores = im.metrics(val["label"], model.predict(val["text"]), classes)
            rows.append(
                {"model": "B4", "prompt_model": model_name, "shots_per_class": n_shots, "split": "val", **scores}
            )
        del model, generate

    print(im.write_results_table(rows, cfg, "baselines_val"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
