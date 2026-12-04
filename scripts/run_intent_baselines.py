"""Fit the intent baselines and score them on validation questions."""

import sys

from tradelens import intent_models as im
from tradelens.config import load_config


def main() -> int:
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

    for name, model in [
        ("B0", im.MajorityBaseline()),
        ("B1", im.KeywordBaseline(cfg)),
        ("B2", im.TfidfLR(seed)),
        ("B3", im.FrozenEncoderLR(im.distilbert_cls_features(cfg), seed)),
    ]:
        model.fit(train["text"], train["label"])
        scores = im.metrics(val["label"], model.predict(val["text"]), classes)
        rows.append({"model": name, "split": "val", "seed": seed, **scores})

    for model_name in settings["prompt_models"]:
        generate = im.qwen_generate_fn(model_name, cfg)
        for n_shots, shots in [(0, None), (1, train)]:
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
