"""Score the local Ollama prompt comparisons on validation questions."""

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

    classes = cfg["intents"]["classes"]
    rows = []
    for tag in cfg["classifier"].get("compare_prompt_ollama", []):
        if not im.ollama_available(tag):
            print(f"Ollama unavailable for {tag}.", file=sys.stderr)
            continue
        generate = im.ollama_generate_fn(tag, cfg)
        for shots_per_class, shots in [(0, None), (1, train)]:
            model = im.PromptClassifier(generate, cfg, shots=shots)
            scores = im.metrics(val["label"], model.predict(val["text"]), classes)
            rows.append(
                {
                    "model": "CMP B4",
                    "prompt_model": f"ollama:{tag}",
                    "shots_per_class": shots_per_class,
                    "split": "val",
                    **scores,
                }
            )

    if not rows:
        return 1
    print(im.write_results_table(rows, cfg, "prompt7b_val"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
