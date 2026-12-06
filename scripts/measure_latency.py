"""Time the saved seed-42 checkpoint on CPU over a fixed, class-balanced set of val questions (AC4.7)."""

import json
import sys

import torch

from tradelens import intent_models as im
from tradelens.config import _REPO_ROOT, load_config
from tradelens.data import sha256_file


def main() -> int:
    cfg = load_config()
    settings = cfg["classifier"]
    try:
        _, val = im.load_validation_data(cfg)
        model_dir = _REPO_ROOT / im.target_settings(cfg)["model_dir"]
        im.check_intent_checkpoint(model_dir, cfg, sha256_file(_REPO_ROOT / cfg["intents"]["dataset"]))
    except (FileNotFoundError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1

    # Single-query inference: many intra-op threads oversubscribe small CPUs (WSL: ~250 ms at 16 vs ~11 ms at 4).
    torch.set_num_threads(settings["inference_threads"])
    texts = im.latency_queries(val, 48, im.CHECKPOINT_SEED)
    classifier = im.load_intent_classifier(model_dir, cfg)
    classifier.predict(texts[0])  # warm-up
    latency = im.measure_latency(classifier.predict, texts, repeats=1)
    classes = cfg["intents"]["classes"]
    latency.update(
        {
            "device": "cpu",
            "threads": settings["inference_threads"],
            "seed": im.CHECKPOINT_SEED,
            "split": "val",
            "target_ms": settings["latency_target_ms"],
            "per_class_counts": dict.fromkeys(classes, len(texts) // len(classes)),
        }
    )
    path = _REPO_ROOT / settings["out_dir"] / "latency.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(latency, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"median {latency['median_ms']:.1f} ms, p95 {latency['p95_ms']:.1f} ms ({path})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
