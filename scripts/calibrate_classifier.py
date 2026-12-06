"""Fit the seed-42 checkpoint's temperature on validation rows and report reliability."""

import json

from tradelens import calibration
from tradelens import intent_models as im
from tradelens.config import _REPO_ROOT, load_config


def main() -> int:
    cfg = load_config()
    _, val = im.load_validation_data(cfg)
    settings = cfg["classifier"]
    options = settings["calibration"]
    provenance = im.results_provenance(cfg)
    checkpoint = _REPO_ROOT / settings["model_dir"]
    im.check_checkpoint_meta(checkpoint, cfg, provenance["dataset_sha256"])
    classifier = im.IntentClassifier.load(checkpoint)
    logits = classifier.logits_batch(val["text"])
    labels = [classifier.classes.index(label) for label in val["label"]]

    temperature = calibration.fit_temperature(logits, labels, options["temperature_bounds"])
    raw = calibration.softmax(logits, 1.0)
    scaled = calibration.softmax(logits, temperature)
    n_bins = options["n_bins"]
    threshold = calibration.choose_oos_threshold(scaled, labels, classifier.classes, options["oos_target_recall"])
    payload = {
        "temperature": temperature,
        "ece_raw": calibration.ece(raw, labels, n_bins),
        "ece_temperature": calibration.ece(scaled, labels, n_bins),
        **threshold,
        "checkpoint": settings["model_dir"],
        "dataset_sha256": provenance["dataset_sha256"],
        "config_hash": provenance["config_hash"],
        "git_commit": provenance["git_commit"],
    }

    out_dir = _REPO_ROOT / settings["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    calibration.reliability_plot(
        out_dir / "reliability_val.png",
        calibration.reliability_table(raw, labels, n_bins),
        calibration.reliability_table(scaled, labels, n_bins),
    )
    report = json.dumps(payload, indent=2, sort_keys=True)
    (out_dir / "calibration.json").write_text(report + "\n", encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
