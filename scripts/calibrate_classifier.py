"""Fit a rule for each available checkpoint on validation rows and report seed-42 reliability."""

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
    metadata = {key: provenance[key] for key in ("dataset_sha256", "config_hash", "git_commit")}
    target = im.target_settings(cfg)
    base = _REPO_ROOT / target["model_dir"]
    out_dir = _REPO_ROOT / settings["out_dir"]
    n_bins = options["n_bins"]
    per_seed = []
    payload = None
    for seed in settings["seeds"]:
        checkpoint = im.checkpoint_path(base, seed)
        if not checkpoint.is_dir():
            continue
        im.check_intent_checkpoint(checkpoint, cfg, metadata["dataset_sha256"], seed=seed)
        classifier = im.load_intent_classifier(checkpoint, cfg)
        logits = classifier.logits_batch(val["text"])
        labels = [classifier.classes.index(label) for label in val["label"]]

        temperature = calibration.fit_temperature(logits, labels, options["temperature_bounds"])
        raw = calibration.softmax(logits, 1.0)
        scaled = calibration.softmax(logits, temperature)
        threshold = calibration.choose_oos_threshold(scaled, labels, classifier.classes, options["oos_target_recall"])
        scores = {
            "temperature": temperature,
            "ece_raw": calibration.ece(raw, labels, n_bins),
            "ece_temperature": calibration.ece(scaled, labels, n_bins),
        }
        per_seed.append({"seed": seed, "threshold": threshold["threshold"], **scores})
        im.write_calibration(
            checkpoint,
            {
                **metadata,
                **scores,
                "seed": seed,
                "oos_threshold": threshold["threshold"],
                "recall": threshold["recall"],
                "precision": threshold["precision"],
                "n_oos": threshold["n_oos"],
            },
        )
        if seed == im.CHECKPOINT_SEED:
            payload = {**scores, **threshold, **metadata, "checkpoint": target["model_dir"]}
            out_dir.mkdir(parents=True, exist_ok=True)
            calibration.reliability_plot(
                out_dir / "reliability_val.png",
                calibration.reliability_table(raw, labels, n_bins),
                calibration.reliability_table(scaled, labels, n_bins),
            )

    if payload is not None:
        payload["per_seed"] = per_seed
        report = json.dumps(payload, indent=2, sort_keys=True)
        (out_dir / "calibration.json").write_text(report + "\n", encoding="utf-8")
        print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
