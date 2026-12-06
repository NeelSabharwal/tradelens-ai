"""Compare classifier rules on validation intents and development refusal stages."""

import json

from tradelens import ask, guard, llm, rag_eval
from tradelens import intent_models as im
from tradelens.config import _REPO_ROOT, config_hash, git_commit, load_config
from tradelens.data import sha256_file


def main() -> int:
    import torch

    cfg = load_config()
    if cfg["ask"]["card_split"] in guard.SEALED_SPLITS:
        raise ValueError("Development checks require unsealed results cards")
    questions, source = rag_eval.load_dev_questions(cfg)
    _, val = im.load_validation_data(cfg)
    settings = cfg["classifier"]
    checkpoint = _REPO_ROOT / im.target_settings(cfg)["model_dir"]
    dataset_sha256 = sha256_file(_REPO_ROOT / cfg["intents"]["dataset"])
    im.check_intent_checkpoint(checkpoint, cfg, dataset_sha256)
    torch.set_num_threads(settings["inference_threads"])
    retrieve = llm.make_retriever(cfg)

    def retrieve_passages(question: str, k: int) -> list[dict]:
        return [
            {"text": "", "title": "", "source": "", "licence": "", "url": "", **hit} for hit in retrieve(question, k)
        ]

    rows = []
    for rule in ("off", "on"):
        classifier = im.load_intent_classifier(checkpoint, cfg)
        if rule == "on":
            classifier.set_rule(im.read_calibration(checkpoint, dataset_sha256))
        # classifier.predict, exactly as llm.make_classifier hands it to the app and the frozen run
        pipeline = ask.Pipeline(cfg, classifier.predict, retrieve_passages, generate=None)
        outcomes = [(item["answerable"], pipeline.stage(item["question"]).refusal) for item in questions]
        labels, _ = classifier.predict_batch(val["text"])
        scores = im.metrics(val["label"], labels, cfg["intents"]["classes"])
        n_answerable = sum(answerable for answerable, _ in outcomes)
        rows.append(
            {
                "rule": rule,
                "n_answerable": n_answerable,
                "n_unanswerable": len(outcomes) - n_answerable,
                "false_refusals": sum(answerable and refusal is not None for answerable, refusal in outcomes),
                "correct_refusals": sum(not answerable and refusal is not None for answerable, refusal in outcomes),
                "oos_refusals": sum(refusal == "out_of_scope" for _, refusal in outcomes),
                "val_macro_f1": scores["macro_f1"],
                "val_oos_recall": scores["oos_recall"],
            }
        )

    report = {
        "provenance": {"config_hash": config_hash(cfg), "git_commit": git_commit(), "dev_source": source},
        "rows": rows,
    }
    output = _REPO_ROOT / "eval/results/calibrated_rule_dev.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {output}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
