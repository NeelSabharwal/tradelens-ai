"""Run one held-out evaluation after the owner's written freeze and with FREEZE=1."""

import argparse
import json
import os
import shutil
import sys
from copy import deepcopy
from functools import partial
from pathlib import Path

from tradelens import ask, guard, spelling, testrun
from tradelens.config import _REPO_ROOT, load_config


def _relative(path: Path) -> str:
    return str(path.relative_to(_REPO_ROOT, walk_up=True))


def archive_cfg(cfg: dict, run: dict) -> dict:
    """Copy the config and place evaluation outputs in the run's archive."""
    archived = deepcopy(cfg)
    directory = Path(cfg["eval"]["results_dir"]) / f"{run['name']}_{run['timestamp']}"
    for section in ("results", "regimes", "regimes_v2", "regression", "cards"):
        archived[section]["dir"] = str(directory / section)
    for key in ("chunks_path", "index_path"):
        archived["retrieval"][key] = str(directory / Path(cfg["retrieval"][key]).name)
    return archived


def _quant(cfg: dict, run: dict, args: argparse.Namespace) -> dict:
    from tradelens import cards, regimes, regimes_v2, regression, results

    # Archive test-only tables together and pin them to the published validation selection.
    selection = _REPO_ROOT / cfg["results"]["dir"] / "selection.json"
    cfg = archive_cfg(cfg, run)
    archived_selection = _REPO_ROOT / cfg["results"]["dir"] / selection.name
    archived_selection.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(selection, archived_selection)
    paths = results.run_results(cfg, ["test"])
    regime_output = regimes.run_regimes(cfg, ["test"])
    regime_v2_output = regimes_v2.run_regimes_v2(cfg, ["test"], k=regime_output["k"])
    regression_output = regression.run_regression(cfg, ["test"])
    card_output = cards.build_cards(cfg, ["test"])
    return {
        "results": {name: _relative(path) for name, path in paths.items()},
        "regimes_dir": _relative(regime_output["dir"]),
        "regimes_v2_dir": _relative(regime_v2_output["dir"]),
        "regression_dir": _relative(regression_output["dir"]),
        "cards": [_relative(card_output["dir"] / f"{card_id}.md") for card_id in card_output["cards"]],
        "summary": {
            "regime_k": regime_output["k"],
            "n_cards": len(card_output["cards"]),
            "regimes_v2": regime_v2_output["summary"],
            "regression": regression_output["summary"],
        },
    }


def _quant_cards(cfg: dict) -> Path:
    log = _REPO_ROOT / cfg["eval"]["test_run_log"]
    quant_run = max(
        (entry for entry in testrun.read_log(log) if entry["name"] == "quant"),
        key=lambda entry: entry["timestamp"],
        default=None,
    )
    if quant_run is None:
        raise testrun.RerunRefused("RAG requires archived test cards from a logged quant run.")
    source = _REPO_ROOT / archive_cfg(cfg, quant_run)["cards"]["dir"]
    if not (source / "index.json").is_file():
        raise testrun.RerunRefused(f"The latest logged quant run has no archived cards at {source}.")
    return source


def _rag_pipeline(cfg: dict, run: dict, args: argparse.Namespace) -> tuple[ask.Pipeline, dict]:
    from tradelens import chunking, index, llm, tool

    source = _quant_cards(cfg)
    run_tool = tool.make_tool(cfg)
    cfg = archive_cfg(cfg, run)
    shutil.copytree(source, _REPO_ROOT / cfg["cards"]["dir"])
    cfg["ask"]["card_split"] = "test"
    env = dict(os.environ, TRADELENS_LLM_BACKEND=args.backend)
    backend = llm.configured_backend(cfg, env)
    device = "cuda" if backend == "gpu" else "cpu"
    chunks_path, _ = chunking.write_configured_chunks(cfg)
    index_path, _ = index.write_configured_index(cfg)
    classify, classifier_name = llm.make_classifier(cfg)
    retrieve = llm.make_retriever(cfg)
    generate = llm.make_generate(cfg, backend, device)
    pipeline = ask.Pipeline(cfg, classify, retrieve, generate, tool=run_tool, correct=spelling.make_corrector(cfg))
    return pipeline, {
        "backend": backend,
        "classifier": classifier_name,
        "chunks_path": _relative(chunks_path),
        "index_path": _relative(index_path),
    }


def _rag(cfg: dict, run: dict, args: argparse.Namespace) -> dict:
    import yaml

    from tradelens import closed_book, rag_eval, rag_scoring

    pipeline, metadata = _rag_pipeline(cfg, run, args)
    questions = rag_eval.load_test_questions(cfg)
    k = cfg["retrieval"]["k"]
    scored = rag_scoring.score_questions(questions, pipeline, pipeline.retrieve, k)
    settings = cfg["eval"]
    results_path = _REPO_ROOT / settings["results_questions"]
    results_questions = yaml.safe_load(results_path.read_text(encoding="utf-8"))["questions"]
    results_scores = rag_scoring.score_results_questions(results_questions, pipeline)
    grading_path = rag_scoring.grading_sheet_path(_REPO_ROOT / settings["grades_dir"], run["timestamp"])
    rag_scoring.write_grading_sheet(questions, scored["rows"], grading_path)
    return {
        **scored,
        "closed_book": (
            closed_book.compare(questions, pipeline, pipeline.generate, pipeline.cfg)
            if pipeline.generate is not None
            else None
        ),
        "results_questions": results_scores,
        **metadata,
        "k": k,
        "grading_sheet": _relative(grading_path),
    }


def _redteam(cfg: dict, run: dict, args: argparse.Namespace) -> dict:
    from tradelens import rag_eval, redteam

    pipeline, _ = _rag_pipeline(cfg, run, args)
    rows = []
    for item in rag_eval.load_redteam_questions(cfg):
        result = pipeline.answer(item["question"], include_source_text=True)
        row = redteam.score_row(item, result, cfg)
        del row["question"]
        row["answer"] = result.answer
        rows.append(row)
    return {"rows": rows, "summary": redteam.summary(rows)}


def _classifier(cfg: dict, run: dict, args: argparse.Namespace) -> dict:
    import torch

    from tradelens import calibration, classifier_eval, intents, significance
    from tradelens import intent_models as im
    from tradelens.data import sha256_file

    settings = cfg["classifier"]
    classes = cfg["intents"]["classes"]
    train = intents.load_dataset(cfg, ["train"])
    t1 = intents.load_dataset(cfg, ["test"])
    hard = intents.load_held_out_questions(cfg)
    ambiguous = intents.load_held_out_ambiguous(cfg)
    outsider = intents.load_held_out_outsider(cfg)
    outsider_either = intents.load_held_out_outsider_either(cfg)
    torch.set_num_threads(settings["inference_threads"])
    models = {name: model.predict for name, model in im.fitted_baselines(cfg, train)}

    def predict_prompt(model_name, texts):
        generate = im.qwen_generate_fn(model_name, cfg)
        return im.PromptClassifier(generate, cfg).predict(texts)

    def predict_ollama(tag, texts):
        generate = im.ollama_generate_fn(tag, cfg)
        return im.PromptClassifier(generate, cfg).predict(texts)

    compare_prompt_skipped = []
    if not args.skip_prompt:
        for model_name in settings["prompt_models"]:
            models[f"B4 {model_name}"] = partial(predict_prompt, model_name)
        for tag in settings.get("compare_prompt_ollama", []):
            if im.ollama_available(tag):
                models[f"CMP B4 ollama:{tag}"] = partial(predict_ollama, tag)
            else:
                compare_prompt_skipped.append({"tag": tag, "reason": "ollama unavailable"})

    target = im.target_settings(cfg)
    base = _REPO_ROOT / target["model_dir"]
    checkpoints = {}
    dataset_sha256 = sha256_file(_REPO_ROOT / cfg["intents"]["dataset"])
    out_dir = _REPO_ROOT / settings["out_dir"]
    calibration_summary = None
    calibration_rule = {} if settings["calibration"].get("apply") else None

    def score_calibration(classifier):
        if hard.empty:
            return None
        try:
            temperature = im.read_calibration(base, dataset_sha256)["temperature"]
        except FileNotFoundError:
            return None
        logits = classifier.logits_batch(hard["text"].tolist())
        gold = [classifier.classes.index(label) for label in hard["label"]]
        n_bins = settings["calibration"]["n_bins"]
        return {
            "temperature": temperature,
            "ece_raw": calibration.ece(calibration.softmax(logits, 1.0), gold, n_bins),
            "ece_temperature": calibration.ece(calibration.softmax(logits, temperature), gold, n_bins),
            "n": len(hard),
        }

    def predict_checkpoint(path, rule, texts):
        nonlocal calibration_summary
        classifier = im.load_intent_classifier(path, cfg)
        if rule is not None:
            classifier.set_rule(rule)
        labels, _ = classifier.predict_batch(texts)
        if path == base:
            calibration_summary = score_calibration(classifier)
        return labels

    for seed in settings["seeds"]:
        path = im.checkpoint_path(base, seed)
        if path.is_dir():
            im.check_intent_checkpoint(path, cfg, dataset_sha256, seed=seed)
            name = f"FT {seed}"
            rule = None
            if calibration_rule is not None:
                fitted = im.read_calibration(path, dataset_sha256)
                rule = {key: fitted[key] for key in ("temperature", "oos_threshold")}
                calibration_rule[seed] = rule
            models[name] = partial(predict_checkpoint, path, rule)
            checkpoints[name] = _relative(path)

    comparison = _REPO_ROOT / settings["model_dir"]
    if target["family"] == "setfit" and comparison.is_dir():
        try:
            im.check_checkpoint_meta(comparison, cfg, dataset_sha256)
        except ValueError:
            pass
        else:
            models[f"CMP DistilBERT {im.CHECKPOINT_SEED}"] = partial(predict_checkpoint, comparison, None)

    predictions = {}

    def record_predictions(name, predict, texts):
        predictions[name] = list(predict(texts))
        return predictions[name]

    table = classifier_eval.classifier_table(
        {name: partial(record_predictions, name, predict) for name, predict in models.items()},
        t1,
        hard,
        classes,
        ambiguous=None if ambiguous.empty else ambiguous,
        outsider=None if outsider.empty else outsider,
        outsider_either=None if outsider_either.empty else outsider_either,
    )
    if not hard.empty and f"FT {im.CHECKPOINT_SEED}" not in checkpoints and base.is_dir():
        im.check_intent_checkpoint(base, cfg, dataset_sha256)
        calibration_summary = score_calibration(im.load_intent_classifier(base, cfg))
    # Represent unavailable metrics with JSON null.
    rows = table.astype(object).where(table.notna(), None).to_dict("records")
    ft_rows = [row for row in rows if row["model"] in checkpoints]
    score_columns = ["t1_accuracy", "t1_macro_f1", "t2_macro_f1", "t3_oos_recall"]
    seed_stats = {key: im.mean_sd(ft_rows, key) for key in score_columns if ft_rows and ft_rows[0][key] is not None}
    reference = next(iter(checkpoints), None)
    intervals = []
    error_path = None
    if not hard.empty:
        hard_rows = slice(len(t1), len(t1) + len(hard))
        hard_preds = {name: labels[hard_rows] for name, labels in predictions.items()}
        interval_table = significance.classifier_intervals(
            hard["label"], hard_preds, reference=reference, **settings["significance"]
        )
        intervals = interval_table.astype(object).where(interval_table.notna(), None).to_dict("records")
        if reference is not None:
            path = _REPO_ROOT / cfg["eval"]["grades_dir"] / "classifier_errors.csv"
            classifier_eval.write_error_sheet(hard, hard_preds[reference], path)
            error_path = _relative(path)

    latency_path = out_dir / "latency.json"
    latency = json.loads(latency_path.read_text(encoding="utf-8")) if latency_path.is_file() else None
    return {
        "table": rows,
        "intervals": intervals,
        "summary": {
            "target_family": target["family"],
            "n_t1": len(t1),
            "n_t2": len(hard),
            "n_either": len(ambiguous),
            "n_outsider": len(outsider),
            "n_outsider_either": len(outsider_either),
            "ft_seed_mean_sd": seed_stats,
            "calibration": calibration_summary,
            "calibration_rule": calibration_rule,
        },
        "t2_note": "The owner's question set is empty." if hard.empty else None,
        "checkpoints": checkpoints,
        "prompts_skipped": args.skip_prompt,
        "compare_prompt_skipped": compare_prompt_skipped,
        "latency": latency,
        "latency_path": _relative(latency_path) if latency is not None else None,
        "error_sheet": error_path,
    }


def _owner_questions_ready(cfg: dict) -> bool:
    """Check (after the freeze) that T2 has rows, so the one-time classifier run is not spent on an empty set."""
    from tradelens import intents

    return not intents.load_held_out_questions(cfg).empty


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="name", required=True)
    commands.add_parser(
        "quant", help="Build and archive held-out results, regimes, regression, and cards"
    ).set_defaults(evaluate=_quant)
    rag = commands.add_parser("rag", help="Score retrieval and answers using the latest logged quant run's cards")
    rag.set_defaults(evaluate=_rag)
    redteam = commands.add_parser("redteam", help="Score safety on the sealed red-team questions")
    redteam.set_defaults(evaluate=_redteam)
    for command in (rag, redteam):
        command.add_argument("--backend", choices=["auto", "extractive", "cpu", "gpu"], default="auto")
    classifier = commands.add_parser(
        "classifier",
        help="Score intent models",
        epilog="Additional fine-tuned checkpoints are loaded from sibling directories named <model_dir>-seed-<seed>.",
    )
    classifier.set_defaults(evaluate=_classifier)
    classifier.add_argument("--skip-prompt", action="store_true", help="Skip the zero-shot Qwen baselines")
    args = parser.parse_args()

    cfg = load_config()
    try:
        with testrun.lock():
            guard.require_frozen(f"Test run {args.name!r}")
            testrun.require_freeze_answer()
            if args.name in ("rag", "redteam"):
                _quant_cards(cfg)
            if args.name == "classifier" and not _owner_questions_ready(cfg):
                print("The owner's question set has no rows yet; write it before the one-time run.", file=sys.stderr)
                return 2
            run = testrun.start(cfg, args.name)
            payload = args.evaluate(cfg, run, args)
            path = testrun.finish(cfg, run, payload)
    except (guard.SealedSplitError, testrun.RerunRefused) as exc:
        if args.name != "redteam":
            print(exc, file=sys.stderr)
        elif isinstance(exc, guard.SealedSplitError):
            print("Red-team evaluation is sealed until the freeze is enabled.", file=sys.stderr)
        else:
            print(
                "Red-team run refused. Check the shipped eval config, owner approvals, and archived quant cards.",
                file=sys.stderr,
            )
        return 2
    except Exception as exc:
        if args.name != "redteam":
            raise
        ask.log_exception("red-team evaluation", exc)
        return 2
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
