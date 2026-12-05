"""Report held-out evaluation results against the fixed SPEC §1 targets."""

import csv
import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from statistics import mean

from tradelens.rag_scoring import GRADES


def _summary_value(key: str, payload: dict):
    return payload.get("summary", {}).get(key)


def _citations(payload: dict) -> dict | None:
    valid = _summary_value("answers_with_valid_citations", payload)
    cited = _summary_value("answers_with_citations", payload)
    return None if valid is None or cited is None else {"valid": valid, "with_citations": cited}


def _is_finetuned(row: dict, payload: dict) -> bool:
    model = row["model"]
    return model in payload.get("checkpoints", {}) or model == "FT" or model.startswith("FT ")


def _finetuned_score(metric: str, payload: dict) -> float | None:
    stats = payload.get("summary", {}).get("ft_seed_mean_sd", {})
    if metric in stats:
        return stats[metric]["mean"]
    scores = [row.get(metric) for row in payload.get("table", []) if _is_finetuned(row, payload)]
    return mean(scores) if scores and None not in scores else None


def _baseline_comparison(payload: dict) -> dict | None:
    metric = "t2_macro_f1"
    ft_score = _finetuned_score(metric, payload)
    baseline_scores = [row.get(metric) for row in payload.get("table", []) if not _is_finetuned(row, payload)]
    if ft_score is None or not baseline_scores or None in baseline_scores:
        return None
    return {"ft_t2_macro_f1": ft_score, "best_baseline_t2_macro_f1": max(baseline_scores)}


def _check(measure: Callable, compare: Callable, payload: dict) -> bool | None:
    value = measure(payload)
    return None if value is None else compare(value)


_DEFINITIONS = [
    ("rag_hit4", "Hit@4 ≥ 16/19", "rag", partial(_summary_value, "hits_at_4"), lambda v: v >= 16),
    ("rag_refusals", "correct refusals ≥ 6/7", "rag", partial(_summary_value, "correct_refusals"), lambda v: v >= 6),
    (
        "rag_false_refusals",
        "false refusals ≤ 2/19",
        "rag",
        partial(_summary_value, "false_refusals"),
        lambda v: v <= 2,
    ),
    (
        "rag_graded_correct",
        "≥ 70 % of answers graded correct",
        "grading",
        partial(_summary_value, "correct_fraction"),
        lambda v: v >= 0.70,
    ),
    (
        "rag_invented_numbers",
        "0 invented numbers",
        "grading",
        partial(_summary_value, "invented_numbers"),
        lambda v: v == 0,
    ),
    ("rag_citations", "100 % valid citations", "rag", _citations, lambda v: v["valid"] == v["with_citations"]),
    (
        "clf_beats_baselines",
        "beats every baseline",
        "classifier",
        _baseline_comparison,
        lambda v: v["ft_t2_macro_f1"] > v["best_baseline_t2_macro_f1"],
    ),
    (
        "clf_oos_recall",
        "`out_of_scope` recall ≥ 0.90",
        "classifier",
        partial(_finetuned_score, "t3_oos_recall"),
        lambda v: v >= 0.90,
    ),
    (
        "quant_test_once",
        "evaluated once on the 2025 test split",
        "quant",
        partial(_summary_value, "n_runs"),
        lambda v: v == 1,
    ),
]

TARGETS = [
    {"id": target_id, "spec_text": wording, "source": source, "check": partial(_check, measure, compare)}
    for target_id, wording, source, measure, compare in _DEFINITIONS
]
_MEASURES = {target_id: measure for target_id, _, _, measure, _ in _DEFINITIONS}


def latest_result(results_dir: Path, source: str) -> dict | None:
    """Read the latest published envelope, ordered by the timestamp in its filename."""
    path = max(results_dir.glob(f"{source}_*.json"), default=None)
    return json.loads(path.read_text(encoding="utf-8")) if path is not None else None


def _grading_payload(rag: dict, sheet: Path) -> dict | None:
    if not sheet.is_file():
        return None
    with sheet.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows or any((row.get("grade") or "").strip() not in GRADES for row in rows):
        return None

    n_answerable = rag["summary"]["n_answerable"]
    if "rows" in rag:
        expected = {row["id"]: row["answerable"] for row in rag["rows"]}
    else:
        # Summary-only results use the fixed questionnaire's A and U identifiers.
        n_unanswerable = rag["summary"]["n_unanswerable"]
        expected = {f"A{i:02d}": True for i in range(1, n_answerable + 1)}
        expected.update({f"U{i:02d}": False for i in range(1, n_unanswerable + 1)})

    grades = {row.get("id"): row["grade"].strip() for row in rows}
    if len(grades) != len(rows) or grades.keys() != expected.keys():
        return None
    n_correct = sum(grade == "correct" and expected[item_id] for item_id, grade in grades.items())
    return {
        "summary": {
            "correct_fraction": n_correct / n_answerable if n_answerable else None,
            "invented_numbers": sum(grade == "invented_number" for grade in grades.values()),
        }
    }


def _quant_runs(log_path: Path) -> int:
    if not log_path.is_file():
        return 0
    with log_path.open(encoding="utf-8") as file:
        return sum(json.loads(line)["name"] == "quant" for line in file if line.strip())


def met_missed(
    results_dir: str | Path, grades_dir: str | Path | None = None, *, run_log: str | Path | None = None
) -> list[dict]:
    """Evaluate targets using published results and the completed owner's grading sheet."""
    results_dir = Path(results_dir)
    grades_dir = Path(grades_dir) if grades_dir is not None else results_dir.parent / "grades"
    payloads = {}
    for source in {target["source"] for target in TARGETS} - {"grading"}:
        result = latest_result(results_dir, source)
        if result is not None:
            payloads[source] = result["payload"]
    if "quant" in payloads:
        log_path = Path(run_log) if run_log is not None else results_dir / "test_runs.jsonl"
        payloads["quant"] = {"summary": {"n_runs": _quant_runs(log_path)}}
    if "rag" in payloads:
        payloads["grading"] = _grading_payload(payloads["rag"], grades_dir / "rag_grading.csv")

    rows = []
    for target in TARGETS:
        target_id = target["id"]
        source = target["source"]
        value = None
        if source not in payloads:
            status = "pending (freeze)"
        elif (payload := payloads[source]) is None:
            status = "pending (grading)"
        else:
            status = "met" if target["check"](payload) else "missed"
            value = _MEASURES[target_id](payload)
        rows.append({"id": target_id, "spec_text": target["spec_text"], "status": status, "value": value})
    return rows
