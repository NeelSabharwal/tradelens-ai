"""Export saved TradeLens evaluations as CSV and Markdown report tables."""

import argparse
import json
from pathlib import Path

import pandas as pd

from tradelens import guard, targets, testrun
from tradelens.config import _REPO_ROOT, load_config

_QUANT_TABLES = {
    "backtests": "results",
    "baselines": "results",
    "random_timing": "results",
    "per_regime": "regimes",
    "regime_share": "regimes",
}
_REGRESSION_TABLES = {"regression_vol": "vol", "regression_direction": "direction"}


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_table(out_dir: Path, name: str, table: pd.DataFrame, caption: str) -> list[Path]:
    csv_path = out_dir / f"{name}.csv"
    md_path = out_dir / f"{name}.md"
    table = table.map(lambda value: json.dumps(value, sort_keys=True) if isinstance(value, dict) else value)
    table.to_csv(csv_path, index=False)

    def line(cells) -> str:
        values = [str(cell).replace("|", r"\|").replace("\n", " ") for cell in cells]
        return "| " + " | ".join(values) + " |"

    lines = [caption, "", line(table.columns), line(["---"] * len(table.columns))]
    display = table.astype(object).where(table.notna(), "")
    lines.extend(line(row) for row in display.itertuples(index=False, name=None))
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [csv_path, md_path]


def _split_table(path: Path, splits: list[str]) -> pd.DataFrame:
    return pd.read_parquet(_REPO_ROOT / path, engine="pyarrow", filters=[("split", "in", splits)])


def _archived_quant_paths(results_dir: Path, run_log: Path) -> dict[str, Path]:
    if not guard.is_frozen():
        return {}
    result = targets.latest_result(results_dir, "quant", ledger=testrun.read_log(run_log))
    if result is None:
        return {}
    payload = result["payload"]
    paths = {name: Path(path) for name, path in payload.get("results", {}).items()}
    if "regimes_dir" in payload:
        paths.update(
            {name: Path(payload["regimes_dir"]) / f"{name}.parquet" for name in ("per_regime", "regime_share")}
        )
    if "regression_dir" in payload:
        paths.update(
            {name: Path(payload["regression_dir"]) / f"{stem}.parquet" for name, stem in _REGRESSION_TABLES.items()}
        )
    return paths


def _quant_tables(cfg: dict, out_dir: Path, results_dir: Path, run_log: Path) -> list[Path]:
    allowed = guard.check_splits(
        split for split in guard.KNOWN_SPLITS if split not in guard.SEALED_SPLITS or guard.is_frozen()
    )
    archived = _archived_quant_paths(results_dir, run_log)
    written = []
    paths = {name: Path(cfg[section]["dir"]) / f"{name}.parquet" for name, section in _QUANT_TABLES.items()}
    if "regression" in cfg:
        paths.update(
            {name: Path(cfg["regression"]["dir"]) / f"{stem}.parquet" for name, stem in _REGRESSION_TABLES.items()}
        )
    for name, path in paths.items():
        archive = archived.get(name)
        sources = {path: allowed if archive is None else [split for split in allowed if split != "test"]}
        if archive is not None:
            sources[archive] = guard.check_splits(["test"])
        if name in _REGRESSION_TABLES:
            sources = {source: splits for source, splits in sources.items() if (_REPO_ROOT / source).is_file()}
        if not sources:
            continue
        tables = [_split_table(source, splits) for source, splits in sources.items()]
        table = tables[0] if len(tables) == 1 else pd.concat(tables, ignore_index=True)
        splits = ", ".join(split for split in allowed if split in table["split"].values) or "No rows"
        caption = f"Source {', '.join(map(str, sources))}. Splits {splits}."
        if "cost_bps" in table and not table.empty:
            costs = ", ".join(f"{cost:g}" for cost in sorted(table["cost_bps"].dropna().unique()))
            if costs:
                caption += f" Costs {costs} bps per side."
        written.extend(_write_table(out_dir, name, table, caption))
    return written


def build(cfg: dict, out_dir: str | Path) -> list[Path]:
    """Write report tables from saved artifacts, including train and validation event studies."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = cfg["eval"]
    results_dir = _REPO_ROOT / settings["results_dir"]
    grades_dir = _REPO_ROOT / settings["grades_dir"]
    run_log = _REPO_ROOT / settings["test_run_log"]
    written = _quant_tables(cfg, out_dir, results_dir, run_log)
    if "regimes_v2" in cfg:
        for name in ("methods", "scree"):
            path = Path(cfg["regimes_v2"]["dir"]) / f"{name}.parquet"
            if (_REPO_ROOT / path).is_file():
                table = pd.read_parquet(_REPO_ROOT / path, engine="pyarrow")
                written.extend(_write_table(out_dir, f"regimes_v2_{name}", table, f"Source {path}. Split train."))

    events_path = Path(cfg["results"]["dir"]) / "events.parquet"
    events = _split_table(events_path, ["train", "val"])
    written.extend(_write_table(out_dir, "events", events, f"Source {events_path}. Splits train, val."))

    classifier_dir = Path(cfg["classifier"]["out_dir"])
    classifier_paths = [classifier_dir / f"{name}_val.csv" for name in ("baselines", "finetune")]
    classifier = pd.concat([pd.read_csv(_REPO_ROOT / path) for path in classifier_paths], ignore_index=True)
    written.extend(
        _write_table(
            out_dir,
            "classifier_val",
            classifier.loc[classifier["split"].eq("val")],
            f"Source {', '.join(map(str, classifier_paths))}. Split val.",
        )
    )

    retrieval_path = results_dir / "retrieval_dev.json"
    retrieval = _read_json(retrieval_path)
    retrieval_summary = {key: retrieval[key] for key in ("k", "n_answerable", "hit_at_k", "hit_target", "mrr")}
    written.extend(
        _write_table(
            out_dir, "retrieval_dev", pd.DataFrame([retrieval_summary]), f"Source {retrieval_path.name}. Split dev."
        )
    )

    ablation_path = results_dir / "ablation_dev.json"
    if ablation_path.is_file():
        ablation = _read_json(ablation_path)
        rows = [
            {"section": section, **row} for section in ("retrieval_refusal", "generation") for row in ablation[section]
        ]
        table = pd.DataFrame(rows).convert_dtypes() if rows else pd.DataFrame(columns=["section"])
        written.extend(_write_table(out_dir, "ablation_dev", table, f"Source {ablation_path.name}. Split dev."))

    target_rows = targets.met_missed(results_dir, grades_dir, run_log=run_log)
    written.extend(
        _write_table(
            out_dir,
            "met_missed",
            pd.DataFrame(target_rows),
            "Sources coord/SPEC.md §1, evaluation result JSON, "
            f"{run_log.name}, and rag_grading_<timestamp>.csv. Split held-out test.",
        )
    )
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=_REPO_ROOT / "reports/tables")
    args = parser.parse_args()
    paths = build(load_config(), args.out_dir)
    print(f"Wrote {len(paths)} files to {args.out_dir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
