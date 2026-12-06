"""Compare configured intent model families on validation data."""

import argparse
import json

import pandas as pd

from tradelens import intent_models, model_compare
from tradelens.config import _REPO_ROOT, load_config


def main():
    cfg = load_config()
    settings = cfg["classifier"]
    models = settings["compare_models"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", nargs="+", choices=list(models), default=list(models))
    args = parser.parse_args()

    train_df, val_df = intent_models.load_validation_data(cfg)
    provenance = intent_models.results_provenance(cfg)
    # Finished runs are kept in a checkpoint file, so an interrupted multi-hour run resumes where it stopped.
    # Rows are reused only for the same config hash and dataset.
    partial = _REPO_ROOT / settings["out_dir"] / ".model_compare_val.partial.jsonl"
    key = {"config_hash": provenance["config_hash"], "dataset_sha256": provenance["dataset_sha256"]}
    done = {}
    if partial.is_file():
        for line in partial.read_text(encoding="utf-8").splitlines():
            saved = json.loads(line)
            if saved["key"] == key:
                done[(saved["row"]["family"], saved["row"]["seed"])] = saved["row"]
    rows = []
    for family in dict.fromkeys(args.families):
        for seed in settings["seeds"]:
            row = done.get((family, seed))
            if row is None:
                row = model_compare.run_family(family, models[family], train_df, val_df, cfg, seed)
                partial.parent.mkdir(parents=True, exist_ok=True)
                with partial.open("a", encoding="utf-8") as file:
                    file.write(json.dumps({"key": key, "row": row}) + "\n")
            rows.append(row)
    table = model_compare.compare_table(rows)
    payload = {
        "rows": rows,
        "table": table.to_dict(orient="records"),
        "provenance": provenance,
    }

    artifact = _REPO_ROOT / settings["out_dir"] / "model_compare_val"
    report = _REPO_ROOT / "reports/tables/model_compare_val"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    artifact.with_suffix(".json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(artifact.with_suffix(".csv"), index=False, lineterminator="\n", encoding="utf-8")
    table.to_csv(report.with_suffix(".csv"), index=False, lineterminator="\n", encoding="utf-8")

    cells = [table.columns, ["---"] * len(table.columns), *table.itertuples(index=False, name=None)]
    markdown = "\n".join("| " + " | ".join(str(value) for value in line) + " |" for line in cells)
    report.with_suffix(".md").write_text(markdown + "\n", encoding="utf-8")
    partial.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
