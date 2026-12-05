"""Choose the retrieval refusal threshold from development scores."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from tradelens.ask import choose_tau
from tradelens.config import _REPO_ROOT, config_hash, git_commit, load_config
from tradelens.data import sha256_file


def main() -> int:
    source = "eval/rag_dev.yaml"
    output = _REPO_ROOT / "eval/results/tau_dev.json"
    report = json.loads(output.with_name("retrieval_dev.json").read_text(encoding="utf-8"))
    if report["provenance"]["questions_path"] != source:
        raise ValueError(f"Expected retrieval scores from {source}")

    answerable_scores = []
    unanswerable_scores = []
    for row in report["per_question"]:
        scores = answerable_scores if row["answerable"] else unanswerable_scores
        scores.append(row["top_score"])
    result = choose_tau(answerable_scores, unanswerable_scores)
    result.update(
        source=source,
        dev_sha256=sha256_file(_REPO_ROOT / source),
        provenance={"config_hash": config_hash(load_config()), "git_commit": git_commit()},
    )
    with TemporaryDirectory(dir=output.parent) as temp_dir:
        staged = Path(temp_dir) / output.name
        staged.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        staged.replace(output)

    print(f"Chosen τ = {result['tau']!r} ({result['balanced_accuracy']:.2%} balanced accuracy).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
