"""Write retrieval, refusal, and generation comparisons for the dev set."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from tradelens import ablation, guard, llm, rag_eval
from tradelens.config import _REPO_ROOT, config_hash, git_commit, load_config


def main() -> int:
    cfg = load_config()
    if cfg["ask"]["card_split"] in guard.SEALED_SPLITS:
        raise ValueError("Development ablations require unsealed results cards")
    questions, source = rag_eval.load_dev_questions(cfg)
    classify, _ = llm.make_classifier(cfg)
    retrieve = llm.make_retriever(cfg)
    results_dir = _REPO_ROOT / "eval/results"
    report = {
        "provenance": {"config_hash": config_hash(cfg), "git_commit": git_commit(), "dev_source": source},
        "retrieval_refusal": ablation.retrieval_refusal_grid(
            questions, classify, retrieve, cfg, ks=[2, 4, 6], taus={"on": cfg["retrieval"]["tau"], "off": None}
        ),
        "generation": ablation.generation_rows(results_dir / "llm_compare_dev"),
    }

    output = results_dir / "ablation_dev.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp_dir:
        staged = Path(temp_dir) / output.name
        staged.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged.replace(output)
    print(f"Wrote {output}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
