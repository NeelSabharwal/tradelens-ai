"""Committed report tables match what the reproduce notebook builds (audit, 7 Dec 2026).

`notebooks/reproduce.ipynb` ends with `scripts/build_report_tables.py`. On a clean checkout, the rebuilt tables differed
from the committed ones (retrieval Hit@4 1.0 vs 0.947, old τ in the ablation table, missing tables), because the
committed copies were not regenerated after later merges. This test rebuilds every table from the committed artifacts
into a temporary folder and requires the committed copies to match. Nothing here reads the sealed test split.
"""

import importlib.util
from pathlib import Path

from tradelens.config import load_config

REPO = Path(__file__).resolve().parents[1]


def _builder():
    spec = importlib.util.spec_from_file_location("build_report_tables", REPO / "scripts/build_report_tables.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_committed_tables_match_a_fresh_build(tmp_path, monkeypatch):
    monkeypatch.chdir(REPO)
    written = _builder().build(load_config(), tmp_path)
    assert written
    stale = []
    for path in written:
        committed = REPO / "reports/tables" / path.name
        if not committed.exists() or committed.read_text(encoding="utf-8") != path.read_text(encoding="utf-8"):
            stale.append(path.name)
    assert stale == [], f"regenerate with `python scripts/build_report_tables.py`: {stale}"


def test_uv_setup_merges_the_pytorch_cpu_index_like_pip():
    # requirements.txt adds the PyTorch CPU index; uv's default first-index strategy then looks for every package
    # (numpy==2.5.5 among them) only there and fails, so `make setup` broke on machines without python3.12.
    makefile = (REPO / "Makefile").read_text(encoding="utf-8")
    assert "--index-strategy unsafe-best-match -r requirements.txt" in makefile
