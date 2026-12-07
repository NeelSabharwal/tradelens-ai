"""Reproducible corpus rebuilds (7 Dec 2026, pre-freeze robustness pass).

Wikipedia's TextExtracts API always returns the current revision. Asking for an old `revids` gives the same text, which
I checked on 7 Dec. So a page cannot be fetched at a pinned revision without switching to a different text source,
which would change every Wikipedia chunk. Instead the build compares each fetched text with the recorded manifest:
- same sha256 → keep the recorded `resolved_version`, so an unchanged text gives a byte-identical manifest even when the
  page or branch has newer revisions (WP02 got a no-text-change revision on 6 Dec 2026);
- different sha256 → record the new version and list the document in `result["changed"]`; the script prints it.
Fakes only: no network.
"""

from __future__ import annotations

import copy
import csv
from pathlib import Path

from tradelens import corpus
from tradelens.config import load_config

CFG = load_config()


def _cfg(tmp_path):
    cfg = copy.deepcopy(CFG)
    cfg["corpus"]["dir"] = str(tmp_path / "corpus")
    cfg["corpus"]["manifest"] = str(tmp_path / "corpus" / "manifest.csv")
    return cfg


def _fetchers(version="v1", changed=()):
    def fetch(doc):
        words = " ".join(f"{doc['id'].lower()}word{i}" for i in range(80))
        extra = " edited" if doc["id"] in changed else ""
        return corpus.Fetched(text=f"{doc['title']}\n\n{words}{extra}", resolved_version=f"{version}-{doc['id']}")

    return {src: fetch for src in ("QuantConnect", "Wikipedia", "arXiv", "Binance")}


def _manifest(cfg):
    with Path(cfg["corpus"]["manifest"]).open(encoding="utf-8") as f:
        return {row["id"]: row for row in csv.DictReader(f)}


def test_unchanged_text_keeps_the_recorded_version_and_bytes(tmp_path):
    cfg = _cfg(tmp_path)
    first = corpus.build_corpus(cfg, _fetchers("v1"))
    assert first["changed"] == []
    before = Path(cfg["corpus"]["manifest"]).read_bytes()
    second = corpus.build_corpus(cfg, _fetchers("v2"))  # newer revisions, same text
    assert second["changed"] == []
    assert Path(cfg["corpus"]["manifest"]).read_bytes() == before
    assert all(row["resolved_version"].startswith("v1-") for row in _manifest(cfg).values())


def test_changed_text_records_the_new_version_and_is_reported(tmp_path):
    cfg = _cfg(tmp_path)
    corpus.build_corpus(cfg, _fetchers("v1"))
    doc_id = next(iter(_manifest(cfg)))
    result = corpus.build_corpus(cfg, _fetchers("v2", changed={doc_id}))
    assert result["changed"] == [doc_id]
    rows = _manifest(cfg)
    assert rows[doc_id]["resolved_version"] == f"v2-{doc_id}"
    assert all(row["resolved_version"].startswith("v1-") for key, row in rows.items() if key != doc_id)


def test_first_build_without_a_manifest_reports_nothing(tmp_path):
    assert corpus.build_corpus(_cfg(tmp_path), _fetchers())["changed"] == []


def test_script_prints_changed_documents():
    src = (Path(__file__).resolve().parents[1] / "scripts/build_corpus.py").read_text(encoding="utf-8")
    assert 'result["changed"]' in src
