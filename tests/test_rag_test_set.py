"""T3.5 / AC3.7 — the protected RAG test set: verbatim one-time copy, never edited, read only with FREEZE=1."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from tradelens import guard, rag_eval
from tradelens.config import load_config

REPO = Path(__file__).resolve().parents[1]
CFG = load_config()


def test_test_set_unchanged_since_copy():
    """Integrity check by hash only (no evaluation, no parsing of questions)."""
    expected = (REPO / CFG["eval"]["rag_test_sha256"]).read_text().split()[0]
    actual = hashlib.sha256((REPO / CFG["eval"]["rag_test"]).read_bytes()).hexdigest()
    assert actual == expected


def test_loader_refuses_without_freeze():
    with pytest.raises(guard.SealedSplitError):
        rag_eval.load_test_questions(CFG)


def test_loader_checks_hash_when_frozen(monkeypatch, tmp_path):
    monkeypatch.setenv("FREEZE", "1")
    import copy

    cfg = copy.deepcopy(CFG)
    fake = tmp_path / "rag_test.yaml"
    fake.write_text("questions: []\n")
    cfg["eval"]["rag_test"] = str(fake)
    with pytest.raises(ValueError, match="sha256"):
        rag_eval.load_test_questions(cfg)


def test_no_source_file_reads_test_set_outside_guarded_loader():
    """Only rag_eval.load_test_questions may open the test set path."""
    offenders = []
    for p in (REPO / "src").rglob("*.py"):
        text = p.read_text(encoding="utf-8")
        if "rag_test" in text and p.name != "rag_eval.py":
            offenders.append(p.name)
    for p in (REPO / "scripts").rglob("*.py"):
        if "rag_test" in p.read_text(encoding="utf-8"):
            offenders.append(p.name)
    assert offenders == []
