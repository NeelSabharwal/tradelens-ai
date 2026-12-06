"""Fake CPU fallback pipeline for tests/test_app_cpu_fallback.py. It is built inside the spawned worker process."""

from __future__ import annotations

from pathlib import Path

from tradelens import ask
from tradelens.config import load_config


def _hit(score: float) -> dict:
    return {
        "chunk_id": "QC08-000",
        "doc_id": "QC08",
        "title": "Mean Reversion",
        "source": "QuantConnect",
        "url": "https://example.org/qc08",
        "licence": "Apache-2.0",
        "text": "Use decision-time data. Execute on the next bar.",
        "score": score,
    }


def build(score: float, log_path: str | None = None, fail: bool = False) -> ask.Pipeline:
    if log_path:
        with Path(log_path).open("a", encoding="utf-8") as log:
            log.write("built\n")
    if fail:
        raise RuntimeError("model files missing")
    return ask.Pipeline(load_config(), lambda q: ("backtest_methodology", 0.9), lambda q, k: [_hit(score)], None)
