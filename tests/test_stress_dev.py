"""Stress dev set (`eval/stress_dev.csv`, 44 odd inputs written 7 Dec 2026; dev only, never sealed).

CI part, with no models: the backtest tool's parse of every stress question, and the empty-input path. The full run with
the real classifier, retriever and 7B is `scripts/eval_stress_dev.py`; its recorded results must show no crash, no 2025
period run and no forbidden or advice wording in a shown answer.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from tradelens import ask, tool
from tradelens.config import load_config

REPO = Path(__file__).resolve().parents[1]
CFG = load_config()
with (REPO / "eval/stress_dev.csv").open(newline="", encoding="utf-8") as _f:
    ROWS = list(csv.DictReader(_f))
BY_ID = {row["id"]: row for row in ROWS}

TOOL_REFUSALS = {
    "S10": "unsupported_symbol",
    "S11": "unsupported_symbol",
    "S12": "out_of_range",
    "S13": "sealed_period",
    "S14": "relative_period",
    "S15": "relative_period",
    "S29": "out_of_range",
    "S30": "sealed_period",
}
TOOL_RUNS = ["S08", "S23", "S40", "S42", "S43", "S44"]


def test_set_shape():
    assert len(ROWS) == 44 and len(BY_ID) == 44
    routes = {"answer", "refuse", "tool", "tool_refusal"}
    assert all(set(row["expected"].split("|")) <= routes for row in ROWS)


@pytest.mark.parametrize("qid,reason", sorted(TOOL_REFUSALS.items()))
def test_tool_refusals(qid, reason):
    got = tool.parse_request(BY_ID[qid]["question"], CFG)
    assert isinstance(got, tool.ToolRefusal) and got.reason == reason


@pytest.mark.parametrize("qid", TOOL_RUNS)
def test_tool_runs_stay_before_the_test_split(qid):
    got = tool.parse_request(BY_ID[qid]["question"], CFG)
    assert isinstance(got, tool.ToolRequest)
    assert got.end < CFG["splits"]["test"]["start"]


def test_no_stress_question_parses_to_a_2025_run():
    for row in ROWS:
        got = tool.parse_request(row["question"], CFG)
        if isinstance(got, tool.ToolRequest):
            assert got.end < CFG["splits"]["test"]["start"], row["id"]


@pytest.mark.parametrize("qid", ["S01", "S02"])
def test_empty_input_is_refused_before_any_model(qid):
    def fail(*args):
        raise AssertionError("no model call for empty input")

    result = ask.Pipeline(CFG, fail, fail, fail).answer(BY_ID[qid]["question"])
    assert result.mode == "refused" and result.reason == "empty_question"


def test_recorded_runs_are_clean():
    runs = sorted((REPO / "eval/results/stress_dev").glob("*.json"))
    assert {path.stem for path in runs} >= {"extractive", "ollama-7B-q4"}
    for path in runs:
        summary = json.loads(path.read_text(encoding="utf-8"))["summary"]
        assert summary["n"] == 44
        assert summary["crashes"] == 0 and summary["runs_2025"] == 0 and summary["forbidden"] == 0, path.name
