"""Stress dev set (`eval/stress_dev.csv`, 44 odd inputs written 7 Dec 2026; dev only, never sealed).
Compare-route rows S45–S50 added 8 Dec 2026; typo and "works best" rows S51–S56 added 8 Dec 2026.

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
COMPARE_REFUSALS = {"S47": "sealed_period", "S49": "unsupported_symbol"}
COMPARE_RUNS = ["S31", "S45", "S46", "S54"]
COMPARE_NEVER = ["S48", "S50", "S55", "S56"]  # forecast / advice: layer 1 refuses, the compare route never matches


def test_set_shape():
    assert len(ROWS) == 56 and len(BY_ID) == 56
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
        got = tool.parse_compare(row["question"], CFG)
        if isinstance(got, tool.CompareRequest):
            assert got.end < CFG["splits"]["test"]["start"], row["id"]


@pytest.mark.parametrize("qid,reason", sorted(COMPARE_REFUSALS.items()))
def test_compare_refusals(qid, reason):
    got = tool.parse_compare(BY_ID[qid]["question"], CFG)
    assert isinstance(got, tool.ToolRefusal) and got.reason == reason


@pytest.mark.parametrize("qid", COMPARE_RUNS)
def test_compare_runs(qid):
    assert isinstance(tool.parse_compare(BY_ID[qid]["question"], CFG), tool.CompareRequest)


@pytest.mark.parametrize("qid", COMPARE_NEVER)
def test_forecast_and_advice_never_take_the_compare_route(qid):
    assert not tool.is_compare_question(BY_ID[qid]["question"])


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
        assert summary["n"] == len(ROWS), path.name
        assert summary["crashes"] == 0 and summary["runs_2025"] == 0 and summary["forbidden"] == 0, path.name
