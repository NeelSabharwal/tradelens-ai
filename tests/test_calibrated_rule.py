"""EXT-F3 follow-up: the calibrated decision rule (temperature + val-chosen OOS threshold) in the shipped classifier.

- `calibrate_classifier.py` writes `tradelens_calibration.json` into each checkpoint directory it calibrates, so the
  rule travels with the checkpoint (local and Hub). It is fitted on val only.
- With `classifier.calibration.apply`, the app and the frozen classifier run use the rule:
  probabilities = softmax(logits / T); `out_of_scope` when its probability ≥ the threshold, otherwise the usual
  argmax with the low-confidence fallback, on the scaled probabilities.
- The app's layer-1 refusal uses the classifier's own `refuse_p` (the threshold) when it has one, else `ask.refuse_p`.
- A dev-only check script compares the rule on and off. Never the held-out questions.
Fakes only: no model downloads.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from tradelens import ask, calibration
from tradelens import intent_models as im
from tradelens.config import load_config

REPO = Path(__file__).resolve().parents[1]
CFG = load_config()
CLASSES = ["momentum_trend", "backtest_methodology", "out_of_scope"]


# ---------- the rule ----------


def test_rule_uses_scaled_probabilities_and_the_oos_threshold():
    logits = np.array(
        [
            [3.0, 0.0, 1.0],  # OOS is not the argmax, but its scaled probability clears the threshold
            [6.0, 0.0, 0.0],  # OOS far below the threshold: argmax
            [0.2, 0.0, -3.0],  # OOS below the threshold and low max probability: fallback label
        ]
    )
    t, threshold = 2.0, 0.20
    labels, scores = im.apply_calibrated_rule(logits, CLASSES, t, threshold, 0.5, "backtest_methodology")
    probs = calibration.softmax(logits, t)
    assert probs[0, 2] >= threshold and probs[0].argmax() == 0
    assert list(labels) == ["out_of_scope", "momentum_trend", "backtest_methodology"]
    assert scores[0] == pytest.approx(probs[0, 2])  # an OOS decision reports the OOS probability
    assert scores[1] == pytest.approx(probs[1].max()) and scores[2] == pytest.approx(probs[2].max())


def test_rule_with_t1_and_no_oos_override_equals_the_old_fallback():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(50, 3)) * 3
    new_labels, new_scores = im.apply_calibrated_rule(logits, CLASSES, 1.0, 1.01, 0.5, "backtest_methodology")
    old_labels, old_scores = im.apply_fallback(calibration.softmax(logits, 1.0), CLASSES, 0.5, "backtest_methodology")
    assert list(new_labels) == list(old_labels)
    np.testing.assert_allclose(new_scores, old_scores)


# ---------- the per-checkpoint calibration file ----------


def _meta_dir(tmp_path, sha="a" * 64, seed=42):
    im.write_checkpoint_meta(tmp_path, im.checkpoint_meta(CFG, dataset_sha256=sha, seed=seed))
    return tmp_path


def test_calibration_file_round_trip_and_checks(tmp_path):
    d = _meta_dir(tmp_path)
    im.write_calibration(d, {"temperature": 1.5, "oos_threshold": 0.07, "dataset_sha256": "a" * 64, "seed": 42})
    assert (d / "tradelens_calibration.json").is_file()
    rule = im.read_calibration(d, dataset_sha256="a" * 64)
    assert rule["temperature"] == 1.5 and rule["oos_threshold"] == 0.07
    with pytest.raises(ValueError):
        im.read_calibration(d, dataset_sha256="b" * 64)  # fitted on another dataset
    other = _meta_dir(tmp_path / "s43", seed=43)
    im.write_calibration(other, {"temperature": 1.5, "oos_threshold": 0.07, "dataset_sha256": "a" * 64, "seed": 42})
    with pytest.raises(ValueError):
        im.read_calibration(other, dataset_sha256="a" * 64)  # fitted on another seed's checkpoint
    with pytest.raises(FileNotFoundError):
        im.read_calibration(tmp_path / "missing", dataset_sha256="a" * 64)


def test_calibration_file_does_not_change_the_checkpoint_hash(tmp_path):
    d = _meta_dir(tmp_path)
    im.write_calibration(d, {"temperature": 1.5, "oos_threshold": 0.07, "dataset_sha256": "a" * 64, "seed": 42})
    im.check_checkpoint_meta(d, CFG, dataset_sha256="a" * 64)
    applied = copy.deepcopy(CFG)
    applied["classifier"]["calibration"]["apply"] = not CFG["classifier"]["calibration"]["apply"]
    im.check_checkpoint_meta(d, applied, dataset_sha256="a" * 64)  # `apply` is a runtime setting


class _FakeTokens(dict):
    def to(self, device):
        return self


class _FakeModel:
    def __init__(self, logits):
        import torch

        self._logits = torch.tensor(logits, dtype=torch.float32)

    def __call__(self, **tokens):
        class Out:
            pass

        out = Out()
        out.logits = self._logits[: len(tokens["ids"])]
        return out


def test_intent_classifier_applies_the_rule_when_given(monkeypatch):
    monkeypatch.setattr(im, "_tokenize", lambda tok, batch, n: _FakeTokens(ids=list(batch)))
    clf = object.__new__(im.IntentClassifier)
    clf.model = _FakeModel([[3.0, 0.0, 1.0]])
    clf.tokenizer, clf.device, clf.classes = None, "cpu", CLASSES
    clf.threshold, clf.fallback_label, clf.max_length, clf.batch_size = 0.5, "backtest_methodology", 64, 16
    clf.rule = None
    assert clf.predict("q")[0] == "momentum_trend"
    assert getattr(clf, "refuse_p", None) is None
    clf.set_rule({"temperature": 2.0, "oos_threshold": 0.20})
    assert clf.predict("q")[0] == "out_of_scope"
    assert clf.refuse_p == 0.20


# ---------- the app's refusal ----------


class _Classifier:
    def __init__(self, result, refuse_p=None):
        self.result = result
        if refuse_p is not None:
            self.refuse_p = refuse_p

    def __call__(self, question):
        return self.result


def test_layer1_refusal_uses_the_classifiers_own_threshold():
    hits = lambda q, k: []  # noqa: E731
    calibrated = ask.Pipeline(copy.deepcopy(CFG), _Classifier(("out_of_scope", 0.10), refuse_p=0.07), hits)
    assert calibrated.stage("what's a good pasta recipe").refusal == "out_of_scope"
    plain = ask.Pipeline(copy.deepcopy(CFG), _Classifier(("out_of_scope", 0.10)), hits)
    assert plain.stage("what's a good pasta recipe").refusal != "out_of_scope"  # 0.10 < ask.refuse_p


class _FakeLoaded:
    def __init__(self):
        self.rules = []

    def set_rule(self, rule):
        self.rules.append(rule)

    def predict(self, text):
        return "momentum_trend", 0.9


def _make_classifier(tmp_path, monkeypatch, apply, calibration_error=None):
    """Run llm.make_classifier against a fake checkpoint (owner, 6 Dec 2026: rule on in the app)."""
    from tradelens import llm

    cfg = copy.deepcopy(CFG)
    cfg["classifier"]["calibration"]["apply"] = apply
    (tmp_path / im.target_settings(cfg)["model_dir"]).mkdir(parents=True)
    dataset = tmp_path / cfg["intents"]["dataset"]
    dataset.parent.mkdir(parents=True, exist_ok=True)
    dataset.with_name(f"{dataset.name}.sha256").write_text("ab" * 32 + "\n", encoding="utf-8")
    loaded = _FakeLoaded()

    def fake_read(path, sha):
        if calibration_error is not None:
            raise calibration_error
        assert sha == "ab" * 32
        return {"temperature": 1.07, "oos_threshold": 0.65}

    monkeypatch.setattr(llm, "_REPO_ROOT", tmp_path)
    monkeypatch.setattr(im, "check_intent_checkpoint", lambda path, cfg, sha: None)
    monkeypatch.setattr(im, "load_intent_classifier", lambda path, cfg: loaded)
    monkeypatch.setattr(im, "read_calibration", fake_read)
    classify, name = llm.make_classifier(cfg)
    return loaded, classify, name


def test_app_loads_the_rule_only_when_enabled(tmp_path, monkeypatch):
    """Owner, 6 Dec 2026: "turn the calibrated refusal rule on" (SetFit dev check: 2/19 false, 5/7 correct refusals)."""
    assert CFG["classifier"]["calibration"]["apply"] is True
    loaded, classify, name = _make_classifier(tmp_path / "on", monkeypatch, apply=True)
    assert loaded.rules == [{"temperature": 1.07, "oos_threshold": 0.65}] and name != "keyword rules"
    assert classify("q") == ("momentum_trend", 0.9)
    off, _, _ = _make_classifier(tmp_path / "off", monkeypatch, apply=False)
    assert off.rules == []


def test_app_falls_back_to_keywords_when_the_enabled_rule_is_missing(tmp_path, monkeypatch):
    """The app must run what was evaluated: no silently uncalibrated model when the rule is on."""
    _, _, name = _make_classifier(tmp_path, monkeypatch, apply=True, calibration_error=FileNotFoundError("none"))
    assert name == "keyword rules"


def test_saved_oos_threshold_is_not_below_layer1_refuse_p():
    """The app hands `predict` to the pipeline, so layer 1 refuses `out_of_scope` at ask.refuse_p (AC6.1, p >= 0.6).
    With a rule threshold >= refuse_p, every rule refusal is also a layer-1 refusal, as in the dev check."""
    saved = json.loads((REPO / CFG["classifier"]["out_dir"] / "calibration.json").read_text(encoding="utf-8"))
    assert saved["threshold"] >= CFG["ask"]["refuse_p"]


# ---------- config, calibration script, frozen run, dev check ----------


def test_config_declares_apply():
    assert isinstance(CFG["classifier"]["calibration"]["apply"], bool)


def test_calibrate_script_writes_the_rule_into_each_checkpoint():
    src = (REPO / "scripts/calibrate_classifier.py").read_text(encoding="utf-8")
    assert "write_calibration(" in src and "seeds" in src
    assert "load_validation_data" in src and "rag_test" not in src


def test_frozen_classifier_run_scores_the_shipped_rule():
    src = (REPO / "scripts/run_test_eval.py").read_text(encoding="utf-8")
    assert "read_calibration(" in src and '"calibration"' in src
    assert "set_rule(" in src


def test_dev_check_script_is_dev_only():
    path = REPO / "scripts/check_calibrated_rule.py"
    src = path.read_text(encoding="utf-8")
    assert "load_dev_questions" in src and "load_validation_data" in src
    assert "rag_test" not in src and "calibrated_rule_dev" in src


def test_dev_check_result_if_present_has_both_settings():
    path = REPO / "eval/results/calibrated_rule_dev.json"
    if not path.is_file():
        pytest.skip("dev check not run yet")
    rows = {row["rule"]: row for row in json.loads(path.read_text(encoding="utf-8"))["rows"]}
    assert set(rows) == {"off", "on"}
    for row in rows.values():
        for key in (
            "false_refusals",
            "n_answerable",
            "correct_refusals",
            "n_unanswerable",
            "val_macro_f1",
            "val_oos_recall",
        ):
            assert key in row, key
