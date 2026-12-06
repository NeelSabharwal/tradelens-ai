"""SetFit (MiniLM) as the target-2 classifier (owner decision card, 6 Dec 2026). DistilBERT stays a reported comparison.

- `intent_model.family` selects the classifier that the app, the dev checks and the frozen run use.
- A SetFit checkpoint carries `tradelens_meta.json` with `family: setfit` and its own training hash. The DistilBERT hash
  and the pinned DistilBERT checkpoint are unchanged.
- `SetFitIntentClassifier` has the same interface as `IntentClassifier`: predict/predict_batch with the 0.5 fallback,
  logits_batch (log-probabilities), probabilities, set_rule/refuse_p and __call__.
- The frozen run scores the target family's seeds as `FT <seed>`. DistilBERT seed 42 is a comparison row that the
  "beats every baseline" target ignores.
Fakes only: no model downloads, no sealed data.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from tradelens import intent_models as im
from tradelens import targets
from tradelens.config import load_config

REPO = Path(__file__).resolve().parents[1]
CFG = load_config()
CLASSES = CFG["intents"]["classes"]


# ---------- config and hashes ----------


def test_config_block():
    m = CFG["intent_model"]
    assert m["family"] in ("setfit", "distilbert")
    assert m["base"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert m["model_dir"] == "models/intent-setfit" and m["hub_id"].startswith("NeelSabharwal/")


def test_setfit_meta_is_separate_from_the_distilbert_hash():
    meta = im.setfit_checkpoint_meta(CFG, "a" * 64, 42)
    assert meta["family"] == "setfit" and meta["seed"] == 42
    changed = copy.deepcopy(CFG)
    changed["classifier"]["setfit"]["num_iterations"] += 1
    assert im.setfit_checkpoint_meta(changed, "a" * 64, 42) != meta
    assert im.checkpoint_meta(changed, "a" * 64, 42) == im.checkpoint_meta(CFG, "a" * 64, 42)  # DistilBERT unaffected
    other = copy.deepcopy(CFG)
    other["classifier"]["lr"] = 1e-4
    assert im.setfit_checkpoint_meta(other, "a" * 64, 42) == meta  # DistilBERT settings don't touch SetFit


def test_check_intent_checkpoint_dispatches_on_family(tmp_path):
    im.write_checkpoint_meta(tmp_path, im.setfit_checkpoint_meta(CFG, "a" * 64, 42))
    assert im.checkpoint_family(tmp_path) == "setfit"
    im.check_intent_checkpoint(tmp_path, CFG, "a" * 64, seed=42)
    with pytest.raises(ValueError):
        im.check_intent_checkpoint(tmp_path, CFG, "b" * 64, seed=42)
    d = tmp_path / "distil"
    im.write_checkpoint_meta(d, im.checkpoint_meta(CFG, "a" * 64, 42))
    assert im.checkpoint_family(d) == "distilbert"
    im.check_intent_checkpoint(d, CFG, "a" * 64, seed=42)


def test_target_checkpoint_settings_follow_the_family():
    setfit = copy.deepcopy(CFG)
    setfit["intent_model"]["family"] = "setfit"
    s = im.target_settings(setfit)
    assert s["family"] == "setfit" and s["model_dir"] == "models/intent-setfit"
    assert s["hub_id"] == setfit["intent_model"]["hub_id"] and s["name"] == "fine-tuned SetFit (MiniLM)"
    distil = copy.deepcopy(CFG)
    distil["intent_model"]["family"] = "distilbert"
    d = im.target_settings(distil)
    assert d["model_dir"] == CFG["classifier"]["model_dir"] and d["hub_revision"] == CFG["classifier"]["hub_revision"]
    assert d["name"] == "fine-tuned DistilBERT"


# ---------- the SetFit classifier ----------


class _FakeSetFit:
    labels = CLASSES

    def __init__(self, probs):
        self._probs = np.asarray(probs, dtype=float)

    def predict_proba(self, texts, as_numpy=True):
        return self._probs[: len(texts)]


def _clf(probs):
    return im.SetFitIntentClassifier(_FakeSetFit(probs), CFG)


def _row(**p):
    row = np.full(len(CLASSES), 0.0)
    for label, value in p.items():
        row[CLASSES.index(label)] = value
    return row


def test_predict_uses_the_configured_fallback():
    clf = _clf(
        [_row(mean_reversion=0.9, out_of_scope=0.1), _row(momentum_trend=0.4, mean_reversion=0.35, out_of_scope=0.25)]
    )
    labels, scores = clf.predict_batch(["a", "b"])
    assert labels == ["mean_reversion", CFG["classifier"]["fallback_label"]]
    assert scores == pytest.approx([0.9, 0.4])
    assert clf("a")[0] == "mean_reversion"  # callable like the DistilBERT classifier
    assert getattr(clf, "refuse_p", None) is None


def test_logits_are_log_probabilities_and_the_rule_applies():
    probs = [_row(momentum_trend=0.7, out_of_scope=0.3)]
    clf = _clf(probs)
    logits = clf.logits_batch(["a"])
    from tradelens import calibration

    np.testing.assert_allclose(
        calibration.softmax(logits, 1.0), np.clip(probs, 1e-12, 1) / np.clip(probs, 1e-12, 1).sum(), atol=1e-9
    )
    assert clf.probabilities("a")["momentum_trend"] == pytest.approx(0.7)
    clf.set_rule({"temperature": 1.0, "oos_threshold": 0.25})
    assert clf.predict("a")[0] == "out_of_scope" and clf.refuse_p == 0.25


def test_load_intent_classifier_dispatches(tmp_path, monkeypatch):
    im.write_checkpoint_meta(tmp_path, im.setfit_checkpoint_meta(CFG, "a" * 64, 42))
    monkeypatch.setattr(im.SetFitIntentClassifier, "load", classmethod(lambda cls, path, cfg: ("setfit", path)))
    assert im.load_intent_classifier(tmp_path, CFG) == ("setfit", tmp_path)


# ---------- app, scripts, frozen run, targets ----------


def test_make_classifier_uses_the_target_family():
    src = (REPO / "src/tradelens/llm.py").read_text(encoding="utf-8")
    assert "target_settings(" in src and "load_intent_classifier(" in src and "check_intent_checkpoint(" in src


def test_scripts_load_through_the_dispatcher():
    for name in ("calibrate_classifier.py", "check_calibrated_rule.py", "measure_latency.py", "run_test_eval.py"):
        src = (REPO / "scripts" / name).read_text(encoding="utf-8")
        assert "IntentClassifier.load(" not in src or "load_intent_classifier(" in src, name
        assert "load_intent_classifier(" in src, name


def test_frozen_run_reports_distilbert_as_a_comparison():
    src = (REPO / "scripts/run_test_eval.py").read_text(encoding="utf-8")
    assert 'f"CMP DistilBERT {' in src or '"CMP DistilBERT' in src
    payload = {
        "checkpoints": {"FT 42": "models/intent-setfit"},
        "table": [
            {"model": "B2", "t2_macro_f1": 0.70},
            {"model": "CMP DistilBERT 42", "t2_macro_f1": 0.99},
            {"model": "FT 42", "t2_macro_f1": 0.80},
        ],
    }
    by_id = {t["id"]: t for t in targets.TARGETS}
    assert by_id["clf_beats_baselines"]["check"](payload) is True  # the comparison row is not a baseline


def test_train_script():
    src = (REPO / "scripts/train_setfit.py").read_text(encoding="utf-8")
    assert "setfit_checkpoint_meta(" in src and "load_validation_data" in src and "rag_test" not in src


def test_space_requirements_include_setfit():
    reqs = (REPO / "app/requirements.txt").read_text(encoding="utf-8")
    assert "setfit==" in reqs


def test_local_setfit_checkpoint_matches_config_if_present():
    """Mirrors the DistilBERT deployed-checkpoint guard for the target model once it exists locally or is pinned."""
    fixture = REPO / "tests/fixtures/deployed_setfit_meta.json"
    if not fixture.is_file():
        pytest.skip("no SetFit checkpoint pinned yet")
    from tradelens.data import sha256_file

    deployed = json.loads(fixture.read_text(encoding="utf-8"))
    assert im.setfit_checkpoint_meta(CFG, sha256_file(REPO / CFG["intents"]["dataset"]), 42) == deployed
