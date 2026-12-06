"""EXT-F2 (owner, 5 Dec 2026): a val-only comparison of intent model families, 3 seeds each.

DistilBERT fine-tuning (the target-2 model, unchanged), DeBERTa-v3-small fine-tuning with the same recipe,
frozen MiniLM sentence embeddings + logistic regression, and SetFit on MiniLM. A table only: the app and the frozen
target-2 evaluation keep DistilBERT. Fakes only here: no model download, no training, never a sealed file.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest

from tests.test_intents import FakeEmbedder
from tradelens import intent_models, model_compare
from tradelens.config import load_config

REPO = Path(__file__).resolve().parents[1]
CFG = load_config()


def test_config_lists_the_families_and_keeps_distilbert_as_the_base():
    c = CFG["classifier"]
    assert list(c["compare_models"]) == ["distilbert", "deberta_v3_small", "minilm_lr", "setfit_minilm"]
    assert c["compare_models"]["distilbert"] == c["base"]  # the target-2 model is unchanged
    assert c["setfit"]["num_iterations"] >= 1


def test_embedding_logistic_regression_learns_separable_texts():
    texts = ["momentum trend crossover", "trend momentum breakout", "funding rate tomorrow", "price tomorrow exact"]
    labels = ["momentum_trend", "momentum_trend", "out_of_scope", "out_of_scope"]
    model = model_compare.EmbeddingLogReg(FakeEmbedder(), seed=42).fit(texts, labels)
    assert model.predict(["momentum trend", "exact price tomorrow"]) == ["momentum_trend", "out_of_scope"]


def test_finetune_accepts_a_base_model_override():
    params = inspect.signature(intent_models.finetune).parameters
    assert "base" in params and params["base"].default is None  # None keeps classifier.base


def test_compare_table_aggregates_seeds():
    rows = [
        {"family": "a", "seed": 42, "macro_f1": 0.6, "accuracy": 0.7, "oos_recall": 0.9, "train_s": 10.0},
        {"family": "a", "seed": 43, "macro_f1": 0.8, "accuracy": 0.9, "oos_recall": 1.0, "train_s": 12.0},
        {"family": "b", "seed": 42, "macro_f1": 0.5, "accuracy": 0.5, "oos_recall": 0.5, "train_s": 1.0},
    ]
    table = model_compare.compare_table(rows).set_index("family")
    assert list(table.reset_index().columns) == [
        "family",
        "n_seeds",
        "macro_f1_mean",
        "macro_f1_sd",
        "accuracy_mean",
        "oos_recall_mean",
        "train_s_mean",
    ]
    assert table.loc["a", "macro_f1_mean"] == pytest.approx(0.7)
    assert table.loc["a", "macro_f1_sd"] == pytest.approx(0.1414213562)
    assert table.loc["b", "macro_f1_sd"] == 0.0 and table.loc["a", "n_seeds"] == 2
    assert table.index.tolist() == ["a", "b"]  # sorted by macro_f1_mean, descending


def test_compare_script_is_val_only():
    src = (REPO / "scripts/compare_intent_models.py").read_text(encoding="utf-8")
    assert "load_validation_data" in src
    assert not re.search(r"""["']test["']""", src) and "hard" not in src and "outsider" not in src
    assert "rag_test" not in src


def test_app_does_not_use_the_comparison_models():
    for path in [REPO / "app/app.py", REPO / "src/tradelens/llm.py", REPO / "src/tradelens/ask.py"]:
        text = path.read_text(encoding="utf-8")
        assert "model_compare" not in text and "deberta" not in text.lower() and "setfit" not in text.lower()
