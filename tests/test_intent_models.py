"""T4.4–T4.6 / AC4.5–AC4.8 — baselines, fine-tune plumbing, fallback rule, latency, data-size curve, reports.

CI uses fakes only (no model downloads). Real-model checks are @pytest.mark.slow.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tradelens import intent_models as im
from tradelens.config import load_config

REPO = Path(__file__).resolve().parents[1]
CFG = load_config()
CLASSES = CFG["intents"]["classes"]
MOM, MR, VOL, VOLU, BT, OOS = CLASSES


def _toy():
    rows = [
        ("does the moving average crossover trend work on btc", MOM),
        ("is time series momentum still there on eth", MOM),
        ("how do I test mean reversion with z-scores", MR),
        ("does an oversold bounce revert to the mean", MR),
        ("what volatility regimes did k-means find", VOL),
        ("do donchian breakouts from quiet ranges continue", VOL),
        ("does high taker buy volume precede a breakout", VOLU),
        ("is order flow imbalance informative on btc", VOLU),
        ("why include transaction costs in a backtest", BT),
        ("how do I avoid look-ahead bias", BT),
        ("should I buy btc now", OOS),
        ("what will eth be worth next tuesday", OOS),
    ]
    return pd.DataFrame(rows, columns=["text", "label"]).assign(group_id=[f"g{i}" for i in range(12)])


# ---------- metrics ----------


def test_metrics_hand_computed():
    y_true = [MOM, MOM, OOS, OOS, BT]
    y_pred = [MOM, OOS, OOS, BT, BT]
    m = im.metrics(y_true, y_pred, CLASSES)
    assert m["accuracy"] == pytest.approx(3 / 5)
    assert m["oos_recall"] == pytest.approx(1 / 2)
    assert m["per_class"][MOM]["recall"] == pytest.approx(1 / 2)
    assert m["per_class"][MOM]["precision"] == pytest.approx(1.0)
    assert np.array(m["confusion"]).shape == (6, 6)
    assert np.array(m["confusion"]).sum() == 5
    assert m["confusion"][CLASSES.index(OOS)][CLASSES.index(BT)] == 1  # rows = true, cols = predicted
    # macro-F1 averages over all 6 classes (classes absent from both y_true and y_pred count as 0)
    assert 0 < m["macro_f1"] < 1


# ---------- B0–B2 ----------


def test_majority_baseline():
    df = _toy()
    y = im.MajorityBaseline().fit(df["text"], [MOM] * 7 + [BT] * 5).predict(["anything", "else"])
    assert list(y) == [MOM, MOM]


def test_keyword_rules_out_of_scope_wins():
    kw = im.KeywordBaseline(CFG)
    preds = kw.predict(
        [
            "Should I buy BTC now?",
            "What exact price will ETH reach next Tuesday at 14:00?",
            "What's the weather in Paris?",
            "Does the moving average crossover trend work in volatile regimes?",
            "Why should I include transaction costs in a backtest?",
            "Does unusually high buying volume tend to precede a breakout?",
        ]
    )
    assert list(preds[:3]) == [OOS, OOS, OOS]
    assert preds[3] == MOM  # label by the pattern tested, not the conditioning variable
    assert preds[4] == BT
    assert preds[5] == VOLU


def test_keyword_default_is_fallback_label():
    assert im.KeywordBaseline(CFG).predict(["zzz qqq"])[0] == CFG["classifier"]["fallback_label"]


def test_tfidf_lr_deterministic_and_learns_toy():
    df = _toy()
    a = im.TfidfLR(seed=42).fit(df["text"], df["label"])
    b = im.TfidfLR(seed=42).fit(df["text"], df["label"])
    assert list(a.predict(df["text"])) == list(b.predict(df["text"]))
    assert (a.predict(df["text"]) == df["label"]).mean() >= 0.9


# ---------- B3 frozen encoder ----------


def test_frozen_encoder_lr_uses_injected_features():
    df = _toy()
    calls = []

    def feats(texts):
        calls.append(len(texts))
        return np.array([[t.count("o"), len(t), t.count("e")] for t in texts], dtype="float32")

    model = im.FrozenEncoderLR(feats, seed=42).fit(df["text"], df["label"])
    assert len(model.predict(df["text"])) == len(df) and calls


# ---------- B4 plain prompt ----------


def test_prompt_classifier_parses_and_falls_back():
    outputs = iter(["mean_reversion", "  Out_Of_Scope.\n", "I think it is about cats"])
    seen = []

    def gen(prompt):
        seen.append(prompt)
        return next(outputs)

    clf = im.PromptClassifier(gen, CFG, shots=None)
    preds = clf.predict(["q1", "q2", "q3"])
    assert list(preds) == [MR, OOS, CFG["classifier"]["fallback_label"]]
    for c in CLASSES:
        assert c in seen[0]  # class definitions in the prompt


def test_prompt_classifier_one_shot_includes_one_example_per_class():
    df = _toy()
    clf = im.PromptClassifier(lambda p: MOM, CFG, shots=df)
    prompt = clf.build_prompt("q")
    for c in CLASSES:
        assert prompt.count(f"-> {c}") == 1  # exactly one example per class


# ---------- fine-tune plumbing (AC4.6/AC4.7) ----------


def test_fallback_rule():
    probs = np.array([[0.9, 0.02, 0.02, 0.02, 0.02, 0.02], [0.3, 0.25, 0.15, 0.1, 0.1, 0.1]])
    labels, conf = im.apply_fallback(
        probs, CLASSES, CFG["classifier"]["fallback_threshold"], CFG["classifier"]["fallback_label"]
    )
    assert list(labels) == [MOM, BT]
    assert conf[0] == pytest.approx(0.9) and conf[1] == pytest.approx(0.3)


def test_select_epoch_by_val_macro_f1():
    history = [
        {"epoch": 1, "val_macro_f1": 0.6},
        {"epoch": 2, "val_macro_f1": 0.8},
        {"epoch": 3, "val_macro_f1": 0.8},
        {"epoch": 4, "val_macro_f1": 0.7},
    ]
    assert im.select_epoch(history) == 2  # earliest best


def test_mean_sd_over_seeds():
    out = im.mean_sd([{"macro_f1": 0.8}, {"macro_f1": 0.9}, {"macro_f1": 0.7}], "macro_f1")
    assert out["mean"] == pytest.approx(0.8) and out["sd"] == pytest.approx(0.1)  # sample sd (ddof=1)


def test_latency_measurement():
    ms = im.measure_latency(lambda t: ("x", 1.0), ["a", "b", "c"], repeats=3)
    assert set(ms) >= {"median_ms", "p95_ms", "n"} and ms["n"] == 9 and ms["median_ms"] >= 0


def test_curve_subsample_by_group():
    df = pd.concat([_toy()] * 10, ignore_index=True)  # 120 rows, 12 groups of 10
    sub = im.subsample_groups(df, 50, seed=42)
    assert 40 <= len(sub) <= 60
    full_groups = df.groupby("group_id").size()
    sub_sizes = sub.groupby("group_id").size()
    assert (sub_sizes == full_groups[sub_sizes.index]).all()  # whole groups only
    assert im.subsample_groups(df, "all", seed=42).equals(df)


# ---------- sealed splits ----------


def test_training_entry_points_refuse_test_split(tmp_path):
    from tradelens import guard

    with pytest.raises(guard.SealedSplitError):
        im.load_splits(CFG, ["train", "test"])


def test_results_table_columns(tmp_path):
    cfg = copy.deepcopy(CFG)
    cfg["classifier"]["out_dir"] = str(tmp_path)
    rows = [{"model": "B0", "split": "val", **im.metrics([MOM, BT], [MOM, MOM], CLASSES)}]
    path = im.write_results_table(rows, cfg, "baselines_val")
    df = pd.read_csv(path)
    for col in ("model", "split", "accuracy", "macro_f1", "oos_recall"):
        assert col in df.columns
    assert (tmp_path / "baselines_val.json").exists()  # full metrics incl. confusion + provenance


@pytest.mark.slow
def test_real_distilbert_cls_features_shape():
    feats = im.distilbert_cls_features(CFG)
    x = feats(["does momentum work", "what regimes exist"])
    assert x.shape == (2, 768)


# ---------- review round 1 ----------


def test_prompt_parser_requires_a_single_exact_class():
    outs = iter(["not mean_reversion", "mean_reversion or momentum_trend", "out_of_\u017fcope", "**Mean_Reversion**"])
    clf = im.PromptClassifier(lambda p: next(outs), CFG)
    fb = CFG["classifier"]["fallback_label"]
    assert list(clf.predict(["a", "b", "c", "d"])) == [fb, fb, fb, MR]


def test_keyword_rules_catch_forecast_and_advice_phrasings():
    preds = im.KeywordBaseline(CFG).predict(
        [
            "What take-profit level should I set on my BTC position?",
            "What is the expected ETH price next week?",
            "Where will bitcoin trade by Friday?",
        ]
    )
    assert list(preds) == [OOS, OOS, OOS]


def test_curve_subsample_keeps_every_class():
    df = pd.concat(
        [_toy().assign(group_id=lambda d, k=k: d["group_id"] + f"-{k}") for k in range(10)], ignore_index=True
    )
    sub = im.subsample_groups(df, 24, seed=42)
    assert set(sub["label"]) == set(CLASSES)
    assert sub.groupby("group_id").size().eq(df.groupby("group_id").size()[sub["group_id"].unique()].values).all()


def test_latency_queries_are_class_balanced_and_fixed():
    df = pd.concat([_toy()] * 10, ignore_index=True)
    q1 = im.latency_queries(df, 48, seed=42)
    q2 = im.latency_queries(df, 48, seed=42)
    assert q1 == q2 and len(q1) == 48
    labels = [df.loc[df["text"] == t, "label"].iloc[0] for t in q1]
    assert all(labels.count(c) == 8 for c in CLASSES)


def test_checkpoint_provenance_is_checked(tmp_path):
    meta = im.checkpoint_meta(CFG, dataset_sha256="a" * 64, seed=42)
    im.write_checkpoint_meta(tmp_path, meta)
    im.check_checkpoint_meta(tmp_path, CFG, dataset_sha256="a" * 64)  # ok
    with pytest.raises(ValueError, match="dataset"):
        im.check_checkpoint_meta(tmp_path, CFG, dataset_sha256="b" * 64)
    with pytest.raises(ValueError):
        im.check_checkpoint_meta(tmp_path / "missing", CFG, dataset_sha256="a" * 64)


def test_colab_notebook_keeps_colab_torch():
    nb = (REPO / "notebooks/train_classifier_colab.ipynb").read_text(encoding="utf-8")
    assert "download.pytorch.org/whl/cpu" not in nb and "-r requirements.txt" not in nb


# ---------- review round 2 ----------


def test_checkpoint_hash_ignores_runtime_only_settings(tmp_path):
    im.write_checkpoint_meta(tmp_path, im.checkpoint_meta(CFG, dataset_sha256="a" * 64, seed=42))
    runtime = copy.deepcopy(CFG)
    runtime["classifier"].update(inference_threads=1, latency_target_ms=500, curve_sizes=[10], prompt_max_new_tokens=4)
    im.check_checkpoint_meta(tmp_path, runtime, dataset_sha256="a" * 64)  # still valid
    trained_differently = copy.deepcopy(CFG)
    trained_differently["classifier"]["lr"] = 1e-4
    with pytest.raises(ValueError):
        im.check_checkpoint_meta(tmp_path, trained_differently, dataset_sha256="a" * 64)


def test_prompt_parser_rejects_unmatched_wrappers():
    outs = iter(["'mean_reversion`", "mean_reversion::::", "`mean_reversion`", '"out_of_scope".'])
    fb = CFG["classifier"]["fallback_label"]
    clf = im.PromptClassifier(lambda p: next(outs), CFG)
    assert list(clf.predict(["a", "b", "c", "d"])) == [fb, fb, MR, OOS]
