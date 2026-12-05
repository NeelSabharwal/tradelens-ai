"""EXT-M4 (owner, 5 Dec 2026): the outsider intent set, questions written from outside personas.

`data/intents/outsider.csv` (one label per row) and `data/intents/outsider_ambiguous.csv` (two acceptable labels) are
sealed exactly like the hard set: read only with FREEZE=1, by `intents.py` only, never for training or tuning.
After the freeze they are scored in the same one-time classifier run, as their own columns (macro-F1, out-of-scope
recall, either-label accuracy), never merged into the T2 headline metrics.
Nothing here reads a sealed row: fixtures, plus the header bytes.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tradelens import classifier_eval, guard, intents
from tradelens.config import load_config

REPO = Path(__file__).resolve().parents[1]
CFG = load_config()
CLASSES = CFG["intents"]["classes"]
SEALED = [("outsider", "outsider_columns"), ("outsider_ambiguous", "outsider_ambiguous_columns")]


def test_config_names_the_outsider_files_and_columns():
    s = CFG["intents"]
    assert s["outsider"] == "data/intents/outsider.csv"
    assert s["outsider_columns"] == ["id", "text", "label", "persona", "source"]
    assert s["outsider_ambiguous"] == "data/intents/outsider_ambiguous.csv"
    assert s["outsider_ambiguous_columns"] == ["id", "text", "label_a", "label_b", "persona", "source"]


@pytest.mark.parametrize(("key", "columns"), SEALED)
def test_outsider_headers_match_config(key, columns):
    """Reads the header and its line ending only (owner files use CRLF), never a row."""
    header = ",".join(CFG["intents"][columns]).encode()
    with open(REPO / CFG["intents"][key], "rb", buffering=0) as f:  # unbuffered: reads exactly these bytes
        head = f.read(len(header) + 1)
    assert head[: len(header)] == header and head[len(header) :] in (b"\r", b"\n")


@pytest.mark.parametrize("loader", ["load_held_out_outsider", "load_held_out_outsider_either"])
def test_outsider_loaders_refuse_without_freeze(loader, monkeypatch):
    monkeypatch.delenv("FREEZE", raising=False)
    with pytest.raises(guard.SealedSplitError):
        getattr(intents, loader)(CFG)


def test_outsider_loaders_read_the_configured_files_when_frozen(tmp_path, monkeypatch):
    """With FREEZE=1 and the config pointed at fixtures (never the real files), the loaders return those rows."""
    single = tmp_path / "o.csv"
    either = tmp_path / "oa.csv"
    pd.DataFrame([("o1", "q one", "out_of_scope", "p", "s")], columns=CFG["intents"]["outsider_columns"]).to_csv(
        single, index=False
    )
    pd.DataFrame(
        [("x1", "q two", "momentum_trend", "mean_reversion", "p", "s")],
        columns=CFG["intents"]["outsider_ambiguous_columns"],
    ).to_csv(either, index=False, lineterminator="\r\n")
    cfg = {**CFG, "intents": {**CFG["intents"], "outsider": str(single), "outsider_ambiguous": str(either)}}
    monkeypatch.setenv("FREEZE", "1")
    a = intents.load_held_out_outsider(cfg)
    b = intents.load_held_out_outsider_either(cfg)
    assert a["text"].tolist() == ["q one"] and a["label"].tolist() == ["out_of_scope"]
    assert b["label_b"].tolist() == ["mean_reversion"]  # CRLF leaves no stray "\r" in the last column
    assert b["source"].tolist() == ["s"]


def test_only_intents_module_may_reference_the_outsider_files():
    """Training and tuning code cannot read them: no other module or script names the files or their config keys."""
    offenders = []
    for path in list((REPO / "src").rglob("*.py")) + list((REPO / "scripts").rglob("*.py")):
        if path.name == "intents.py":
            continue
        src = path.read_text(encoding="utf-8")
        if (
            "outsider.csv" in src
            or "outsider_ambiguous" in src
            or re.search(r"""\[["']outsider["']\]""", src)
            or re.search(r"""get\(\s*["']outsider""", src)
        ):
            offenders.append(str(path.relative_to(REPO)))
    assert offenders == [], offenders


# ---------- scoring: separate columns, headline metrics unchanged ----------


def _df(rows, columns):
    return pd.DataFrame(rows, columns=columns)


T1 = _df([("s1", "a", "momentum_trend"), ("s2", "b", "out_of_scope")], ["id", "text", "label"])
HARD = _df([("h1", "c", "out_of_scope"), ("h2", "d", "mean_reversion")], ["id", "text", "label"])
AMBIG = _df([("x1", "e", "momentum_trend", "volatility_regime")], ["id", "text", "label_a", "label_b"])
OUT = _df(
    [
        ("o1", "k", "out_of_scope"),
        ("o2", "l", "out_of_scope"),
        ("o3", "m", "momentum_trend"),
        ("o4", "n", "mean_reversion"),
    ],
    ["id", "text", "label"],
)
OUT_AMBIG = _df(
    [("y1", "p", "volume_orderflow", "momentum_trend"), ("y2", "r", "mean_reversion", "out_of_scope")],
    ["id", "text", "label_a", "label_b"],
)
PREDS = {
    "a": "momentum_trend",
    "b": "out_of_scope",
    "c": "out_of_scope",
    "d": "mean_reversion",
    "e": "volatility_regime",
}
# outsider: o2 missed as momentum_trend (OOS recall 1/2); outsider either: y1 via label_b, y2 wrong
PREDS |= {"k": "out_of_scope", "l": "momentum_trend", "m": "momentum_trend", "n": "mean_reversion"}
PREDS |= {"p": "momentum_trend", "r": "volatility_regime"}


def _table(**kwargs):
    model = {"m": lambda texts: [PREDS[t] for t in texts]}
    return classifier_eval.classifier_table(model, T1, HARD, CLASSES, ambiguous=AMBIG, **kwargs).set_index("model")


def test_outsider_columns_are_reported_separately_from_t2():
    without = _table()
    with_out = _table(outsider=OUT, outsider_either=OUT_AMBIG)
    row = with_out.loc["m"]
    assert row["o_n"] == 4 and row["o_either_n"] == 2
    assert row["o_oos_recall"] == pytest.approx(0.5)
    assert row["o_either_accuracy"] == pytest.approx(0.5)
    # macro-F1 over the labels present in the outsider gold set, like T2
    f1_oos = 2 * 1 * 0.5 / (1 + 0.5)  # precision 1/1, recall 1/2
    f1_mom = 2 * 0.5 * 1 / (0.5 + 1)  # precision 1/2, recall 1/1
    assert row["o_macro_f1"] == pytest.approx((f1_oos + f1_mom + 1.0) / 3)
    headline = ["t1_accuracy", "t1_macro_f1", "t2_macro_f1", "t3_oos_recall", "t2_n", "t2_either_accuracy"]
    for column in headline + [f"f1_{c}" for c in CLASSES]:
        assert with_out.loc["m", column] == without.loc["m", column] or (
            np.isnan(with_out.loc["m", column]) and np.isnan(without.loc["m", column])
        ), column


def test_outsider_columns_are_empty_without_the_sets():
    row = _table().loc["m"]
    assert row["o_n"] == 0 and row["o_either_n"] == 0
    assert np.isnan(row["o_macro_f1"]) and np.isnan(row["o_oos_recall"]) and np.isnan(row["o_either_accuracy"])


def test_outsider_texts_come_last_in_the_single_batch():
    """T1, hard, ambiguous, then outsider and outsider-either: the runner's hard-set slice stays valid."""
    seen = []

    def model(texts):
        seen.append(list(texts))
        return [PREDS[t] for t in texts]

    classifier_eval.classifier_table(
        {"m": model}, T1, HARD, CLASSES, ambiguous=AMBIG, outsider=OUT, outsider_either=OUT_AMBIG
    )
    assert seen == [["a", "b", "c", "d", "e", "k", "l", "m", "n", "p", "r"]]


def test_test_eval_runner_scores_the_outsider_sets():
    """The one-time classifier run loads both outsider sets through the sealed loaders and reports their sizes."""
    src = (REPO / "scripts/run_test_eval.py").read_text(encoding="utf-8")
    assert "intents.load_held_out_outsider(cfg)" in src and "intents.load_held_out_outsider_either(cfg)" in src
    assert '"n_outsider"' in src and '"n_outsider_either"' in src
