"""EXT-F1 (pre-freeze extension, 5 Dec 2026): richer intent training data.

- Local-LLM paraphrases (Ollama Qwen, €0) and hard negatives between neighbouring intents are generated once by
  `scripts/generate_intent_variants.py` into a committed CSV, and merged by the dataset builder.
- Every generated row keeps its seed's `group_id`, so a seed's variants never cross train/val/test.
- Fine-tuning can use balanced class weights; the learning curve has more points.
Fixtures and fakes only: no Ollama, no model download, never the hard set.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.test_intents import REPO, FakeEmbedder, _cfg, _seeds
from tradelens import intent_models, intents
from tradelens.config import load_config

CFG = load_config()
CLASSES = CFG["intents"]["classes"]


def _variants(seeds: pd.DataFrame) -> pd.DataFrame:
    """Two paraphrases and one hard negative per seed, deterministic."""
    rows = []
    for i, (text, label, group) in enumerate(seeds[["text", "label", "group_id"]].itertuples(index=False)):
        rows.append((f"In other words, {text.lower()} (v{i}a)", label, group, "llm_paraphrase", "fake"))
        rows.append((f"Put differently: {text.lower()} (v{i}b)", label, group, "llm_paraphrase", "fake"))
        other = CLASSES[(CLASSES.index(label) + 1) % len(CLASSES)]
        rows.append((f"Unrelated neighbour question number {i} about {other}", other, group, "hard_negative", "fake"))
    return pd.DataFrame(rows, columns=["text", "label", "group_id", "source", "model"])


# ---------- config ----------


def test_config_declares_the_llm_variants_and_training_options():
    s = CFG["intents"]
    assert s["llm_variants"] == "data/intents/llm_variants.csv"
    assert s["llm_paraphrases_per_seed"] >= 1 and s["hard_negatives_per_seed"] >= 1
    assert "qwen" in s["paraphraser"].lower()  # AC4.2: the paraphrasing model is recorded
    c = CFG["classifier"]
    assert c["class_weights"] == "balanced"
    sizes = c["curve_sizes"]
    assert sizes[0] == 50 and sizes[-1] == "all" and len(sizes) >= 5  # AC4.8 points kept, more added


# ---------- loading and validating generated rows ----------


def test_load_llm_variants_accepts_valid_rows(tmp_path):
    seeds = _seeds()
    path = tmp_path / "v.csv"
    _variants(seeds).to_csv(path, index=False)
    out = intents.load_llm_variants(path, seeds, CFG)
    assert list(out.columns) == ["text", "label", "group_id", "source"]
    assert set(out["source"]) == {"llm_paraphrase", "hard_negative"}


@pytest.mark.parametrize(
    "mutate",
    [
        lambda df: df.assign(group_id="no-such-seed-group"),  # must belong to a seed group
        lambda df: df.assign(source="template"),  # only the two generated sources
        lambda df: df.assign(label="not_a_class"),
        # a paraphrase must keep its seed's label
        lambda df: df.assign(label=np.where(df["source"].eq("llm_paraphrase"), "out_of_scope_x", df["label"])),
        lambda df: df.assign(text=""),
    ],
)
def test_load_llm_variants_rejects_bad_rows(mutate, tmp_path):
    seeds = _seeds()
    path = tmp_path / "v.csv"
    mutate(_variants(seeds)).to_csv(path, index=False)
    with pytest.raises(ValueError):
        intents.load_llm_variants(path, seeds, CFG)


def test_hard_negative_with_its_seeds_label_is_rejected(tmp_path):
    seeds = _seeds()
    df = _variants(seeds)
    first_seed_label = seeds["label"].iloc[0]
    df.loc[df["source"].eq("hard_negative"), "label"] = df.loc[df["source"].eq("hard_negative"), "group_id"].map(
        seeds.set_index("group_id")["label"]
    )
    assert (df.loc[df["source"].eq("hard_negative"), "label"].iloc[0]) == first_seed_label
    path = tmp_path / "v.csv"
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match="hard negative"):
        intents.load_llm_variants(path, seeds, CFG)


# ---------- expansion and splits ----------


def test_expand_adds_llm_rows_within_the_per_seed_limits():
    seeds = _seeds()
    cfg = copy.deepcopy(CFG)
    cfg["intents"]["llm_paraphrases_per_seed"] = 1
    cfg["intents"]["hard_negatives_per_seed"] = 1
    variants = _variants(seeds)[["text", "label", "group_id", "source"]]
    out = intents.expand(seeds, cfg, 42, llm_variants=variants)
    per_group = out.groupby(["group_id", "source"]).size()
    assert per_group.xs("llm_paraphrase", level="source").max() == 1
    assert per_group.xs("hard_negative", level="source").max() == 1
    without = intents.expand(seeds, cfg, 42)
    assert not set(without["source"]) & {"llm_paraphrase", "hard_negative"}
    # the rule-based rows are unchanged by adding LLM rows
    rule = out.loc[~out["source"].isin(["llm_paraphrase", "hard_negative"])].reset_index(drop=True)
    pd.testing.assert_frame_equal(rule, without.reset_index(drop=True))


def test_built_dataset_keeps_each_seed_group_in_one_split(tmp_path):
    cfg = _cfg(tmp_path)
    path = tmp_path / "v.csv"
    _variants(_seeds()).to_csv(path, index=False)
    cfg["intents"]["llm_variants"] = str(path)
    meta = intents.build_dataset(cfg, FakeEmbedder())
    df = pd.read_csv(cfg["intents"]["dataset"], dtype=str, keep_default_na=False)
    assert df.groupby("group_id")["split"].nunique().max() == 1
    assert {"llm_paraphrase", "hard_negative"} <= set(df["source"])
    assert meta["n_llm_rows"] == int(df["source"].isin(["llm_paraphrase", "hard_negative"]).sum())
    assert "qwen" in meta["paraphraser"].lower()


def test_build_dataset_refuses_a_missing_configured_variants_file(tmp_path):
    cfg = _cfg(tmp_path)
    cfg["intents"]["llm_variants"] = str(tmp_path / "missing.csv")
    with pytest.raises(FileNotFoundError):
        intents.build_dataset(cfg, FakeEmbedder())


def test_committed_variants_file_is_valid_and_covers_every_seed():
    seeds = intents.load_seeds(REPO / CFG["intents"]["seeds"], CFG)
    out = intents.load_llm_variants(REPO / CFG["intents"]["llm_variants"], seeds, CFG)
    assert set(out["group_id"]) == set(seeds["group_id"])
    assert out["source"].eq("hard_negative").any()


def test_generated_rows_never_come_from_the_hard_set():
    """The generator script never names the sealed files (same rule as tests/test_intents.py)."""
    src = (REPO / "scripts/generate_intent_variants.py").read_text(encoding="utf-8")
    assert "hard.csv" not in src and "hard_ambiguous" not in src and "load_hard" not in src
    assert "rag_test" not in src


# ---------- generator helpers (no network) ----------


def _generator():
    sys.path.insert(0, str(REPO / "scripts"))
    import generate_intent_variants

    return generate_intent_variants


def test_neighbours_come_from_the_labeling_guide():
    gen = _generator()
    neighbours = gen.neighbours(REPO / "data/intents/LABELING.md", CLASSES)
    assert set(neighbours) == set(CLASSES)
    for label, others in neighbours.items():
        assert others and label not in others and set(others) <= set(CLASSES)


def test_parse_lines_strips_numbering_and_keeps_n():
    gen = _generator()
    raw = "1. First question?\n2) Second question?\n- Third question?\n\n4. Fourth one?\n"
    assert gen.parse_lines(raw, 3) == ["First question?", "Second question?", "Third question?"]


def test_generate_rows_with_a_fake_model():
    gen = _generator()
    seeds = _seeds().head(3)

    def fake(prompt: str) -> str:
        return "\n".join(f"{i}. A rewritten question {i} {len(prompt)}?" for i in range(1, 9))

    neighbours = {c: [o for o in CLASSES if o != c][:2] for c in CLASSES}
    rows = gen.generate_rows(seeds, fake, neighbours, n_paraphrases=4, n_negatives=2, model="fake", seed=42)
    assert len(rows) == 3 * (4 + 2)
    assert set(rows["source"]) == {"llm_paraphrase", "hard_negative"}
    hn = rows.loc[rows["source"].eq("hard_negative")]
    seed_label = seeds.set_index("group_id")["label"]
    assert (hn["label"] != hn["group_id"].map(seed_label)).all()


# ---------- class weights ----------


def test_balanced_class_weights():
    labels = ["a", "a", "a", "b"]
    w = intent_models.class_weights(labels, ["a", "b"])
    assert w == pytest.approx([4 / (2 * 3), 4 / (2 * 1)])
    assert intent_models.class_weights(["a", "b"], ["a", "b", "c"])[2] == 0.0  # absent class gets no weight


def test_curve_sizes_resolve_against_train_size():
    assert intent_models.resolve_curve_sizes([50, 150, 300, "all"], 200) == [50, 150, 200]


def test_paths_exist_for_documentation():
    assert Path(REPO / "data/intents/LABELING.md").is_file()


def test_checkpoint_hash_ignores_sealed_eval_set_paths():
    """Adding or moving a sealed evaluation file must not invalidate a trained checkpoint (it did after #20/#25)."""
    im = intent_models
    base = im.training_config_hash(CFG)
    sealed = copy.deepcopy(CFG)
    for key in intents.EVAL_ONLY_KEYS:
        sealed["intents"].pop(key, None)
    assert im.training_config_hash(sealed) == base
    sealed["intents"]["some_new_eval_set"] = "x"  # unknown keys still count: only listed evaluation keys are ignored
    assert im.training_config_hash(sealed) != base
    trained = copy.deepcopy(CFG)
    trained["intents"]["hard_negatives_per_seed"] += 1
    assert im.training_config_hash(trained) != base
    assert set(intents.EVAL_ONLY_KEYS) <= set(CFG["intents"])


def test_config_still_matches_the_deployed_checkpoint():
    """The app silently falls back to keyword rules when the training hash drifts (#20, #25, and nearly #31).

    `tests/fixtures/deployed_checkpoint_meta.json` is the `tradelens_meta.json` of the pinned Hub revision. A config
    change that alters it needs a retrain, an owner upload and a `hub_revision` bump, then this fixture is updated.
    """
    import json

    from tradelens.data import sha256_file

    deployed = json.loads((REPO / "tests/fixtures/deployed_checkpoint_meta.json").read_text(encoding="utf-8"))
    dataset_sha = sha256_file(REPO / CFG["intents"]["dataset"])
    assert intent_models.checkpoint_meta(CFG, dataset_sha, 42) == deployed
