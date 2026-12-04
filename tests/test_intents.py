"""T4.1–T4.3 / AC4.1–AC4.4 — labelling guide, dataset tooling, group split, sealed hard set.

CI never downloads models: every embedder here is a deterministic fake.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tradelens import guard, intents
from tradelens.config import load_config

REPO = Path(__file__).resolve().parents[1]
CFG = load_config()
CLASSES = CFG["intents"]["classes"]


class FakeEmbedder:
    """Bag-of-lowercase-words hashing embedder: identical word sets → cosine 1; disjoint → ~0."""

    def encode(self, texts, normalize_embeddings=True, **_):
        out = np.zeros((len(texts), 256), dtype="float32")
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                out[i, hash(w) % 256] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


def _cfg(tmp_path):
    cfg = copy.deepcopy(CFG)
    cfg["intents"]["seeds"] = cfg["intents"]["seeds_fixture"]
    cfg["intents"]["dataset"] = str(tmp_path / "dataset.csv")
    cfg["intents"]["dataset_meta"] = str(tmp_path / "dataset.json")
    return cfg


def _seeds():
    return intents.load_seeds(REPO / CFG["intents"]["seeds_fixture"], CFG)


# ---------- AC4.1 labelling guide ----------


def test_labeling_guide_structure():
    text = (REPO / "data/intents/LABELING.md").read_text(encoding="utf-8")
    for cls in CLASSES:
        m = re.search(rf"^## `?{cls}`?\s*$(.*?)(?=^## |\Z)", text, flags=re.M | re.S)
        assert m, f"missing section for {cls}"
        body = m.group(1)
        pos = re.search(r"Positives?:?\s*\n((?:\s*[-*\d].*\n?)+)", body)
        near = re.search(r"Near-miss(?:es)?:?\s*\n((?:\s*[-*\d].*\n?)+)", body)
        assert pos and len(re.findall(r"^\s*(?:[-*]|\d+\.)\s+\S", pos.group(1), flags=re.M)) >= 5, cls
        assert near and len(re.findall(r"^\s*(?:[-*]|\d+\.)\s+\S", near.group(1), flags=re.M)) >= 3, cls
        # every near-miss names its correct class
        for line in re.findall(r"^\s*(?:[-*]|\d+\.)\s+(.*)$", near.group(1), flags=re.M):
            assert any(c in line for c in CLASSES if c != cls), line
    assert re.search(r"tie-break", text, flags=re.I)


# ---------- seeds ----------


def test_classes_match_config():
    assert list(intents.CLASSES) == CLASSES and len(CLASSES) == 6


def test_load_seeds_validates(tmp_path):
    seeds = _seeds()
    assert list(seeds.columns[:4]) == ["text", "label", "group_id", "source"]
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"text": ["x"], "label": ["not_a_class"], "group_id": ["g1"], "source": ["seed"]}).to_csv(
        bad, index=False
    )
    with pytest.raises(ValueError):
        intents.load_seeds(bad, CFG)
    bad2 = tmp_path / "bad2.csv"
    pd.DataFrame(
        {"text": ["a", "b"], "label": [CLASSES[0], CLASSES[1]], "group_id": ["g1", "g1"], "source": ["seed"] * 2}
    ).to_csv(bad2, index=False)
    with pytest.raises(ValueError):  # one group_id must not span two labels
        intents.load_seeds(bad2, CFG)
    missing = tmp_path / "missing.csv"
    pd.DataFrame({"text": ["a"], "label": [CLASSES[0]]}).to_csv(missing, index=False)
    with pytest.raises(ValueError):
        intents.load_seeds(missing, CFG)


def test_generator_never_reads_proposed_seeds():
    src = (REPO / "src/tradelens/intents.py").read_text(encoding="utf-8")
    assert "seeds.proposed" not in src


# ---------- expansion ----------


def test_expand_inherits_group_and_label_and_is_deterministic():
    seeds = _seeds()
    a = intents.expand(seeds, CFG, seed=42)
    b = intents.expand(seeds, CFG, seed=42)
    pd.testing.assert_frame_equal(a, b)
    assert set(a["source"]) <= {"seed", "template", "paraphrase", "noise"}
    assert (a["source"] == "seed").sum() == len(seeds)
    per_group = a.groupby("group_id")
    assert per_group.size().max() <= 1 + CFG["intents"]["variants_per_seed"]
    assert per_group.size().min() >= 1 + CFG["intents"]["variants_per_seed"] // 2
    assert (per_group["label"].nunique() == 1).all()
    lab = dict(zip(seeds["group_id"], seeds["label"], strict=True))
    assert (a["group_id"].map(lab) == a["label"]).all()
    assert a["text"].str.strip().str.len().gt(0).all()


def test_noise_variants_differ_from_their_seed():
    a = intents.expand(_seeds(), CFG, seed=42)
    seed_text = a[a["source"] == "seed"].set_index("group_id")["text"]
    noisy = a[a["source"] == "noise"]
    assert len(noisy) > 0
    assert (noisy["text"].to_numpy() != noisy["group_id"].map(seed_text).to_numpy()).all()


# ---------- dedup ----------


def test_dedup_across_groups_only():
    df = pd.DataFrame(
        {
            "text": [
                "does momentum work on btc",
                "Does momentum work on BTC?",
                "does momentum work on btc",
                "volume spikes",
            ],
            "label": [CLASSES[0], CLASSES[0], CLASSES[0], CLASSES[3]],
            "group_id": ["g1", "g1", "g2", "g3"],
            "source": ["seed", "noise", "seed", "seed"],
        }
    )
    out = intents.dedup(df, FakeEmbedder(), threshold=0.95)
    # within-group near-duplicate (g1 noise) is kept; cross-group near-duplicate (g2) is dropped; first occurrence wins
    assert out["group_id"].tolist() == ["g1", "g1", "g3"]


def test_dedup_drops_exact_duplicates_within_group():
    df = pd.DataFrame(
        {"text": ["a b c", "a b c"], "label": [CLASSES[0]] * 2, "group_id": ["g1"] * 2, "source": ["seed", "template"]}
    )
    assert len(intents.dedup(df, FakeEmbedder(), threshold=0.95)) == 1


# ---------- AC4.3 group split ----------


def test_group_split_disjoint_and_deterministic():
    df = intents.expand(_seeds(), CFG, seed=42)
    a = intents.group_split(df, CFG)
    b = intents.group_split(df, CFG)
    assert a["split"].tolist() == b["split"].tolist()
    assert set(a["split"]) == {"train", "val", "test"}
    assert (a.groupby("group_id")["split"].nunique() == 1).all()
    share = a.groupby("split")["group_id"].nunique() / a["group_id"].nunique()
    assert share["train"] == pytest.approx(0.70, abs=0.15)


def test_build_dataset_writes_csv_and_provenance(tmp_path):
    cfg = _cfg(tmp_path)
    out = intents.build_dataset(cfg, FakeEmbedder())
    df = pd.read_csv(cfg["intents"]["dataset"])
    assert list(df.columns) == ["text", "label", "group_id", "source", "split"]
    assert len(df) == out["n_rows"]
    meta = json.loads(Path(cfg["intents"]["dataset_meta"]).read_text())
    for key in (
        "config_hash",
        "git_commit",
        "seed",
        "paraphraser",
        "embedding_model",
        "dedup_cosine",
        "n_rows",
        "class_counts",
    ):
        assert key in meta, key
    assert meta["paraphraser"] == cfg["intents"]["paraphraser"]
    first = Path(cfg["intents"]["dataset"]).read_bytes()
    intents.build_dataset(cfg, FakeEmbedder())
    assert Path(cfg["intents"]["dataset"]).read_bytes() == first  # byte-identical rerun


def test_build_dataset_refuses_missing_owner_seeds(tmp_path):
    cfg = _cfg(tmp_path)
    cfg["intents"]["seeds"] = str(tmp_path / "nope.csv")
    with pytest.raises(FileNotFoundError, match="seeds"):
        intents.build_dataset(cfg, FakeEmbedder())


# ---------- AC4.4 sealed hard set ----------


def test_hard_file_is_header_only():
    """Reads the header line only: once the owner writes rows, no sealed content is read here."""
    expected = ",".join(CFG["intents"]["hard_columns"]) + "\n"
    with open(REPO / CFG["intents"]["hard"], "rb", buffering=0) as f:  # unbuffered: reads exactly these bytes
        header = f.read(len(expected.encode()))
    assert header.decode("utf-8") == expected


def test_hard_loader_refuses_without_freeze():
    with pytest.raises(guard.SealedSplitError):
        intents.load_hard(CFG)


def test_synthetic_test_split_refused_without_freeze(tmp_path):
    cfg = _cfg(tmp_path)
    intents.build_dataset(cfg, FakeEmbedder())
    assert set(intents.load_dataset(cfg, ["train", "val"])["split"]) == {"train", "val"}
    with pytest.raises(guard.SealedSplitError):
        intents.load_dataset(cfg, ["test"])


def test_only_intents_module_may_reference_hard_set():
    """Training and tuning code cannot read the hard set: no other module or script names it."""
    offenders = []
    for path in list((REPO / "src").rglob("*.py")) + list((REPO / "scripts").rglob("*.py")):
        if path.name == "intents.py":
            continue
        src = path.read_text(encoding="utf-8")
        if "hard.csv" in src or re.search(r"""\[["']hard["']\]""", src) or "load_hard" in src:
            offenders.append(str(path.relative_to(REPO)))
    allowed = {"scripts/eval_intents_frozen.py"}  # the one-time, FREEZE-gated evaluation (M8)
    assert set(offenders) <= allowed, offenders


def test_hard_overlap_check():
    data = pd.DataFrame({"text": ["Does momentum work on BTC?", "What regimes exist?"], "group_id": ["g1", "g2"]})
    hard = pd.DataFrame(
        {
            "id": ["H1", "H2"],
            "text": ["does momentum work on btc", "Totally different words here"],
            "label": [CLASSES[0], CLASSES[2]],
        }
    )
    hits = intents.hard_overlap(data, hard, FakeEmbedder(), threshold=0.95)
    assert hits["hard_id"].tolist() == ["H1"] and hits["group_id"].tolist() == ["g1"]
