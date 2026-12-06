"""Build and load the group-split intent dataset."""

import json
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from tradelens import guard
from tradelens.config import _REPO_ROOT, config_hash, git_commit

CLASSES = (
    "momentum_trend",
    "mean_reversion",
    "volatility_regime",
    "volume_orderflow",
    "backtest_methodology",
    "out_of_scope",
)
_SEED_COLUMNS = ["text", "label", "group_id", "source"]
_LLM_SOURCES = ("llm_paraphrase", "hard_negative")
# Sealed evaluation-set paths and schemas: they never change the trained weights, so the checkpoint hash ignores them.
EVAL_ONLY_KEYS = (
    "hard",
    "hard_columns",
    "hard_ambiguous",
    "hard_ambiguous_columns",
    "outsider",
    "outsider_columns",
    "outsider_ambiguous",
    "outsider_ambiguous_columns",
)
_OVERLAP_COLUMNS = ["hard_id", "group_id", "text", "hard_text", "cosine"]

_SHARED_SLOTS = (
    ("BTC", "ETH", "bitcoin", "ether"),
    ("hourly", "1h", "daily"),
    ("low-volatility", "high-volatility"),
    ("24-bar", "36-bar", "48-bar"),
    ("10-period", "14-period", "20-period"),
)
_INDICATOR_SLOTS = {
    "momentum_trend": (("SMA", "EMA"), ("simple moving average", "exponential moving average")),
    "volatility_regime": (("Donchian channel", "price channel"),),
    "volume_orderflow": (("taker-buy share", "aggressive-buy share"),),
}
_QUESTION_FRAMES = (
    "Can you answer this: {}",
    "Can you explain this research question: {}",
    "I'm trying to understand the following: {}",
    "I'd like to know: {}",
    "Could you clarify this for me: {}",
    "Here's what I'm wondering: {}",
    "A question I'd like to explore: {}",
    "Could you walk me through this question: {}",
)


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def load_seeds(path: str | Path, cfg: dict) -> pd.DataFrame:
    """Read seeds and validate text, labels and group assignments."""
    seeds = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = set(_SEED_COLUMNS) - set(seeds.columns)
    if missing:
        raise ValueError(f"Missing seed columns: {', '.join(sorted(missing))}")
    if not seeds["label"].isin(CLASSES).all() or not seeds["label"].isin(cfg["intents"]["classes"]).all():
        raise ValueError("Seed labels must be configured intent classes")
    if seeds["text"].str.strip().eq("").any():
        raise ValueError("Seed text must not be empty")
    if seeds["group_id"].str.strip().eq("").any():
        raise ValueError("Seed group_id must not be empty")
    if seeds.groupby("group_id")["label"].nunique().gt(1).any():
        raise ValueError("Each seed group_id must map to exactly one label")
    return seeds[_SEED_COLUMNS]


def load_llm_variants(
    path: str | Path, seeds: pd.DataFrame, cfg: dict, *, only_seed_groups: bool = False
) -> pd.DataFrame:
    """Validate generated rows against the configured classes and their seed groups.

    With ``only_seed_groups``, rows of groups that are not in ``seeds`` (e.g. a fixture seed file) are dropped first.
    """
    variants = pd.read_csv(path, dtype=str, keep_default_na=False)
    if only_seed_groups and "group_id" in variants:
        variants = variants.loc[variants["group_id"].isin(seeds["group_id"])]
    missing = {*_SEED_COLUMNS, "model"} - set(variants.columns)
    if missing:
        raise ValueError(f"Missing LLM variant columns: {', '.join(sorted(missing))}")
    if variants["text"].str.strip().eq("").any():
        raise ValueError("LLM variant text must not be empty")
    if not variants["source"].isin(_LLM_SOURCES).all():
        raise ValueError("LLM variant source must be llm_paraphrase or hard_negative")
    if not variants["label"].isin(cfg["intents"]["classes"]).all():
        raise ValueError("LLM variant labels must be configured intent classes")

    seed_labels = seeds.drop_duplicates("group_id").set_index("group_id")["label"]
    group_labels = variants["group_id"].map(seed_labels)
    if group_labels.isna().any():
        raise ValueError("LLM variant group_id must belong to a seed group")
    same_label = variants["label"].eq(group_labels)
    if (variants["source"].eq("llm_paraphrase") & ~same_label).any():
        raise ValueError("An LLM paraphrase must keep its seed's label")
    if (variants["source"].eq("hard_negative") & same_label).any():
        raise ValueError("A hard negative must have a different label from its seed")
    return variants[_SEED_COLUMNS]


def _template_variants(text: str, label: str) -> Iterator[str]:
    for slots in (*_SHARED_SLOTS, *_INDICATOR_SLOTS.get(label, ())):
        pattern = r"\b(?:" + "|".join(re.escape(slot) for slot in slots) + r")\b"
        matches = list(re.finditer(pattern, text, flags=re.IGNORECASE))
        terms = {match[0].casefold() for match in matches}
        if len(terms) == 1:
            for replacement in slots:
                if replacement.casefold() not in terms:
                    yield re.sub(pattern, replacement, text, flags=re.IGNORECASE)


def _noise_variants(text: str) -> Iterator[str]:
    yield text.lower()
    yield text.rstrip("?!.,")
    yield f"{text} pls"
    yield re.sub(r"\bplease\b", "pls", text, flags=re.IGNORECASE)
    yield re.sub(r"\bcan you\b", "can u", text, flags=re.IGNORECASE)
    for word in re.finditer(r"\b[A-Za-z]{5,}\b", text):
        index = word.start() + 1
        yield text[:index] + text[index + 1] + text[index] + text[index + 2 :]
        yield text[:index] + text[index + 1 :]


def expand(seeds: pd.DataFrame, cfg: dict, seed: int, llm_variants: pd.DataFrame | None = None) -> pd.DataFrame:
    """Generate rule-based variants, then append generated rows within each group's limits."""
    rng = np.random.default_rng(seed)
    limit = cfg["intents"]["variants_per_seed"]
    rows = []
    # Reserve seed texts so a variant cannot displace an original during deduplication.
    seen = set(seeds["text"])
    for text, label, group, _ in seeds[_SEED_COLUMNS].itertuples(index=False, name=None):
        rows.append((text, label, group, "seed"))
        question = text.strip()
        candidates = {
            "template": list(_template_variants(question, label)),
            "paraphrase": [frame.format(question) for frame in _QUESTION_FRAMES],
            "noise": list(_noise_variants(question)),
        }
        for pool in candidates.values():
            rng.shuffle(pool)

        count = 0
        while count < limit and any(candidates.values()):
            for source, pool in candidates.items():
                while pool:
                    variant = pool.pop()
                    if variant and variant not in seen:
                        rows.append((variant, label, group, source))
                        seen.add(variant)
                        count += 1
                        break
                if count == limit:
                    break
        if count < (limit + 1) // 2:
            raise ValueError(f"Too few distinct variants for seed group {group!r}")

    if llm_variants is not None:
        limits = {
            "llm_paraphrase": cfg["intents"]["llm_paraphrases_per_seed"],
            "hard_negative": cfg["intents"]["hard_negatives_per_seed"],
        }
        counts = Counter()
        for text, label, group, source in llm_variants[_SEED_COLUMNS].itertuples(index=False, name=None):
            key = (group, source)
            if text not in seen and counts[key] < limits[source]:
                rows.append((text, label, group, source))
                seen.add(text)
                counts[key] += 1
    return pd.DataFrame(rows, columns=_SEED_COLUMNS)


def dedup(df: pd.DataFrame, embedder, threshold: float) -> pd.DataFrame:
    """Keep the first exact match and remove semantic duplicates across groups."""
    exact = df["text"].map(_normalize)
    unique = df.loc[~exact.duplicated()]
    if unique.empty:
        return unique.copy()

    vectors = np.asarray(embedder.encode(unique["text"].tolist(), normalize_embeddings=True))
    groups = unique["group_id"].to_numpy()
    kept = np.zeros(len(unique), dtype=bool)
    for i, vector in enumerate(vectors):
        other_groups = kept[:i] & (groups[:i] != groups[i])
        kept[i] = not np.any(vectors[:i][other_groups] @ vector > threshold)
    return unique.iloc[kept].copy()


def group_split(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Assign test groups first, then divide the remainder into train and validation."""
    split = cfg["intents"]["split"]
    first = GroupShuffleSplit(n_splits=1, test_size=split["test"], random_state=split["seed"])
    remainder, test = next(first.split(df, groups=df["group_id"]))
    remaining = df.iloc[remainder]
    second = GroupShuffleSplit(
        n_splits=1, test_size=split["val"] / (split["train"] + split["val"]), random_state=split["seed"]
    )
    train, val = next(second.split(remaining, groups=remaining["group_id"]))
    labels = np.empty(len(df), dtype=object)
    labels[test] = "test"
    labels[remainder[train]] = "train"
    labels[remainder[val]] = "val"
    return df.assign(split=labels)


def _owner_seeds_path(cfg: dict) -> Path:
    path = _REPO_ROOT / cfg["intents"]["seeds"]
    if not path.is_file():
        raise FileNotFoundError(f"Intent seeds are missing at {path}. The owner (Atul, T2.9) must supply them.")
    return path


def build_dataset(cfg: dict, embedder) -> dict:
    """Build the dataset and write its reproducibility metadata."""
    settings = cfg["intents"]
    seeds = load_seeds(_owner_seeds_path(cfg), cfg)
    seed = settings["split"]["seed"]
    threshold = settings["dedup_cosine"]
    variants = None
    if variants_path := settings.get("llm_variants"):
        variants = load_llm_variants(_REPO_ROOT / variants_path, seeds, cfg, only_seed_groups=True)
    expanded = expand(seeds, cfg, seed, llm_variants=variants)
    dataset = group_split(dedup(expanded, embedder, threshold), cfg)
    meta = {
        "config_hash": config_hash(cfg),
        "git_commit": git_commit(),
        "seed": seed,
        "paraphraser": settings["paraphraser"],
        "embedding_model": cfg["models"]["embedding"],
        "dedup_cosine": threshold,
        "n_rows": len(dataset),
        "n_llm_rows": int(dataset["source"].isin(_LLM_SOURCES).sum()),
        "class_counts": dataset["label"].value_counts().reindex(CLASSES, fill_value=0).to_dict(),
        "split_counts": dataset["split"].value_counts().to_dict(),
    }
    dataset_path = _REPO_ROOT / settings["dataset"]
    meta_path = _REPO_ROOT / settings["dataset_meta"]
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(dataset_path, index=False, lineterminator="\n", encoding="utf-8")
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return meta


def load_dataset(cfg: dict, splits: Iterable[str]) -> pd.DataFrame:
    """Load rows for the requested, authorized splits."""
    checked = guard.check_splits(splits)
    df = pd.read_csv(_REPO_ROOT / cfg["intents"]["dataset"], dtype=str, keep_default_na=False)
    return df.loc[df["split"].isin(checked)].copy()


def load_hard(cfg: dict) -> pd.DataFrame:
    """Load the held-out questions after the freeze."""
    guard.require_frozen(cfg["intents"]["hard"])
    return pd.read_csv(_REPO_ROOT / cfg["intents"]["hard"], dtype=str, keep_default_na=False)


def load_held_out_questions(cfg: dict) -> pd.DataFrame:
    """Provide the owner's questions to the frozen evaluation runner."""
    return load_hard(cfg)


def load_held_out_ambiguous(cfg: dict) -> pd.DataFrame:
    """Load the held-out questions with two acceptable labels after the freeze."""
    path = cfg["intents"]["hard_ambiguous"]
    guard.require_frozen(path)
    return pd.read_csv(_REPO_ROOT / path, dtype=str, keep_default_na=False)


def load_held_out_outsider(cfg: dict) -> pd.DataFrame:
    """Load the single-label outsider questions after the freeze."""
    path = cfg["intents"]["outsider"]
    guard.require_frozen(path)
    return pd.read_csv(_REPO_ROOT / path, dtype=str, keep_default_na=False)


def load_held_out_outsider_either(cfg: dict) -> pd.DataFrame:
    """Load the outsider questions with two acceptable labels after the freeze."""
    path = cfg["intents"]["outsider_ambiguous"]
    guard.require_frozen(path)
    return pd.read_csv(_REPO_ROOT / path, dtype=str, keep_default_na=False)


def hard_overlap(data_df: pd.DataFrame, hard_df: pd.DataFrame, embedder, threshold: float) -> pd.DataFrame:
    """Report each normalized exact match or above-threshold cosine match."""
    if data_df.empty or hard_df.empty:
        return pd.DataFrame(columns=_OVERLAP_COLUMNS)

    texts = data_df["text"].tolist()
    hard_texts = hard_df["text"].tolist()
    vectors = np.asarray(embedder.encode(texts + hard_texts, normalize_embeddings=True))
    scores = vectors[len(texts) :] @ vectors[: len(texts)].T
    normalized = np.array([_normalize(text) for text in texts])
    groups = data_df["group_id"].to_numpy()
    hits = []
    for hard_id, hard_text, similarities in zip(hard_df["id"], hard_texts, scores, strict=True):
        matches = (normalized == _normalize(hard_text)) | (similarities > threshold)
        for i in np.flatnonzero(matches):
            hits.append((hard_id, groups[i], texts[i], hard_text, float(similarities[i])))
    return pd.DataFrame(hits, columns=_OVERLAP_COLUMNS)
