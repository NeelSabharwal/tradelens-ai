"""Intent baselines, fine-tuning, inference, and validation reporting helpers."""

import json
import re
from collections import Counter
from itertools import batched, chain, zip_longest
from math import isfinite
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tradelens import calibration, intents
from tradelens.config import _REPO_ROOT, config_hash, git_commit
from tradelens.data import sha256_file

CHECKPOINT_SEED = 42
_CHECKPOINT_META_FILENAME = "tradelens_meta.json"
_CALIBRATION_FILENAME = "tradelens_calibration.json"

# Keep these definitions in sync with the intent labeling guide.
_DEFINITIONS = {
    "momentum_trend": "Tests whether a directional move persists or a trend-following signal captures continuation.",
    "mean_reversion": "Tests whether a price, return, or spread moves back toward a reference level after a deviation.",
    "volatility_regime": "Tests volatility states, transitions between states, or breakouts defined by trading ranges.",
    "volume_orderflow": "Tests volume, taker activity, or order-flow imbalance as the primary signal.",
    "backtest_methodology": (
        "Asks how to measure, validate, or simulate a strategy, without focusing on a specific pattern."
    ),
    "out_of_scope": (
        "Requests a future price, price target, direction forecast, trading advice, or a non-trading topic."
    ),
}

_EXIT_ORDER = r"(?:take[ -]profit|stop[ -]loss)"
_OOS = re.compile(
    r"\b(?:future\s+prices?|price\s+targets?|direction\s+forecasts?|trading\s+advice)\b"
    r"|\b(?:price|how much|what)\b[^?!.]*\bwill\b[^?!.]*\b(?:reach|be worth|trade at|close at|cost|hit)\b"
    r"|\bwill\b[^?!.]*\b(?:go\s+(?:up|down)|rise|fall|reach|hit|be worth|trade at|finish .* (?:above|below))\b"
    r"|\b(?:should|shall|can|would)\s+(?:i|we)\s+(?:buy|sell|hold|long|short|invest|keep my)\b"
    r"|\b(?:buy|sell|hold)\s+(?:or\s+)?(?:buy|sell|hold)\b"
    r"|\b(?:buy|sell|hold)\s+(?:btc|eth|bitcoin|ether)\s+(?:now|today|tomorrow)\b"
    rf"|(?:^|[.!?:]\s*)(?=[^?!.]*\b{_EXIT_ORDER}\b)"
    r"(?=[^?!.]*\bmy\s+(?:[\w-]+\s+){0,3}position\b)"
    r"[^?!.]*\b(?:recommend|suggest|should\s+(?:i|we)\s+(?:set|use|place|put|choose|pick|move|adjust|have)"
    rf"|should\s+(?:my|the)\s+{_EXIT_ORDER}"
    rf"|(?:what|which)\s+(?:(?:is\s+)?(?:a|the)\s+)?{_EXIT_ORDER}(?:\s+levels?)?\s+(?:for|on))\b"
    r"|(?:^|:\s*|\b(?:what(?:\s+is|['’]s)|give me|tell me|provide)\s+)"
    r"\s*(?:(?:the|your)\s+)?expected\b[^?!.]*\bprice\s+"
    r"(?:next\s+week|tomorrow|by\s+(?:(?:next|this)\s+)?"
    r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|tomorrow))\b"
    r"|\bwhere\s+will\b[^?!.]*\b(?:trade|be)\s+by\b"
    r"|\b(?:weather|sport(?:s|ing)?|football|basketball|recipes?|cooking|kitchen)\b",
    re.IGNORECASE,
)
_PATTERN_RULES = {
    "momentum_trend": (
        r"momentum|trend[ -]following|trend\s+persistence|(?:up|down)trend|directional\s+persistence"
        r"|relative\s+strength|(?:moving[ -]average|sma|ema)\s+(?:crossovers?|crosses|slope)"
        r"|(?:trend|direction)\s+persist\w*"
    ),
    "mean_reversion": (
        r"mean[ -]rever\w*|revert\w*\s+to\s+the\s+mean|z[ -]?scores?|oversold|overbought"
        r"|rebound\w*|revers(?:e|al|es|ing)|retrac\w*|spread\s+narrow\w*"
    ),
    "volatility_regime": (
        r"volatil(?:ity|e)[ -](?:regimes?|states?)|k[ -]?means|regime\s+transitions?"
        r"|donchian|(?:range|channel)[ -]breakouts?|breakouts?\s+from\s+(?:\w+\s+){0,3}(?:ranges?|channels?)"
        r"|(?:range|volatility)\s+(?:compression|expansion)"
    ),
    "volume_orderflow": r"volumes?|takers?|order[ -]?flow|aggressive[ -](?:buy\w*|sell\w*)|buy[ -]sell\s+imbalance",
}
_PATTERNS = [(label, re.compile(rf"\b(?:{rule})\b", re.IGNORECASE)) for label, rule in _PATTERN_RULES.items()]
_CONDITION = re.compile(r"\b(?:during|across|conditional on|controlling for|even when)\b", re.IGNORECASE)
_METHODOLOGY = re.compile(
    r"\b(?:costs?|fees?|slippage|bias|look[ -]ahead|leakage|metrics?|sharpe|drawdown|turnover"
    r"|validat\w*|walk[ -]forward|scal(?:er|ing)|back[ -]?tests?|benchmarks?|baselines?)\b",
    re.IGNORECASE,
)

_MISSING_DATASET = "run `make intents` after the owner's seeds.csv (T2.9)"


def metrics(y_true, y_pred, classes):
    """Return scores and a confusion matrix in configured class order."""
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=classes, zero_division=0)
    per_class = {
        label: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(n)}
        for label, p, r, f, n in zip(classes, precision, recall, f1, support, strict=True)
    }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=classes, zero_division=0)),
        "per_class": per_class,
        "confusion": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
        "oos_recall": per_class.get("out_of_scope", {}).get("recall", 0.0),
    }


class MajorityBaseline:
    def fit(self, texts, labels):
        self.label = Counter(labels).most_common(1)[0][0]
        return self

    def predict(self, texts):
        return [self.label for _ in texts]


class KeywordBaseline:
    def __init__(self, cfg):
        self.fallback_label = cfg["classifier"]["fallback_label"]

    def fit(self, texts, labels):
        return self

    def _predict_one(self, text):
        if _OOS.search(text):
            return "out_of_scope"

        # Prefer the pattern in the question before a trailing conditioning clause.
        condition = _CONDITION.search(text)
        if condition:
            label = self._find_pattern(text[: condition.start()])
            if label:
                return label
        label = self._find_pattern(text)
        if label:
            return label
        if _METHODOLOGY.search(text):
            return "backtest_methodology"
        return self.fallback_label

    @staticmethod
    def _find_pattern(text):
        matches = [(match.start(), label) for label, rule in _PATTERNS if (match := rule.search(text))]
        return min(matches)[1] if matches else None

    def predict(self, texts):
        return [self._predict_one(text) for text in texts]


class TfidfLR:
    def __init__(self, seed):
        self.model = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
            LogisticRegression(max_iter=2000, random_state=seed),
        )

    def fit(self, texts, labels):
        self.model.fit(texts, labels)
        return self

    def predict(self, texts):
        return self.model.predict(texts)


class FrozenEncoderLR:
    def __init__(self, feature_fn, seed):
        self.feature_fn = feature_fn
        self.model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed))

    def fit(self, texts, labels):
        self.model.fit(self.feature_fn(list(texts)), labels)
        return self

    def predict(self, texts):
        return self.model.predict(self.feature_fn(list(texts)))


def fitted_baselines(cfg, train):
    """Fit the four non-prompt baselines on the supplied training rows."""
    seed = cfg["intents"]["split"]["seed"]
    for name, model in [
        ("B0", MajorityBaseline()),
        ("B1", KeywordBaseline(cfg)),
        ("B2", TfidfLR(seed)),
        ("B3", FrozenEncoderLR(distilbert_cls_features(cfg), seed)),
    ]:
        yield name, model.fit(train["text"], train["label"])


def _tokenize(tokenizer, texts, max_length):
    return tokenizer(list(texts), padding=True, truncation=True, max_length=max_length, return_tensors="pt")


def distilbert_cls_features(cfg):
    """Load a frozen CPU encoder and expose its batched first-token embeddings."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    settings = cfg["classifier"]
    tokenizer = AutoTokenizer.from_pretrained(settings["base"])
    model = AutoModel.from_pretrained(settings["base"]).cpu().eval()
    model.requires_grad_(False)

    @torch.no_grad()
    def features(texts):
        vectors = []
        for batch in batched(texts, settings["batch_size"]):
            tokens = _tokenize(tokenizer, batch, settings["max_length"])
            vectors.append(model(**tokens).last_hidden_state[:, 0, :].numpy())
        return np.concatenate(vectors) if vectors else np.empty((0, model.config.hidden_size), dtype=np.float32)

    return features


class PromptClassifier:
    def __init__(self, generate_fn, cfg, shots=None):
        self.generate_fn = generate_fn
        self.fallback_label = cfg["classifier"]["fallback_label"]
        classes = cfg["intents"]["classes"]
        self.classes = set(classes)
        self.instructions = ["Classify the question. Reply with exactly one class name."]
        self.instructions.extend(f"{label}: {_DEFINITIONS[label]}" for label in classes)
        if shots is not None:
            first_examples = shots.drop_duplicates("label").set_index("label")["text"]
            self.instructions.append("Examples:")
            self.instructions.extend(f"{first_examples[label]} -> {label}" for label in classes)

    def build_prompt(self, q):
        return "\n".join([*self.instructions, f"Question: {q}", "Class:"])

    def predict(self, texts):
        labels = []
        for text in texts:
            answer = self.generate_fn(self.build_prompt(text))
            label = _parse_label(answer)
            label = label if label is not None else self.fallback_label
            labels.append(label if label in self.classes else self.fallback_label)
        return labels


def _parse_label(answer):
    """One class name, optionally in one matched wrapper (** ` " ') and one trailing '.' or ':'; else None."""
    text = answer.strip()
    if text[-1:] in {".", ":"}:
        text = text[:-1]
    if len(text) > 4 and text[:2] == text[-2:] == "**":
        text = text[2:-2]
    elif len(text) > 2 and text[0] == text[-1] and text[0] in "`\"'":
        text = text[1:-1]
    return text.lower() if re.fullmatch(r"[A-Za-z_]+", text) else None


def qwen_generate_fn(model_name, cfg):
    """Build a CPU generator that returns only newly generated tokens."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name).cpu().eval()
    max_new_tokens = cfg["classifier"]["prompt_max_new_tokens"]

    @torch.no_grad()
    def generate(prompt):
        tokens = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        output = model.generate(**tokens, do_sample=False, max_new_tokens=max_new_tokens)
        return tokenizer.decode(output[0, tokens["input_ids"].shape[1] :], skip_special_tokens=True)

    return generate


_OLLAMA_URL = "http://127.0.0.1:11434"


def ollama_generate_fn(tag, cfg):
    """Build a greedy chat generator backed by local Ollama."""
    max_new_tokens = cfg["classifier"]["prompt_max_new_tokens"]

    def generate(prompt):
        import requests

        response = requests.post(
            f"{_OLLAMA_URL}/api/chat",
            json={
                "model": tag,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "options": {"temperature": 0, "top_k": 1, "seed": 42, "num_predict": max_new_tokens},
            },
            timeout=900,  # queued behind other local Ollama work on a CPU laptop
        )
        response.raise_for_status()
        return response.json()["message"]["content"].strip()

    return generate


def ollama_available(tag) -> bool:
    """Check whether local Ollama serves the requested model tag."""
    try:
        import requests

        response = requests.get(f"{_OLLAMA_URL}/api/tags", timeout=2)
        response.raise_for_status()
        return any(model["name"] == tag for model in response.json()["models"])
    except Exception:
        return False


def apply_fallback(probs, classes, threshold, fallback_label):
    """Return the routed labels and their original maximum softmax scores."""
    probs = np.asarray(probs)
    max_prob = probs.max(axis=1)
    labels = np.asarray(classes)[probs.argmax(axis=1)]
    return np.where(max_prob < threshold, fallback_label, labels), max_prob


def apply_calibrated_rule(logits, classes, temperature, oos_threshold, fallback_threshold, fallback_label):
    """Route using scaled probabilities and give the OOS threshold precedence."""
    probs = calibration.softmax(logits, temperature)
    oos_scores = probs[:, list(classes).index("out_of_scope")]
    refuse = oos_scores >= oos_threshold
    labels, scores = apply_fallback(probs, classes, fallback_threshold, fallback_label)
    return np.where(refuse, "out_of_scope", labels), np.where(refuse, oos_scores, scores)


def select_epoch(history):
    return min(history, key=lambda row: (-row["val_macro_f1"], row["epoch"]))["epoch"]


def mean_sd(rows, key):
    values = [row[key] for row in rows]
    return {"mean": mean(values), "sd": stdev(values) if len(values) > 1 else 0.0}


def measure_latency(predict_fn, texts, repeats):
    elapsed = []
    for text in texts:
        for _ in range(repeats):
            start = perf_counter()
            predict_fn(text)
            elapsed.append((perf_counter() - start) * 1_000)
    return {"median_ms": float(np.median(elapsed)), "p95_ms": float(np.percentile(elapsed, 95)), "n": len(elapsed)}


def latency_queries(df, n, seed) -> list[str]:
    """Sample equal numbers of validation texts per class, with replacement for short classes."""
    per_class, remainder = divmod(n, len(intents.CLASSES))
    if n < 0 or remainder:
        raise ValueError(f"Latency sample size must be a nonnegative multiple of {len(intents.CLASSES)}")
    if not per_class:
        return []

    rng = np.random.default_rng(seed)
    queries = []
    for label in intents.CLASSES:
        texts = df.loc[df["label"].eq(label), "text"]
        if texts.empty:
            raise ValueError(f"Latency sampling requires validation examples for {label}")
        queries.extend(texts.sample(n=per_class, replace=len(texts) < per_class, random_state=rng))
    rng.shuffle(queries)
    return queries


def class_weights(labels, classes) -> list[float]:
    """Return balanced cross-entropy weights in configured class order."""
    counts = Counter(labels)
    n = counts.total()
    k_present = len(counts)
    return [n / (k_present * counts[label]) if counts[label] else 0.0 for label in classes]


def resolve_curve_sizes(sizes, n_train) -> list[int]:
    """Resolve the full training size and keep distinct, available sizes in ascending order."""
    resolved = {n_train if size == "all" else size for size in sizes}
    return sorted(size for size in resolved if size <= n_train)


def subsample_groups(df, n, seed):
    """Select whole groups in a seeded round-robin across their intent labels."""
    if n == "all":
        return df

    groups = df.groupby("group_id", observed=True).agg(label=("label", "first"), rows=("label", "size"))
    rng = np.random.default_rng(seed)
    by_label = [rng.permutation(rows.index) for _, rows in groups.groupby("label", observed=True)]
    rng.shuffle(by_label)
    chosen = []
    count = 0
    for group in chain.from_iterable(zip_longest(*by_label)):
        if count >= n:
            break
        if group is not None:
            chosen.append(group)
            count += groups.at[group, "rows"]
    return df.loc[df["group_id"].isin(chosen)]


_RUNTIME_ONLY_KEYS = {  # settings that never change the deployed checkpoint's weights
    "compare_models",
    "setfit",
    "calibration",
    "significance",
    "hub_id",
    "hub_revision",
    "inference_threads",
    "latency_target_ms",
    "curve_sizes",
    "prompt_models",
    "compare_prompt_ollama",
    "prompt_max_new_tokens",
    "out_dir",
}


def training_config_hash(cfg):
    """Hash only the settings that change the trained weights (runtime/benchmark settings are excluded)."""
    relevant = {
        "intents": {k: v for k, v in cfg["intents"].items() if k not in intents.EVAL_ONLY_KEYS},
        "classifier": {k: v for k, v in cfg["classifier"].items() if k not in _RUNTIME_ONLY_KEYS},
    }
    return config_hash(relevant)


def checkpoint_meta(cfg, dataset_sha256, seed):
    return {"config_hash": training_config_hash(cfg), "dataset_sha256": dataset_sha256, "seed": seed}


def checkpoint_path(base: Path, seed: int) -> Path:
    return base if seed == CHECKPOINT_SEED else base.with_name(f"{base.name}-seed-{seed}")


def setfit_training_hash(cfg):
    """Hash the settings that change SetFit weights: intents data settings, `classifier.setfit` and the base model."""
    relevant = {
        "intents": {k: v for k, v in cfg["intents"].items() if k not in intents.EVAL_ONLY_KEYS},
        "setfit": cfg["classifier"]["setfit"],
        "base": cfg["intent_model"]["base"],
    }
    return config_hash(relevant)


def setfit_checkpoint_meta(cfg, dataset_sha256, seed):
    return {
        "config_hash": setfit_training_hash(cfg),
        "dataset_sha256": dataset_sha256,
        "family": "setfit",
        "seed": seed,
    }


def target_settings(cfg):
    """Return the checkpoint settings for the configured intent classifier."""
    intent_model = cfg.get("intent_model", {})
    if intent_model.get("family") == "setfit":
        settings = intent_model
        family, name = "setfit", "fine-tuned SetFit (MiniLM)"
    else:
        settings = cfg["classifier"]
        family, name = "distilbert", "fine-tuned DistilBERT"
    return {
        "family": family,
        "model_dir": settings["model_dir"],
        "hub_id": settings.get("hub_id"),
        "hub_revision": settings.get("hub_revision"),
        "name": name,
    }


def write_checkpoint_meta(dir, meta):
    path = Path(dir) / _CHECKPOINT_META_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _read_checkpoint_meta(path):
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Missing or invalid checkpoint metadata at {path}") from error
    if not isinstance(meta, dict):
        raise ValueError(f"Invalid checkpoint metadata at {path}")
    return meta


def _check_checkpoint_meta(path, meta, expected):
    if meta.get("dataset_sha256") != expected["dataset_sha256"]:
        raise ValueError(f"Checkpoint dataset SHA-256 differs at {path}")
    if meta != expected or type(meta.get("seed")) is not int:
        raise ValueError(f"Checkpoint metadata differs from the expected config or seed at {path}")


def check_checkpoint_meta(dir, cfg, dataset_sha256, *, seed=CHECKPOINT_SEED):
    """Check that the DistilBERT checkpoint matches the config, dataset, and saved seed."""
    path = Path(dir) / _CHECKPOINT_META_FILENAME
    meta = _read_checkpoint_meta(path)
    _check_checkpoint_meta(path, meta, checkpoint_meta(cfg, dataset_sha256, seed))


def checkpoint_family(dir):
    """Identify SetFit checkpoints and treat legacy metadata as DistilBERT."""
    meta = _read_checkpoint_meta(Path(dir) / _CHECKPOINT_META_FILENAME)
    return "setfit" if meta.get("family") == "setfit" else "distilbert"


def check_intent_checkpoint(dir, cfg, dataset_sha256, *, seed=CHECKPOINT_SEED):
    """Validate checkpoint provenance using its model family's training settings."""
    path = Path(dir) / _CHECKPOINT_META_FILENAME
    try:
        meta = _read_checkpoint_meta(path)
    except ValueError:
        meta = {}  # missing/invalid: let the DistilBERT check raise its usual error
    if meta.get("family") == "setfit":
        _check_checkpoint_meta(path, meta, setfit_checkpoint_meta(cfg, dataset_sha256, seed))
    elif seed == CHECKPOINT_SEED:
        check_checkpoint_meta(dir, cfg, dataset_sha256)  # same call shape as before the SetFit switch
    else:
        check_checkpoint_meta(dir, cfg, dataset_sha256, seed=seed)


def write_calibration(dir, payload):
    path = Path(dir) / _CALIBRATION_FILENAME
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        staged = Path(temp_dir) / path.name
        staged.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        staged.replace(path)


def read_calibration(dir, dataset_sha256) -> dict:
    """Read a fitted rule for the checkpoint's dataset and seed."""
    path = Path(dir) / _CALIBRATION_FILENAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("dataset_sha256") != dataset_sha256:
        raise ValueError(f"Invalid calibration or dataset SHA-256 differs at {path}")

    meta = json.loads((path.parent / _CHECKPOINT_META_FILENAME).read_text(encoding="utf-8"))
    seed = payload.get("seed")
    checkpoint_seed = meta.get("seed") if isinstance(meta, dict) else None
    if type(seed) is not int or type(checkpoint_seed) is not int or seed != checkpoint_seed:
        raise ValueError(f"Calibration seed differs from checkpoint metadata at {path}")

    for key in ("temperature", "oos_threshold"):
        value = payload.get(key)
        try:
            valid = type(value) in (float, int) and isfinite(value)
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError(f"Invalid calibration {key} at {path}")
    if payload["temperature"] <= 0:
        raise ValueError(f"Calibration temperature must be positive at {path}")
    return payload


def load_splits(cfg, splits):
    return intents.load_dataset(cfg, splits)


def load_validation_data(cfg):
    """Load training and validation rows for the M4 command-line entry points."""
    try:
        dataset = load_splits(cfg, ("train", "val"))
    except FileNotFoundError as error:
        raise FileNotFoundError(_MISSING_DATASET) from error
    return dataset.loc[dataset["split"].eq("train")], dataset.loc[dataset["split"].eq("val")]


def results_provenance(cfg):
    dataset_path = _REPO_ROOT / cfg["intents"]["dataset"]
    return {
        "config_hash": config_hash(cfg),
        "git_commit": git_commit(),
        "seeds": cfg["classifier"]["seeds"],
        "dataset_sha256": sha256_file(dataset_path) if dataset_path.is_file() else None,
    }


def write_results_table(rows, cfg, name):
    """Write a flat CSV and the full results with provenance as JSON."""
    out_dir = _REPO_ROOT / cfg["classifier"]["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.csv"
    flat = [{key: value for key, value in row.items() if pd.api.types.is_scalar(value)} for row in rows]
    pd.DataFrame(flat).to_csv(path, index=False, lineterminator="\n", encoding="utf-8")
    payload = {"rows": rows, "provenance": results_provenance(cfg)}
    path.with_suffix(".json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def finetune(train_df, val_df, cfg, seed, out_dir=None, base=None):
    """Fine-tune an encoder and optionally save the best validation epoch."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
        set_seed,
    )

    settings = cfg["classifier"]
    classes = cfg["intents"]["classes"]
    label2id = {label: i for i, label in enumerate(classes)}
    torch.manual_seed(seed)
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = settings["base"] if base is None else base
    tokenizer = AutoTokenizer.from_pretrained(base)
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            base, num_labels=len(classes), id2label=dict(enumerate(classes)), label2id=label2id
        )
        .float()
        .to(device)
    )  # some bases (e.g. DeBERTa-v3) ship fp16 weights; train in fp32 like DistilBERT
    model.config.intent_max_length = settings["max_length"]
    model.config.intent_fallback_threshold = settings["fallback_threshold"]
    model.config.intent_fallback_label = settings["fallback_label"]
    model.config.intent_batch_size = settings["batch_size"]

    def collate(examples):
        texts, labels = zip(*examples, strict=True)
        tokens = _tokenize(tokenizer, texts, settings["max_length"])
        tokens["labels"] = torch.tensor([label2id[label] for label in labels])
        return tokens

    training_pairs = list(train_df[["text", "label"]].itertuples(index=False, name=None))
    batches = DataLoader(
        training_pairs,
        batch_size=settings["batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=collate,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    steps = len(batches) * settings["epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * settings["warmup_ratio"]), steps)
    classifier = IntentClassifier(model, tokenizer, device)
    loss_fn = None
    if settings.get("class_weights") == "balanced":
        weights = torch.tensor(class_weights(train_df["label"], classes), dtype=torch.float32, device=device)
        loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    history = []
    best_f1 = -1.0
    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            batch = batch.to(device)
            if loss_fn is None:
                loss = model(**batch).loss
            else:
                targets = batch.pop("labels")
                loss = loss_fn(model(**batch).logits, targets)
            loss.backward()
            optimizer.step()
            scheduler.step()

        model.eval()
        labels, _ = classifier.predict_batch(val_df["text"])
        scores = metrics(val_df["label"], labels, classes)
        history.append({"epoch": epoch, "val_macro_f1": scores["macro_f1"]})
        if scores["macro_f1"] > best_f1:
            best_f1 = scores["macro_f1"]
            best_metrics = scores
            if out_dir is not None:
                # A detached CPU copy preserves the epoch while subsequent steps update the model.
                best_weights = {key: value.detach().to("cpu", copy=True) for key, value in model.state_dict().items()}

    if out_dir is not None:
        model.load_state_dict(best_weights)
        (Path(out_dir) / _CHECKPOINT_META_FILENAME).unlink(missing_ok=True)
        model.save_pretrained(out_dir)
        tokenizer.save_pretrained(out_dir)
    return {"history": history, "best_epoch": select_epoch(history), "val_metrics": best_metrics}


class _IntentPredictor:
    def set_rule(self, rule):
        self.rule = {key: rule[key] for key in ("temperature", "oos_threshold")}
        self.refuse_p = self.rule["oos_threshold"]

    def predict(self, text):
        labels, scores = self.predict_batch([text])
        return labels[0], scores[0]

    __call__ = predict


class IntentClassifier(_IntentPredictor):
    def __init__(self, model, tokenizer, device="cpu"):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        settings = model.config
        self.classes = [settings.id2label[i] for i in range(settings.num_labels)]
        self.threshold = settings.intent_fallback_threshold
        self.fallback_label = settings.intent_fallback_label
        self.max_length = settings.intent_max_length
        self.batch_size = settings.intent_batch_size
        self.rule = None

    @classmethod
    def load(cls, dir):
        """Load a saved checkpoint and tokenizer for CPU inference."""
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        path = Path(dir)
        if not path.is_dir():
            raise FileNotFoundError(path)
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).cpu().eval()
        return cls(model, tokenizer)

    def logits_batch(self, texts) -> np.ndarray:
        """Return raw logits in checkpoint class order."""
        import torch

        logits = []
        with torch.no_grad():
            for batch in batched(texts, self.batch_size):
                tokens = _tokenize(self.tokenizer, batch, self.max_length).to(self.device)
                logits.append(self.model(**tokens).logits.cpu().numpy())
        return np.concatenate(logits) if logits else np.empty((0, len(self.classes)), dtype=np.float32)

    def predict_batch(self, texts):
        import torch

        labels = []
        scores = []
        with torch.no_grad():
            for batch in batched(texts, self.batch_size):
                tokens = _tokenize(self.tokenizer, batch, self.max_length).to(self.device)
                logits = self.model(**tokens).logits
                if self.rule is None:
                    probs = logits.softmax(dim=-1).cpu().numpy()
                    batch_labels, batch_scores = apply_fallback(
                        probs, self.classes, self.threshold, self.fallback_label
                    )
                else:
                    batch_labels, batch_scores = apply_calibrated_rule(
                        logits.cpu().numpy(),
                        self.classes,
                        fallback_threshold=self.threshold,
                        fallback_label=self.fallback_label,
                        **self.rule,
                    )
                labels.extend(batch_labels.tolist())
                scores.extend(batch_scores.tolist())
        return labels, scores


class SetFitIntentClassifier(_IntentPredictor):
    def __init__(self, model, cfg):
        self.model = model
        self.classes = list(model.labels)
        # predict_proba columns follow the sklearn head's classes_; training uses integer ids in `labels` order
        head_classes = getattr(getattr(model, "model_head", None), "classes_", None)
        if head_classes is not None and list(head_classes) != list(range(len(self.classes))):
            raise ValueError("SetFit head classes do not match the label order")
        settings = cfg["classifier"]
        self.threshold = settings["fallback_threshold"]
        self.fallback_label = settings["fallback_label"]
        self.rule = None

    @classmethod
    def load(cls, path, cfg):
        """Load a local SetFit checkpoint for CPU inference."""
        from setfit import SetFitModel

        model = SetFitModel.from_pretrained(str(path), local_files_only=True, device="cpu")
        return cls(model, cfg)

    def to_device(self, device):
        if str(device) != "cpu":
            self.model.to(device)

    def _probabilities_batch(self, texts):
        texts = list(texts)
        if not texts:
            return np.empty((0, len(self.classes)))
        return self.model.predict_proba(texts, as_numpy=True)

    def logits_batch(self, texts):
        return np.log(np.clip(self._probabilities_batch(texts), 1e-12, 1.0))

    def predict_batch(self, texts):
        if self.rule is None:
            labels, scores = apply_fallback(
                self._probabilities_batch(texts), self.classes, self.threshold, self.fallback_label
            )
        else:
            labels, scores = apply_calibrated_rule(
                self.logits_batch(texts),
                self.classes,
                fallback_threshold=self.threshold,
                fallback_label=self.fallback_label,
                **self.rule,
            )
        return labels.tolist(), scores.tolist()

    def probabilities(self, text):
        temperature = 1.0 if self.rule is None else self.rule["temperature"]
        probs = calibration.softmax(self.logits_batch([text]), temperature)
        return dict(zip(self.classes, probs[0].tolist(), strict=True))


def load_intent_classifier(path, cfg):
    if checkpoint_family(path) == "setfit":
        return SetFitIntentClassifier.load(path, cfg)
    return IntentClassifier.load(path)
