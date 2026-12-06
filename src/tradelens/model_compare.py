"""Fit and compare intent model families on validation data."""

from tempfile import TemporaryDirectory
from time import perf_counter

import pandas as pd
from sklearn.linear_model import LogisticRegression

from tradelens import intent_models


class EmbeddingLogReg:
    def __init__(self, embedder, seed, C=1.0):
        self.embedder = embedder
        self.classifier = LogisticRegression(C=C, max_iter=2000, random_state=seed)

    def fit(self, texts, labels):
        embeddings = self.embedder.encode(list(texts), normalize_embeddings=True)
        self.classifier.fit(embeddings, labels)
        return self

    def predict(self, texts) -> list[str]:
        embeddings = self.embedder.encode(list(texts), normalize_embeddings=True)
        return self.classifier.predict(embeddings).tolist()


def train_setfit(train_df, cfg, seed, model_id):
    from datasets import Dataset
    from setfit import SetFitModel, Trainer, TrainingArguments

    classes = cfg["intents"]["classes"]
    label_ids = {label: i for i, label in enumerate(classes)}
    dataset = Dataset.from_dict(
        {"text": train_df["text"].tolist(), "label": [label_ids[label] for label in train_df["label"]]}
    )
    model = SetFitModel.from_pretrained(model_id, device="cpu", labels=classes)
    with TemporaryDirectory() as output_dir:
        args = TrainingArguments(output_dir=output_dir, seed=seed, **cfg["classifier"]["setfit"])
        Trainer(model=model, args=args, train_dataset=dataset).train()
    return model


def compare_table(rows):
    columns = ["family", "seed", "macro_f1", "accuracy", "oos_recall", "train_s"]
    table = (
        pd.DataFrame(rows, columns=columns)
        .groupby("family", as_index=False)
        .agg(
            n_seeds=("seed", "size"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_sd=("macro_f1", "std"),
            accuracy_mean=("accuracy", "mean"),
            oos_recall_mean=("oos_recall", "mean"),
            train_s_mean=("train_s", "mean"),
        )
    )
    table["macro_f1_sd"] = table["macro_f1_sd"].fillna(0.0)
    return table.sort_values("macro_f1_mean", ascending=False, kind="stable", ignore_index=True)


def run_family(family, model_id, train_df, val_df, cfg, seed):
    start = perf_counter()
    if family in ("distilbert", "deberta_v3_small"):
        scores = intent_models.finetune(train_df, val_df, cfg, seed, base=model_id)["val_metrics"]
        train_s = perf_counter() - start
    else:
        if family == "minilm_lr":
            from sentence_transformers import SentenceTransformer

            model = EmbeddingLogReg(SentenceTransformer(model_id, device="cpu"), seed)
            model.fit(train_df["text"], train_df["label"])
        elif family == "setfit_minilm":
            model = train_setfit(train_df, cfg, seed, model_id)
        else:
            raise ValueError(f"Unknown model family: {family}")
        train_s = perf_counter() - start
        scores = intent_models.metrics(
            val_df["label"], model.predict(val_df["text"].tolist()), cfg["intents"]["classes"]
        )

    return {
        "family": family,
        "seed": seed,
        "macro_f1": scores["macro_f1"],
        "accuracy": scores["accuracy"],
        "oos_recall": scores["oos_recall"],
        "train_s": train_s,
    }
