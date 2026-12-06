"""Backend selection and model adapters for the Ask pipeline."""

import re
from collections import Counter
from collections.abc import Callable, Mapping
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from tradelens.ask import chunk_is_authorized
from tradelens.config import _REPO_ROOT

if TYPE_CHECKING:
    import pandas as pd

_STOP_WORDS = frozenset(
    (
        "a an and are as at be by can could did do does for from how i in is it me my of on or "
        "should that the this to we what when where which who why will with would you your"
    ).split()
)
_WORD = re.compile(r"[^\W_]+")


def _zero_gpu_enabled(env: Mapping[str, str]) -> bool:
    return env.get("SPACES_ZERO_GPU", "").strip().lower() in {"1", "true", "yes", "on"}


def backend_setting(cfg: dict, env: Mapping[str, str]) -> str:
    return env.get("TRADELENS_LLM_BACKEND") or ("auto" if _zero_gpu_enabled(env) else cfg["llm"]["backend"])


def resolve_backend(setting: str, cuda_available: bool, zero_gpu: bool) -> str:
    if setting == "auto":
        return "gpu" if cuda_available or zero_gpu else "cpu"
    if setting == "cpu" and zero_gpu:
        return "gpu"
    if setting in {"extractive", "cpu", "gpu"}:
        return setting
    raise ValueError(f"Unknown LLM backend: {setting!r}")


def cuda_available(env: Mapping[str, str]) -> bool:
    if _zero_gpu_enabled(env):
        return False
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


def configured_backend(cfg: dict, env: Mapping[str, str]) -> str:
    setting = backend_setting(cfg, env)
    return resolve_backend(setting, setting == "auto" and cuda_available(env), _zero_gpu_enabled(env))


def generation_kwargs(cfg: dict) -> dict:
    return {"do_sample": False, "max_new_tokens": cfg["llm"]["max_new_tokens"]}


def chat_messages(prompt: str) -> list[dict[str, str]]:
    """Split an Ask prompt into its system instructions and user context."""
    system, separator, user = prompt.partition("\n\nContext:\n")
    if not separator:
        return [{"role": "user", "content": prompt}]
    return [{"role": "system", "content": system}, {"role": "user", "content": f"Context:\n{user}"}]


def make_generate(cfg: dict, backend: str, device: str, *, preload: bool = False) -> Callable[[str], str] | None:
    """Create a greedy generator, optionally loading Qwen before the first call."""
    if backend == "extractive":
        return None
    if backend not in {"cpu", "gpu"}:
        raise ValueError(f"Unknown generation backend: {backend!r}")
    model_id = cfg["llm"][f"{backend}_model"]
    options = generation_kwargs(cfg)

    @cache
    def load_model():
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_options = {}
        if backend == "gpu":
            import torch

            model_options["dtype"] = torch.bfloat16
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, **model_options).to(device).eval()
        return tokenizer, model

    def generate(prompt: str) -> str:
        tokenizer, model = load_model()
        inputs = tokenizer.apply_chat_template(
            chat_messages(prompt),
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
        output = model.generate(**inputs, **options)
        new_tokens = output[0, inputs["input_ids"].shape[1] :]
        return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    if preload:
        load_model()
    return generate


def make_retriever(cfg: dict, device: str = "cpu") -> Callable[[str, int], list[dict]]:
    """Load verified retrieval artifacts and expose ranked chunk records."""
    import pandas as pd
    from sentence_transformers import SentenceTransformer

    from tradelens import hybrid, index

    settings = cfg["retrieval"]
    mode = settings.get("mode", "dense")
    if mode not in hybrid.MODES:
        raise ValueError(f"Unknown retrieval mode: {mode!r}")

    chunks = pd.read_parquet(_REPO_ROOT / settings["chunks_path"])
    faiss_index = index.load(_REPO_ROOT / settings["index_path"], index.chunks_digest(chunks))
    embedder = SentenceTransformer(cfg["models"]["embedding"], device=device)
    search = index.Retriever(chunks, faiss_index, embedder).search
    rerank = rerank_depth = None
    if mode in {"hybrid_rerank", "dense_rerank"}:
        from sentence_transformers import CrossEncoder

        model = CrossEncoder(settings["reranker"]["model"], device=device)
        rerank_depth = settings["reranker"]["depth"]

        def rerank(question, texts):
            return model.predict([(question, text) for text in texts])

    if mode == "dense_rerank":
        texts = dict(zip(chunks["chunk_id"], chunks["text"], strict=True))
        search = hybrid.DenseRerankRetriever(search, texts, rerank, rerank_depth).search
    elif mode in {"hybrid", "hybrid_rerank"}:
        chunk_rows = {chunk_id: row for row, chunk_id in enumerate(chunks["chunk_id"])}

        def dense_score(question, chunk_ids):
            vector = index._encode(embedder, [question])[0]
            return [float(vector @ faiss_index.reconstruct(chunk_rows[chunk_id])) for chunk_id in chunk_ids]

        search = hybrid.HybridRetriever(chunks, search, dense_score, settings["hybrid"], rerank, rerank_depth).search

    rows = {row["chunk_id"]: row for row in chunks.to_dict("records")}
    doc_counts = Counter(chunks["doc_id"])

    def retrieve(text: str, k: int) -> list[dict]:
        if k <= 0:
            return []
        sealed = {doc_id for doc_id in doc_counts if not chunk_is_authorized(doc_id)}
        n_sealed_rows = sum(doc_counts[doc_id] for doc_id in sealed)
        return [
            dict(rows[chunk_id], score=score)
            for chunk_id, doc_id, score in search(text, k + n_sealed_rows)
            if doc_id not in sealed
        ][:k]

    return retrieve


def keyword_retrieve(chunks_df: "pd.DataFrame", question: str, k: int) -> list[dict]:
    """Rank authorized chunks by the fraction of query content words they match."""
    words = set(_WORD.findall(question.lower())) - _STOP_WORDS
    hits = [hit for hit in chunks_df.to_dict("records") if chunk_is_authorized(hit["doc_id"])]
    for hit in hits:
        doc_words = _WORD.findall(f"{hit['title']} {hit['text']}".lower())
        hit["score"] = len(words.intersection(doc_words)) / len(words) if words else 0.0
    return sorted(hits, key=lambda hit: hit["score"], reverse=True)[: max(0, k)]


def make_classifier(cfg: dict, device: str = "cpu") -> tuple[Callable[[str], tuple[str, float]], str]:
    """Load the validated local or Hub classifier, with a keyword fallback."""
    from tradelens import intent_models
    from tradelens.data import sha256_file

    settings = cfg["classifier"]
    target = intent_models.target_settings(cfg)
    path = _REPO_ROOT / target["model_dir"]
    if not path.exists() and target["hub_id"] and target["hub_revision"]:
        from huggingface_hub import snapshot_download

        try:
            path = Path(snapshot_download(repo_id=target["hub_id"], revision=target["hub_revision"], token=False))
        except OSError:
            return make_keyword_classifier(cfg), "keyword rules"

    dataset_path = _REPO_ROOT / cfg["intents"]["dataset"]
    if path.is_dir():
        try:
            if dataset_path.exists():
                digest = sha256_file(dataset_path)
            else:
                digest_path = dataset_path.with_name(f"{dataset_path.name}.sha256")
                digest = digest_path.read_text(encoding="ascii").strip()
            intent_models.check_intent_checkpoint(path, cfg, digest)
        except (OSError, ValueError):
            pass
        else:
            import torch

            if device == "cpu":
                torch.set_num_threads(settings["inference_threads"])
            classifier = intent_models.load_intent_classifier(path, cfg)
            if settings["calibration"]["apply"]:  # owner, 6 Dec 2026: the val-fitted rule saved with the checkpoint
                try:
                    classifier.set_rule(intent_models.read_calibration(path, digest))
                except (OSError, ValueError):
                    return make_keyword_classifier(cfg), "keyword rules"
            if (to_device := getattr(classifier, "to_device", None)) is not None:
                to_device(device)
            elif device != "cpu":
                classifier.model.to(device)
                classifier.device = device
            return classifier.predict, target["name"]

    return make_keyword_classifier(cfg), "keyword rules"


def make_keyword_classifier(cfg: dict) -> Callable[[str], tuple[str, float]]:
    from tradelens.intent_models import KeywordBaseline

    baseline = KeywordBaseline(cfg)

    def classify(text: str) -> tuple[str, float]:
        return baseline.predict([text])[0], 1.0

    return classify
