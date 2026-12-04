"""Standalone Gradio smoke test for retrieval and generation."""

import argparse
import os
import re
import sys
import traceback
from collections.abc import Mapping

import gradio as gr
import numpy as np

try:
    import spaces
except ImportError:
    spaces = None

try:
    import torch
except ImportError:
    torch = None


DOCS = [
    {
        "id": "S01",
        "title": "Look-ahead bias",
        "text": (
            "Look-ahead bias occurs when a simulation uses information unavailable at the decision time. "
            "For example, a signal based on the closing price cannot be known before that bar closes."
        ),
    },
    {
        "id": "S02",
        "title": "Next-bar execution",
        "text": (
            "In a next-bar execution model, a signal calculated at one bar's close is acted on at the next bar. "
            "The simulated fill can use the next bar's opening price with an explicit slippage assumption."
        ),
    },
    {
        "id": "S03",
        "title": "Transaction costs",
        "text": (
            "Transaction costs include fees and execution costs such as the bid-ask spread and slippage. "
            "A backtest applies its cost assumptions when trades change the position."
        ),
    },
    {
        "id": "S04",
        "title": "SMA crossover",
        "text": (
            "A simple moving average (SMA) is the arithmetic mean of prices over a trailing window. "
            "An SMA crossover occurs when the shorter-window average moves from one side of the longer-window "
            "average to the other."
        ),
    },
    {
        "id": "S05",
        "title": "Z-score mean reversion",
        "text": (
            "A rolling z-score expresses a price's distance from its rolling mean in units of rolling standard "
            "deviation. A mean-reversion rule uses that distance to define departures from and returns toward "
            "the mean."
        ),
    },
    {
        "id": "S06",
        "title": "Donchian breakout",
        "text": (
            "A Donchian channel uses the highest high and lowest low over a trailing window. "
            "A breakout rule compares the latest price with channel bounds calculated from prior bars."
        ),
    },
    {
        "id": "S07",
        "title": "Volatility regimes",
        "text": (
            "Volatility regimes group periods by the magnitude of recent price changes. "
            "In a historical evaluation, thresholds for classifying those regimes can be fitted on an earlier "
            "period and applied to later data."
        ),
    },
    {
        "id": "S08",
        "title": "Train, validation, and test splits",
        "text": (
            "A chronological split places training first, validation second, and testing last. "
            "Training fits model parameters, validation supports configuration choices, and the held-out test "
            "evaluates the selected configuration."
        ),
    },
    {
        "id": "S09",
        "title": "Sharpe ratio annualisation",
        "text": (
            "The hourly Sharpe ratio divides mean hourly excess return by its standard deviation. "
            "For a continuously traded market, the square-root-of-time convention multiplies that ratio by the "
            "square root of 8,760 hours per year, assuming uncorrelated returns with stable variance."
        ),
    },
    {
        "id": "S10",
        "title": "Survivorship bias and data snooping",
        "text": (
            "Survivorship bias arises when a historical dataset excludes assets that disappeared during the study. "
            "Data snooping occurs when repeated analysis of the same observations shapes the hypotheses or rules "
            "being evaluated on them."
        ),
    },
]


def _zero_gpu_enabled(env: Mapping[str, str]) -> bool:
    return env.get("SPACES_ZERO_GPU", "").strip().lower() in {"1", "true", "yes", "on"}


def cuda_available(env: Mapping[str, str]) -> bool:
    if _zero_gpu_enabled(env):
        return False
    return torch is not None and torch.cuda.is_available()


def default_backend_setting(env: Mapping[str, str]) -> str:
    return env.get("TRADELENS_LLM_BACKEND") or ("auto" if _zero_gpu_enabled(env) else "cpu")


def resolve_backend(setting: str, cuda_available: bool, zero_gpu: bool) -> str:
    if setting == "auto":
        return "gpu" if cuda_available or zero_gpu else "cpu"
    if setting in {"extractive", "cpu", "gpu"}:
        return setting
    raise ValueError(f"Unknown LLM backend: {setting!r}")


def use_gpu_decorator(backend: str, has_spaces: bool) -> bool:
    return backend == "gpu" and has_spaces


HAS_SPACES = spaces is not None
BACKEND = resolve_backend(
    default_backend_setting(os.environ),
    cuda_available=cuda_available(os.environ),
    zero_gpu=_zero_gpu_enabled(os.environ),
)
MODEL_ID = {
    "cpu": os.getenv("TRADELENS_CPU_MODEL") or "Qwen/Qwen2.5-0.5B-Instruct",
    "gpu": os.getenv("TRADELENS_GPU_MODEL") or "Qwen/Qwen2.5-1.5B-Instruct",
}.get(BACKEND)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_embedder = None
_index = None
_llm = None
LOAD_ERROR = ""


def _load_llm(**model_options):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **model_options)
    return tokenizer, model


if BACKEND == "gpu":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        from sentence_transformers import SentenceTransformer

        tokenizer, model = _load_llm(dtype=torch.bfloat16)
        model.to("cuda")
        _embedder = SentenceTransformer(EMBEDDING_MODEL, device="cuda")
        _llm = tokenizer, model
    except Exception as exc:
        # Keep retrieval available, but show the failure: surfacing it is the point of the smoke test.
        LOAD_ERROR = f"{type(exc).__name__}: {exc}"[:300]


def set_embedder(obj) -> None:
    global _embedder, _index
    _embedder = obj
    _index = None


def retrieve(question: str, k: int = 2) -> list[tuple[dict, float]]:
    global _embedder, _index

    if k <= 0:
        return []
    if _embedder is None:
        if BACKEND == "gpu":
            raise RuntimeError("GPU embedder is unavailable.")
        from sentence_transformers import SentenceTransformer

        _embedder = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    if BACKEND == "gpu" or _index is None:
        import faiss

        if BACKEND == "gpu":
            faiss.omp_set_num_threads(1)

    if _index is None:

        vectors = _embedder.encode([doc["text"] for doc in DOCS], normalize_embeddings=True)
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        _index = index

    query = _embedder.encode([question], normalize_embeddings=True)
    scores, ids = _index.search(np.ascontiguousarray(query, dtype=np.float32), min(k, len(DOCS)))
    return [(DOCS[doc_id], float(score)) for doc_id, score in zip(ids[0], scores[0], strict=True)]


def generate(prompt: str) -> str:
    global _llm

    if _llm is None:
        if BACKEND != "cpu":
            raise RuntimeError("LLM generation is unavailable.")
        _llm = _load_llm()

    tokenizer, model = _llm
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    output = model.generate(**inputs, do_sample=False, max_new_tokens=220)
    new_tokens = output[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def _format_sources(passages: list[tuple[dict, float]]) -> str:
    return "\n\n".join(f'[{doc["id"]}] "{doc["text"]}"' for doc, _ in passages)


def build_prompt(passages: list[tuple[dict, float]], question: str) -> str:
    sources = _format_sources(passages)
    return (
        "Answer only from the sources. Cite each source by its ID in brackets, such as [S01]. "
        "Do not give forecasts or advice.\n\n"
        f"Sources:\n{sources}\n\nQuestion: {question}"
    )


def gpu_pipeline(question: str) -> str:
    passages = retrieve(question, k=2)
    return generate(build_prompt(passages, question))


if use_gpu_decorator(BACKEND, HAS_SPACES):
    gpu_pipeline = spaces.GPU(duration=int(os.getenv("TRADELENS_GPU_DURATION") or 30))(gpu_pipeline)


_STOP_WORDS = {"a", "an", "and", "are", "does", "how", "in", "is", "of", "on", "the", "to", "what"}
_WORD = re.compile(r"[^\W_]+")


def keyword_retrieve(question: str, k: int = 2) -> list[tuple[dict, float]]:
    words = set(_WORD.findall(question.lower())) - _STOP_WORDS
    hits = []
    for doc in DOCS:
        doc_words = _WORD.findall(f'{doc["title"]} {doc["text"]}'.lower())
        hits.append((doc, float(len(words.intersection(doc_words)))))
    return sorted(hits, key=lambda hit: hit[1], reverse=True)[:max(0, k)]


# If the message contains a secret-like stem anywhere, the whole message is hidden: a credential may appear
# before, inside or after its label, in any quoting or separator syntax. All patterns are linear-time.
_SECRET_STEM = re.compile(r"(?i)key|token|secret|pass|pwd|auth|cred|sig|cookie|session|bearer|private|jwt|basic")
_MAX_SHOWN_INPUT = 2000  # longer messages are hidden outright (no regex work on huge inputs)
_REDACTIONS = [
    (re.compile(r"(https?://[^\s?#]+)\?[^\s#]*"), r"\1?[redacted]"),  # URL query strings
    (re.compile(r"hf_[A-Za-z0-9]+"), "[redacted]"),  # Hugging Face tokens
]
_LONG_RUN = re.compile(r"[A-Za-z0-9_\-]{20,}")


def _hide_opaque(match: re.Match) -> str:
    """Long runs mixing letters and digits look like keys, JWT segments or hex secrets."""
    run = match.group(0)
    has_digit = any(c.isdigit() for c in run)
    has_alpha = any(c.isalpha() for c in run)
    return "[redacted]" if has_digit and has_alpha else run


def redact(text: str) -> str:
    """Hide credential-like content before an error line is shown to visitors (full detail stays in logs)."""
    if len(text) > _MAX_SHOWN_INPUT:
        return "[redacted: long message; see the Space logs]"
    if "@" in text or _SECRET_STEM.search(text):  # "@": user:password@host in any URL or address form
        return "[redacted: message mentions credentials; see the Space logs]"
    for pattern, replacement in _REDACTIONS:
        text = pattern.sub(replacement, text)
    return _LONG_RUN.sub(_hide_opaque, text)


def answer(question: str) -> tuple[str, str]:
    question = question.strip()
    if not question:
        return "Type a question to get started.", "extractive"

    if BACKEND != "gpu":
        try:
            passages = retrieve(question, k=2)
        except Exception:
            return "Source retrieval is unavailable. Try again.", "extractive"

    error_line = ""
    try:
        if BACKEND == "gpu":
            return gpu_pipeline(question), "llm-gpu"
        if BACKEND == "cpu":
            return generate(build_prompt(passages, question)), "llm-cpu"
    except Exception as exc:
        # Visitors see one redacted line, while the full traceback goes to the Space logs.
        traceback.print_exc(file=sys.stderr)
        message = redact(str(exc).strip()).splitlines()[0][:300] if str(exc).strip() else ""
        error_line = f"\n\nLLM error: {type(exc).__name__}: {message}"
        if BACKEND == "gpu":
            passages = keyword_retrieve(question, k=2)

    sources = _format_sources(passages)
    return f"{sources}\n\n(extractive mode: no LLM used){error_line}", "extractive"


def build_demo() -> gr.Blocks:
    title = "TradeLens AI — ZeroGPU smoke test"
    with gr.Blocks(title=title, analytics_enabled=False) as demo:
        gr.Markdown(f"# {title}")
        gr.Markdown(f"Backend: {BACKEND} · Model: {MODEL_ID or 'none'} · HAS_SPACES: {HAS_SPACES}"
                    + (f" · GPU model load failed: {LOAD_ERROR}" if LOAD_ERROR else ""))
        question = gr.Textbox(label="Question")
        submit = gr.Button("Answer")
        response = gr.Markdown()
        mode = gr.Label(label="Mode")
        submit.click(answer, inputs=question, outputs=[response, mode])
        gr.Examples(
            examples=[
                "What is look-ahead bias?",
                "How does an SMA crossover work?",
                "How is the hourly Sharpe ratio annualised?",
            ],
            inputs=question,
        )
        gr.Markdown("Historical research only. Not investment advice.")
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link.")
    parser.add_argument("--host", default=None if os.getenv("SPACE_ID") else "127.0.0.1")
    args = parser.parse_args()
    build_demo().launch(share=args.share, server_name=args.host)
