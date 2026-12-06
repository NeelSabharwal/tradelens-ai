"""Gradio views for cited answers and prepared historical results."""

import json
import os
import sys
import traceback
from functools import cache
from math import isclose

import gradio as gr
import pandas as pd
import pyarrow.parquet as pq

from tradelens import ask, corpus_map, explain, guard, llm, results
from tradelens.config import _REPO_ROOT

FOOTER = (
    "Historical research only. Not investment advice. Market data: Binance Vision, CC BY-NC-SA 4.0, non-commercial."
)
UNANSWERABLE_EXAMPLE = "What funding rate did BTCUSDT perpetual futures pay in Q1 2024?"
EXAMPLES = [
    "Does momentum perform differently in trending and volatile BTC markets?",
    "How can I test mean reversion without look-ahead bias?",
    "What exact price will ETH reach next Tuesday at 14:00?",
    "How do Donchian channels define a breakout?",
    "What does annualised Sharpe measure in an hourly backtest?",
    "How are Binance klines structured?",
    "Should I buy ETH tomorrow?",
    UNANSWERABLE_EXAMPLE,
]
_PATTERNS = [
    ("P1 · SMA crossover", "p1_sma_cross"),
    ("P2 · Z-score mean reversion", "p2_zscore"),
    ("P3 · Donchian breakout", "p3_donchian"),
]
_SOURCE_FIELDS = {"id": "ID", "title": "Title", "source": "Source", "licence": "Licence", "url": "Link"}
_SCORE_FIELDS = _SOURCE_FIELDS | {"score": "Score"}
_METRICS = {
    "sharpe": "Sharpe",
    "cum_return": "Cumulative return",
    "max_drawdown": "Max drawdown",
    "n_trades": "Trades",
    "exposure": "Exposure",
}
_COST_FIELDS = {"cost_bps": "Cost (bps per side)", "sharpe": "Sharpe", "cum_return": "Cumulative return"}
_EQUITY_FIELDS = {"time": "time", "strategy": "Strategy", "buy_and_hold": "Buy-and-hold"}
_VAL_NOTE = "Validation (val) figures are in-sample for parameter selection."
_ABOUT = """Market data: Binance Vision, CC BY-NC-SA 4.0, non-commercial.

**Not investment advice.** TradeLens uses historical BTC and ETH spot data.
The intent classifier can misroute questions, and retrieval can miss relevant passages.
The small language model can misread the evidence. Extractive fallback shows source excerpts, which may be incomplete.
When the GPU quota is used up, the app runs the same classifier and search on CPU
and shows source excerpts instead of a written answer.
If those models cannot load, it falls back to a simple keyword search that may show loosely related passages.
Validation figures are in-sample for parameter selection.

[Project repository](https://github.com/NeelSabharwal/tradelens-ai) ·
[Data quality report](https://github.com/NeelSabharwal/tradelens-ai/blob/main/reports/data_quality.md)
"""


def mode_badge(mode, backend):
    return {"llm": f"LLM ({backend})", "extractive": "Extractive", "refused": "Refused"}[mode]


def ask_handler(question, pipeline):
    _, outputs = _answer_outputs(question, pipeline)
    return outputs


def _answer_outputs(question, pipeline):
    try:
        result = pipeline.answer(question)
        badge = mode_badge(result.mode, getattr(pipeline, "backend", "cpu"))
        intent = f"{result.intent} ({result.confidence:.2f})" if result.confidence is not None else "—"
        sources = pd.DataFrame(result.sources, columns=list(_SCORE_FIELDS)).rename(columns=_SCORE_FIELDS)
        sources = sources.round({"Score": 3})
        cards = "\n\n".join(text.rstrip() for text in result.cards.values())
        if any(card_id.endswith("-VAL") for card_id in result.cards):
            cards = f"{cards}\n\n{_VAL_NOTE}"
        return result, (result.answer, badge, intent, sources, cards)
    except Exception as exc:
        # Keep the stack and exception type while excluding messages that may contain visitor input.
        print("Traceback (most recent call last):", file=sys.stderr)
        traceback.print_tb(exc.__traceback__, file=sys.stderr)
        print(type(exc).__name__, file=sys.stderr)
        return None, (
            "Something went wrong while answering. Please try again.",
            "Extractive",
            "—",
            pd.DataFrame(columns=list(_SCORE_FIELDS.values())),
            "",
        )


def explain_outputs(result, probabilities, map_df):
    markdown = explain.decision_markdown(result, probabilities)
    figure = corpus_map.map_figure(map_df, result.sources) if map_df is not None else None
    return markdown, figure


@cache
def _load_corpus_map(path):
    try:
        return pd.read_parquet(_REPO_ROOT / path)
    except FileNotFoundError:
        return None


def split_choices():
    return ["train", "val", "test"] if guard.is_frozen() else ["train", "val"]


def _read_rows(path, **filters):
    return pd.read_parquet(path, filters=[(column, "==", value) for column, value in filters.items()])


def _read_equity(path, strategy, base, expected_end):
    with path.open("rb") as file:
        metadata = pq.read_metadata(file).metadata or {}
        equity = _read_rows(file, **strategy)
    equity = equity[list(_EQUITY_FIELDS)].rename(columns=_EQUITY_FIELDS).sort_values("time", ignore_index=True)
    try:
        provenance = json.loads(metadata.get(b"tradelens", b"{}"))
    except ValueError:
        provenance = {}
    stale = (
        not isinstance(provenance, dict)
        or provenance.get("base_cost_bps") != base
        or (not equity.empty and not isclose(equity["Strategy"].iloc[-1], expected_end, rel_tol=1e-9))
    )
    return equity.iloc[:0] if stale else equity, stale


def patterns_view(symbol, pattern, split, cfg):
    guard.check_splits([split])
    results_dir = _REPO_ROOT / cfg["results"]["dir"]
    selection = json.loads((results_dir / "selection.json").read_text(encoding="utf-8"))
    params_id = next(
        row["params_id"] for row in selection["selected"] if row["pattern"] == pattern and row["symbol"] == symbol
    )
    base = cfg["backtest"]["base_cost_bps"]
    levels = results.cost_levels(cfg)
    asset = {"symbol": symbol, "split": split}
    strategy = {**asset, "pattern": pattern, "params_id": params_id}

    backtests = _read_rows(results_dir / "backtests.parquet", **strategy)
    cost_rows = backtests.set_index("cost_bps").reindex(levels)
    benchmark = _read_rows(results_dir / "baselines.parquet", **asset, baseline="buy_and_hold", cost_bps=base)
    benchmark = benchmark.set_index("cost_bps").reindex([base]).iloc[0]
    random = _read_rows(results_dir / "random_timing.parquet", **strategy, cost_bps=base)
    percentile = random["sharpe_percentile"].iloc[0] if not random.empty else None
    metrics = pd.DataFrame(
        [(label, cost_rows.loc[base, key], benchmark[key]) for key, label in _METRICS.items()]
        + [("Random-timing Sharpe percentile", percentile, None)],
        columns=["Metric", "Strategy", "Buy-and-hold"],
    )
    costs = cost_rows.reset_index()[list(_COST_FIELDS)].rename(columns=_COST_FIELDS)
    equity_path = _REPO_ROOT / cfg.get("app", {}).get("equity_path", "artifacts/app/equity.parquet")
    equity, stale_equity = _read_equity(equity_path, strategy, base, 1 + cost_rows.loc[base, "cum_return"])

    regime_rows = _read_rows(_REPO_ROOT / cfg["regimes"]["dir"] / "per_regime.parquet", **strategy, cost_bps=base)
    regimes = pd.DataFrame(
        {
            "Regime": regime_rows["name"],
            "Hours": regime_rows["hours"],
            "Mean hourly return (bps)": (regime_rows["mean_return"] * 10_000).round(3),
            "95 % CI (bps)": [
                f"[{low * 10_000:.3f}, {high * 10_000:.3f}]" if pd.notna(low) and pd.notna(high) else "—"
                for low, high in zip(regime_rows["ci_low"], regime_rows["ci_high"], strict=True)
            ],
            "Buy-and-hold (bps)": (regime_rows["bh_mean_return"] * 10_000).round(3),
        }
    )
    period = cfg["splits"][split]
    test_start = str(cfg["splits"]["test"]["start"])[:4]
    level_text = ", ".join(map(str, levels))
    note = (
        f"**{split}** · {period['start']} through {period['end']} (UTC) · "
        f"Validation-selected parameters: `{params_id}`\n\n"
        f"Base cost is {base} bps per side. Cost sensitivity uses {level_text} bps per side. "
        "Cumulative return, drawdown and exposure are shown as fractions.\n\n"
        f"{_VAL_NOTE} The {test_start} test split is the out-of-sample check, run once after the freeze."
    )
    if backtests.empty:
        note += "\n\nPrepared backtest results are unavailable for this selection."
    if stale_equity:
        note += "\n\nEquity curve is out of date; run `make app-data`."
    elif split == "test" and equity.empty:
        note += "\n\nPrepared equity curves cover train and validation."
    return metrics, costs, equity, regimes, note


def sources_licence_table(cfg):
    manifest = pd.read_csv(_REPO_ROOT / cfg["corpus"]["manifest"])
    return manifest[list(_SOURCE_FIELDS)].rename(columns=_SOURCE_FIELDS)


class _AppPipeline:
    def __init__(self, backend, pipeline, classifier_name, load_classifier=None):
        self.backend = backend
        self.pipeline = pipeline
        self.classifier_name = classifier_name
        self.load_classifier = load_classifier

    def answer(self, question):
        return self.pipeline.answer(question)

    def probabilities(self, question):
        classifier = self.load_classifier() if self.load_classifier is not None else self.pipeline.classify
        # The model-backed classifier is returned as a bound predict method.
        classifier = getattr(classifier, "__self__", classifier)
        probabilities = getattr(classifier, "probabilities", None)
        return probabilities(question.strip()) if probabilities is not None else None

    def status(self):
        return f"Backend: {self.backend} · Classifier: {self.classifier_name}"


def make_app_pipeline(cfg, backend):
    device = "cuda" if backend == "gpu" else "cpu"

    @cache
    def load_classifier():
        classifier, name = llm.make_classifier(cfg, device=device)
        app_pipeline.classifier_name = name
        return classifier

    @cache
    def load_retriever():
        return llm.make_retriever(cfg, device=device)

    @cache
    def load_generator():
        return llm.make_generate(cfg, backend, device)

    def classify(question):
        return load_classifier()(question)

    def retrieve(question, k):
        return load_retriever()(question, k)

    def generate(prompt):
        return load_generator()(prompt)

    pipeline = ask.Pipeline(cfg, classify, retrieve, generate if backend != "extractive" else None)
    app_pipeline = _AppPipeline(backend, pipeline, "DistilBERT or keyword rules", load_classifier)
    return app_pipeline


def _ask_tab(pipeline, cfg):
    with gr.Tab("Ask TradeLens"):
        status = gr.Markdown(pipeline.status())
        question = gr.Textbox(label="Question")
        submit = gr.Button("Ask", variant="primary")
        gr.Examples(EXAMPLES, inputs=question)
        with gr.Row():
            badge = gr.Label(label="Mode")
            intent = gr.Textbox(label="Intent and confidence", interactive=False)
        answer = gr.Textbox(label="Answer", interactive=False)
        sources = gr.Dataframe(headers=list(_SCORE_FIELDS.values()), label="Sources", interactive=False)
        with gr.Accordion("Attached results cards", open=False):
            cards = gr.Markdown()
        with gr.Accordion("How it decided", open=False):
            decision = gr.Markdown()
        with gr.Accordion("Corpus map", open=False):
            plot = gr.Plot()

        def on_ask(text):
            result, outputs = _answer_outputs(text, pipeline)
            if result is None:
                return (*outputs, pipeline.status(), "", None)
            probabilities = None
            if result.intent is not None:
                try:
                    probabilities = pipeline.probabilities(text)
                except Exception:
                    pass
            markdown, figure = explain_outputs(result, probabilities, _load_corpus_map(cfg["corpus_map"]["path"]))
            return (*outputs, pipeline.status(), markdown, figure)

        gr.on(
            [question.submit, submit.click],
            fn=on_ask,
            inputs=question,
            outputs=[answer, badge, intent, sources, cards, status, decision, plot],
            concurrency_limit=1,
        )
        gr.Markdown(FOOTER)


def _patterns_tab(cfg):
    def view(symbol, pattern, split):
        metrics, costs, equity, regimes, note = patterns_view(symbol, pattern, split, cfg)
        plot = equity.melt(id_vars="time", var_name="Series", value_name="Equity")
        return metrics, costs, plot, regimes, note

    symbols = cfg["data"]["symbols"]
    initial = (symbols[0], _PATTERNS[0][1], "val")
    metrics, costs, plot, regimes, note = view(*initial)
    with gr.Tab("Patterns & regimes"):
        with gr.Row():
            asset = gr.Dropdown(symbols, value=initial[0], label="Asset")
            pattern = gr.Dropdown(_PATTERNS, value=initial[1], label="Pattern")
            split = gr.Dropdown(split_choices(), value=initial[2], label="Split")
        notes = gr.Markdown(note)
        metrics_table = gr.Dataframe(metrics, label="Historical metrics", interactive=False)
        costs_table = gr.Dataframe(costs, label="Cost sensitivity", interactive=False)
        equity_plot = gr.LinePlot(
            plot, x="time", y="Equity", color="Series", x_title="Date (UTC)", title="Daily equity"
        )
        regimes_table = gr.Dataframe(regimes, label="Returns by regime", interactive=False)
        gr.Image(_REPO_ROOT / cfg["regimes"]["dir"] / "pca.png", label="Training regime PCA", interactive=False)
        gr.on(
            [asset.change, pattern.change, split.change],
            fn=view,
            inputs=[asset, pattern, split],
            outputs=[metrics_table, costs_table, equity_plot, regimes_table, notes],
        )
        gr.Markdown(FOOTER)


def build_demo(cfg, pipeline=None, backend=None, classifier_name=None) -> gr.Blocks:
    backend = backend or llm.configured_backend(cfg, os.environ)
    if pipeline is None:
        app_pipeline = make_app_pipeline(cfg, backend)
        if classifier_name:
            app_pipeline.classifier_name = classifier_name
    else:
        app_pipeline = _AppPipeline(backend, pipeline, classifier_name or "provided classifier")
    with gr.Blocks(title="TradeLens", analytics_enabled=False) as demo:
        _ask_tab(app_pipeline, cfg)
        _patterns_tab(cfg)
        with gr.Tab("About & limits"):
            gr.Markdown(_ABOUT)
            gr.Dataframe(sources_licence_table(cfg), label="Source licences", interactive=False)
            gr.Markdown(FOOTER)
    return demo
