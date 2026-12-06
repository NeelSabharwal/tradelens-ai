"""Launch the TradeLens Gradio app locally or on a Space."""

import argparse
import os
import sys
import time
import traceback
from functools import cache
from pathlib import Path
from threading import Lock

app_dir = Path(__file__).resolve().parent
src = app_dir.parent / "src"
if not (app_dir / "tradelens").is_dir() and src.is_dir():  # repo layout; the staged Space vendors tradelens/
    sys.path.insert(0, str(src))

from tradelens import ask, llm, tool  # noqa: E402
from tradelens.config import _REPO_ROOT, load_config  # noqa: E402

CFG = load_config()
BACKEND = llm.configured_backend(CFG, os.environ)
PIPELINE = None
CLASSIFIER_NAME = None
_cpu_pipeline_lock = Lock()


@cache
def _fallback_pipeline():
    @cache
    def load_chunks():
        import pandas as pd

        return pd.read_parquet(_REPO_ROOT / CFG["retrieval"]["chunks_path"])

    def retrieve(question, k):
        return llm.keyword_retrieve(load_chunks(), question, k)

    return ask.Pipeline(
        CFG, llm.make_keyword_classifier(CFG), retrieve, generate=None, tau=None, tool=tool.make_tool(CFG)
    )


@cache
def _cpu_pipeline() -> ask.Pipeline | None:
    try:
        return ask.Pipeline(
            CFG,
            llm.make_classifier(CFG, device="cpu")[0],
            llm.make_retriever(CFG, device="cpu"),
            generate=None,
            tool=tool.make_tool(CFG),
        )
    except Exception as exc:
        ask.log_exception("cpu_fallback", exc)
        return None


def _fallback_answer(question: str, unavailable: str) -> ask.AskResult:
    # Serialize the first cache lookup so concurrent requests share one build attempt.
    with _cpu_pipeline_lock:
        pipeline = _cpu_pipeline()
    if pipeline is not None:
        try:
            result = pipeline.answer(question, unavailable=unavailable)
        except Exception as exc:
            ask.log_exception("cpu_fallback", exc)
        else:
            if result.reason != "retrieval_unavailable":
                return result
    return _fallback_pipeline().answer(question, unavailable=unavailable)


if BACKEND == "gpu":
    try:
        try:
            import spaces
        except ImportError:
            spaces = None

        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        classify, CLASSIFIER_NAME = llm.make_classifier(CFG, device="cuda")
        gpu_pipeline = ask.Pipeline(
            CFG,
            classify,
            llm.make_retriever(CFG, device="cuda"),
            llm.make_generate(CFG, BACKEND, "cuda", preload=True),
            tool=tool.make_tool(CFG),
        )

        def gpu_stage(question):
            return gpu_pipeline.stage(question)

        if spaces is not None:
            gpu_stage = spaces.GPU(duration=CFG["llm"]["gpu_duration_s"])(gpu_stage)

        class _GpuPipeline:
            def answer(self, question):
                try:
                    started = time.perf_counter()
                    try:
                        stage = gpu_stage(question)
                    finally:
                        elapsed = time.perf_counter() - started
                        print(f"tradelens: gpu_stage seconds={elapsed:.1f}", file=sys.stderr, flush=True)
                except Exception as exc:
                    ask.log_exception("gpu_stage", exc)
                    unavailable = "gpu_quota" if type(exc).__name__ == "ZeroGPUQuotaExceeded" else "gpu_unavailable"
                    return _fallback_answer(question, unavailable=unavailable)
                if stage.refusal == "retrieval_unavailable":
                    print(
                        "tradelens: gpu_stage reason=retrieval_unavailable; using CPU fallback",
                        file=sys.stderr,
                        flush=True,
                    )
                    return _fallback_answer(question, unavailable="gpu_unavailable")
                return gpu_pipeline.finish(stage)

        PIPELINE = _GpuPipeline()
    except Exception:
        traceback.print_exc(file=sys.stderr)
        PIPELINE = _fallback_pipeline()
        BACKEND = "extractive"
        CLASSIFIER_NAME = "keyword rules"


def main() -> None:
    from tradelens.app_ui import build_demo

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link.")
    args = parser.parse_args()
    demo = build_demo(CFG, PIPELINE, BACKEND, CLASSIFIER_NAME)
    options = {"run_history": False} if hasattr(demo, "run_history") else {}
    demo.launch(
        share=args.share,
        server_name=None if os.getenv("SPACE_ID") else "127.0.0.1",
        enable_monitoring=False,
        **options,
    )


if __name__ == "__main__":
    main()
