"""`retrieval.context_k` (dev experiment, 7 Dec 2026): chunks passed to the generator; defaults to `retrieval.k`.

Used only by `scripts/compare_gen_models.py ... <context_k>`. The shipped config does not set it, so the app
keeps k = 4.
"""

import copy

from tradelens import ask
from tradelens.config import load_config

CFG = load_config()


def _asked(cfg):
    asked = []

    def retrieve(question, k):
        asked.append(k)
        return []

    ask.Pipeline(cfg, lambda q: ("pattern_explanation", 0.9), retrieve, None).stage("q")
    return asked


def test_shipped_config_uses_k():
    assert "context_k" not in CFG["retrieval"]
    assert _asked(CFG) == [CFG["retrieval"]["k"]] == [4]


def test_context_k_overrides_the_generator_context_only():
    cfg = copy.deepcopy(CFG)
    cfg["retrieval"]["context_k"] = 6
    assert _asked(cfg) == [6]
