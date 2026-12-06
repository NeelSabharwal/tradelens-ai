"""AC1.2: all settings live in configs/config.yaml; provenance helpers."""

from tradelens.config import config_hash, git_commit, load_config


def test_config_has_required_settings():
    cfg = load_config()
    assert cfg["data"]["symbols"] == ["BTCUSDT", "ETHUSDT"]
    assert cfg["data"]["interval"] == "1h"
    assert cfg["data"]["start_month"] == "2020-12"
    assert cfg["data"]["end_month"] == "2025-12"
    assert cfg["costs"]["fee_bps"] == 10
    assert cfg["costs"]["slippage_bps"] == 2
    assert cfg["costs"]["sensitivity_bps"] == [0, 5, 10, 20]
    assert cfg["project"]["seeds"] == [42, 43, 44]
    assert cfg["project"]["hours_per_year"] == 8760
    assert cfg["models"]["embedding"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert cfg["llm"]["cpu_model"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert cfg["llm"]["gpu_model"] == "Qwen/Qwen2.5-7B-Instruct"  # owner, 6 Dec 2026 (7B approved; dev comparison)


def test_split_dates_match_doc02_a3():
    s = load_config()["splits"]
    assert s["warmup"] == {"start": "2020-12-01", "end": "2020-12-31"}
    assert s["train"] == {"start": "2021-01-01", "end": "2023-12-31"}
    assert s["val"] == {"start": "2024-01-01", "end": "2024-12-31"}
    assert s["test"] == {"start": "2025-01-01", "end": "2025-12-31"}


def test_config_hash_is_stable_and_sensitive():
    cfg = load_config()
    h1 = config_hash(cfg)
    assert h1 == config_hash(load_config())
    assert len(h1) == 64 and all(c in "0123456789abcdef" for c in h1)
    cfg["costs"]["fee_bps"] = 11
    assert config_hash(cfg) != h1


def test_git_commit_returns_string():
    c = git_commit()
    assert isinstance(c, str) and c
