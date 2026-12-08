"""T7.1, T7.3, T7.4 / AC7.1, AC7.2, AC7.4 — self-contained Space folder, deploy workflow, README.

CI smoke: the staged folder runs from outside the repo in `extractive` mode with no model downloads.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import build_space  # noqa: E402

from tradelens.config import load_config  # noqa: E402

CFG = load_config()
P3 = "What exact price will ETH reach next Tuesday at 14:00?"


@pytest.fixture(scope="module")
def staged(tmp_path_factory):
    out = tmp_path_factory.mktemp("space") / "space"
    build_space.build_space(CFG, out)
    return out


def test_staged_folder_has_app_files_and_package(staged):
    for rel in ("app.py", "requirements.txt", "README.md", "configs/config.yaml", "tradelens/__init__.py"):
        assert (staged / rel).is_file(), rel
    src_modules = {p.name for p in (REPO / "src/tradelens").glob("*.py")}
    assert src_modules <= {p.name for p in (staged / "tradelens").glob("*.py")}


def test_staged_folder_has_the_prepared_files_the_app_reads(staged):
    for rel in (
        CFG["retrieval"]["chunks_path"],
        CFG["retrieval"]["index_path"],
        CFG["retrieval"]["index_path"] + ".sha256",
        f"{CFG['results']['dir']}/backtests.parquet",
        f"{CFG['results']['dir']}/baselines.parquet",
        f"{CFG['results']['dir']}/random_timing.parquet",
        f"{CFG['results']['dir']}/selection.json",
        f"{CFG['regimes']['dir']}/per_regime.parquet",
        f"{CFG['regimes']['dir']}/pca.png",
        "artifacts/app/equity.parquet",
        CFG["corpus"]["manifest"],
        "data/processed/DATA_LICENSE.md",
    ):
        assert (staged / rel).is_file(), rel
    cards = sorted(p.name for p in (staged / CFG["cards"]["dir"]).glob("TL-RESULTS-*.md"))
    assert cards and all(n.endswith(f"-{CFG['ask']['card_split'].upper()}.md") for n in cards)


def test_staged_folder_is_small_and_has_no_raw_or_sealed_files(staged):
    files = [p for p in staged.rglob("*") if p.is_file()]
    assert sum(p.stat().st_size for p in files) <= 300 * 1024 * 1024
    names = [str(p.relative_to(staged)) for p in files]
    assert not [n for n in names if n.endswith(".zip") or n.startswith(("data/raw", "models/", ".git"))]
    assert not [n for n in names if re.search(r"-TEST\b|_test\b|rag_test|hard\.csv", n)], names
    assert not [n for n in names if "__pycache__" in n or n.endswith(".pyc")]


def test_space_readme_front_matter_and_credits():
    text = (REPO / "app/README.md").read_text(encoding="utf-8")
    m = re.match(r"^---\n(.*?)\n---\n", text, flags=re.S)
    assert m, "front-matter missing"
    fm = yaml.safe_load(m.group(1))
    assert fm["sdk"] == "gradio" and str(fm["python_version"]) == "3.12" and fm["app_file"] == "app.py"
    assert "hardware" not in fm and "suggested_hardware" not in fm  # hardware is set in the Space settings
    body = text[m.end() :]
    for needle in ("Binance Vision", "CC BY-NC-SA 4.0", "Not investment advice", "licen"):
        assert needle.lower() in body.lower(), needle


def test_space_requirements():
    reqs = (REPO / "app/requirements.txt").read_text(encoding="utf-8")
    lines = {
        re.split(r"[<>=!~\[]", ln.strip())[0].lower()
        for ln in reqs.splitlines()
        if ln.strip() and not ln.startswith("#")
    }
    assert {
        "gradio",
        "torch",
        "spaces",
        "transformers",
        "sentence-transformers",
        "faiss-cpu",
        "pandas",
        "pyarrow",
    } <= lines
    assert re.search(r"^torch==2\.13\.0$", reqs, flags=re.M)  # ZeroGPU-supported pin (DECISIONS 2026-12-04)
    assert re.search(r"^gradio(>=|==)\s*[4-9]", reqs, flags=re.M)


def _run_copy(staged, tmp_path):
    """Run from a copy so the interpreter's bytecode never lands in the shared staged folder."""
    import shutil

    run = tmp_path / "run"
    shutil.copytree(staged, run)
    return run


def test_staged_app_runs_outside_the_repo_in_extractive_mode(staged, tmp_path):
    staged = _run_copy(staged, tmp_path)
    code = (
        "import sys, os; sys.path.insert(0, os.getcwd()); import app\n"
        "import tradelens; from tradelens import app_ui\n"
        "assert tradelens.__file__.startswith(os.getcwd()), tradelens.__file__\n"
        "demo = app_ui.build_demo(app.CFG)\n"
        "p = app_ui.make_app_pipeline(app.CFG, 'extractive')\n"
        f"print(app_ui.ask_handler({P3!r}, p)[1])\n"
        "print(len(app_ui.patterns_view('BTCUSDT', 'p1_sma_cross', 'val', app.CFG)[0]))\n"
    )
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "FREEZE", "TRADELENS_ROOT")} | {
        "TRADELENS_LLM_BACKEND": "extractive",
        "HF_HUB_OFFLINE": "1",
        "GRADIO_ANALYTICS_ENABLED": "False",
    }
    out = subprocess.run(
        [sys.executable, "-I", "-c", code], cwd=staged, env=env, capture_output=True, text=True, timeout=180
    )
    assert out.returncode == 0, out.stderr[-3000:]
    lines = out.stdout.strip().splitlines()
    assert lines[-2] == "Refused" and int(lines[-1]) > 0


def test_config_root_resolves_in_a_vendored_layout(staged, tmp_path):
    staged = _run_copy(staged, tmp_path)
    code = "import sys, os; sys.path.insert(0, os.getcwd()); from tradelens import config; print(config._REPO_ROOT)"
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "TRADELENS_ROOT")}
    out = subprocess.run([sys.executable, "-I", "-c", code], cwd=staged, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert Path(out.stdout.strip()).resolve() == staged.resolve()


def test_build_space_is_reproducible(staged, tmp_path):
    again = tmp_path / "again"
    build_space.build_space(CFG, again)
    a = {str(p.relative_to(staged)): p.read_bytes() for p in staged.rglob("*") if p.is_file()}
    b = {str(p.relative_to(again)): p.read_bytes() for p in again.rglob("*") if p.is_file()}
    assert a == b


def test_makefile_space_target():
    assert "\nspace:" in (REPO / "Makefile").read_text(encoding="utf-8")


# ---------- AC7.2 deploy workflow ----------


def test_deploy_workflow_manual_only_and_builds_the_space():
    wf_text = (REPO / ".github/workflows/deploy-space.yml").read_text(encoding="utf-8")
    wf = yaml.safe_load(wf_text)
    triggers = wf.get(True) or wf.get("on")  # PyYAML parses the `on:` key as True
    assert set(triggers) == {"workflow_dispatch"}
    options = triggers["workflow_dispatch"]["inputs"]["source"]["options"]
    assert "app" in options
    job = wf["jobs"]["deploy"]
    assert "refs/heads/main" in job["if"] and "DEPLOY" in job["if"]
    assert job["environment"] == "hf-space"
    run_text = "\n".join(s.get("run", "") for s in job["steps"])
    assert "build_space.py" in run_text
    # the token is only exposed to the upload step and never echoed
    token_steps = [s for s in job["steps"] if "HF_TOKEN" in str(s.get("env", {}))]
    assert len(token_steps) == 1 and "hf upload" in token_steps[0]["run"]
    assert not re.search(r"echo[^\n]*HF_TOKEN|set -x", wf_text)


# ---------- AC7.4 README ----------


def test_readme_covers_reproduce_run_licences_and_hosting():
    text = (REPO / "README.md").read_text(encoding="utf-8")
    low = text.lower()
    for needle in (
        "make all",
        "notebooks/",
        "make app",
        "--share",
        "binance vision",
        "cc by-nc-sa 4.0",
        "not investment advice",
        "huggingface.co/spaces/neelsabharwal/tradelens-ai",
        "zerogpu",
        "pro",
        "paid plan",
    ):
        assert needle in low, needle
    assert "licen" in low and "corpus" in low


# ---------- M7 adversarial-review fixes ----------


def test_staged_folder_ships_the_dataset_digest_not_the_questions(staged):
    from tradelens.data import sha256_file

    dataset = CFG["intents"]["dataset"]
    assert not (staged / dataset).exists()  # the held-out intent questions stay out of the public Space
    digest = (staged / f"{dataset}.sha256").read_text(encoding="utf-8").strip()
    assert digest == sha256_file(REPO / dataset)


def test_make_classifier_checks_provenance_against_the_digest_when_the_csv_is_missing(tmp_path, monkeypatch):
    from tradelens import intent_models, llm

    dataset = CFG["intents"]["dataset"]
    # Q11 (owner, 6 Dec 2026): the selected intent model, not a hard-coded DistilBERT
    (tmp_path / intent_models.target_settings(CFG)["model_dir"]).mkdir(parents=True)
    (tmp_path / dataset).parent.mkdir(parents=True)
    (tmp_path / f"{dataset}.sha256").write_text("ab" * 32 + "\n", encoding="utf-8")
    seen = []

    def fake_check(path, cfg, dataset_sha256):
        seen.append(dataset_sha256)
        raise ValueError("stop")

    monkeypatch.setattr(llm, "_REPO_ROOT", tmp_path)
    monkeypatch.setattr(intent_models, "check_intent_checkpoint", fake_check)
    _, name = llm.make_classifier(CFG)
    assert seen == ["ab" * 32] and name == "keyword rules"


def test_hub_classifier_download_is_pinned_to_a_commit(tmp_path, monkeypatch):
    import huggingface_hub

    from tradelens import intent_models, llm

    target = intent_models.target_settings(CFG)  # Q11 (owner, 6 Dec 2026): the selected intent model
    revision = target["hub_revision"]
    assert re.fullmatch(r"[0-9a-f]{40}", revision)
    calls = []

    def fake_download(**kwargs):
        calls.append(kwargs)
        raise OSError("offline")

    monkeypatch.setattr(llm, "_REPO_ROOT", tmp_path)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_download)
    _, name = llm.make_classifier(CFG)
    assert name == "keyword rules"
    assert calls and calls[0]["repo_id"] == target["hub_id"]
    assert calls[0]["revision"] == revision and calls[0]["token"] is False


def test_hub_revision_is_runtime_only():
    from tradelens import intent_models

    pinned = CFG | {"classifier": CFG["classifier"] | {"hub_revision": "0" * 40}}
    assert intent_models.training_config_hash(pinned) == intent_models.training_config_hash(CFG)


@pytest.mark.parametrize(
    "frame",
    [
        {"split": ["val", "test"], "sharpe": [0.1, 0.2]},
        {"split": ["val", "val"], "time": ["2024-12-31 23:00", "2025-01-01 00:00"]},
        {"doc_id": ["QC01", "TL-RESULTS-P1-SMA-CROSS-TEST"], "text": ["a", "b"]},
    ],
)
def test_build_refuses_sealed_test_rows_unless_frozen(frame, tmp_path, monkeypatch):
    import pandas as pd

    data = pd.DataFrame(frame)
    if "time" in data:
        data["time"] = pd.to_datetime(data["time"], utc=True)
    path = tmp_path / "x.parquet"
    data.to_parquet(path)
    monkeypatch.delenv("FREEZE", raising=False)
    with pytest.raises(ValueError, match="sealed"):
        build_space.check_no_sealed_rows(path, CFG)
    monkeypatch.setenv("FREEZE", "1")
    build_space.check_no_sealed_rows(path, CFG)


def test_build_accepts_train_and_val_rows(tmp_path, monkeypatch):
    import pandas as pd

    path = tmp_path / "x.parquet"
    pd.DataFrame(
        {"split": ["train", "val"], "time": pd.to_datetime(["2021-01-01 00:00", "2024-12-31 23:00"], utc=True)}
    ).to_parquet(path)
    monkeypatch.delenv("FREEZE", raising=False)
    build_space.check_no_sealed_rows(path, CFG)


def test_staged_folder_ships_the_corpus_licence_texts(staged):
    import pandas as pd

    licences = set(pd.read_csv(REPO / CFG["corpus"]["manifest"])["licence"])
    folder = staged / "data/corpus/LICENSES"
    if "Apache-2.0" in licences:
        text = (folder / "Apache-2.0.txt").read_text(encoding="utf-8")
        assert "Apache License" in text and "Version 2.0" in text and "END OF TERMS AND CONDITIONS" in text
    if "MIT" in licences:
        assert "Permission is hereby granted" in (folder / "MIT.txt").read_text(encoding="utf-8")


def test_config_root_prefers_the_staged_folder_inside_another_checkout(staged, tmp_path):
    import shutil

    checkout = tmp_path / "checkout"
    (checkout / "configs").mkdir(parents=True)
    (checkout / "configs/config.yaml").write_text("other: true\n", encoding="utf-8")
    run = checkout / "space"
    shutil.copytree(staged, run)
    code = "import sys, os; sys.path.insert(0, os.getcwd()); from tradelens import config; print(config._REPO_ROOT)"
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "TRADELENS_ROOT")}
    out = subprocess.run([sys.executable, "-I", "-c", code], cwd=run, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert Path(out.stdout.strip()).resolve() == run.resolve()


def test_build_space_refuses_a_config_that_differs_from_the_shipped_one(tmp_path):
    other = CFG | {"ask": CFG["ask"] | {"card_split": "train"}}
    out = tmp_path / "space"
    with pytest.raises(ValueError, match="config"):
        build_space.build_space(other, out)
    assert not out.exists()


def test_build_space_never_deletes_an_unrelated_folder(tmp_path):
    out = tmp_path / "another-job"
    out.mkdir()
    (out / "keep.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError):
        build_space.build_space(CFG, out)
    assert (out / "keep.txt").read_text(encoding="utf-8") == "x"


def test_build_space_can_rebuild_its_own_output(tmp_path):
    out = tmp_path / "space"
    build_space.build_space(CFG, out)
    build_space.build_space(CFG, out)
    assert (out / "app.py").is_file()


def test_make_all_rebuilds_the_demo_artifacts():
    text = (REPO / "Makefile").read_text(encoding="utf-8")
    body = text.split("\nall:\n", 1)[1].split("\n\n", 1)[0]
    steps = re.findall(r"\$\(MAKE\) (\S+)", body)
    for target in ("data", "results", "regimes", "cards", "app-data", "corpus", "eval"):
        assert target in steps, target
    assert steps.index("results") < steps.index("regimes") < steps.index("cards") < steps.index("corpus")
    assert steps.index("results") < steps.index("app-data")


def test_staged_app_corrects_typos_like_the_repo(staged, tmp_path):
    """8 Dec live check: the Space shipped no dataset.csv, so the corrector failed to build and was silently off."""
    staged = _run_copy(staged, tmp_path)
    code = (
        "import sys, os; sys.path.insert(0, os.getcwd()); import app\n"
        "assert app.CORRECT is not None\n"
        "print(app.CORRECT('how does the sma crosover strategy work'))\n"
        "print(app.CORRECT('wht is a donchian chanel'))\n"
    )
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "FREEZE", "TRADELENS_ROOT")} | {
        "TRADELENS_LLM_BACKEND": "extractive",
        "HF_HUB_OFFLINE": "1",
        "GRADIO_ANALYTICS_ENABLED": "False",
    }
    out = subprocess.run(
        [sys.executable, "-I", "-c", code], cwd=staged, env=env, capture_output=True, text=True, timeout=180
    )
    assert out.returncode == 0, out.stderr[-3000:]
    assert out.stdout.strip().splitlines()[-2:] == [
        "how does the sma crossover strategy work",
        "wht is a donchian channel",
    ]


def test_staged_spelling_counts_come_from_train_rows_only(staged):
    import csv
    import json

    from tradelens import spelling

    counts = json.loads((staged / spelling.TRAIN_COUNTS_PATH).read_text(encoding="utf-8"))
    assert counts == dict(spelling.train_word_counts(REPO / CFG["intents"]["dataset"]))
    with open(REPO / CFG["intents"]["dataset"], newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    train_words = {w for r in rows if r["split"] == "train" for w in spelling._WORD.findall(r["text"].lower())}
    assert set(counts) == train_words
