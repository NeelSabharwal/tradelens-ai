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
