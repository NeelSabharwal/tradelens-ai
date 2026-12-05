"""Load project settings and record artifact provenance."""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import yaml

_PACKAGE_PARENTS = Path(__file__).resolve().parents
if "TRADELENS_ROOT" in os.environ:
    _REPO_ROOT = Path(os.environ["TRADELENS_ROOT"]).resolve()
elif _PACKAGE_PARENTS[1].name == "src" and (_PACKAGE_PARENTS[2] / "configs" / "config.yaml").is_file():
    _REPO_ROOT = _PACKAGE_PARENTS[2]
else:
    _REPO_ROOT = _PACKAGE_PARENTS[1]
DEFAULT_CONFIG_PATH = _REPO_ROOT / "configs" / "config.yaml"


def load_config(path: str | Path | None = None) -> dict:
    """Load YAML settings, using the environment override for the default path."""
    config_path = Path(path if path is not None else os.environ.get("TRADELENS_CONFIG", DEFAULT_CONFIG_PATH))
    with config_path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def config_hash(cfg: dict) -> str:
    """Return the SHA-256 digest of the canonical JSON settings."""
    canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def git_commit() -> str:
    """Return the repository's HEAD SHA when available."""
    git = shutil.which("git")
    if git is None:
        return "unknown"
    try:
        return (
            subprocess.check_output(
                [git, "rev-parse", "HEAD"], cwd=_REPO_ROOT, stderr=subprocess.DEVNULL, text=True
            ).strip()
            or "unknown"
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
