"""Authorize and record one-time held-out evaluations."""

import fcntl
import json
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from tradelens import guard
from tradelens.config import _REPO_ROOT, config_hash, git_commit

_TIMESTAMP = "%Y%m%dT%H%M%SZ"


class RerunRefused(RuntimeError):
    """The owner has not approved another run of this evaluation."""


@contextmanager
def lock(*, root: Path = _REPO_ROOT) -> Iterator[None]:
    """Serialize CLI evaluations across authorization, scoring, and publication."""
    fd = os.open(root, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def start(cfg: dict, name: str, *, root: Path = _REPO_ROOT) -> dict:
    """Check the freeze and count the owner's approvals before scoring."""
    guard.require_frozen(f"Test run {name!r}")
    log = root / cfg["eval"]["test_run_log"]
    try:
        lines = log.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        lines = []
    n_prev = sum(json.loads(line)["name"] == name for line in lines if line.strip())
    if n_prev:
        approval = re.compile(rf"^\s*(?:[-*+]\s+)?Re-run approved: {re.escape(name)}\b")
        decisions = root / "coord" / "DECISIONS.md"
        n_approved = 0
        if os.environ.get("TRADELENS_RERUN") == name and decisions.is_file():
            n_approved = sum(bool(approval.match(line)) for line in decisions.read_text(encoding="utf-8").splitlines())
        if n_approved < n_prev:
            raise RerunRefused(
                f"Test run {name!r} has already completed {n_prev} time(s). "
                f"Record one 'Re-run approved: {name}' line per re-run with the owner's reason "
                f"in coord/DECISIONS.md, then set TRADELENS_RERUN={name}."
            )

    timestamp = datetime.now(UTC)
    results_dir = root / cfg["eval"]["results_dir"]
    # Approved re-runs can start in the same second as a previous run.
    while (results_dir / f"{name}_{timestamp.strftime(_TIMESTAMP)}.json").exists():
        timestamp += timedelta(seconds=1)
    seeds = cfg.get("project", {}).get("seeds", cfg.get("seeds", [42, 43, 44]))
    run = {
        "name": name,
        "timestamp": timestamp.strftime(_TIMESTAMP),
        "config_hash": config_hash(cfg),
        "git_commit": git_commit(),
        "seeds": list(seeds),
    }
    # Log the start, not the finish: a run that crashes after seeing test data still counts as a run (AC8.1).
    entry = {key: run[key] for key in ("name", "timestamp", "config_hash", "git_commit")}
    entry["path"] = str((results_dir / f"{name}_{run['timestamp']}.json").relative_to(root, walk_up=True))
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as file:
        file.write(json.dumps(entry, sort_keys=True) + "\n")
    return run


def finish(cfg: dict, run: dict, payload: dict, *, root: Path = _REPO_ROOT) -> Path:
    """Publish the result file of a run that start() has already logged."""
    settings = cfg["eval"]
    path = root / settings["results_dir"] / f"{run['name']}_{run['timestamp']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        staged = Path(temp_dir) / path.name
        staged.write_text(
            json.dumps({"provenance": run, "payload": payload}, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        os.link(staged, path)
    return path
