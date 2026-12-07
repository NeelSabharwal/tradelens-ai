"""Build the licensed core corpus and record the provenance of each document."""

from __future__ import annotations

import csv
import fcntl
import hashlib
import logging
import os
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from tempfile import TemporaryDirectory

import requests
import yaml

from tradelens.chunking import clean_html, clean_notebook, clean_text

_LOG = logging.getLogger(__name__)
_EMAIL = re.compile(r"[\w.%+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}")
_REGISTER_COLUMNS = ("id", "title", "author", "source", "url", "version", "format", "coverage", "licence", "share")
_MANIFEST_COLUMNS = (*_REGISTER_COLUMNS, "resolved_version", "sha256", "n_words")


class CorpusError(Exception):
    """The corpus build failed."""


class LicenceError(CorpusError):
    """A document is ineligible for the core corpus."""


class FetchError(CorpusError):
    """A registered document could not be retrieved."""


@dataclass(frozen=True)
class Fetched:
    text: str
    resolved_version: str


def load_register(cfg: dict) -> dict:
    """Read the configured corpus register."""
    path = Path(cfg["corpus"]["register"])
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise CorpusError(f"Cannot read corpus register {path}: {exc}") from exc


def check_licence(doc: dict, cfg: dict) -> None:
    """Reject link-only documents and licences absent from the allow-list."""
    doc_id = doc["id"]
    if doc_id.startswith("LX"):
        raise LicenceError(f"{doc_id} is link-only and cannot enter the core corpus")
    licence = doc.get("licence")
    if licence not in cfg["corpus"]["allowed_licences"]:
        raise LicenceError(f"{doc_id} has a disallowed licence: {licence!r}")


def build_corpus(cfg: dict, fetchers: dict[str, Callable[[dict], Fetched]]) -> dict:
    """Validate, fetch and publish the registered core documents."""
    settings = cfg["corpus"]
    documents = sorted(load_register(cfg)["documents"], key=lambda doc: doc["id"])
    for doc in documents:
        check_licence(doc, cfg)
    ids = [doc["id"] for doc in documents]
    if len(set(ids)) != len(ids) or any(not doc_id.isalnum() for doc_id in ids):
        raise CorpusError("Core document IDs must be unique and alphanumeric")

    manifest = Path(settings["manifest"])
    previous_rows = _read_manifest(manifest)
    texts = {}
    rows = []
    failed = []
    changed = []
    for doc in documents:
        doc_id = doc["id"]
        try:
            fetched = fetchers[doc["source"]](doc)
            if not fetched.text.strip():
                raise FetchError("No text extracted")
        except FetchError as exc:
            _LOG.warning("%s: %s", doc_id, exc)
            failed.append(doc_id)
            continue

        if _EMAIL.search(fetched.text):
            raise CorpusError(f"{doc_id}: text contains an email address (no personal data)")
        text = fetched.text.replace("\r\n", "\n").replace("\r", "\n")
        if not text.endswith("\n"):
            text += "\n"
        content = text.encode("utf-8")
        texts[f"{doc_id}.txt"] = content
        sha256 = hashlib.sha256(content).hexdigest()
        resolved_version = fetched.resolved_version
        previous = previous_rows.get(doc_id)
        if previous is not None:
            if previous["sha256"] == sha256:
                resolved_version = previous["resolved_version"]
            else:
                changed.append(doc_id)
        rows.append(
            {
                **{column: doc[column] for column in _REGISTER_COLUMNS},
                "resolved_version": resolved_version,
                "sha256": sha256,
                "n_words": len(text.split()),
            }
        )

    minimum = settings["min_core_docs"]
    if len(texts) < minimum:
        raise CorpusError(f"Only {len(texts)} core documents fetched (minimum {minimum})")

    directory = Path(settings["dir"])
    try:
        _write_corpus(directory, manifest, texts, rows)
    except OSError as exc:
        raise CorpusError(f"Cannot write corpus: {exc}") from exc
    return {"n_core": len(texts), "failed": failed, "manifest": manifest, "changed": sorted(changed)}


def _read_manifest(manifest: Path) -> dict[str, dict[str, str]]:
    required = ("id", "sha256", "resolved_version")
    try:
        with manifest.open(encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file, strict=True)
            rows = {}
            for row in reader:
                if any(row.get(column) is None for column in required):
                    return {}
                rows[row["id"]] = row
            return rows
    except (OSError, UnicodeError, csv.Error):
        return {}


def _write_corpus(directory: Path, manifest: Path, texts: dict[str, bytes], rows: list[dict]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as staged_texts, TemporaryDirectory(dir=manifest.parent) as staged_manifest:
        staged = Path(staged_texts)
        for name, content in texts.items():
            (staged / name).write_bytes(content)
        csv_path = Path(staged_manifest) / manifest.name
        with csv_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=_MANIFEST_COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

        # Serialize publication without leaving a lock file in the corpus.
        directory_fd = os.open(directory, os.O_RDONLY)
        try:
            fcntl.flock(directory_fd, fcntl.LOCK_EX)
            for path in staged.iterdir():
                path.replace(directory / path.name)
            for path in directory.glob("*.txt"):
                if path.name not in texts and (path.is_file() or path.is_symlink()):
                    path.unlink()
            csv_path.replace(manifest)
        finally:
            os.close(directory_fd)


def _git(directory: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(directory), *args], stderr=subprocess.PIPE, timeout=300)


class _GitFetcher:
    def __init__(self, cfg: dict) -> None:
        self.cache = Path(cfg["corpus"]["cache_dir"])
        self.versions: dict[tuple[str, str], str] = {}

    def _checkout(self, repo: str, ref: str, *, branch: bool) -> tuple[Path, str]:
        directory = self.cache / repo
        key = (repo, ref)
        if key in self.versions:
            return directory, self.versions[key]

        exists = directory.exists()
        if not exists:
            directory.parent.mkdir(parents=True, exist_ok=True)
            # A blob-less clone keeps full history (so abbreviated pins resolve) but downloads file
            # contents only on demand, for the registered paths read via `cat-file`.
            _git(
                directory.parent,
                "clone",
                "--filter=blob:none",
                "--no-checkout",
                f"https://github.com/{repo}.git",
                directory.name,
            )
        if branch and exists:
            _git(directory, "fetch", "origin", f"+refs/heads/{ref}:refs/remotes/origin/{ref}")
        revision = f"refs/remotes/origin/{ref}" if branch else ref
        try:
            sha = _git(directory, "rev-parse", "--verify", f"{revision}^{{commit}}").decode().strip()
        except subprocess.CalledProcessError:
            if branch or not exists:
                raise
            _git(directory, "fetch", "origin")
            sha = _git(directory, "rev-parse", "--verify", f"{revision}^{{commit}}").decode().strip()
        self.versions[key] = sha
        return directory, sha

    def _fetch(self, doc: dict, repo: str, ref: str, *, branch: bool = False, verbatim: bool = False) -> Fetched:
        try:
            directory, sha = self._checkout(repo, ref, branch=branch)
            # Read tracked blobs from the resolved commit, which also excludes local cache edits.
            raw_paths = _git(directory, "ls-tree", "-r", "-z", sha, "--", *doc["paths"]).decode("utf-8")
            blobs = {}
            for entry in raw_paths.split("\0")[:-1]:
                metadata, path = entry.split("\t", 1)
                mode, _, object_id = metadata.split()
                if mode in {"100644", "100755"}:
                    blobs[path] = object_id

            parts = []
            for path in doc["paths"]:
                paths = (
                    [path]
                    if path in blobs
                    else sorted(
                        name
                        for name in blobs
                        if name.startswith(path + "/") and Path(name).suffix.lower() in {".html", ".php", ".md"}
                    )
                )
                if not paths:
                    raise FetchError(f"No supported files at {path} in {repo}@{sha}")
                for name in paths:
                    raw = _git(directory, "cat-file", "blob", blobs[name]).decode("utf-8")
                    suffix = Path(name).suffix.lower()
                    if verbatim:
                        parts.append(raw)
                    elif suffix in {".html", ".php"}:
                        parts.append(clean_html(raw))
                    elif suffix == ".ipynb":
                        parts.append(clean_notebook(raw))
                    else:
                        parts.append(clean_text(raw))
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
            raise FetchError(f"Cannot read {repo}@{ref}: {exc}") from exc
        return Fetched("\n\n".join(parts), sha)


class QuantConnectFetcher(_GitFetcher):
    """Read the registered QuantConnect files at their pinned commits."""

    def __call__(self, doc: dict) -> Fetched:
        return self._fetch(doc, doc["repo"], doc["commit"])


class BinanceFetcher(_GitFetcher):
    """Read Binance documentation at the resolved master commit."""

    def __call__(self, doc: dict) -> Fetched:
        return self._fetch(doc, "binance/binance-public-data", "master", branch=True, verbatim=True)


class WikipediaFetcher:
    """Retrieve a plaintext extract and its revision ID from the Action API."""

    def __init__(self, cfg: dict, session=None, sleep=time.sleep) -> None:
        settings = cfg["corpus"]["wikipedia"]
        self.api = settings["api"]
        self.delay = settings["delay_s"]
        self.session = requests.Session() if session is None else session
        self.sleep = sleep
        self.requested = False
        user_agent = settings["user_agent"]
        assert "@" not in user_agent, "Wikipedia User-Agent must contain no email address"
        self.session.headers["User-Agent"] = user_agent

    def __call__(self, doc: dict) -> Fetched:
        if self.requested:
            self.sleep(self.delay)
        self.requested = True
        params = {
            "action": "query",
            "prop": "extracts|revisions",
            "explaintext": 1,
            "rvprop": "ids",
            "format": "json",
            "formatversion": 2,
            "titles": doc["page"],
        }
        try:
            response = self.session.get(self.api, params=params, timeout=30)
            response.raise_for_status()
            page = response.json()["query"]["pages"][0]
            extract = page["extract"]
            revid = page["revisions"][0]["revid"]
            if not isinstance(extract, str) or not extract.strip() or not isinstance(revid, int):
                raise ValueError("Missing extract or revision ID")
        except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as exc:
            raise FetchError(f"Cannot fetch Wikipedia page {doc['page']}: {exc}") from exc
        return Fetched(extract, f"revid={revid}")


_HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_BLOCK_TAGS = _HEADINGS | {"blockquote", "div", "figcaption", "li", "p", "section", "td", "th", "tr"}
_REFERENCE_TITLES = {"references", "bibliography", "references and notes"}


class _ArxivText(HTMLParser):
    """Extract article text while omitting bibliography markup and page chrome."""

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.omitted_tag = ""
        self.omitted_depth = 0
        self.article_finished = False
        self.section_depth = 0
        self.heading_start = 0
        self.references: tuple[int, str, int] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self.article_finished:
            return
        if self.omitted_depth:
            if tag == self.omitted_tag:
                self.omitted_depth += 1
            return
        attributes = dict(attrs)
        classes = (attributes.get("class") or "").split()
        section_id = attributes.get("id")
        if (
            tag in {"head", "nav", "footer", "script", "style", "annotation", "annotation-xml"}
            or {"ltx_bibliography", "ltx_biblist"}.intersection(classes)
            or attributes.get("role") == "doc-bibliography"
            or (tag in {"section", "div", "aside"} and section_id in {"bib", "bibliography", "references"})
        ):
            self.omitted_tag = tag
            self.omitted_depth = 1
            return
        if tag == "article":
            self.parts.clear()
            self.references = None
        elif tag == "section":
            self.section_depth += 1
        elif tag in _HEADINGS:
            self.heading_start = len(self.parts)
        elif tag == "br":
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if self.article_finished:
            return
        if self.omitted_depth:
            if tag == self.omitted_tag:
                self.omitted_depth -= 1
            return
        if self.references is not None:
            start, level, depth = self.references
            if tag in _HEADINGS and tag <= level:
                del self.parts[start : self.heading_start]
                self.heading_start = start
                self.references = None
            elif tag in {"article", "body"} or (tag == "section" and depth == self.section_depth):
                del self.parts[start:]
                self.references = None
        if tag in _HEADINGS and self.references is None:
            title = " ".join("".join(self.parts[self.heading_start :]).split())
            if title.casefold() in _REFERENCE_TITLES:
                self.references = (self.heading_start, tag, self.section_depth)
            elif tag != "h1":
                self.parts[self.heading_start :] = [f"\n## {title}"]
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")
        if tag == "section":
            self.section_depth -= 1
        elif tag == "article":
            self.article_finished = True

    def handle_data(self, data: str) -> None:
        if not self.omitted_depth and not self.article_finished:
            self.parts.append(data)

    def text(self) -> str:
        end = self.references[0] if self.references is not None else len(self.parts)
        return "".join(self.parts[:end])


class ArxivFetcher:
    """Extract text from the pinned arXiv HTML without rewriting the prose."""

    def __init__(self, cfg: dict, session=None, sleep=time.sleep) -> None:
        settings = cfg["corpus"]["arxiv"]
        self.html_base = settings["html_base"].rstrip("/")
        self.delay = settings["delay_s"]
        self.session = requests.Session() if session is None else session
        self.sleep = sleep
        self.requested = False

    def __call__(self, doc: dict) -> Fetched:
        version = f"{doc['arxiv_id']}{doc['arxiv_version']}"
        if self.requested:
            self.sleep(self.delay)
        self.requested = True
        try:
            response = self.session.get(f"{self.html_base}/{version}", timeout=30)
            response.raise_for_status()
            parser = _ArxivText()
            parser.feed(response.text)
            parser.close()
            article_text = _drop_front_matter(parser.text(), doc.get("title"))
            if not article_text.strip():
                raise ValueError("No text extracted")
        except (requests.RequestException, ValueError) as exc:
            raise FetchError(f"Cannot fetch arXiv HTML for {version}: {exc}") from exc
        return Fetched(article_text, version)


def _drop_front_matter(text: str, title: str | None = None) -> str:
    """Keep the title and everything from the Abstract on; author names, emails and affiliations are dropped
    (authors are credited in the manifest). The registered title is used when given, so an author line can never
    be stored as the title."""
    lines = text.split("\n")
    first = next((i for i, line in enumerate(lines) if line.strip()), None)
    if first is not None:
        for i in range(first + 1, len(lines)):
            label = lines[i].strip().casefold().removeprefix("## ")
            if label == "abstract" or label.startswith(("abstract:", "abstract.")):
                return (title or lines[first].strip()) + "\n\n" + "\n".join(lines[i:])
    raise FetchError("arXiv HTML is missing an Abstract marker")
