"""T3.1 / AC3.1, AC3.2, AC3.8 — corpus builder: register, licence allow-list, manifest, link-only never shipped.

All fetchers are injected fakes: CI never touches the network.
"""

from __future__ import annotations

import copy
import csv
import hashlib

import pytest

from tradelens import corpus
from tradelens.config import load_config

CFG = load_config()


def _cfg(tmp_path):
    cfg = copy.deepcopy(CFG)
    cfg["corpus"]["dir"] = str(tmp_path / "corpus")
    cfg["corpus"]["manifest"] = str(tmp_path / "corpus" / "manifest.csv")
    return cfg


def _fake_fetchers(calls=None):
    def fetch(doc):
        if calls is not None:
            calls.append(doc["id"])
        words = " ".join(f"{doc['id'].lower()}word{i}" for i in range(80))
        return corpus.Fetched(text=f"{doc['title']}\n\n{words}", resolved_version=f"pinned-{doc['id']}")

    return {src: fetch for src in ("QuantConnect", "Wikipedia", "arXiv", "Binance")}


def test_register_matches_doc02():
    reg = corpus.load_register(CFG)
    ids = [d["id"] for d in reg["documents"]]
    assert len(ids) == 40 and len(set(ids)) == 40
    assert sum(i.startswith("QC") for i in ids) == 20
    assert sum(i.startswith("WP") for i in ids) == 14
    assert sum(i.startswith("AX") for i in ids) == 4
    assert sum(i.startswith("BN") for i in ids) == 2
    qc = {d["id"]: d for d in reg["documents"] if d["source"] == "QuantConnect"}
    assert {d["commit"] for d in qc.values()} == {"ea9b5a5", "d89cf67"}  # AC3.1 pinned commits
    assert all(d["id"].startswith("LX") for d in reg["link_only"])


def test_every_register_licence_is_allowed():
    for doc in corpus.load_register(CFG)["documents"]:
        corpus.check_licence(doc, CFG)


def test_disallowed_licence_rejected():
    doc = {"id": "XX01", "licence": "arXiv.org perpetual, non-exclusive license"}
    with pytest.raises(corpus.LicenceError):
        corpus.check_licence(doc, CFG)


def test_build_writes_docs_and_manifest(tmp_path):
    cfg = _cfg(tmp_path)
    out = corpus.build_corpus(cfg, fetchers=_fake_fetchers())
    d = tmp_path / "corpus"
    assert out["n_core"] == 40
    assert len(list(d.glob("*.txt"))) == 40
    with open(d / "manifest.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 40
    for col in (
        "id",
        "title",
        "author",
        "source",
        "url",
        "version",
        "licence",
        "resolved_version",
        "sha256",
        "n_words",
    ):
        assert col in rows[0], col
    for r in rows:
        text = (d / f"{r['id']}.txt").read_bytes()
        assert r["sha256"] == hashlib.sha256(text).hexdigest()
        assert r["resolved_version"] == f"pinned-{r['id']}"


def test_build_is_deterministic(tmp_path):
    cfg = _cfg(tmp_path)
    corpus.build_corpus(cfg, fetchers=_fake_fetchers())
    first = {p.name: p.read_bytes() for p in (tmp_path / "corpus").iterdir()}
    corpus.build_corpus(cfg, fetchers=_fake_fetchers())
    assert {p.name: p.read_bytes() for p in (tmp_path / "corpus").iterdir()} == first


def test_link_only_never_fetched_or_written(tmp_path):
    cfg = _cfg(tmp_path)
    calls = []
    corpus.build_corpus(cfg, fetchers=_fake_fetchers(calls))
    assert not any(c.startswith("LX") for c in calls)
    assert not list((tmp_path / "corpus").glob("LX*"))


def test_link_only_id_in_core_list_is_refused(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    reg = corpus.load_register(cfg)
    bad = copy.deepcopy(reg)
    bad["documents"].append({**bad["documents"][0], "id": "LX01"})
    monkeypatch.setattr(corpus, "load_register", lambda c: bad)
    with pytest.raises(corpus.LicenceError):
        corpus.build_corpus(cfg, fetchers=_fake_fetchers())


def test_disallowed_licence_stops_build_and_writes_nothing(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    reg = copy.deepcopy(corpus.load_register(cfg))
    reg["documents"][3]["licence"] = "All rights reserved"
    monkeypatch.setattr(corpus, "load_register", lambda c: reg)
    with pytest.raises(corpus.LicenceError):
        corpus.build_corpus(cfg, fetchers=_fake_fetchers())
    assert not (tmp_path / "corpus" / "manifest.csv").exists()


def test_too_few_documents_fails(tmp_path):
    cfg = _cfg(tmp_path)
    fetchers = _fake_fetchers()

    def failing(doc):
        raise corpus.FetchError("offline")

    fetchers["Wikipedia"] = failing  # 40 - 14 = 26 < 30
    with pytest.raises(corpus.CorpusError, match="30"):
        corpus.build_corpus(cfg, fetchers=fetchers)


def test_one_failed_fetch_is_reported_not_fatal(tmp_path):
    cfg = _cfg(tmp_path)
    fetchers = _fake_fetchers()
    ok = fetchers["arXiv"]

    def flaky(doc):
        if doc["id"] == "AX03":
            raise corpus.FetchError("404")
        return ok(doc)

    fetchers["arXiv"] = flaky
    out = corpus.build_corpus(cfg, fetchers=fetchers)
    assert out["n_core"] == 39 and out["failed"] == ["AX03"]


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


class _FakeSession:
    def __init__(self):
        self.headers = {}
        self.calls = []

    def get(self, url, params=None, timeout=None, headers=None):
        self.calls.append({"url": url, "params": params, "headers": {**self.headers, **(headers or {})}})
        page = {"pageid": 1, "title": params.get("titles"), "extract": "Body text.", "revisions": [{"revid": 123}]}
        return _FakeResponse({"query": {"pages": [page]}})


def test_wikipedia_fetcher_user_agent_and_delay():
    """AC3.8: descriptive User-Agent with no email; ≥ 1 s between requests; revid recorded."""
    session, sleeps = _FakeSession(), []
    fetch = corpus.WikipediaFetcher(CFG, session=session, sleep=sleeps.append)
    docs = [d for d in corpus.load_register(CFG)["documents"] if d["source"] == "Wikipedia"][:3]
    results = [fetch(d) for d in docs]
    ua = session.calls[0]["headers"]["User-Agent"]
    assert "TradeLens" in ua and "@" not in ua
    assert all(r.resolved_version == "revid=123" for r in results)
    assert len(session.calls) == 3
    assert len([s for s in sleeps if s >= CFG["corpus"]["wikipedia"]["delay_s"]]) >= 2  # before requests 2 and 3


def test_config_user_agent_has_no_email():
    assert "@" not in CFG["corpus"]["wikipedia"]["user_agent"]
    assert CFG["corpus"]["wikipedia"]["delay_s"] >= 1.0


class _HtmlSession:
    def __init__(self, html):
        self.html = html

    def get(self, url, params=None, timeout=None, headers=None):
        resp = _FakeResponse(None)
        resp.text = self.html
        return resp


def test_arxiv_fetcher_drops_author_block_with_emails():
    """No personal data: author names/emails/affiliations between title and Abstract are not stored."""
    html = (
        "<html><body><article><h1>Paper Title</h1><div>Jane Doe</div><div>Note: jane@uni.edu</div>"
        "<h6>Abstract</h6><p>We study returns.</p><section><h2>1 Intro</h2><p>Body text.</p></section>"
        "</article></body></html>"
    )
    fetch = corpus.ArxivFetcher(CFG, session=_HtmlSession(html), sleep=lambda s: None)
    doc = {"arxiv_id": "2401.00001", "arxiv_version": "v1"}
    text = fetch(doc).text
    assert "Paper Title" in text and "We study returns." in text and "Body text." in text
    assert "@" not in text and "Jane Doe" not in text


def test_built_corpus_has_no_email_addresses(tmp_path):
    cfg = _cfg(tmp_path)
    fetchers = _fake_fetchers()
    base = fetchers["Wikipedia"]
    fetchers["Wikipedia"] = lambda doc: corpus.Fetched(base(doc).text + "\ncontact: someone@example.org", "r")
    with pytest.raises(corpus.CorpusError, match="email"):
        corpus.build_corpus(cfg, fetchers=fetchers)


def test_arxiv_headings_kept_as_sections():
    html = (
        "<html><body><article><h1>T</h1><h6>Abstract</h6><p>A.</p>"
        "<section><h2>4.4 Forecasting models</h2><p>Body.</p></section></article></body></html>"
    )
    text = corpus.ArxivFetcher(CFG, session=_HtmlSession(html), sleep=lambda s: None)(
        {"arxiv_id": "1", "arxiv_version": "v1"}
    ).text
    assert "## 4.4 Forecasting models" in text


def test_arxiv_inline_abstract_label_and_fail_closed():
    inline = (
        "<html><body><article><h1>T</h1><div>Jane Doe, Uni X</div><p>Abstract: We study.</p></article></body></html>"
    )
    fetch = corpus.ArxivFetcher(CFG, session=_HtmlSession(inline), sleep=lambda s: None)
    text = fetch({"arxiv_id": "1", "arxiv_version": "v1"}).text
    assert "We study." in text and "Jane Doe" not in text
    none = "<html><body><article><h1>T</h1><div>Jane Doe</div><p>Body only.</p></article></body></html>"
    fetch = corpus.ArxivFetcher(CFG, session=_HtmlSession(none), sleep=lambda s: None)
    with pytest.raises(corpus.FetchError):
        fetch({"arxiv_id": "1", "arxiv_version": "v1"})


def test_arxiv_title_from_register_and_punctuated_abstract_heading():
    """Review M3 round 2: an author line can never become the stored title; `Abstract:` headings are accepted."""
    html = "<html><body><article><div>Jane Doe</div><h2>Abstract:</h2><p>We study.</p></article></body></html>"
    fetch = corpus.ArxivFetcher(CFG, session=_HtmlSession(html), sleep=lambda s: None)
    text = fetch({"arxiv_id": "1", "arxiv_version": "v1", "title": "Registered Title"}).text
    assert text.startswith("Registered Title\n") and "We study." in text and "Jane Doe" not in text
