"""T3.2 / AC3.3, AC3.4 — cleaning and chunking with per-chunk metadata."""

from __future__ import annotations

import json

import pytest

from tradelens import chunking
from tradelens.config import load_config

CFG = load_config()
META = {
    "doc_id": "WP05",
    "title": "Donchian channel",
    "source": "Wikipedia",
    "url": "https://en.wikipedia.org/wiki/Donchian_channel",
    "version": "revid=123",
    "licence": "CC BY-SA 4.0",
    "topic_tags": "volatility;breakout",
}


class WhitespaceTokenizer:
    """Stand-in for the MiniLM tokenizer in CI: one word-piece per whitespace token, plus [CLS]/[SEP]."""

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [0] * (len(text.split()) + (2 if add_special_tokens else 0))}


def _words(n, stem="w"):
    return " ".join(f"{stem}{i}" for i in range(n))


# ---------- cleaning ----------


def test_clean_html_strips_tags_code_php_nav():
    html = (
        "<nav>Home | Docs</nav><h2>Introduction</h2><p>Look-ahead bias is <b>bad</b>.</p>"
        "<pre>x = df.shift(-1)</pre><?php echo 'hi'; ?><div class='code'><code>print(1)</code></div>"
        "<p>Second &amp; last.</p><script>var a=1;</script>"
    )
    out = chunking.clean_html(html)
    assert "## Introduction" in out
    assert "Look-ahead bias is bad." in out and "Second & last." in out
    for junk in ("<", "shift(-1)", "php", "print(1)", "Home | Docs", "var a"):
        assert junk not in out


def test_clean_text_drops_reference_sections():
    text = (
        "Intro para.\n\n== History ==\nKept text.\n\n== See also ==\n* Foo\n\n"
        "== References ==\n1. Bar\n\n== External links ==\n* Baz"
    )
    out = chunking.clean_text(text)
    assert "Kept text." in out and "## History" in out
    for gone in ("Foo", "Bar", "Baz", "See also", "References", "External links"):
        assert gone not in out


def test_clean_notebook_keeps_markdown_cells_only():
    nb = {
        "cells": [
            {"cell_type": "markdown", "source": ["# Z-Scores\n", "A z-score measures distance."]},
            {"cell_type": "code", "source": ["import numpy as np"]},
            {"cell_type": "markdown", "source": "Second cell with $\\mu$ math."},
        ]
    }
    out = chunking.clean_notebook(json.dumps(nb))
    assert "A z-score measures distance." in out and "Second cell" in out
    assert "import numpy" not in out
    assert "## Z-Scores" in out


def test_clean_normalises_whitespace():
    assert chunking.clean_text("a   b\n\n\n\nc\t d") == "a b\n\nc d"


# ---------- chunking ----------


def test_chunks_sizes_overlap_and_title():
    text = _words(500)
    chunks = chunking.chunk_document(text, META, CFG, tokenizer=WhitespaceTokenizer())
    assert len(chunks) >= 3
    bodies = [c["body"].split() for c in chunks]
    assert all(len(b) <= CFG["chunking"]["words"] for b in bodies)
    # consecutive chunks overlap by exactly the configured number of words (no sentence breaks in this text)
    for a, b in zip(bodies, bodies[1:], strict=False):
        assert a[-CFG["chunking"]["overlap"] :] == b[: CFG["chunking"]["overlap"]]
    assert all(c["text"].startswith("Donchian channel — ") for c in chunks)
    assert bodies[0][0] == "w0" and bodies[-1][-1] == "w499"  # every word covered


def test_short_tail_chunks_dropped():
    chunks = chunking.chunk_document(_words(30), META, CFG, tokenizer=WhitespaceTokenizer())
    assert chunks == []  # under 40 words


def test_prefers_sentence_boundaries():
    sent = "This sentence has exactly eleven words in it right here now."
    text = " ".join([sent] * 40)  # 440 words; 160 is not a multiple of 11
    chunks = chunking.chunk_document(text, META, CFG, tokenizer=WhitespaceTokenizer())
    assert all(c["body"].rstrip().endswith(".") for c in chunks[:-1])


def test_no_chunk_exceeds_wordpiece_limit():
    class HeavyTokenizer(WhitespaceTokenizer):
        def __call__(self, text, add_special_tokens=True):
            return {"input_ids": [0] * (2 * len(text.split()) + 2)}  # every word = 2 pieces

    chunks = chunking.chunk_document(_words(800), META, CFG, tokenizer=HeavyTokenizer())
    tok = HeavyTokenizer()
    assert chunks
    assert all(len(tok(c["text"])["input_ids"]) <= CFG["chunking"]["max_wordpieces"] for c in chunks)


def test_chunk_metadata_complete():
    chunks = chunking.chunk_document(_words(400), META, CFG, tokenizer=WhitespaceTokenizer(), section="Definition")
    for pos, c in enumerate(chunks):
        assert set(chunking.CHUNK_COLUMNS) <= set(c)
        assert c["chunk_id"] == f"WP05-{pos:03d}"
        assert c["position"] == pos
        for key in ("doc_id", "title", "source", "url", "version", "licence", "topic_tags"):
            assert c[key] == META[key]
        assert c["section"] == "Definition"


def test_chunk_columns_match_doc03():
    assert list(chunking.CHUNK_COLUMNS) == [
        "chunk_id",
        "doc_id",
        "title",
        "source",
        "url",
        "version",
        "licence",
        "topic_tags",
        "section",
        "position",
        "text",
    ]


@pytest.mark.slow
def test_real_minilm_tokenizer_limit():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(CFG["models"]["embedding"])
    long = " ".join(["Bollinger-Bands' %b (percent-b) indicator's characteristics"] * 60)
    chunks = chunking.chunk_document(long, META, CFG, tokenizer=tok)
    assert all(len(tok(c["text"])["input_ids"]) <= CFG["chunking"]["max_wordpieces"] for c in chunks)


def test_clean_notebook_drops_images_and_html():
    nb = {
        "cells": [
            {"cell_type": "markdown", "source": "![Logo](https://x/icon.png)\n<hr>\n\n## Title\nKept <b>prose</b>."}
        ]
    }
    out = chunking.clean_notebook(json.dumps(nb))
    assert "Kept prose." in out and "## Title" in out
    for junk in ("![", "icon.png", "<hr>", "<b>"):
        assert junk not in out


def test_project_docs_are_chunked_with_metadata(tmp_path):
    """T3.3 / AC3.5: TL-METHOD and TL-DATA are indexed as TradeLens documents."""
    import copy

    cfg = copy.deepcopy(CFG)
    cfg["corpus"]["dir"] = str(tmp_path / "empty")  # no corpus docs: project docs only
    df = chunking.build_chunks(cfg, WhitespaceTokenizer())
    assert {"TL-METHOD", "TL-DATA"} <= set(df["doc_id"])
    tl = df[df["doc_id"].isin(["TL-METHOD", "TL-DATA"])]  # TL-RESULTS cards are indexed too (CC BY-NC-SA, M6)
    assert (tl["source"] == "TradeLens").all() and (tl["licence"] == "MIT").all()
    assert tl["url"].str.contains("docs/project/TL-").all()


def _corpus_dir(tmp_path, doc_id, licence, text="alpha beta " * 40, sha=None):
    import copy
    import hashlib

    d = tmp_path / "corpus"
    d.mkdir(parents=True)
    (d / f"{doc_id}.txt").write_text(text, encoding="utf-8")
    digest = sha or hashlib.sha256(text.encode()).hexdigest()
    (d / "manifest.csv").write_text(
        "id,title,author,source,url,version,format,coverage,licence,share,resolved_version,sha256,n_words\n"
        f"{doc_id},T,A,Wikipedia,https://x,v,f,c,{licence},Yes,r,{digest},80\n",
        encoding="utf-8",
    )
    cfg = copy.deepcopy(CFG)
    cfg["corpus"]["dir"] = str(d)
    cfg["corpus"]["manifest"] = str(d / "manifest.csv")
    cfg["corpus"]["project_docs_dir"] = str(tmp_path / "none")
    return cfg


def test_build_chunks_refuses_link_only_and_disallowed(tmp_path):
    """Review M3: the chunker re-checks licences; link-only or non-allowed docs never reach the index."""
    with pytest.raises(ValueError):
        chunking.build_chunks(_corpus_dir(tmp_path / "a", "LX01", "CC BY 4.0"), WhitespaceTokenizer())
    with pytest.raises(ValueError):
        chunking.build_chunks(_corpus_dir(tmp_path / "b", "WP01", "All rights reserved"), WhitespaceTokenizer())


def test_build_chunks_refuses_tampered_text(tmp_path):
    cfg = _corpus_dir(tmp_path, "WP01", "CC BY-SA 4.0", sha="0" * 64)
    with pytest.raises(ValueError, match="sha256"):
        chunking.build_chunks(cfg, WhitespaceTokenizer())
