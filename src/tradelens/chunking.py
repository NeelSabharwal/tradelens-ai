"""Clean corpus documents and prepare chunks for embedding."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd

from tradelens.config import git_commit

CHUNK_COLUMNS = [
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

_METADATA_COLUMNS = CHUNK_COLUMNS[1:8]
_OMITTED_TAGS = {"script", "style", "nav", "pre", "code"}
_HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_BLOCK_TAGS = {"article", "blockquote", "br", "div", "hr", "li", "p", "section", "td", "th", "tr"}
_OMITTED_SECTIONS = {"see also", "references", "external links", "notes", "further reading"}
_WIKI_HEADING = re.compile(r"(={2,})[ \t]*([^=].*?)[ \t]*\1")
_MARKDOWN_HEADING = re.compile(r"(#{1,6})[ \t]+(.+?)")
_FENCED_CODE = re.compile(r"^[ \t]*(`{3,}|~{3,})[^\n]*\n.*?^[ \t]*\1[ \t]*$", re.MULTILINE | re.DOTALL)
_SENTENCE_END = re.compile(r"""[.!?]["'”’»)}\]]*$""")


class _HTMLCleaner(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.omitted: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _OMITTED_TAGS:
            if not self.omitted:
                self.parts.append(" " if tag == "code" else "\n")
            self.omitted.append(tag)
        elif not self.omitted:
            if tag in _HEADINGS:
                self.parts.append("\n## ")
            elif tag in _BLOCK_TAGS:
                self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if self.omitted:
            if tag == self.omitted[-1]:
                self.omitted.pop()
        elif tag in _HEADINGS or tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.omitted:
            self.parts.append(data)


def clean_html(html: str) -> str:
    """Extract HTML prose and headings, skipping navigation and code."""
    parser = _HTMLCleaner()
    parser.feed(re.sub(r"<\?php\b.*?(?:\?>|\Z)", "", html, flags=re.IGNORECASE | re.DOTALL))
    parser.close()
    return clean_text("".join(parser.parts))


def clean_notebook(json_text: str) -> str:
    """Join the markdown cells of a notebook."""
    cells = json.loads(json_text)["cells"]
    text = "\n\n".join("".join(cell["source"]) for cell in cells if cell["cell_type"] == "markdown")
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)  # markdown images
    return clean_text(re.sub(r"<[^>\n]+>", "", text))  # inline HTML tags


def clean_text(text: str) -> str:
    """Normalise headings and whitespace and remove back matter."""
    lines = []
    omitted_level = None
    text = _FENCED_CODE.sub("", text.replace("\r\n", "\n").replace("\r", "\n"))
    for line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", line).strip()
        heading = _WIKI_HEADING.fullmatch(line) or _MARKDOWN_HEADING.fullmatch(line)
        if heading:
            marker, title = heading.groups()
            title = re.sub(r" #+$", "", title)
            level = len(marker)
            if omitted_level is not None and level > omitted_level:
                continue
            omitted_level = level if title.casefold() in _OMITTED_SECTIONS else None
            line = f"## {title}"
        if omitted_level is None:
            lines.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def chunk_document(text: str, meta: dict, cfg: dict, tokenizer, section: str = "") -> list[dict]:
    """Make overlapping, title-prefixed chunks within the tokenizer budget."""
    settings = cfg["chunking"]
    size = settings["words"]
    overlap = settings["overlap"]
    minimum = settings["min_words"]
    limit = settings["max_wordpieces"]
    if size <= 0 or minimum <= 0 or not 0 <= overlap < size:
        raise ValueError("Chunk sizes must be positive and overlap must be smaller than the window")

    words = []
    sections = []
    for line in text.splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
            line = section
        line_words = line.split()
        words.extend(line_words)
        sections.extend([section] * len(line_words))

    chunks = []
    start = 0
    while len(words) - start >= minimum:
        end = min(start + size, len(words))
        if end < len(words):
            first_boundary = start + max(minimum, size - size // 3)
            for boundary in range(end, first_boundary - 1, -1):
                if _SENTENCE_END.search(words[boundary - 1]):
                    end = boundary
                    break

        while end - start >= minimum:
            body = " ".join(words[start:end])
            chunk_text = f"{meta['title']} — {body}"
            if len(tokenizer(chunk_text)["input_ids"]) <= limit:
                position = len(chunks)
                chunks.append(
                    {
                        "chunk_id": f"{meta['doc_id']}-{position:03d}",
                        **{key: meta[key] for key in _METADATA_COLUMNS},
                        "section": sections[start],
                        "position": position,
                        "text": chunk_text,
                        "body": body,
                    }
                )
                break
            end -= 1
        else:
            start += 1
            continue

        if end == len(words):
            break
        start = max(start + 1, end - overlap)
    return chunks


def build_chunks(cfg: dict, tokenizer) -> pd.DataFrame:
    """Build the embedding table from the corpus manifest and project documents."""
    corpus = cfg["corpus"]
    corpus_paths = sorted(Path(corpus["dir"]).glob("*.txt"))
    chunks = []
    if corpus_paths:
        with Path(corpus["manifest"]).open(encoding="utf-8", newline="") as manifest:
            metadata = {row["id"]: row for row in csv.DictReader(manifest)}
        for path in corpus_paths:
            doc_id = path.stem
            row = metadata.get(doc_id)
            if row is None:
                raise ValueError(f"{doc_id} is missing from the corpus manifest")
            if doc_id.startswith("LX"):
                raise ValueError(f"{doc_id} is link-only and cannot be chunked")
            licence = row.get("licence")
            if licence not in corpus["allowed_licences"]:
                raise ValueError(f"{doc_id} has a disallowed licence: {licence!r}")
            content = path.read_bytes()
            if hashlib.sha256(content).hexdigest() != row.get("sha256"):
                raise ValueError(f"{doc_id} does not match the manifest sha256")
            meta = {
                **row,
                "doc_id": doc_id,
                "version": row.get("resolved_version") or row["version"],
                "topic_tags": row.get("topic_tags", row.get("coverage", "")),
            }
            text = clean_text(content.decode("utf-8"))
            chunks.extend(chunk_document(text, meta, cfg, tokenizer))

    project_paths = sorted(Path(corpus.get("project_docs_dir", "docs/project")).glob("TL-*.md"))
    if project_paths:
        version = git_commit()
        for path in project_paths:
            title, _, body = path.read_text(encoding="utf-8").partition("\n")
            has_title = title.startswith("# ")
            meta = {
                "doc_id": path.stem,
                "title": title[2:].strip() if has_title else path.stem,
                "source": "TradeLens",
                "url": f"https://github.com/NeelSabharwal/tradelens-ai/blob/{version}/docs/project/{path.name}",
                "version": version,
                "licence": "MIT",
                "topic_tags": "",
            }
            text = clean_text(body if has_title else title + "\n" + body)
            chunks.extend(chunk_document(text, meta, cfg, tokenizer))
    return pd.DataFrame(chunks, columns=CHUNK_COLUMNS)
