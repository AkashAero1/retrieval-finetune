"""Agent Nexus's ingestion steps for Markdown/text files, copied here unchanged.

Agent Nexus turns a .md upload into chunks like this
(agent_nexus/backend/app/rag/service.py :: ingest_document):

    DocumentParser().parse(text)        -> sections, split at "# ..." or "1. ..." lines
    TextCleaner().clean(section)        -> unicode / whitespace clean-up
    DocumentChunker(1000, 150, 40)      -> ~1000-character chunks, 150 characters of overlap

The training data must contain exactly the chunks Agent Nexus stores, otherwise a
model tuned here would be tested on text it never sees in the app. So this file is a
copy of those three classes (Markdown/text path only), and
tests/test_chunking_matches_agent_nexus.py checks the two stay identical.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
MIN_CHUNK_SIZE = 40


@dataclass
class Section:
    content: str
    section_header: str | None = None


@dataclass
class Chunk:
    content: str
    chunk_index: int
    section_header: str | None = None


# ── Parser (DocumentParser, flat-text path) ──────────────────────────────────

HEADER_PATTERNS = [
    re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE),  # Markdown headers
    re.compile(r"^(\d+\.[\d.]*)\s+(.+)$", re.MULTILINE),  # Numbered sections
    re.compile(r"^([A-Z][A-Z\s]{3,})$", re.MULTILINE),  # ALL CAPS headers
]


def _detect_header(text: str) -> str | None:
    for pattern in HEADER_PATTERNS:
        match = pattern.search(text[:500])
        if match:
            return match.group(0).strip()[:200]
    return None


def _parser_clean(text: str) -> str:
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_sections(text: str) -> list[Section]:
    cleaned = _parser_clean(text)
    parts = re.split(r"\n(?=#{1,6}\s|\d+\.\s)", cleaned)
    sections = []
    for part in parts:
        part = part.strip()
        if part:
            sections.append(Section(content=part, section_header=_detect_header(part)))
    if not sections:
        sections.append(Section(content=cleaned))
    return sections


# ── Cleaner (TextCleaner) ────────────────────────────────────────────────────

_LIGATURES = {
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "--",
    "\u2026": "...",
    "\u00a0": " ",
}


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", text)
    for old, new in _LIGATURES.items():
        text = text.replace(old, new)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" +\n", "\n", text)
    text = re.sub(r"[.\-_=]{10,}", "", text)
    return text.strip()


# ── Chunker (DocumentChunker) ────────────────────────────────────────────────

SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _split(text: str, separators: list[str]) -> list[str]:
    if len(text) <= CHUNK_SIZE:
        return [text]
    if not separators:
        return [text[i : i + CHUNK_SIZE] for i in range(0, len(text), CHUNK_SIZE - CHUNK_OVERLAP)]

    separator, remaining = separators[0], separators[1:]
    if not separator:
        return _split(text, [])

    chunks: list[str] = []
    current = ""
    for part in text.split(separator):
        candidate = (current + separator + part).strip() if current else part.strip()
        if len(candidate) <= CHUNK_SIZE:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if len(part) > CHUNK_SIZE:
                chunks.extend(_split(part, remaining))
                current = ""
            else:
                current = part.strip()
    if current:
        chunks.append(current)

    if CHUNK_OVERLAP > 0 and len(chunks) > 1:
        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            prev = chunks[i - 1]
            tail = prev[-CHUNK_OVERLAP:] if len(prev) > CHUNK_OVERLAP else ""
            overlapped.append(tail + " " + chunks[i])
        chunks = overlapped
    return chunks


def chunk_section(text: str, section_header: str | None) -> list[Chunk]:
    if not text or not text.strip():
        return []
    chunks = []
    for i, content in enumerate(_split(text, SEPARATORS)):
        content = content.strip()
        if len(content) >= MIN_CHUNK_SIZE:
            chunks.append(Chunk(content=content, chunk_index=i, section_header=section_header))
    return chunks


# ── The whole ingestion path ─────────────────────────────────────────────────


def chunk_document(text: str) -> list[Chunk]:
    """Same chunks, in the same order, as Agent Nexus's ingest_document for a .md file."""
    chunks: list[Chunk] = []
    for section in parse_sections(text):
        for chunk in chunk_section(clean_text(section.content), section.section_header):
            chunk.chunk_index = len(chunks)
            chunks.append(chunk)
    return chunks
