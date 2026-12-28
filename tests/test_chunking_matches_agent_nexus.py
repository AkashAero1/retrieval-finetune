"""Our copy of the chunker must produce exactly what Agent Nexus stores.

Skipped when the Agent Nexus repo isn't on this machine (for example on Colab).
"""

from __future__ import annotations

import sys

import pytest

from rft.chunking import chunk_document
from rft.config import CHUNKS_FILE, agent_nexus_path

NEXUS = agent_nexus_path()
pytestmark = pytest.mark.skipif(not (NEXUS / "backend").exists(), reason="Agent Nexus not found")


def nexus_chunks(text: str) -> list[tuple[str, int, str | None]]:
    """Run Agent Nexus's own parser -> cleaner -> chunker, as ingest_document does for a .md."""
    sys.path.insert(0, str(NEXUS))
    try:
        from backend.app.rag.ingestion.chunker import DocumentChunker
        from backend.app.rag.ingestion.cleaner import TextCleaner
        from backend.app.rag.ingestion.parser import DocumentParser
    finally:
        sys.path.remove(str(NEXUS))

    chunker = DocumentChunker(chunk_size=1000, chunk_overlap=150, min_chunk_size=40)
    out = []
    for section in DocumentParser().parse(text, [text]):
        for chunk in chunker.chunk_text(TextCleaner().clean(section.content),
                                        section_header=section.section_header):
            out.append((chunk.content, len(out), chunk.section_header))
    return out


def ours(text: str) -> list[tuple[str, int, str | None]]:
    return [(c.content, c.chunk_index, c.section_header) for c in chunk_document(text)]


@pytest.mark.parametrize("path", sorted((NEXUS / "sample_docs").glob("*.md")), ids=lambda p: p.name)
def test_sample_docs(path):
    text = path.read_text(encoding="utf-8")
    assert ours(text) == nexus_chunks(text)


def test_long_document_with_hard_splits():
    # One huge paragraph forces the sentence / word / character fallbacks and the overlap code.
    text = "# Title\n\n" + " ".join(f"Sentence {i} about expenses." for i in range(400)) + "\n\n"
    text += "x" * 2500
    assert ours(text) == nexus_chunks(text)


@pytest.mark.skipif(not CHUNKS_FILE.exists(), reason="corpus not built yet")
def test_whole_corpus():
    import json

    from rft.config import RAW

    if not (RAW / "docs").exists():
        pytest.skip("raw pages not downloaded (python -m rft.corpus fetch && build)")
    docs = {}
    for line in CHUNKS_FILE.open(encoding="utf-8"):
        row = json.loads(line)
        docs.setdefault(row["doc_id"], row["source_path"])
    for doc_id, rel in docs.items():
        text = (RAW / rel).read_text(encoding="utf-8", errors="replace")
        assert ours(text) == nexus_chunks(text), doc_id
