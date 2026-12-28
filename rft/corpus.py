"""Build the corpus: public GitLab handbook pages -> cleaned .md files -> Agent Nexus chunks.

Why this corpus: Agent Nexus's own sample library is 4 short files (about 15 chunks), far
too small to train on or to split by document. The GitLab handbook is a real, public
company handbook (CC BY-SA 4.0, https://handbook.gitlab.com) on the same topics as
Agent Nexus's sample docs: leave, benefits, expenses, IT and security policy, legal.

Steps
  1. fetch:  shallow, sparse git clone of the handbook at a pinned commit (only the
             policy folders below), into data/raw/gitlab-handbook (git-ignored)
  2. build:  for each page, strip Hugo/HTML noise, keep the title as "# Title",
             write it to data/raw/docs/<doc>.md (the exact file you would upload to
             Agent Nexus), chunk it with Agent Nexus's chunker, write data/processed/chunks.jsonl

    uv run python -m rft.corpus fetch
    uv run python -m rft.corpus build
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

from rft.chunking import chunk_document
from rft.config import CHUNKS_FILE, PROCESSED, RAW

REPO = "https://gitlab.com/gitlab-com/content-sites/handbook.git"
COMMIT = "3648f36ca0cbccf725678428a8d1e6a5fb123053"  # main on 2026-12-24
CLONE = RAW / "gitlab-handbook"
DOCS = RAW / "docs"

# Employee-facing policy areas (folders under content/handbook/).
INCLUDE = [
    "people-policies",
    "total-rewards",
    "people-group",
    "finance",
    "business-technology",
    "legal",
    "communication",
    "company/culture",
    "security/corporate",
    "security/policies_and_standards",
    "security/security-and-technology-policies",
    "security/best-practices",
]
EXCLUDE = ["legal/legacy"]  # superseded policies kept for history

MIN_BODY_CHARS = 400  # pages shorter than this are navigation stubs


def fetch() -> None:
    if not CLONE.exists():
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", "--sparse",
                        REPO, str(CLONE)], check=True)
    paths = sorted({p.split("/")[0] for p in INCLUDE})
    subprocess.run(["git", "-C", str(CLONE), "sparse-checkout", "set",
                    *[f"content/handbook/{p}" for p in paths]], check=True)
    if subprocess.run(["git", "-C", str(CLONE), "checkout", COMMIT]).returncode != 0:
        subprocess.run(["git", "-C", str(CLONE), "fetch", "--depth", "1", "origin", COMMIT],
                       check=True)
        subprocess.run(["git", "-C", str(CLONE), "checkout", COMMIT], check=True)


# ── Cleaning ─────────────────────────────────────────────────────────────────

FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)
SHORTCODE = re.compile(r"\{\{[<%].*?[%>]\}\}", re.S)
HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
SUMMARY = re.compile(r"<summary>(.*?)</summary>", re.S | re.I)
HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
REF_LINK = re.compile(r"\[([^\]]+)\]\[[^\]]*\]")
REF_DEF = re.compile(r"^\s*\[[^\]]+\]:\s*\S+.*$", re.M)
KRAMDOWN = re.compile(r"\{:[^}]*\}")


def clean_page(raw: str) -> tuple[str, str]:
    """Return (title, cleaned markdown). Keeps headings, lists and tables; drops markup noise."""
    title = ""
    m = FRONT_MATTER.match(raw)
    if m:
        for line in m.group(1).splitlines():
            if line.startswith("title:"):
                title = line.split(":", 1)[1].strip().strip("\"'")
        raw = raw[m.end():]
    text = HTML_COMMENT.sub("", raw)
    text = SHORTCODE.sub("", text)
    text = SUMMARY.sub(r"\1", text)
    text = HTML_TAG.sub("", text)
    text = IMAGE.sub("", text)
    text = LINK.sub(r"\1", text)
    text = REF_LINK.sub(r"\1", text)
    text = REF_DEF.sub("", text)
    text = KRAMDOWN.sub("", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return title, text


def doc_id_for(path: Path, root: Path) -> str:
    rel = path.relative_to(root).with_suffix("").as_posix()
    return rel[: -len("/_index")] if rel.endswith("/_index") else rel


def build() -> None:
    root = CLONE / "content" / "handbook"
    DOCS.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    rows, skipped = [], Counter()
    for folder in INCLUDE:
        for path in sorted((root / folder).rglob("*.md")):
            doc_id = doc_id_for(path, root)
            if any(doc_id.startswith(e) for e in EXCLUDE):
                skipped["excluded"] += 1
                continue
            title, body = clean_page(path.read_text(encoding="utf-8", errors="replace"))
            if len(body) < MIN_BODY_CHARS:
                skipped["too short"] += 1
                continue
            title = title or doc_id.rsplit("/", 1)[-1].replace("-", " ").title()
            file = DOCS / (doc_id.replace("/", "__") + ".md")
            file.write_text(f"# {title}\n\n{body}\n", encoding="utf-8")
            text = file.read_text(encoding="utf-8")
            for chunk in chunk_document(text):
                rows.append({
                    "chunk_id": f"{doc_id}#{chunk.chunk_index:03d}",
                    "doc_id": doc_id,
                    "topic": folder.split("/")[0],
                    "title": title,
                    "section": chunk.section_header,
                    "text": chunk.content,
                    "source_path": file.relative_to(RAW).as_posix(),
                })
    with CHUNKS_FILE.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    per_doc = Counter(r["doc_id"] for r in rows)
    sizes = sorted(per_doc.values())
    print(f"{len(per_doc)} documents, {len(rows)} chunks  (skipped: {dict(skipped)})")
    print(f"chunks per document: median {sizes[len(sizes) // 2]}, max {sizes[-1]}")
    print("by topic:", dict(Counter(r["topic"] for r in rows)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["fetch", "build"])
    args = parser.parse_args()
    fetch() if args.step == "fetch" else build()


if __name__ == "__main__":
    main()
