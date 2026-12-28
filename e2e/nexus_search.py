"""Run questions through Agent Nexus's REAL retrieval code, with the fine-tuning flag off or on.

Runs with Agent Nexus's own Python environment, not this project's:

    D:/PROJECTS/agent_nexus/nexusenv/Scripts/python.exe e2e/nexus_search.py --config base
    D:/PROJECTS/agent_nexus/nexusenv/Scripts/python.exe e2e/nexus_search.py --config finetuned \
        --embedding runs/bi-hard-s13/model --reranker runs/ce-s13/model

What it does:
  1. points Agent Nexus at a fresh temporary SQLite database (your real data is untouched)
  2. uploads the 69 held-out TEST pages as one user, through Agent Nexus's own
     ingest_document (parse -> clean -> chunk -> embed with the configured model)
  3. asks every e2e question through Agent Nexus's own rag.service.search
     (vector + BM25 + RRF + cross-encoder, top 5)
  4. writes the 5 chunks per question to runs/e2e/contexts_<config>.json

Only the test pages are indexed: Agent Nexus scans at most 5,000 chunks per user
(MAX_SCAN_CHUNKS), and the full corpus has 11k.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def configure(args: argparse.Namespace, tmp: Path) -> None:
    """Environment must be set before any Agent Nexus module is imported."""
    os.environ.update(
        DATABASE_URL=f"sqlite+aiosqlite:///{(tmp / 'e2e.db').as_posix()}",
        UPLOAD_DIR=str(tmp / "uploads"),
        GENERATED_DIR=str(tmp / "generated"),
        EMBEDDING_PROVIDER="local",
        RERANKER_ENABLED="true",
        MODEL_WARMUP="false",
        RETRIEVAL_FINETUNED="true" if args.config == "finetuned" else "false",
        FINETUNED_EMBEDDING_MODEL=str(Path(args.embedding).resolve()) if args.embedding else "",
        FINETUNED_RERANKER_MODEL=str(Path(args.reranker).resolve()) if args.reranker else "",
    )
    sys.path.insert(0, str(Path(args.agent_nexus).resolve()))


async def run(args: argparse.Namespace) -> dict:
    from backend.app.config import get_settings
    from backend.app.database.connection import async_engine, async_session_factory, init_db
    from backend.app.database.models import Document, User
    from backend.app.rag import service as rag

    settings = get_settings()
    print(f"config={args.config}  embedder={settings.embedding_model}  reranker={settings.reranker_model}")

    splits = json.loads((DATA / "processed" / "splits.json").read_text(encoding="utf-8"))
    test_docs = set(splits["test"])
    files = {}
    for line in (DATA / "processed" / "chunks.jsonl").open(encoding="utf-8"):
        c = json.loads(line)
        if c["doc_id"] in test_docs:
            files[c["doc_id"]] = DATA / "raw" / c["source_path"]

    await init_db()
    async with async_session_factory() as session:
        user = User(username="e2e", email="e2e@example.com", hashed_password="x", role="user")
        session.add(user)
        await session.flush()
        filename_to_doc = {}
        for doc_id, src in sorted(files.items()):
            target = Path(settings.UPLOAD_DIR) / str(user.id) / f"{uuid.uuid4()}.md"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, target)
            doc = Document(uploaded_by=user.id, filename=src.name, file_path=str(target),
                           file_type="md", file_size_bytes=target.stat().st_size, status="pending")
            session.add(doc)
            await session.flush()
            await rag.ingest_document(session, doc)
            filename_to_doc[src.name] = doc_id
        await session.commit()
        print(f"indexed {len(files)} test pages")

        questions = [json.loads(line) for line in Path(args.questions).open(encoding="utf-8")]
        out = {}
        for i, q in enumerate(questions, 1):
            hits = await rag.search(session, q["query"], user.id, top_k=5)
            out[q["query_id"]] = [
                {"chunk_id": f"{filename_to_doc[h['filename']]}#{h['chunk_index']:03d}",
                 "content": h["content"]}
                for h in hits
            ]
            if i % 20 == 0:
                print(f"  {i}/{len(questions)} questions")
    await async_engine.dispose()
    return {"config": args.config, "embedder": settings.embedding_model,
            "reranker": settings.reranker_model, "n_pages": len(files), "contexts": out}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", choices=["base", "finetuned"], required=True)
    parser.add_argument("--embedding", default="", help="fine-tuned bi-encoder folder")
    parser.add_argument("--reranker", default="", help="fine-tuned cross-encoder folder")
    parser.add_argument("--questions", default=str(ROOT / "runs" / "e2e" / "questions.jsonl"))
    parser.add_argument("--agent-nexus", default="D:/PROJECTS/agent_nexus")
    args = parser.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="nexus_e2e_"))
    configure(args, tmp)
    try:
        result = asyncio.run(run(args))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out = ROOT / "runs" / "e2e" / f"contexts_{args.config}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
