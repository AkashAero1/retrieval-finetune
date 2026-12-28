"""Paths and settings. Secrets come from settings.local.toml (git-ignored), never from code."""

from __future__ import annotations

import os
import tomllib
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
RUNS = ROOT / "runs"

CHUNKS_FILE = PROCESSED / "chunks.jsonl"  # one line per chunk: chunk_id, doc_id, text, ...
QUERIES_FILE = PROCESSED / "queries.jsonl"  # one line per query: query_id, query, chunk_id, ...
SPLITS_FILE = PROCESSED / "splits.json"  # {"train": [doc_id, ...], "val": [...], "test": [...]}

# The models Agent Nexus uses today (agent_nexus/backend/app/config.py).
BASE_BI_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
BASE_CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Agent Nexus retrieval settings (rag/service.py :: search).
CANDIDATES = 20  # vector top-20 and BM25 top-20 go into fusion; top-20 fused go to the reranker
TOP_K = 5  # chunks handed to the LLM
RRF_K = 60

SEEDS = (13, 42, 1234)


@lru_cache
def settings() -> dict:
    """Read settings.local.toml (falls back to settings.example.toml for non-secret values)."""
    path = ROOT / "settings.local.toml"
    if not path.exists():
        path = ROOT / "settings.example.toml"
    with path.open("rb") as f:
        return tomllib.load(f)


def gemini_key() -> str:
    key = os.environ.get("GEMINI_API_KEY") or settings().get("gemini", {}).get("api_key", "")
    if not key:
        raise SystemExit(
            "No Gemini key. Copy settings.example.toml to settings.local.toml and paste your key "
            "under [gemini] api_key (or set GEMINI_API_KEY in your shell)."
        )
    return key


def agent_nexus_path() -> Path:
    return Path(settings().get("agent_nexus", {}).get("path", "D:/PROJECTS/agent_nexus"))
