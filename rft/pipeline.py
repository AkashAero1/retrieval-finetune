"""An offline copy of Agent Nexus's retrieval (agent_nexus/backend/app/rag/service.py :: search).

Agent Nexus, for each question:
  1. vector search: embed the question with the bi-encoder, take the 20 chunks with the
     highest cosine similarity
  2. BM25 search: keyword scores over the same chunks, take the top 20 (score > 0)
  3. Reciprocal Rank Fusion (k=60) of the two lists, keep the top 20
  4. cross-encoder reranking of those 20, hand the top 5 to the LLM

Here the chunk embeddings and the BM25 index are built once for the whole corpus, so
hundreds of test queries run in seconds. Every step returns a ranked list of chunk_ids,
and the evaluation scores each step on its own (vector / bm25 / hybrid / hybrid_rerank).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from rft.config import CANDIDATES, RRF_K

MODES = ("vector", "bm25", "hybrid", "hybrid_rerank")


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def bm25_tokenize(text: str) -> list[str]:
    """Agent Nexus's BM25 tokenizer (rag/bm25.py :: BM25Index._tokenize)."""
    text = re.sub(r"[^\w\s]", " ", text.lower())
    return [t for t in text.split() if len(t) > 1]


def rrf_fuse(*rankings: list[str], k: int = RRF_K) -> list[str]:
    """Reciprocal Rank Fusion, same tie order as Agent Nexus (rag/fusion.py :: RankFusion).

    score(chunk) = sum over lists of 1 / (k + rank), rank counted from 1.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=lambda cid: scores[cid], reverse=True)


@dataclass
class Rankings:
    """Ranked chunk_ids for one query, one list per pipeline step."""

    vector: list[str]
    bm25: list[str]
    hybrid: list[str]
    hybrid_rerank: list[str]

    def get(self, mode: str) -> list[str]:
        return getattr(self, mode)


class Retriever:
    """Agent Nexus's hybrid retriever over a fixed set of chunks."""

    def __init__(
        self,
        chunks: list[dict],
        bi_encoder: str | SentenceTransformer,
        cross_encoder: str | CrossEncoder | None,
        candidates: int = CANDIDATES,
        batch_size: int = 64,
    ) -> None:
        self.ids = [c["chunk_id"] for c in chunks]
        self.texts = [c["text"] for c in chunks]
        self.candidates = candidates
        self.batch_size = batch_size

        self.bi = bi_encoder if isinstance(bi_encoder, SentenceTransformer) else \
            SentenceTransformer(bi_encoder, device=device())
        self.ce = cross_encoder if (cross_encoder is None or isinstance(cross_encoder, CrossEncoder)) \
            else CrossEncoder(cross_encoder, device=device())

        # Same as ingestion: normalised embeddings, so a dot product is the cosine similarity.
        self.matrix = self.bi.encode(self.texts, batch_size=batch_size, normalize_embeddings=True,
                                     convert_to_numpy=True, show_progress_bar=False)
        self.bm25 = BM25Okapi([bm25_tokenize(t) for t in self.texts])

    def vector_search(self, queries: list[str]) -> list[list[str]]:
        q = self.bi.encode(queries, batch_size=self.batch_size, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=False)
        sims = q @ self.matrix.T  # (n_queries, n_chunks)
        top = np.argsort(-sims, axis=1, kind="stable")[:, : self.candidates]
        return [[self.ids[i] for i in row] for row in top]

    def bm25_search(self, query: str) -> list[str]:
        scores = self.bm25.get_scores(bm25_tokenize(query))
        top = np.argsort(-scores, kind="stable")[: self.candidates]
        return [self.ids[i] for i in top if scores[i] > 0]  # Agent Nexus drops score <= 0

    def rerank(self, queries: list[str], candidate_lists: list[list[str]]) -> list[list[str]]:
        if self.ce is None:
            return [list(c) for c in candidate_lists]
        text_of = dict(zip(self.ids, self.texts, strict=True))
        pairs = [(q, text_of[cid]) for q, cands in zip(queries, candidate_lists, strict=True)
                 for cid in cands]
        scores = self.ce.predict(pairs, batch_size=self.batch_size, show_progress_bar=False) \
            if pairs else []
        out, pos = [], 0
        for cands in candidate_lists:
            s = scores[pos : pos + len(cands)]
            pos += len(cands)
            if len(cands) <= 1:  # Agent Nexus skips the reranker for 0 or 1 candidates
                out.append(list(cands))
                continue
            order = np.argsort(-np.asarray(s), kind="stable")
            out.append([cands[i] for i in order])
        return out

    def search(self, queries: list[str]) -> list[Rankings]:
        vec = self.vector_search(queries)
        kw = [self.bm25_search(q) for q in queries]
        hyb = [rrf_fuse(v, b)[: self.candidates] for v, b in zip(vec, kw, strict=True)]
        rr = self.rerank(queries, hyb)
        return [Rankings(*row) for row in zip(vec, kw, hyb, rr, strict=True)]
