"""Ranking metrics for ONE query.

Every function gets
    ranked:   chunk_ids in the order the retriever returned them, best first
    relevant: the set of chunk_ids that answer the query (here usually exactly one)
    k:        how many of the top results count

and returns one float between 0 and 1. evaluate.py averages them over all test queries
and bootstrap.py puts confidence intervals on those averages.

Check:   uv run pytest tests/test_metrics.py -q
"""

from __future__ import annotations

import math


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Fraction of the relevant chunks that appear in the top k.

    ranked = [a, b, c], relevant = {c}:     k = 2 -> 0.0,  k = 3 -> 1.0
    ranked = [a, b, c], relevant = {b, z}:  k = 3 -> 0.5   (found 1 of 2)

    Agent Nexus gives the LLM the top 5 chunks, so Recall@5 is "how often did the
    answer reach the LLM at all".
    """
    if not relevant:
        return 0.0
    found = set(ranked[:k]) & relevant  # relevant chunks inside the top k
    return len(found) / len(relevant)


def mrr_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Reciprocal rank of the FIRST relevant chunk within the top k, else 0.

    Ranks count from 1: rank 1 -> 1.0, rank 2 -> 0.5, rank 3 -> 0.333...
    ("MRR" is the Mean of this over all queries; this function scores one query.)
    """
    for rank, chunk_id in enumerate(ranked[:k], start=1):
        if chunk_id in relevant:
            return 1.0 / rank  # stop at the first hit: later hits don't count
    return 0.0


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Normalised Discounted Cumulative Gain with binary relevance.

    DCG@k  = sum over positions i = 1..k of  gain_i / log2(i + 1)
             gain_i = 1 if the i-th result is relevant, else 0
    IDCG@k = DCG of a perfect ranking (all relevant chunks first)
           = sum over i = 1..min(len(relevant), k) of 1 / log2(i + 1)
    nDCG@k = DCG@k / IDCG@k

    Discount by position: a hit at rank 1 earns 1, rank 2 earns 0.63, rank 3 earns 0.5 ...
    Dividing by the ideal DCG puts every query on the same 0-1 scale.
    Example: relevant chunk at rank 3 -> DCG = 1/log2(4) = 0.5, IDCG = 1 -> 0.5
    """
    if not relevant:
        return 0.0
    dcg = sum(1.0 / math.log2(rank + 1)
              for rank, chunk_id in enumerate(ranked[:k], start=1)
              if chunk_id in relevant)
    ideal_hits = min(len(relevant), k)  # a perfect top k can hold at most k relevant chunks
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg
