"""Tests for rft/metrics.py. Every expected value below is worked out by hand in the comment."""

from __future__ import annotations

import math
import random

import pytest

from rft.metrics import mrr_at_k, ndcg_at_k, recall_at_k

RANKED = ["a", "b", "c", "d", "e"]


# ── Recall@k ─────────────────────────────────────────────────────────────────

def test_recall_hit_inside_and_outside_k():
    assert recall_at_k(RANKED, {"c"}, 1) == 0.0  # c is 3rd
    assert recall_at_k(RANKED, {"c"}, 3) == 1.0
    assert recall_at_k(RANKED, {"c"}, 5) == 1.0


def test_recall_two_relevant():
    assert recall_at_k(RANKED, {"b", "d"}, 3) == 0.5  # b found, d is 4th
    assert recall_at_k(RANKED, {"b", "d"}, 5) == 1.0


def test_recall_not_retrieved_and_empty():
    assert recall_at_k(RANKED, {"z"}, 5) == 0.0
    assert recall_at_k([], {"a"}, 5) == 0.0
    assert recall_at_k(RANKED, set(), 5) == 0.0


def test_recall_k_larger_than_list():
    assert recall_at_k(["a", "b"], {"b"}, 10) == 1.0


# ── MRR@k ────────────────────────────────────────────────────────────────────

def test_mrr_positions():
    assert mrr_at_k(RANKED, {"a"}, 10) == 1.0
    assert mrr_at_k(RANKED, {"b"}, 10) == 0.5
    assert mrr_at_k(RANKED, {"c"}, 10) == pytest.approx(1 / 3)


def test_mrr_cutoff():
    assert mrr_at_k(RANKED, {"c"}, 2) == 0.0  # c is 3rd, outside the top 2


def test_mrr_uses_first_relevant():
    assert mrr_at_k(RANKED, {"b", "d"}, 10) == 0.5  # first relevant is b at rank 2


def test_mrr_not_retrieved():
    assert mrr_at_k(RANKED, {"z"}, 10) == 0.0
    assert mrr_at_k(RANKED, set(), 10) == 0.0


# ── nDCG@k ───────────────────────────────────────────────────────────────────

def test_ndcg_perfect_is_one():
    assert ndcg_at_k(RANKED, {"a"}, 10) == pytest.approx(1.0)
    assert ndcg_at_k(RANKED, {"a", "b"}, 10) == pytest.approx(1.0)


def test_ndcg_one_relevant_third():
    # DCG = 1/log2(3+1) = 0.5 ; IDCG = 1/log2(2) = 1
    assert ndcg_at_k(RANKED, {"c"}, 10) == pytest.approx(0.5)


def test_ndcg_two_relevant():
    # relevant b (rank 2) and d (rank 4)
    # DCG  = 1/log2(3) + 1/log2(5) = 0.630930 + 0.430677 = 1.061606
    # IDCG = 1/log2(2) + 1/log2(3) = 1 + 0.630930 = 1.630930
    expected = (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(RANKED, {"b", "d"}, 10) == pytest.approx(expected)  # ~0.650920


def test_ndcg_cutoff_changes_ideal():
    # k=2: only b counts. DCG = 1/log2(3); IDCG@2 = 1 + 1/log2(3)
    expected = (1 / math.log2(3)) / (1 + 1 / math.log2(3))  # ~0.386853
    assert ndcg_at_k(RANKED, {"b", "d"}, 2) == pytest.approx(expected)


def test_ndcg_more_relevant_than_k():
    # 3 relevant but k=2 and the top 2 are both relevant: a perfect top-2 -> 1.0
    assert ndcg_at_k(RANKED, {"a", "b", "c"}, 2) == pytest.approx(1.0)


def test_ndcg_not_retrieved_and_empty():
    assert ndcg_at_k(RANKED, {"z"}, 10) == 0.0
    assert ndcg_at_k(RANKED, set(), 10) == 0.0
    assert ndcg_at_k([], {"a"}, 10) == 0.0


# ── Properties that must hold for any ranking ───────────────────────────────

def test_random_rankings_stay_in_range_and_agree():
    rng = random.Random(0)
    pool = [str(i) for i in range(30)]
    for _ in range(500):
        ranked = rng.sample(pool, rng.randint(0, 20))
        relevant = set(rng.sample(pool, rng.randint(1, 3)))
        for k in (1, 5, 10):
            r, m, n = recall_at_k(ranked, relevant, k), mrr_at_k(ranked, relevant, k), \
                ndcg_at_k(ranked, relevant, k)
            assert 0.0 <= r <= 1.0 and 0.0 <= m <= 1.0 and 0.0 <= n <= 1.0 + 1e-9
            # If nothing relevant is in the top k, all three must be 0; otherwise all > 0.
            hit = any(c in relevant for c in ranked[:k])
            assert (r > 0) == hit and (m > 0) == hit and (n > 0) == hit
        # Recall can only grow as k grows.
        assert recall_at_k(ranked, relevant, 5) <= recall_at_k(ranked, relevant, 10)
