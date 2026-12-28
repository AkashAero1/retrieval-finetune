from __future__ import annotations

import numpy as np

from rft.bootstrap import cluster_bootstrap, paired_cluster_bootstrap


def test_constant_values_give_a_point_interval():
    ci = cluster_bootstrap([0.5] * 20, [f"d{i % 4}" for i in range(20)], n_boot=500)
    assert ci.estimate == ci.lo == ci.hi == 0.5


def test_interval_contains_estimate():
    rng = np.random.default_rng(1)
    values = rng.random(200)
    clusters = [f"d{i % 25}" for i in range(200)]
    ci = cluster_bootstrap(values, clusters, n_boot=2000)
    assert ci.lo < ci.estimate < ci.hi


def test_identical_systems_have_zero_gain():
    values = np.random.default_rng(2).random(100)
    ci = paired_cluster_bootstrap(values, values, [f"d{i % 10}" for i in range(100)], n_boot=500)
    assert ci.estimate == ci.lo == ci.hi == 0.0


def test_clear_gain_is_detected():
    rng = np.random.default_rng(3)
    base = rng.random(300) * 0.5
    better = base + 0.2
    ci = paired_cluster_bootstrap(base, better, [f"d{i % 30}" for i in range(300)], n_boot=2000)
    assert ci.lo > 0.19 and ci.share_at_or_below_zero == 0.0


def test_correlated_clusters_widen_the_interval():
    # 20 documents x 10 queries; every query in a document has the same score.
    rng = np.random.default_rng(4)
    doc_scores = rng.random(20)
    values = np.repeat(doc_scores, 10)
    by_doc = cluster_bootstrap(values, [f"d{i // 10}" for i in range(200)], n_boot=4000)
    by_query = cluster_bootstrap(values, [f"q{i}" for i in range(200)], n_boot=4000)
    # Treating the 200 queries as independent understates the uncertainty (~sqrt(10) times).
    assert (by_doc.hi - by_doc.lo) > 2.5 * (by_query.hi - by_query.lo)
