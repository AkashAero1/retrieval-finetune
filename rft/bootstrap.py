"""Bootstrap confidence intervals for retrieval metrics.

The bootstrap answers "if I had drawn a different test set of the same kind, how much
could this number move?" without assuming any distribution:

  1. resample the test set with replacement, the same size as the original
  2. recompute the average metric on the resample
  3. repeat 10,000 times; the middle 95% of those averages is the 95% confidence interval

Two details matter here:

* Cluster bootstrap. Several test queries come from the same document, so they are not
  independent: if a document is hard, all its queries tend to fail together. Resampling
  single queries would pretend we have more independent evidence than we do and give
  intervals that are too narrow. So we resample whole DOCUMENTS (clusters) and keep all
  queries of each drawn document.

* Paired comparison. To compare fine-tuned vs baseline we bootstrap the per-query
  DIFFERENCE (fine-tuned - baseline) on the same resampled documents. Both systems answer
  the same queries, so most query-to-query noise cancels and the interval on the gain is
  much tighter than comparing two separate intervals.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_BOOT = 10_000


@dataclass
class Interval:
    estimate: float  # the value on the real test set
    lo: float  # 2.5th percentile of the bootstrap distribution
    hi: float  # 97.5th percentile
    share_at_or_below_zero: float | None = None  # paired only: resamples with no gain

    def fmt(self, digits: int = 3) -> str:
        return f"{self.estimate:.{digits}f} [{self.lo:.{digits}f}, {self.hi:.{digits}f}]"


def _cluster_weights(clusters: list[str], n_boot: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-query cluster index, and how many times each cluster is drawn in each resample."""
    names, idx = np.unique(np.asarray(clusters), return_inverse=True)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(names), size=(n_boot, len(names)))  # draw clusters w/ replacement
    counts = np.zeros((n_boot, len(names)))
    np.add.at(counts, (np.arange(n_boot)[:, None], draws), 1)  # times each cluster was drawn
    return idx, counts


def cluster_bootstrap(values, clusters: list[str], n_boot: int = N_BOOT, seed: int = 0,
                      alpha: float = 0.05) -> Interval:
    """CI for the mean of per-query values, resampling whole clusters (documents)."""
    values = np.asarray(values, dtype=float)
    idx, counts = _cluster_weights(clusters, n_boot, seed)
    sums = np.bincount(idx, weights=values)  # total metric per cluster
    sizes = np.bincount(idx).astype(float)  # queries per cluster
    means = (counts @ sums) / (counts @ sizes)  # mean over all queries in each resample
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return Interval(float(values.mean()), float(lo), float(hi))


def paired_cluster_bootstrap(baseline, candidate, clusters: list[str], n_boot: int = N_BOOT,
                             seed: int = 0, alpha: float = 0.05) -> Interval:
    """CI for mean(candidate - baseline) on the same queries, resampling whole clusters."""
    diff = np.asarray(candidate, dtype=float) - np.asarray(baseline, dtype=float)
    idx, counts = _cluster_weights(clusters, n_boot, seed)
    sums = np.bincount(idx, weights=diff)
    sizes = np.bincount(idx).astype(float)
    means = (counts @ sums) / (counts @ sizes)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return Interval(float(diff.mean()), float(lo), float(hi), float((means <= 0).mean()))
