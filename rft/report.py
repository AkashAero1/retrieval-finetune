"""Results table: every setting vs the baseline, with seed spread and bootstrap CIs.

For a setting trained with 3 seeds (runs named <setting>-s13, -s42, -s1234):
  * value     = mean over seeds of the test-set average
  * +- sd     = standard deviation of that average across seeds (training randomness)
  * gain CI   = 95% paired cluster-bootstrap interval of (setting - baseline), using each
                query's metric averaged over the seeds, resampling whole documents
                (test-set randomness)
  * P(no gain)= share of bootstrap resamples where the gain is <= 0

    uv run python -m rft.report          # prints and writes results/results.md
"""

from __future__ import annotations

import json
import re
from collections import defaultdict

import numpy as np

from rft.bootstrap import cluster_bootstrap, paired_cluster_bootstrap
from rft.config import ROOT, RUNS

METRICS = ("recall@5", "mrr@10", "ndcg@10")
STAGES = {"hybrid_rerank": "Full pipeline (what Agent Nexus returns)",
          "vector": "Vector search only (bi-encoder)"}
SEED_SUFFIX = re.compile(r"-s\d+$")


def load_runs(split: str = "test") -> dict[str, list[dict]]:
    settings: dict[str, list[dict]] = defaultdict(list)
    for path in sorted(RUNS.glob(f"*/eval_{split}.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        settings[SEED_SUFFIX.sub("", run["name"])].append(run)
    return settings


def per_query(runs: list[dict], stage: str, metric: str) -> dict[str, float]:
    """Each query's metric averaged over the seeds of a setting."""
    acc: dict[str, list[float]] = defaultdict(list)
    for run in runs:
        for row in run["per_query"]:
            acc[row["query_id"]].append(row["metrics"][stage][metric])
    return {qid: float(np.mean(v)) for qid, v in acc.items()}


def table(settings: dict[str, list[dict]], stage: str) -> list[str]:
    base_runs = settings["baseline"]
    doc_of = {r["query_id"]: r["doc_id"] for r in base_runs[0]["per_query"]}
    lines = [
        f"### {STAGES[stage]}",
        "",
        "| Setting | seeds | " + " | ".join(METRICS) + " | gain in nDCG@10 [95% CI] | P(no gain) |",
        "|---|---|" + "---|" * len(METRICS) + "---|---|",
    ]
    base_q = {m: per_query(base_runs, stage, m) for m in METRICS}
    names = sorted(k for k in settings if k != "baseline")
    if stage == "vector":  # settings that change only the reranker would repeat a row
        names = [n for n in names if n.startswith(("bi-", "loop-")) and "+" not in n
                 and not n.endswith("no-rerank")]
    for name in ["baseline", *names]:
        runs = settings[name]
        cells = []
        for m in METRICS:
            seed_means = [r["means"][stage][m] for r in runs]
            sd = f" ± {np.std(seed_means, ddof=1):.3f}" if len(runs) > 1 else ""
            cells.append(f"{np.mean(seed_means):.3f}{sd}")
        if name == "baseline":
            qs = sorted(base_q["ndcg@10"])
            ci = cluster_bootstrap([base_q["ndcg@10"][q] for q in qs], [doc_of[q] for q in qs])
            gain, p = f"(nDCG@10 itself: {ci.fmt()})", ""
        else:
            cand = per_query(runs, stage, "ndcg@10")
            qs = sorted(set(cand) & set(base_q["ndcg@10"]))
            ci = paired_cluster_bootstrap([base_q["ndcg@10"][q] for q in qs], [cand[q] for q in qs],
                                          [doc_of[q] for q in qs])
            gain = f"{ci.estimate:+.3f} [{ci.lo:+.3f}, {ci.hi:+.3f}]"
            p = f"{ci.share_at_or_below_zero:.3f}"
        lines.append(f"| {name} | {len(runs)} | " + " | ".join(cells) + f" | {gain} | {p} |")
    return lines


def selection(settings_val: dict[str, list[dict]]) -> list[str]:
    """Pick the setting for Agent Nexus on VALIDATION queries only, never on test."""
    score = {name: [r["means"]["hybrid_rerank"]["ndcg@10"] for r in runs]
             for name, runs in settings_val.items()}
    best = max(score, key=lambda k: np.mean(score[k]))
    run = max(settings_val[best], key=lambda r: r["means"]["hybrid_rerank"]["ndcg@10"])["name"]
    lines = ["### Choosing the model for Agent Nexus (validation split)", "",
             "Full-pipeline nDCG@10 on validation queries, mean over seeds. The best setting here is",
             "the one deployed; test numbers played no part in the choice.", "",
             "| Setting | val nDCG@10 |", "|---|---|"]
    for name in sorted(score, key=lambda k: -np.mean(score[k])):
        mark = " **(chosen)**" if name == best else ""
        lines.append(f"| {name}{mark} | {np.mean(score[name]):.3f} |")
    return [*lines, "", f"Deployed run: `{run}` (its best seed on validation)."]


def main() -> None:
    settings = load_runs()
    if "baseline" not in settings:
        raise SystemExit("No baseline yet: uv run python -m rft.evaluate --name baseline")
    base = settings["baseline"][0]
    out = [
        "# Results (test split)",
        "",
        f"{base['n_queries']} test queries from {base['n_documents']} test documents; "
        f"each query searches all {base['n_chunks_searched']} chunks. "
        "Values: mean over seeds ± standard deviation across seeds. "
        "CI: paired cluster bootstrap over test documents, 10,000 resamples.",
        "",
    ]
    for stage in STAGES:
        out += table(settings, stage) + [""]
    out += ["### Baseline, every pipeline stage", "",
            "| Stage | recall@5 | mrr@10 | ndcg@10 | recall@20 |", "|---|---|---|---|---|"]
    for stage, vals in base["means"].items():
        out.append(f"| {stage} | " + " | ".join(f"{vals[m]:.3f}" for m in
                                                 ("recall@5", "mrr@10", "ndcg@10", "recall@20")) + " |")
    val = load_runs("val")
    if val:
        out += ["", *selection(val)]
    text = "\n".join(out) + "\n"
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "results.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
