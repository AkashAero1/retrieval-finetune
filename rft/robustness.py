"""Is the gain real, or an artefact of how the test set was made?

Re-computes the full-pipeline gain (chosen setting vs baseline) on slices of the test set:
  * without test pages that share near-copied text with a TRAIN or VALIDATION page (leakage:
    old versions of the same policy can land in different splits)
  * natural questions and keyword queries separately
  * only the queries whose label was checked and judged "y"

    uv run python -m rft.robustness          # prints and writes results/robustness.md
"""

from __future__ import annotations

import argparse
import json

from rft.bootstrap import paired_cluster_bootstrap
from rft.config import CHUNKS_FILE, ROOT, SPLITS_FILE
from rft.duplicates import near_copies
from rft.report import load_runs, per_query
from rft.review import load_reviews


def leaky_docs() -> set[str]:
    """Test pages with at least one chunk that is a near-copy of a train/val chunk."""
    chunks = [json.loads(line) for line in CHUNKS_FILE.open(encoding="utf-8")]
    test = set(json.loads(SPLITS_FILE.read_text(encoding="utf-8"))["test"])
    doc = {c["chunk_id"]: c["doc_id"] for c in chunks}
    # very short chunks ("## How to Apply") repeat everywhere and carry no answer
    ids = {c["chunk_id"] for c in chunks if c["doc_id"] in test and len(c["text"]) >= 150}
    return {doc[cid] for cid, copies in near_copies(chunks, ids).items()
            if any(doc[o] not in test for o in copies)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--setting", default="bi-hard+ce")
    args = parser.parse_args()
    runs = load_runs("test")
    info = {r["query_id"]: r for r in runs["baseline"][0]["per_query"]}
    leaky = leaky_docs() & {r["doc_id"] for r in info.values()}  # test pages that have queries
    checked = {q for q, r in load_reviews().items() if r["verdict"] == "y"}
    slices = {
        "all test queries": set(info),
        f"without the {len(leaky)} pages that share text with train/val": {
            q for q, r in info.items() if r["doc_id"] not in leaky},
        "natural questions": {q for q, r in info.items() if r["kind"] == "question"},
        "keyword queries": {q for q, r in info.items() if r["kind"] == "keywords"},
        "label checked and correct": set(info) & checked,
    }
    clean = next(name for name in slices if name.startswith("without"))
    lines = [f"# Robustness: {args.setting} vs baseline", "",
             "The split keeps whole pages apart, but some pages repeat text from other pages (old",
             "versions, shared policy blocks). The strict result leaves out every test page that has",
             "a near-copy of any of its chunks (150+ characters) in train or validation.", ""]

    def row(stage: str, metric: str, name: str) -> str:
        base = per_query(runs["baseline"], stage, metric)
        cand = per_query(runs[args.setting], stage, metric)
        qs = sorted(slices[name])
        docs = [info[q]["doc_id"] for q in qs]
        a, b = [base[q] for q in qs], [cand[q] for q in qs]
        ci = paired_cluster_bootstrap(a, b, docs)
        return (f"| {name} | {len(qs)} | {len(set(docs))} | {metric} | {sum(a) / len(a):.3f} | "
                f"{sum(b) / len(b):.3f} | {ci.estimate:+.3f} [{ci.lo:+.3f}, {ci.hi:+.3f}] |")

    head = ["| Test slice | queries | pages | metric | baseline | fine-tuned | gain [95% CI] |",
            "|---|---|---|---|---|---|---|"]
    for stage, title in (("hybrid_rerank", "Full pipeline"), ("vector", "Vector search only")):
        lines += [f"## {title}", "", *head]
        for name in ("all test queries", clean):
            lines += [row(stage, m, name) for m in ("ndcg@10", "mrr@10", "recall@5")]
        if stage == "hybrid_rerank":
            lines += [row(stage, "ndcg@10", name) for name in slices
                      if name not in ("all test queries", clean)]
        lines.append("")
    base = per_query(runs["baseline"], "hybrid_rerank", "ndcg@10")
    cand = per_query(runs[args.setting], "hybrid_rerank", "ndcg@10")
    better = sum(cand[q] > base[q] + 1e-9 for q in info)
    worse = sum(cand[q] < base[q] - 1e-9 for q in info)
    lines += [f"Full pipeline nDCG@10 per query (all): {better} better, {worse} worse, {len(info) - better - worse} unchanged."]
    text = "\n".join(lines) + "\n"
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "robustness.md").write_text(text, encoding="utf-8")
    print(text)
    print("pages sharing text with train/val:", sorted(leaky))


if __name__ == "__main__":
    main()
