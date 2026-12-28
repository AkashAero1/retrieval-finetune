"""Score one retrieval setup on a split, per query and per pipeline stage.

    uv run python -m rft.evaluate --name baseline                       # Agent Nexus today
    uv run python -m rft.evaluate --name bi-hard-s13 --bi runs/bi-hard-s13/model
    uv run python -m rft.evaluate --name ce-s13 --ce runs/ce-s13/model

The search space is the WHOLE corpus (all splits, 11k chunks), like Agent Nexus searching
every document a user uploaded. Only the queries come from the chosen split, so a test
query's answer is always on a page the models never trained on.

Writes runs/<name>/eval_<split>.json with, for every query, the rank of its relevant
chunk and each metric at each stage, so rft.report can pair systems query by query.

A near-copy of the labelled chunk on another page (an old version of the same policy)
counts as the same answer; see rft.duplicates. "metrics_strict" keeps the exact-label
score as well.
"""

from __future__ import annotations

import argparse
import json
import time

from rft.config import BASE_BI_ENCODER, BASE_CROSS_ENCODER, CHUNKS_FILE, QUERIES_FILE, RUNS
from rft.duplicates import collapse, near_copies
from rft.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from rft.pipeline import MODES, Retriever
from rft.review import load_reviews

METRICS = {
    "recall@5": (recall_at_k, 5),  # did the answer reach the LLM (Agent Nexus passes 5 chunks)
    "mrr@10": (mrr_at_k, 10),  # how high is the first right chunk
    "ndcg@10": (ndcg_at_k, 10),  # position-weighted quality of the top 10
    "recall@20": (recall_at_k, 20),  # stage ceiling: what the reranker can work with
}


def load_queries(split: str) -> list[dict]:
    """Queries of a split, minus the ones the hand check marked as wrong labels."""
    rejected = {qid for qid, r in load_reviews().items() if r["verdict"] == "n"}
    return [q for q in map(json.loads, QUERIES_FILE.open(encoding="utf-8"))
            if q["split"] == split and q["query_id"] not in rejected]


def score(rankings, queries, copies: dict[str, list[str]]) -> list[dict]:
    rows = []
    for q, r in zip(queries, rankings, strict=True):
        answer = q["chunk_id"]
        relevant = {answer}
        row = {"query_id": q["query_id"], "doc_id": q["doc_id"], "kind": q["kind"],
               "n_copies": len(copies[answer]), "rank": {}, "metrics": {}, "metrics_strict": {}}
        for mode in MODES:
            strict = r.get(mode)
            ranked = collapse(strict, answer, copies[answer])
            row["rank"][mode] = ranked.index(answer) + 1 if answer in ranked else None
            row["metrics"][mode] = {name: fn(ranked, relevant, k) for name, (fn, k) in METRICS.items()}
            row["metrics_strict"][mode] = {name: fn(strict, relevant, k)
                                           for name, (fn, k) in METRICS.items()}
        rows.append(row)
    return rows


def means(rows: list[dict], key: str = "metrics") -> dict:
    return {mode: {m: sum(r[key][mode][m] for r in rows) / len(rows) for m in METRICS}
            for mode in MODES}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True)
    parser.add_argument("--bi", default=BASE_BI_ENCODER)
    parser.add_argument("--ce", default=BASE_CROSS_ENCODER, help='model path, or "none"')
    parser.add_argument("--split", nargs="+", default=["test"], choices=["val", "test"])
    args = parser.parse_args()

    chunks = [json.loads(line) for line in CHUNKS_FILE.open(encoding="utf-8")]
    started = time.perf_counter()
    retriever = Retriever(chunks, args.bi, None if args.ce == "none" else args.ce)
    print(f"{args.name}: corpus indexed in {time.perf_counter() - started:.1f} s")
    for split in args.split:
        evaluate_split(args, split, chunks, retriever)


def evaluate_split(args: argparse.Namespace, split: str, chunks: list[dict],
                   retriever: Retriever) -> None:
    queries = load_queries(split)
    started = time.perf_counter()
    rankings = retriever.search([q["query"] for q in queries])
    copies = near_copies(chunks, {q["chunk_id"] for q in queries})
    rows = score(rankings, queries, copies)
    result = {
        "name": args.name,
        "split": split,
        "bi_encoder": args.bi,
        "cross_encoder": args.ce,
        "n_queries": len(rows),
        "n_documents": len({r["doc_id"] for r in rows}),
        "n_chunks_searched": len(chunks),
        "seconds": round(time.perf_counter() - started, 1),
        "n_queries_with_copies": sum(r["n_copies"] > 0 for r in rows),
        "means": means(rows),
        "means_strict": means(rows, "metrics_strict"),
        "per_query": rows,
    }
    out = RUNS / args.name / f"eval_{split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")

    print(f"{args.name}: {len(rows)} {split} queries from {result['n_documents']} documents, "
          f"{len(chunks)} chunks searched, {result['seconds']} s")
    print(f"{'stage':15s}" + "".join(f"{m:>11s}" for m in METRICS))
    for mode in MODES:
        print(f"{mode:15s}" + "".join(f"{result['means'][mode][m]:11.3f}" for m in METRICS))
    print(f"({result['n_queries_with_copies']} queries have a near-copy of their answer on "
          f"another page. Exact-label score, full pipeline: " + ", ".join(
              f"{m} {result['means_strict']['hybrid_rerank'][m]:.3f}" for m in METRICS) + ")")


if __name__ == "__main__":
    main()
