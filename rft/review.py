"""Hand-check a random sample of (query, chunk) labels. You are the judge.

LLM-written labels can be wrong: the query may be vague, answered better by another
page, or not answered by the chunk at all. Test labels decide the headline numbers, so
check a random sample of TEST pairs by hand:

    uv run python -m rft.review              # 150 random test pairs; resume any time
    uv run python -m rft.review --summary    # how good are the labels?

For each pair answer:
    y = the chunk answers the query
    p = partly (the chunk is about it but misses part of the answer)
    n = the chunk does not answer it, or the query is too vague to have one answer
    s = skip,  q = quit (progress is saved)

Pairs you mark "n" are dropped from the test set by rft.evaluate, and the README reports
the share of y / p / n, so readers know how noisy the labels are.

If the 150 verdicts came from a model reviewer (rows with "reviewer": "llm"), a person
re-judges a few of them blind, without seeing the earlier verdict:

    uv run python -m rft.review --spot-check     # 30 pairs: every p/n verdict + random y's

A human verdict wins over the model's, and --summary reports how often the two agree.
"""

from __future__ import annotations

import argparse
import json
import random
import textwrap
from collections import Counter

from rft.config import CHUNKS_FILE, PROCESSED, QUERIES_FILE

REVIEW_FILE = PROCESSED / "review.jsonl"
HUMAN_FILE = PROCESSED / "review_human.jsonl"  # blind spot-check of model verdicts


def _read(path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {r["query_id"]: r for r in map(json.loads, path.open(encoding="utf-8"))}


def load_reviews() -> dict[str, dict]:
    """Final verdict per query_id: a human spot-check verdict overrides the first review."""
    reviews = _read(REVIEW_FILE)
    for qid, r in _read(HUMAN_FILE).items():
        if r["verdict"] in {"y", "p", "n"}:
            reviews[qid] = r
    return reviews


def summary() -> None:
    reviews = load_reviews()
    counts = Counter(r["verdict"] for r in reviews.values())
    judged = sum(counts[v] for v in "ypn")
    if not judged:
        print("No reviews yet.")
        return
    print(f"{judged} pairs judged: " + ", ".join(
        f"{v} = {counts[v]} ({counts[v] / judged:.0%})" for v in "ypn"))
    by_kind = Counter((r["kind"], r["verdict"]) for r in reviews.values())
    for kind in ("question", "keywords"):
        n = sum(by_kind[(kind, v)] for v in "ypn")
        if n:
            print(f"  {kind:9s}: {by_kind[(kind, 'y')] / n:.0%} yes of {n}")

    first, human = _read(REVIEW_FILE), _read(HUMAN_FILE)
    pairs = [(first[q]["verdict"], h["verdict"]) for q, h in human.items()
             if q in first and h["verdict"] in {"y", "p", "n"}]
    if pairs:
        print(f"Blind spot-check of {len(pairs)} model verdicts by a person:")
        for group, keep in (("model said y", {"y"}), ("model said p or n", {"p", "n"})):
            sub = [(a, b) for a, b in pairs if a in keep]
            if sub:
                same = sum(a == b for a, b in sub)
                print(f"  {group:18s}: person agreed on {same} of {len(sub)}")
        same = sum(a == b for a, b in pairs)
        print(f"  overall           : {same} of {len(pairs)} ({same / len(pairs):.0%})")


def spot_check(n: int, seed: int) -> None:
    """Re-judge model verdicts blind: every p/n one plus random y's, in shuffled order."""
    chunks = {c["chunk_id"]: c for c in map(json.loads, CHUNKS_FILE.open(encoding="utf-8"))}
    queries = {q["query_id"]: q for q in map(json.loads, QUERIES_FILE.open(encoding="utf-8"))}
    first = [r for r in _read(REVIEW_FILE).values() if r.get("reviewer") == "llm"]
    if not first:
        print("No model verdicts to check.")
        return
    rng = random.Random(seed)
    flagged = [r for r in first if r["verdict"] != "y"]
    rest = [r for r in first if r["verdict"] == "y"]
    pick = flagged + rng.sample(rest, max(0, min(len(rest), n - len(flagged))))
    rng.shuffle(pick)
    done = _read(HUMAN_FILE)
    todo = [r for r in pick if r["query_id"] not in done]
    print(f"{len(pick) - len(todo)} of {len(pick)} done. The earlier verdict is hidden.\n")
    _ask([queries[r["query_id"]] for r in todo], chunks, HUMAN_FILE,
         start=len(pick) - len(todo) + 1, total=len(pick), extra={"reviewer": "human"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=150)
    parser.add_argument("--split", default="test")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--spot-check", type=int, nargs="?", const=30, default=0, metavar="N",
                        help="blindly re-judge N model verdicts (default 30)")
    args = parser.parse_args()
    if args.summary:
        summary()
        return
    if args.spot_check:
        spot_check(args.spot_check, args.seed)
        summary()
        return

    chunks = {c["chunk_id"]: c for c in map(json.loads, CHUNKS_FILE.open(encoding="utf-8"))}
    queries = [q for q in map(json.loads, QUERIES_FILE.open(encoding="utf-8"))
               if q["split"] == args.split]

    # The random sample is only fair once every query of the split exists.
    from rft.querygen import select_sources

    sources = {c["chunk_id"] for c in select_sources(list(chunks.values())) if c["split"] == args.split}
    skipped_file = QUERIES_FILE.with_name("querygen_skipped.jsonl")
    done = {q["chunk_id"] for q in queries}
    if skipped_file.exists():
        done |= {json.loads(line)["chunk_id"] for line in skipped_file.open(encoding="utf-8")}
    if not sources <= done:
        print(f"The {args.split} queries are still being written ({len(sources & done)} of "
              f"{len(sources)} chunks done). Try again in a few minutes.")
        return
    sample = random.Random(args.seed).sample(queries, min(args.n, len(queries)))
    reviews = load_reviews()
    todo = [q for q in sample if q["query_id"] not in reviews]
    print(f"{len(sample) - len(todo)} of {len(sample)} done.\n")

    _ask(todo, chunks, REVIEW_FILE, start=len(sample) - len(todo) + 1, total=len(sample))
    summary()


def _ask(todo: list[dict], chunks: dict, path, start: int, total: int,
         extra: dict | None = None) -> None:
    """Show each (chunk, query) pair and append the verdict to `path`."""
    with path.open("a", encoding="utf-8") as out:
        for i, q in enumerate(todo, start=start):
            c = chunks[q["chunk_id"]]
            print("=" * 80)
            print(f"[{i}/{total}]  page: {c['title']}   ({q['kind']})")
            print("-" * 80)
            print(textwrap.indent(c["text"], "  "))
            print("-" * 80)
            print(f"QUERY:  {q['query']}")
            while (v := input("Does the chunk answer it?  y / p / n / s(kip) / q(uit): ")
                   .strip().lower()) not in {"y", "p", "n", "s", "q"}:
                pass
            if v == "q":
                break
            out.write(json.dumps({"query_id": q["query_id"], "kind": q["kind"],
                                  "verdict": v, **(extra or {})}) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
