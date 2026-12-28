"""Split DOCUMENTS (not queries) into train / validation / test.

Why by document: queries written from the same document share its wording, topic and
neighbouring chunks. If one chunk of a page is in train and the next one in test, the
model has effectively seen the test answer's context, and test scores would be too
optimistic (leakage). Splitting whole documents means every test query is about pages
the model never trained on, which is the real situation for a newly uploaded document.

The split is stratified by topic (the handbook folder: people-group, finance, security...),
so each split covers every topic in roughly the same proportion.

    uv run python -m rft.split            # writes data/processed/splits.json
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict

from rft.config import CHUNKS_FILE, SPLITS_FILE

FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}


def load_chunks() -> list[dict]:
    return [json.loads(line) for line in CHUNKS_FILE.open(encoding="utf-8")]


def split_documents(docs_by_topic: dict[str, list[str]], seed: int) -> dict[str, list[str]]:
    rng = random.Random(seed)
    out: dict[str, list[str]] = {name: [] for name in FRACTIONS}
    for topic in sorted(docs_by_topic):
        docs = sorted(docs_by_topic[topic])
        rng.shuffle(docs)
        n_val = round(len(docs) * FRACTIONS["val"])
        n_test = round(len(docs) * FRACTIONS["test"])
        out["test"] += docs[:n_test]
        out["val"] += docs[n_test : n_test + n_val]
        out["train"] += docs[n_test + n_val :]
    return {name: sorted(ids) for name, ids in out.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    chunks = load_chunks()
    topic_of = {c["doc_id"]: c["topic"] for c in chunks}
    by_topic: dict[str, list[str]] = defaultdict(list)
    for doc_id, topic in topic_of.items():
        by_topic[topic].append(doc_id)

    splits = split_documents(by_topic, args.seed)
    assert not (set(splits["train"]) & set(splits["test"]))
    assert not (set(splits["val"]) & set(splits["test"]))
    SPLITS_FILE.write_text(json.dumps(splits, indent=1), encoding="utf-8")

    n_chunks = defaultdict(int)
    split_of = {d: s for s, ids in splits.items() for d in ids}
    for c in chunks:
        n_chunks[split_of[c["doc_id"]]] += 1
    for name, ids in splits.items():
        print(f"{name:5s}: {len(ids):4d} documents, {n_chunks[name]:5d} chunks")


if __name__ == "__main__":
    main()
