"""Mine hard negatives for training: wrong chunks that LOOK right to the current model.

With in-batch negatives only, the other chunks in a batch are random pages (a travel
policy vs a security policy), which the model already tells apart easily, so they teach
little. A hard negative is a chunk the base model ranks high for the query but which is
not the answer (e.g. the UK parental-leave rules for a question about the US ones).
Learning to push those down is what improves the ranking at the top.

The danger is false negatives: a "negative" that actually answers the query too (the
handbook repeats itself, and neighbouring chunks share 150 characters of overlap).
Training the model to push a correct answer away hurts it. Three filters:

  1. never use a chunk next to the positive in the same document (index +-1)
  2. never use a near-copy of the positive from another page, e.g. the same clause in an
     older version of the same terms (rft.duplicates)
  3. "TopK-PercPos" (NV-Retriever, Moreira et al. 2024): drop any candidate whose score is
     above 95% of the positive's score; something that close is likely relevant too

Mining uses only TRAIN chunks, so no validation or test text is ever seen in training.

Two lists per query:
  dense   from the base bi-encoder's top 50         -> used to train the bi-encoder
  hybrid  from Agent Nexus's hybrid top 20 (vector + BM25, RRF), i.e. exactly what the
          reranker receives in the app              -> used to train the cross-encoder

    uv run python -m rft.mine                 # writes data/processed/negatives.jsonl
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from rft.config import BASE_BI_ENCODER, CHUNKS_FILE, PROCESSED, QUERIES_FILE, SPLITS_FILE
from rft.duplicates import near_copies
from rft.pipeline import Retriever

NEGATIVES_FILE = PROCESSED / "negatives.jsonl"
DENSE_POOL = 50
KEEP = 5
PERC_POS = 0.95


def chunk_index(chunk_id: str) -> int:
    return int(chunk_id.rsplit("#", 1)[1])


def filter_candidates(cands: list[str], positive: str, sims: dict[str, float],
                      doc_of: dict[str, str], copies: frozenset[str] = frozenset()) -> list[str]:
    pos_doc, pos_idx = doc_of[positive], chunk_index(positive)
    limit = PERC_POS * sims[positive]
    out = []
    for cid in cands:
        if cid == positive:
            continue
        if doc_of[cid] == pos_doc and abs(chunk_index(cid) - pos_idx) <= 1:
            continue  # overlapping neighbour
        if cid in copies:
            continue  # the same text on another page: also an answer
        if sims[cid] >= limit:
            continue  # suspiciously close to the positive: maybe also an answer
        out.append(cid)
        if len(out) == KEEP:
            break
    return out


def mine_split(split: str, chunks: list[dict], queries: list[dict], bi: str) -> list[dict]:
    splits = json.loads(SPLITS_FILE.read_text(encoding="utf-8"))
    docs = set(splits[split])
    pool = [c for c in chunks if c["doc_id"] in docs]
    qs = [q for q in queries if q["split"] == split]
    doc_of = {c["chunk_id"]: c["doc_id"] for c in pool}

    retriever = Retriever(pool, bi, cross_encoder=None, candidates=DENSE_POOL)
    q_emb = retriever.bi.encode([q["query"] for q in qs], batch_size=64, normalize_embeddings=True,
                                convert_to_numpy=True, show_progress_bar=True)
    sims_all = q_emb @ retriever.matrix.T
    pos_index = {cid: i for i, cid in enumerate(retriever.ids)}
    dense = [[retriever.ids[i] for i in np.argsort(-row, kind="stable")[:DENSE_POOL]]
             for row in sims_all]
    retriever.candidates = 20
    hybrid = [r.hybrid for r in retriever.search([q["query"] for q in qs])]

    copies = near_copies(pool, {q["chunk_id"] for q in qs})
    rows = []
    for q, row, d, h in zip(qs, sims_all, dense, hybrid, strict=True):
        same = frozenset(copies[q["chunk_id"]])
        sims = {cid: float(row[pos_index[cid]]) for cid in set(d) | set(h) | {q["chunk_id"]}}
        rows.append({
            "query_id": q["query_id"],
            "split": split,
            "dense": filter_candidates(d, q["chunk_id"], sims, doc_of, same),
            "hybrid": filter_candidates(h, q["chunk_id"], sims, doc_of, same),
            "positive_rank_dense": d.index(q["chunk_id"]) + 1 if q["chunk_id"] in d else None,
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bi", default=BASE_BI_ENCODER)
    args = parser.parse_args()
    chunks = [json.loads(line) for line in CHUNKS_FILE.open(encoding="utf-8")]
    queries = [json.loads(line) for line in QUERIES_FILE.open(encoding="utf-8")]
    rows = mine_split("train", chunks, queries, args.bi) + mine_split("val", chunks, queries, args.bi)
    with NEGATIVES_FILE.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    for split in ("train", "val"):
        rs = [r for r in rows if r["split"] == split]
        print(f"{split}: {len(rs)} queries, "
              f"avg {np.mean([len(r['dense']) for r in rs]):.1f} dense / "
              f"{np.mean([len(r['hybrid']) for r in rs]):.1f} hybrid negatives kept")


if __name__ == "__main__":
    main()
