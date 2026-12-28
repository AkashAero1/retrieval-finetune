"""Fine-tune the reranker (cross-encoder/ms-marco-MiniLM-L-6-v2).

A cross-encoder reads the query and the chunk TOGETHER ("[CLS] query [SEP] chunk [SEP]"),
so attention can match words across the two, and outputs one relevance score. That is
more accurate than comparing two separate vectors, but too slow to run over 11k chunks,
which is why Agent Nexus only reranks the hybrid top 20.

Training data: for each train query, (query, positive) with label 1 and up to 4
(query, hard negative) pairs with label 0. The negatives come from the HYBRID top 20 over
train chunks, i.e. the same kind of candidates the reranker sees inside Agent Nexus.
Loss: binary cross-entropy on the logit, with pos_weight = number of negatives so the
rare positives aren't drowned out.

The best epoch is chosen on the validation split (reranking the hybrid top 20, nDCG@10).

    uv run python -m rft.train_crossencoder --name ce-s13 --seed 13
"""

from __future__ import annotations

import argparse
import json
import shutil
import time

import torch
from datasets import Dataset
from sentence_transformers.cross_encoder import (
    CrossEncoder,
    CrossEncoderTrainer,
    CrossEncoderTrainingArguments,
)
from sentence_transformers.cross_encoder.evaluation import CrossEncoderRerankingEvaluator
from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss

from rft.config import BASE_BI_ENCODER, BASE_CROSS_ENCODER, CHUNKS_FILE, QUERIES_FILE, RUNS, SPLITS_FILE
from rft.mine import NEGATIVES_FILE
from rft.pipeline import Retriever, device


def load_pairs(n_neg: int) -> list[dict]:
    text = {c["chunk_id"]: c["text"] for c in map(json.loads, CHUNKS_FILE.open(encoding="utf-8"))}
    negs = {r["query_id"]: r["hybrid"] for r in map(json.loads, NEGATIVES_FILE.open(encoding="utf-8"))}
    rows = []
    for q in map(json.loads, QUERIES_FILE.open(encoding="utf-8")):
        if q["split"] != "train":
            continue
        rows.append({"query": q["query"], "passage": text[q["chunk_id"]], "label": 1.0})
        for cid in (negs.get(q["query_id"]) or [])[:n_neg]:
            rows.append({"query": q["query"], "passage": text[cid], "label": 0.0})
    return rows


def val_evaluator(bi_encoder: str) -> CrossEncoderRerankingEvaluator:
    """Rerank the hybrid top 20 of each val query, as Agent Nexus would (val chunks only)."""
    splits = json.loads(SPLITS_FILE.read_text(encoding="utf-8"))
    val_docs = set(splits["val"])
    chunks = [c for c in map(json.loads, CHUNKS_FILE.open(encoding="utf-8")) if c["doc_id"] in val_docs]
    text = {c["chunk_id"]: c["text"] for c in chunks}
    queries = [q for q in map(json.loads, QUERIES_FILE.open(encoding="utf-8")) if q["split"] == "val"]
    retriever = Retriever(chunks, bi_encoder, cross_encoder=None)
    samples = [{"query": q["query"], "positive": [text[q["chunk_id"]]],
                "documents": [text[cid] for cid in r.hybrid]}
               for q, r in zip(queries, retriever.search([q["query"] for q in queries]), strict=True)]
    # always_rerank_positives=False: if the positive isn't in the top 20, the reranker can't
    # rescue it, exactly like in the app.
    return CrossEncoderRerankingEvaluator(samples, at_k=10, always_rerank_positives=False,
                                          name="val", batch_size=64, write_csv=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--negatives", type=int, default=4, help="hard negatives per query")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--bi", default=BASE_BI_ENCODER, help="bi-encoder that builds val candidates")
    parser.add_argument("--limit", type=int, default=None, help="train rows (quick test only)")
    args = parser.parse_args()

    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)
    model = CrossEncoder(BASE_CROSS_ENCODER, device=device())
    train = Dataset.from_list(load_pairs(args.negatives)[: args.limit])
    evaluator = val_evaluator(args.bi)
    # run it once first: this is the base model's score, and it sets evaluator.primary_metric
    before = evaluator(model)[evaluator.primary_metric]
    targs = CrossEncoderTrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model=f"eval_{evaluator.primary_metric}",
        logging_steps=50,
        seed=args.seed,
        data_seed=args.seed,
        report_to="none",
    )
    started = time.perf_counter()
    loss = BinaryCrossEntropyLoss(model, pos_weight=torch.tensor(float(args.negatives)))
    trainer = CrossEncoderTrainer(model=model, args=targs, train_dataset=train, loss=loss,
                                  evaluator=evaluator)
    trainer.train()
    seconds = time.perf_counter() - started
    after = evaluator(model)[evaluator.primary_metric]
    model.save(str(out / "model"))
    shutil.rmtree(out / "checkpoints", ignore_errors=True)

    log = {
        "args": vars(args),
        "train_pairs": len(train),
        "val_ndcg@10_before": before,
        "val_ndcg@10_after": after,
        "train_seconds": round(seconds, 1),
        "device": device(),
        "history": [h for h in trainer.state.log_history],
    }
    (out / "train_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(f"{args.name}: {len(train)} pairs, {seconds:.0f} s; val rerank nDCG@10 "
          f"{before:.4f} -> {after:.4f}")


if __name__ == "__main__":
    main()
