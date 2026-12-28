"""Fine-tune the bi-encoder (all-MiniLM-L6-v2) with sentence-transformers' Trainer.

Loss: MultipleNegativesRankingLoss (contrastive). Each training row is
(query, positive chunk[, hard negative chunk]); every other chunk in the batch is an
extra negative for free ("in-batch negatives").

Settings compared in the experiments (3 seeds each):
    --negatives none   in-batch negatives only
    --negatives hard   + one mined hard negative per query (rft.mine)
    --lora             train small LoRA adapters (PEFT) instead of all 22M weights

The best epoch is chosen on the VALIDATION split (vector-search nDCG@10 over val chunks);
the test split is never looked at during training.

    uv run python -m rft.train_biencoder --name bi-hard-s13 --seed 13 --negatives hard
    uv run python -m rft.train_biencoder --name bi-lora-s13 --seed 13 --negatives hard --lora
"""

from __future__ import annotations

import argparse
import json
import shutil
import time

import numpy as np
import torch
from datasets import Dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
try:  # sentence-transformers >= 6
    from sentence_transformers.sentence_transformer.evaluation import InformationRetrievalEvaluator
    from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss
except ImportError:
    from sentence_transformers.evaluation import InformationRetrievalEvaluator
    from sentence_transformers.losses import MultipleNegativesRankingLoss

try:
    from sentence_transformers.base.sampler import BatchSamplers
except ImportError:  # sentence-transformers < 6
    from sentence_transformers.training_args import BatchSamplers

from rft.config import BASE_BI_ENCODER, CHUNKS_FILE, QUERIES_FILE, RUNS, SPLITS_FILE
from rft.mine import NEGATIVES_FILE
from rft.pipeline import device

LORA_TARGETS = ["query", "key", "value", "dense"]  # attention projections + feed-forward layers


def load_rows(split: str, negatives: str) -> list[dict]:
    text = {c["chunk_id"]: c["text"] for c in map(json.loads, CHUNKS_FILE.open(encoding="utf-8"))}
    negs = {r["query_id"]: r["dense"] for r in map(json.loads, NEGATIVES_FILE.open(encoding="utf-8"))}
    rows = []
    for q in map(json.loads, QUERIES_FILE.open(encoding="utf-8")):
        if q["split"] != split:
            continue
        row = {"anchor": q["query"], "positive": text[q["chunk_id"]]}
        if negatives == "hard":
            hard = negs.get(q["query_id"]) or []
            if not hard:
                continue  # every row needs the same columns; 10% of queries have none
            row["negative"] = text[hard[0]]
        rows.append(row)
    return rows


def val_evaluator() -> InformationRetrievalEvaluator:
    splits = json.loads(SPLITS_FILE.read_text(encoding="utf-8"))
    val_docs = set(splits["val"])
    corpus = {c["chunk_id"]: c["text"] for c in map(json.loads, CHUNKS_FILE.open(encoding="utf-8"))
              if c["doc_id"] in val_docs}
    queries, relevant = {}, {}
    for q in map(json.loads, QUERIES_FILE.open(encoding="utf-8")):
        if q["split"] == "val":
            queries[q["query_id"]] = q["query"]
            relevant[q["query_id"]] = {q["chunk_id"]}
    return InformationRetrievalEvaluator(queries, corpus, relevant, name="val", batch_size=64,
                                         accuracy_at_k=[5], precision_recall_at_k=[5],
                                         map_at_k=[10], write_csv=False)


def merge_lora(adapter_dir: str, out_dir: str) -> None:
    """Fold the LoRA update into the base weights (W + B @ A) and save a plain model.

    Agent Nexus then loads it like any sentence-transformers model, with no PEFT needed.
    """
    from peft import PeftModel

    base = SentenceTransformer(BASE_BI_ENCODER, device="cpu")
    texts = ["How many days of parental leave do I get?", "Laptops must use full-disk encryption."]
    before = base.encode(texts)
    # merge_and_unload adds B @ A into the base weights and removes the LoRA layers
    PeftModel.from_pretrained(base[0].auto_model, adapter_dir).merge_and_unload()
    base.save(out_dir)

    # The merged model must behave like base + adapter, and must not be the untrained base.
    merged = SentenceTransformer(out_dir, device="cpu").encode(texts)
    adapted = SentenceTransformer(adapter_dir, device="cpu").encode(texts)
    assert np.allclose(merged, adapted, atol=1e-4), "merged model differs from base + adapter"
    assert not np.allclose(merged, before, atol=1e-4), "merging changed nothing"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--negatives", choices=["none", "hard"], default="hard")
    parser.add_argument("--lora", action="store_true")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=None, help="default 2e-5, or 3e-4 with --lora")
    parser.add_argument("--scale", type=float, default=20.0)
    parser.add_argument("--limit", type=int, default=None, help="train rows (quick test only)")
    args = parser.parse_args()
    lr = args.lr or (3e-4 if args.lora else 2e-5)

    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer(BASE_BI_ENCODER, device=device())
    if args.lora:
        from peft import LoraConfig, TaskType

        model.add_adapter(LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, r=args.lora_r,
                                     lora_alpha=2 * args.lora_r, lora_dropout=0.1,
                                     target_modules=LORA_TARGETS))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    train = Dataset.from_list(load_rows("train", args.negatives)[: args.limit])
    evaluator = val_evaluator()
    # run it once first: this is the base model's score, and it sets evaluator.primary_metric
    before = evaluator(model)[evaluator.primary_metric]
    targs = SentenceTransformerTrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=lr,
        warmup_ratio=0.1,
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),
        batch_sampler=BatchSamplers.NO_DUPLICATES,  # a chunk twice in a batch = a false negative
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model=f"eval_{evaluator.primary_metric}",
        logging_steps=20,
        seed=args.seed,
        data_seed=args.seed,
        report_to="none",
    )
    started = time.perf_counter()
    trainer = SentenceTransformerTrainer(
        model=model, args=targs, train_dataset=train, evaluator=evaluator,
        loss=MultipleNegativesRankingLoss(model, scale=args.scale),
    )
    trainer.train()
    seconds = time.perf_counter() - started
    after = evaluator(model)[evaluator.primary_metric]

    final = out / "model"
    if args.lora:
        model.save(str(out / "adapter"))
        merge_lora(str(out / "adapter"), str(final))
    else:
        model.save(str(final))
    shutil.rmtree(out / "checkpoints", ignore_errors=True)

    log = {
        "args": vars(args) | {"lr": lr},
        "train_rows": len(train),
        "trainable_params": trainable,
        "total_params": total,
        "val_ndcg@10_before": before,
        "val_ndcg@10_after": after,
        "train_seconds": round(seconds, 1),
        "device": device(),
        "history": [h for h in trainer.state.log_history if "loss" in h or "eval_loss" in h
                    or any(k.startswith("eval_val") for k in h)],
    }
    (out / "train_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(f"{args.name}: {len(train)} rows, {trainable:,}/{total:,} trainable params, "
          f"{seconds:.0f} s; val nDCG@10 {before:.4f} -> {after:.4f}")


if __name__ == "__main__":
    main()
