"""The bi-encoder fine-tune written as a plain PyTorch loop.

rft.train_biencoder trains the same model with sentence-transformers' Trainer (the
library way, used for the main experiments). This file does the same job by hand, with
no Trainer, so every step is visible:

    text --tokenizer--> token ids --BERT encoder--> one vector per token
         --mean pooling--> one vector per text --L2 normalise--> unit vector
    loss: for each query, its positive must score higher than every other chunk in the
          batch (contrastive, MultipleNegativesRankingLoss)

Check against sentence-transformers:   uv run pytest tests/test_train_loop.py -q
Train with:              uv run python -m rft.train_loop --seed 13 --name loop-hard-s13
Then compare with the library run of the same setting in rft.report.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time

import torch
import torch.nn.functional as F  # noqa: F401  (you will need F.normalize and F.cross_entropy)
from sentence_transformers import SentenceTransformer
from torch import Tensor

from rft.config import BASE_BI_ENCODER, CHUNKS_FILE, QUERIES_FILE, RUNS, SPLITS_FILE
from rft.pipeline import device


# ── Part 1: from token vectors to one text vector ────────────────────────────

def mean_pool(last_hidden: Tensor, attention_mask: Tensor) -> Tensor:
    """Average the token vectors of each text, ignoring padding.

    last_hidden:    (batch, seq_len, dim) float, the encoder's output for every token
    attention_mask: (batch, seq_len) 1 for a real token, 0 for padding
    returns:        (batch, dim)

    Padding tokens must not count: a short text padded to 256 tokens would otherwise be
    averaged with 200 meaningless vectors.
    """
    mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)  # (batch, seq_len, 1): 1.0 or 0.0
    summed = (last_hidden * mask).sum(dim=1)  # padding vectors are zeroed, then add up the rest
    n_real = mask.sum(dim=1).clamp(min=1e-9)  # (batch, 1): number of real tokens per text
    return summed / n_real  # the average over real tokens only


def embed(model, tokenizer, texts: list[str], max_length: int = 256) -> Tensor:
    """Texts -> (batch, dim) unit vectors, WITH gradients (so the loss can train the model).

    Steps: tokenize -> encoder -> mean pooling -> L2 normalise.
    """
    device = next(model.parameters()).device
    # Text -> token ids. padding=True pads to the longest text in the batch; truncation cuts
    # at 256 tokens (the length all-MiniLM-L6-v2 was trained with, and what Agent Nexus uses).
    tokens = tokenizer(texts, padding=True, truncation=True, max_length=max_length,
                       return_tensors="pt")
    tokens = {name: t.to(device) for name, t in tokens.items()}  # input_ids, attention_mask, ...
    token_vectors = model(**tokens).last_hidden_state  # (batch, seq_len, 384), one per token
    text_vectors = mean_pool(token_vectors, tokens["attention_mask"])  # (batch, 384)
    return F.normalize(text_vectors, dim=-1)  # length 1, so a dot product = cosine similarity


# ── Part 2: the loss ─────────────────────────────────────────────────────────

def mnrl_loss(q: Tensor, p: Tensor, n: Tensor | None = None, scale: float = 20.0) -> Tensor:
    """MultipleNegativesRankingLoss (in-batch negatives + optional hard negatives).

    q: (B, d) query vectors, p: (B, d) their positive chunks, n: (B, d) one hard negative
    per query, or None. All are unit vectors, so q @ p.T is a matrix of cosine similarities.

    1. candidates = p, or torch.cat([p, n]) when n is given        -> (B, d) or (2B, d)
    2. scores = scale * q @ candidates.T                            -> (B, B) or (B, 2B)
       row i = how similar query i is to every candidate in the batch
    3. the right candidate for query i is column i (its own positive), so
       labels = torch.arange(B) and the loss is F.cross_entropy(scores, labels)

    scale = 1 / temperature (20 -> 0.05). Cosines live in [-1, 1]; without scaling the
    softmax over them is almost flat and the gradients are tiny.
    """
    candidates = p if n is None else torch.cat([p, n], dim=0)  # (B, d) or (2B, d)
    scores = scale * q @ candidates.T  # (B, B) or (B, 2B): query i vs every candidate
    labels = torch.arange(q.size(0), device=q.device)  # query i's answer is column i
    # Cross-entropy = -log softmax(row i)[i]: a B-way (or 2B-way) classification per query.
    return F.cross_entropy(scores, labels)


# ── Data (given) ─────────────────────────────────────────────────────────────

def load_train_examples(split: str = "train") -> list[dict]:
    """(query, positive text, hard-negative text or None) for every query of the split."""
    from rft.mine import NEGATIVES_FILE

    text = {c["chunk_id"]: c["text"] for c in map(json.loads, CHUNKS_FILE.open(encoding="utf-8"))}
    negs = {r["query_id"]: r["dense"] for r in map(json.loads, NEGATIVES_FILE.open(encoding="utf-8"))}
    out = []
    for q in map(json.loads, QUERIES_FILE.open(encoding="utf-8")):
        if q["split"] == split:
            hard = negs.get(q["query_id"]) or []
            out.append({"query": q["query"], "positive": text[q["chunk_id"]],
                        "positive_id": q["chunk_id"],
                        "negative": text[hard[0]] if hard else None})
    return out


def batches(examples: list[dict], batch_size: int, rng: random.Random) -> list[list[dict]]:
    """Shuffle, then fill batches so no chunk appears twice in a batch.

    Each chunk has 2 queries. If both land in one batch, each query's positive is the
    other query's "negative" too, and the loss would punish a correct answer.
    """
    pool = examples[:]
    rng.shuffle(pool)
    out: list[list[dict]] = []
    while pool:
        batch, seen, rest = [], set(), []
        for ex in pool:
            if len(batch) < batch_size and ex["positive_id"] not in seen:
                batch.append(ex)
                seen.add(ex["positive_id"])
            else:
                rest.append(ex)
        out.append(batch)
        pool = rest
    return out


@torch.no_grad()
def validate(st: SentenceTransformer) -> float:
    """Vector-search nDCG@10 on the validation split (val chunks only; quick)."""
    from rft.metrics import ndcg_at_k
    from rft.pipeline import Retriever

    splits = json.loads(SPLITS_FILE.read_text(encoding="utf-8"))
    val_docs = set(splits["val"])
    chunks = [c for c in map(json.loads, CHUNKS_FILE.open(encoding="utf-8")) if c["doc_id"] in val_docs]
    queries = [q for q in map(json.loads, QUERIES_FILE.open(encoding="utf-8")) if q["split"] == "val"]
    st.eval()
    ranked = Retriever(chunks, st, None).vector_search([q["query"] for q in queries])
    st.train()
    return sum(ndcg_at_k(r, {q["chunk_id"]}, 10) for r, q in zip(ranked, queries, strict=True)) / len(queries)


# ── Part 3: the training loop ────────────────────────────────────────────────

def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    st = SentenceTransformer(BASE_BI_ENCODER, device=device())
    model, tokenizer = st[0].auto_model, st.tokenizer  # the BERT encoder inside, and its tokenizer
    examples = load_train_examples()
    if args.hard_negatives:
        examples = [ex for ex in examples if ex["negative"]]  # every row needs a negative
    else:
        for ex in examples:
            ex["negative"] = None

    steps_per_epoch = math.ceil(len(examples) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(0.1 * total_steps)

    # 1. The optimizer. AdamW: per-weight momentum + adaptive step size, and weight decay
    #    applied separately from the gradient (the "W"). Small lr: the model is already trained.
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    # 2. The learning-rate schedule, as a multiplier on lr for each step:
    #    ramps 0 -> 1 over the warm-up steps, then falls linearly back to 0 at the last step.
    def lr_factor(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)

    # 3. Mixed precision on a GPU: most maths in 16-bit floats (about half the memory, faster),
    #    weights stay 32-bit. Tiny 16-bit gradients would round to 0, so the scaler multiplies
    #    the loss by a big number before backward() and divides the gradients back after.
    on_gpu = device() == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=on_gpu)

    out_dir = RUNS / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    log = {"args": vars(args), "val_ndcg@10": [float(validate(st))], "loss": []}
    print(f"before training: val nDCG@10 = {log['val_ndcg@10'][0]:.4f}")
    best = log["val_ndcg@10"][0]
    model.train()

    for epoch in range(args.epochs):
        started = time.perf_counter()
        for step, batch in enumerate(batches(examples, args.batch_size, rng)):
            # a. Forward pass: three batches of unit vectors. Autograd records every operation.
            with torch.autocast("cuda", dtype=torch.float16, enabled=on_gpu):
                q = embed(model, tokenizer, [ex["query"] for ex in batch])
                p = embed(model, tokenizer, [ex["positive"] for ex in batch])
                n = embed(model, tokenizer, [ex["negative"] for ex in batch]) \
                    if args.hard_negatives else None

            # b. One number saying how badly each query picked its own positive (in 32-bit).
            loss = mnrl_loss(q.float(), p.float(), None if n is None else n.float(),
                             scale=args.scale)

            # c. Backward pass: d(loss)/d(weight) for all 22M weights, via the chain rule.
            scaler.scale(loss).backward()
            # d. If the gradient vector is longer than 1.0, shrink it: no single huge update.
            scaler.unscale_(optimizer)  # back to the true gradient size before measuring it
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            # e. Update the weights, move the lr along the schedule, and reset the gradients
            #    (PyTorch ADDS new gradients to old ones unless you clear them).
            scaler.step(optimizer)  # optimizer.step(), skipped if a gradient overflowed
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()

            if step % 20 == 0:
                log["loss"].append(round(loss.item(), 4))
                print(f"  epoch {epoch + 1} step {step}: loss {loss.item():.4f}, "
                      f"lr {scheduler.get_last_lr()[0]:.2e}")

        score = validate(st)
        log["val_ndcg@10"].append(float(score))
        print(f"epoch {epoch + 1}: val nDCG@10 = {score:.4f} ({time.perf_counter() - started:.0f} s)")
        if score > best:  # keep the best epoch (model selection on VALIDATION, never test)
            best = score
            st.save(str(out_dir / "model"))

    if not (out_dir / "model").exists():
        st.save(str(out_dir / "model"))  # training never beat the base model: save it anyway
    (out_dir / "train_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(f"best val nDCG@10 = {best:.4f}; model in {out_dir / 'model'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--scale", type=float, default=20.0)
    parser.add_argument("--no-hard-negatives", dest="hard_negatives", action="store_false")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
