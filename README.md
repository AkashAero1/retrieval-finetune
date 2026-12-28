# Fine-tuning the retrieval models behind Agent Nexus

Agent Nexus (my agentic RAG platform) finds context for the LLM with a hybrid retriever:
BM25 + vector search over `all-MiniLM-L6-v2` embeddings, Reciprocal Rank Fusion, then a
`ms-marco-MiniLM-L-6-v2` cross-encoder reranks the top 20 and the best 5 go to the LLM.
Both models are general-purpose. This project fine-tunes them on company-policy documents
with **PyTorch + Hugging Face** (sentence-transformers, transformers, PEFT/LoRA), and tests
carefully whether that helps: fixed seeds, 3 runs per setting, document-level splits, and
bootstrap confidence intervals. The best model then goes back into Agent Nexus behind a
config flag, with an end-to-end check of answer quality.

## Results

### Baseline: Agent Nexus as it is today

571 test queries from 61 held-out pages, each searching all 11,354 chunks (`runs/baseline/eval_test.json`).
Brackets: 95% confidence intervals from a cluster bootstrap over pages (10,000 resamples),
because queries from the same page are not independent.

| Stage | Recall@5 | MRR@10 | nDCG@10 | Recall@20 |
|---|---|---|---|---|
| Vector only (MiniLM) | 0.723 [0.657, 0.780] | 0.576 [0.516, 0.633] | 0.627 [0.567, 0.682] | 0.855 |
| BM25 only | 0.809 [0.749, 0.858] | 0.684 [0.624, 0.736] | 0.727 [0.670, 0.775] | 0.898 |
| Hybrid (RRF) | 0.821 [0.759, 0.870] | 0.674 [0.614, 0.727] | 0.724 [0.665, 0.773] | 0.912 |
| **Full pipeline (+ reranker)** | **0.879** [0.819, 0.923] | **0.787** [0.728, 0.836] | **0.814** [0.756, 0.860] | 0.912 |

What this says before any training:
- The answer already reaches the LLM (top 5) for 88% of queries.
- The reranker can only reorder the hybrid top 20, which holds the answer 91.2% of the
  time, so a better reranker alone can add at most about 3 points of Recall@5. MRR and
  nDCG have more room: the answer is often in the top 5 but not first.
- Vector search is the weakest stage, below plain BM25 (nDCG@10 0.627 vs 0.727). Part of
  BM25's lead is a known bias of LLM-written queries, which reuse the passage's words.
- With only 61 test pages the intervals are about ±6 points wide. Comparisons between
  systems therefore use a paired bootstrap on the same queries, which cancels the
  page-to-page variation both systems share.

### Fine-tuned models

The setting was chosen on the **validation** split: both models fine-tuned (`bi-hard+ce`).
Gains are against the baseline on the same test queries, averaged over 3 training seeds.

| | Baseline | Fine-tuned | Gain [95% CI] |
|---|---|---|---|
| **Full pipeline, strict test set** (48 pages, 429 queries) | | | |
| nDCG@10 | 0.823 | **0.848** | **+0.026** [+0.009, +0.042] |
| MRR@10 | 0.799 | 0.828 | +0.028 [+0.008, +0.046] |
| Recall@5 | 0.879 | 0.900 | +0.021 [+0.003, +0.041] |
| **Full pipeline, all test queries** (61 pages, 571 queries) | | | |
| nDCG@10 | 0.814 | 0.852 | +0.038 [+0.020, +0.057] |
| Recall@5 | 0.879 | 0.908 | +0.029 [+0.011, +0.048] |
| **Vector search only, strict test set** | | | |
| nDCG@10 | 0.628 | **0.783** | **+0.155** [+0.122, +0.190] |

**Why two test sets.** The split keeps whole pages apart, but after training I found that 13
test pages repeat some text from a train or validation page (old versions, shared policy
blocks). That is leakage, and it likely inflated the gain. The strict set drops those pages
entirely; it is the number to quote. (`rft/robustness.py`, `results/robustness.md`)

Each setting, full pipeline, all test queries (mean ± sd over 3 seeds):

| Setting | nDCG@10 | Gain [95% CI] | Vector-only nDCG@10 |
|---|---|---|---|
| Baseline | 0.814 | | 0.627 |
| Bi-encoder, in-batch negatives | 0.825 ± 0.002 | +0.010 [+0.003, +0.020] | 0.746 |
| Bi-encoder, + hard negative | 0.826 ± 0.001 | +0.011 [+0.002, +0.023] | 0.779 |
| Bi-encoder, LoRA (2.9% of the weights trained) | 0.826 ± 0.001 | +0.012 [+0.002, +0.024] | 0.781 |
| Bi-encoder, hand-written loop | 0.827 ± 0.001 | +0.012 [+0.003, +0.024] | 0.778 |
| Reranker only | 0.839 ± 0.001 | +0.025 [+0.011, +0.040] | 0.627 |
| **Bi-encoder + reranker** | **0.852** ± 0.002 | **+0.038** [+0.020, +0.057] | 0.779 |
| Fine-tuned bi-encoder, no reranker | 0.782 ± 0.004 | -0.032 [-0.049, -0.016] | 0.779 |

What this says:
- **Fine-tuning helps, and most of the bi-encoder's gain is hidden downstream.** Vector search
  improves by 0.15, but BM25 and the reranker were already fixing most of its mistakes, so
  the full pipeline gains only about 0.01 from it.
- **The reranker was the bottleneck.** Fine-tuning it helps more than twice as much as
  fine-tuning the bi-encoder, and the two gains add up.
- **Hard negatives help vector search** (0.746 to 0.779) but not the full pipeline.
- **LoRA matches full fine-tuning** while training 2.9% of the weights.
- **The hand-written loop matches the library Trainer** with the same settings.
- **The reranker is still worth keeping:** without it, even the fine-tuned bi-encoder is worse
  than the original pipeline.
- It is not better on every query: 83 of 571 improve, 39 get worse, 449 do not change.

Training time on an RTX 3050 laptop GPU (4 GB): about 2 minutes per bi-encoder run
(2.5 with LoRA) and 3 minutes per reranker run.

### End to end: answers from Agent Nexus

60 held-out questions through Agent Nexus's real ingestion and search (69 test pages indexed),
flag off vs on. `gemini-3.5-flash-lite` wrote and graded the answers (`results/e2e.md`).

| | Original models | Fine-tuned | Difference [95% CI] |
|---|---|---|---|
| Right chunk in the top 5 | 95.0% | 96.7% | +1.7 pts [0.0, +5.4] |
| Answer correctness (0 to 1) | 0.942 | 0.933 | -0.008 [-0.057, +0.041] |
| Hallucinated answers | 1.7% | 0.0% | -1.7 pts [-5.4, 0.0] |
| Refusals | 5.0% | 5.0% | 0.0 pts [-4.9, +4.8] |

**No measurable change in answer quality.** The original models already put the right chunk in
the top 5 for 57 of 60 questions, so there was almost nothing left to fix, and 60 questions
cannot detect a small effect. Only 4 questions were graded differently: one was answered
that had been refused, one was refused although its answer was in the context, one got a
lower grade, and one "hallucination" of the original system looks like a grading error (its
answer was correct). The retrieval gain is real; its effect on answers is unproven.

## Problem

The LLM can only answer from the 5 chunks the retriever hands it. If the right chunk isn't
among them, the answer is wrong or a refusal, however good the LLM is. Off-the-shelf
embedding models are trained on web data (MS MARCO, Reddit, Stack Exchange...). Company
documents have their own vocabulary (PTO, entities, PEOs, expense tools), so in-domain
training should help. The question is: by how much, at which stage of the pipeline, and
is the gain bigger than the noise?

## Data

| | |
|---|---|
| Corpus | 455 pages of the public [GitLab handbook](https://handbook.gitlab.com) (CC BY-SA 4.0), commit `3648f36`: people policies, benefits, leave, finance and expenses, IT and security policy, legal, culture. The same kinds of document as Agent Nexus's sample library, which is only 4 short files. |
| Chunks | 11,354, made by **Agent Nexus's own chunking** (1000 characters, 150 overlap). `tests/test_chunking_matches_agent_nexus.py` checks every page gives exactly the chunks Agent Nexus stores. |
| Split | **by document**, stratified by topic: 317 train / 69 validation / 69 test pages (8,135 / 1,803 / 1,416 chunks). No page appears in two splits. |
| Queries | **3,766**, written by `gemini-3.5-flash-lite` (one model and prompt for all of them): a natural question and a short keyword query per chunk, for up to 8 chunks per page (6 on validation pages). The prompt skips chunks with nothing concrete to ask (mission statements, link lists): 1,063 skipped. **578 test** queries from 61 pages, 384 validation, 2,804 train. |
| Label check | 150 random test pairs judged by a **second, stronger LLM** (not the query writer), with a written reason for every verdict other than "yes" (`data/processed/review.jsonl`): **92% yes, 3% partly, 5% wrong**. The 7 wrong pairs are removed from the test set: 4 benefit questions that name no country while several countries' pages differ, 2 English questions on the French copy of a page that also exists in English, 1 that misreads its passage. A person re-judges 30 of these verdicts blind (`rft.review --spot-check`): *pending.* |
| Near-copies | Some pages exist in several versions (AI Functionality Terms v1 to v4, Agile Planning Terms). 30 of 578 test queries (5.2%) have an answer whose text is ≥ 80% the same on another page. Scoring treats such a copy as the same answer (`rft/duplicates.py`) and also reports the exact-label score. Hard-negative mining never uses a copy of the answer as a negative. |

Every query searches **all** 11,354 chunks, as Agent Nexus searches every document a user
uploaded. Test queries always point to pages no model trained on.

## Method

1. **Baseline:** an exact offline copy of Agent Nexus's `search()` (`rft/pipeline.py`),
   scored at every stage: vector, BM25, hybrid (RRF), hybrid + rerank.
2. **Bi-encoder fine-tuning** (`rft/train_biencoder.py`): MultipleNegativesRankingLoss
   (contrastive, in-batch negatives, scale 20), batches with no duplicate chunks, lr 2e-5,
   up to 3 epochs, best epoch on validation nDCG@10. Variants:
   - in-batch negatives only
   - + 1 **hard negative** per query (`rft/mine.py`), mined from train pages only, with
     false-negative filters (no neighbouring chunks, no near-copies of the answer, nothing
     scored above 95% of the positive)
   - **LoRA** (PEFT, r = 16, on attention and feed-forward layers, lr 3e-4), merged into the
     weights afterwards
3. **Cross-encoder fine-tuning** (`rft/train_crossencoder.py`): binary cross-entropy on
   (query, positive) and 4 hard negatives from the hybrid top 20, which is the candidate set
   the reranker sees in the app.
4. **Hand-written PyTorch loop** (`rft/train_loop.py`): the same bi-encoder training without
   the library Trainer; the tests check its pooling and loss against sentence-transformers.
5. **Evaluation:** Recall@5 (did the answer reach the LLM), MRR@10, nDCG@10, plus Recall@20
   (the reranker's ceiling). 3 seeds per setting (13, 42, 1234); 95% **paired cluster
   bootstrap** CIs that resample whole test documents (10,000 resamples).
6. **End to end** (`rft/e2e.py`, `e2e/nexus_search.py`): held-out test questions go through
   Agent Nexus's real ingestion and `search()` with `RETRIEVAL_FINETUNED` off and on. The same
   grounded answer prompt and the same judges as EvalForge (rubric correctness,
   hallucination, refusal) score the answers.

## Using the model in Agent Nexus

Agent Nexus has a flag that is **off by default**, so behaviour is unchanged unless you turn it on:

```
RETRIEVAL_FINETUNED=true
FINETUNED_EMBEDDING_MODEL=D:/PROJECTS/retrieval-finetune/runs/bi-hard-s13/model
FINETUNED_RERANKER_MODEL=D:/PROJECTS/retrieval-finetune/runs/ce-s13/model
```

After switching the embedding model, re-embed stored chunks: `python -m scripts.reindex`.

## Limits

- Queries are LLM-written, not real user questions, and the same LLM and prompt wrote the
  train and test queries. Part of the gain may be the models learning that question style;
  real users could see a smaller gain.
- The page-level split let some repeated text cross between splits. The strict results drop
  those test pages; a better split would group pages that share text before splitting.
- 10% of train queries have no hard negative left after filtering and are skipped in the
  hard-negative runs, so those runs train on 2,525 queries instead of 2,804.
- One labelled chunk per query. Near-copies on other pages are handled (see Data), but an
  answer can also sit in the 150-character overlap of the next chunk, or be phrased
  differently on another page; the retriever is then scored as wrong. This lowers every
  system's absolute numbers about equally.
- The labels were checked by a second LLM, not by a person; a blind human spot-check of
  30 of its verdicts measures how far to trust it.
- A bug in Agent Nexus's chunker, kept here on purpose (this project measures Agent Nexus
  as it is): its recursive splitter adds the 150-character overlap at every recursion
  level, so 108 of 11,354 chunks (1%) repeat the same text up to three times.
- The corpus is one company's handbook.

## How to run

```bash
uv sync                                         # Python 3.12, PyTorch (CUDA on Windows), HF stack
cp settings.example.toml settings.local.toml    # add your Gemini key (git-ignored)

uv run python -m rft.corpus fetch               # sparse clone of the handbook at a pinned commit
uv run python -m rft.corpus build               # cleaned pages -> data/processed/chunks.jsonl
uv run python -m rft.split                      # document-level train / val / test
uv run python -m rft.querygen                   # LLM-written queries (resumable)
uv run python -m rft.review                     # check 150 test pairs (y / p / n)
uv run python -m rft.review --spot-check        # re-judge 30 model verdicts blind
uv run python -m rft.mine                       # hard negatives (train / val pages only)
uv run python -m rft.experiments                # baseline + every setting x 3 seeds
uv run python -m rft.report                     # results/results.md
uv run python -m rft.robustness                 # results/robustness.md (strict test set)
uv run pytest -q                                # tests
```

Google Colab (free T4): `pip install -e .` (PyTorch is preinstalled), then the same commands.
A CPU works too; training is slower.

## Layout

```
rft/chunking.py           Agent Nexus's parser / cleaner / chunker (copied, checked identical)
rft/corpus.py             fetch + clean the handbook, build chunks
rft/split.py              document-level split
rft/querygen.py           LLM-written queries
rft/review.py             label check tool (+ blind spot-check)
rft/duplicates.py         near-copies of a chunk on other pages
rft/pipeline.py           offline copy of Agent Nexus's hybrid retrieval
rft/metrics.py            Recall@k, MRR@k, nDCG@k
rft/bootstrap.py          cluster + paired bootstrap CIs
rft/evaluate.py           score one setup, per query and per stage
rft/mine.py               hard negatives with false-negative filters
rft/train_biencoder.py    bi-encoder fine-tuning (full or LoRA)
rft/train_crossencoder.py reranker fine-tuning
rft/train_loop.py         the bi-encoder training as a plain PyTorch loop
rft/experiments.py        the whole grid, 3 seeds each
rft/report.py             results table, picks the model on validation
rft/robustness.py         leakage check and other slices of the test set
rft/e2e.py, e2e/          end-to-end answer quality through Agent Nexus
```

## Data licence

Handbook text © GitLab, licensed CC BY-SA 4.0. The derived chunks and queries in
`data/processed/` are shared under the same licence.
