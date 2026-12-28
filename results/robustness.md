# Robustness: bi-hard+ce vs baseline

The split keeps whole pages apart, but some pages repeat text from other pages (old
versions, shared policy blocks). The strict result leaves out every test page that has
a near-copy of any of its chunks (150+ characters) in train or validation.

## Full pipeline

| Test slice | queries | pages | metric | baseline | fine-tuned | gain [95% CI] |
|---|---|---|---|---|---|---|
| all test queries | 571 | 61 | ndcg@10 | 0.814 | 0.852 | +0.038 [+0.020, +0.057] |
| all test queries | 571 | 61 | mrr@10 | 0.787 | 0.828 | +0.041 [+0.020, +0.063] |
| all test queries | 571 | 61 | recall@5 | 0.879 | 0.908 | +0.029 [+0.011, +0.048] |
| without the 13 pages that share text with train/val | 429 | 48 | ndcg@10 | 0.823 | 0.848 | +0.026 [+0.009, +0.042] |
| without the 13 pages that share text with train/val | 429 | 48 | mrr@10 | 0.799 | 0.828 | +0.028 [+0.008, +0.046] |
| without the 13 pages that share text with train/val | 429 | 48 | recall@5 | 0.879 | 0.900 | +0.021 [+0.003, +0.041] |
| natural questions | 286 | 61 | ndcg@10 | 0.816 | 0.866 | +0.051 [+0.027, +0.077] |
| keyword queries | 285 | 61 | ndcg@10 | 0.813 | 0.838 | +0.025 [+0.006, +0.045] |
| label checked and correct | 138 | 49 | ndcg@10 | 0.853 | 0.897 | +0.044 [+0.016, +0.071] |

## Vector search only

| Test slice | queries | pages | metric | baseline | fine-tuned | gain [95% CI] |
|---|---|---|---|---|---|---|
| all test queries | 571 | 61 | ndcg@10 | 0.627 | 0.779 | +0.151 [+0.123, +0.181] |
| all test queries | 571 | 61 | mrr@10 | 0.576 | 0.740 | +0.164 [+0.133, +0.197] |
| all test queries | 571 | 61 | recall@5 | 0.723 | 0.855 | +0.131 [+0.096, +0.170] |
| without the 13 pages that share text with train/val | 429 | 48 | ndcg@10 | 0.628 | 0.783 | +0.155 [+0.122, +0.190] |
| without the 13 pages that share text with train/val | 429 | 48 | mrr@10 | 0.577 | 0.749 | +0.172 [+0.136, +0.211] |
| without the 13 pages that share text with train/val | 429 | 48 | recall@5 | 0.723 | 0.856 | +0.134 [+0.090, +0.179] |

Full pipeline nDCG@10 per query (all): 83 better, 39 worse, 449 unchanged.
