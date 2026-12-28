# Results (test split)

571 test queries from 61 test documents; each query searches all 11354 chunks. Values: mean over seeds ± standard deviation across seeds. CI: paired cluster bootstrap over test documents, 10,000 resamples.

### Full pipeline (what Agent Nexus returns)

| Setting | seeds | recall@5 | mrr@10 | ndcg@10 | gain in nDCG@10 [95% CI] | P(no gain) |
|---|---|---|---|---|---|---|
| baseline | 1 | 0.879 | 0.787 | 0.814 | (nDCG@10 itself: 0.814 [0.756, 0.860]) |  |
| baseline-no-rerank | 1 | 0.821 | 0.674 | 0.724 | -0.090 [-0.117, -0.066] | 1.000 |
| bi-hard | 3 | 0.893 ± 0.001 | 0.796 ± 0.001 | 0.826 ± 0.001 | +0.011 [+0.002, +0.023] | 0.003 |
| bi-hard+ce | 3 | 0.908 ± 0.002 | 0.828 ± 0.003 | 0.852 ± 0.002 | +0.038 [+0.020, +0.057] | 0.000 |
| bi-hard-no-rerank | 3 | 0.863 ± 0.003 | 0.746 ± 0.006 | 0.782 ± 0.004 | -0.032 [-0.049, -0.016] | 1.000 |
| bi-inbatch | 3 | 0.888 ± 0.002 | 0.796 ± 0.002 | 0.825 ± 0.002 | +0.010 [+0.003, +0.020] | 0.001 |
| bi-lora | 3 | 0.893 ± 0.000 | 0.797 ± 0.001 | 0.826 ± 0.001 | +0.012 [+0.002, +0.024] | 0.004 |
| ce | 3 | 0.893 ± 0.001 | 0.817 ± 0.001 | 0.839 ± 0.001 | +0.025 [+0.011, +0.040] | 0.000 |
| loop-hard | 3 | 0.892 ± 0.001 | 0.797 ± 0.000 | 0.827 ± 0.001 | +0.012 [+0.003, +0.024] | 0.002 |

### Vector search only (bi-encoder)

| Setting | seeds | recall@5 | mrr@10 | ndcg@10 | gain in nDCG@10 [95% CI] | P(no gain) |
|---|---|---|---|---|---|---|
| baseline | 1 | 0.723 | 0.576 | 0.627 | (nDCG@10 itself: 0.627 [0.567, 0.682]) |  |
| bi-hard | 3 | 0.855 ± 0.004 | 0.740 ± 0.006 | 0.779 ± 0.005 | +0.151 [+0.123, +0.181] | 0.000 |
| bi-inbatch | 3 | 0.831 ± 0.006 | 0.700 ± 0.005 | 0.746 ± 0.004 | +0.118 [+0.092, +0.145] | 0.000 |
| bi-lora | 3 | 0.862 ± 0.007 | 0.744 ± 0.002 | 0.781 ± 0.002 | +0.154 [+0.125, +0.184] | 0.000 |
| loop-hard | 3 | 0.856 ± 0.003 | 0.738 ± 0.002 | 0.778 ± 0.002 | +0.150 [+0.122, +0.180] | 0.000 |

### Baseline, every pipeline stage

| Stage | recall@5 | mrr@10 | ndcg@10 | recall@20 |
|---|---|---|---|---|
| vector | 0.723 | 0.576 | 0.627 | 0.855 |
| bm25 | 0.809 | 0.684 | 0.727 | 0.898 |
| hybrid | 0.821 | 0.674 | 0.724 | 0.912 |
| hybrid_rerank | 0.879 | 0.787 | 0.814 | 0.912 |

### Choosing the model for Agent Nexus (validation split)

Full-pipeline nDCG@10 on validation queries, mean over seeds. The best setting here is
the one deployed; test numbers played no part in the choice.

| Setting | val nDCG@10 |
|---|---|
| bi-hard+ce **(chosen)** | 0.862 |
| ce | 0.853 |
| bi-inbatch | 0.847 |
| bi-lora | 0.845 |
| bi-hard | 0.843 |
| loop-hard | 0.843 |
| baseline | 0.836 |
| bi-hard-no-rerank | 0.801 |
| baseline-no-rerank | 0.748 |

Deployed run: `bi-hard+ce-s13` (its best seed on validation).
