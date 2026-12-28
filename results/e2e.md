# End-to-end answer quality (Agent Nexus, flag off vs on)

60 held-out test questions; Agent Nexus indexed the 69 test pages. Answer and judge model: gemini-3.5-flash-lite. CI: paired cluster bootstrap over documents.

- base: embedder `sentence-transformers/all-MiniLM-L6-v2`, reranker `cross-encoder/ms-marco-MiniLM-L-6-v2`
- finetuned: embedder `D:\PROJECTS\retrieval-finetune\runs\bi-hard-s13\model`, reranker `D:\PROJECTS\retrieval-finetune\runs\ce-s13\model`

| Metric | base | finetuned | difference [95% CI] |
|---|---|---|---|
| context_hit | 0.950 [0.885, 1.000] | 0.967 [0.910, 1.000] | +0.017 [+0.000, +0.054] |
| answer_correctness | 0.942 [0.875, 0.992] | 0.933 [0.868, 0.984] | -0.008 [-0.057, +0.041] |
| hallucination_rate | 0.017 [0.000, 0.054] | 0.000 [0.000, 0.000] | -0.017 [-0.054, +0.000] |
| refusal_rate | 0.050 [0.000, 0.115] | 0.050 [0.000, 0.113] | +0.000 [-0.049, +0.048] |

2 of 60 questions got exactly the same 5 chunks in both configs (answers and judgements reused for those).
