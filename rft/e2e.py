"""End-to-end check: does better retrieval give better ANSWERS in Agent Nexus?

Retrieval metrics say whether the right chunk reached the LLM. This checks what users see:
the answer. Only one thing changes between the two runs, the retrieval models
(Agent Nexus with RETRIEVAL_FINETUNED off vs on); the answer prompt, the LLM and the judge
are the same.

Scoring is EvalForge-style (D:/PROJECTS/evalforge/evalforge/metrics.py): the same grounded
answer prompt, the same rubric correctness judge, the same hallucination judge and the
same refusal detector. RAGAS is left out because it costs ~10 LLM calls per question.

Steps
    uv run python -m rft.e2e prepare --n 60           # pick test questions + reference answers
    <agent_nexus python> e2e/nexus_search.py --config base
    <agent_nexus python> e2e/nexus_search.py --config finetuned --embedding ... --reranker ...
    uv run python -m rft.e2e score                    # answer + judge both configs, report

Saving calls: when both configs hand the LLM exactly the same 5 chunks, the prompt is
identical, so the answer and the judgements are computed once and reused (any difference
would be LLM noise, not an effect of retrieval).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re

from pydantic import BaseModel

from rft.bootstrap import cluster_bootstrap, paired_cluster_bootstrap
from rft.config import CHUNKS_FILE, ROOT, RUNS
from rft.evaluate import load_queries
from rft.llm import Gemini

E2E = RUNS / "e2e"
QUESTIONS = E2E / "questions.jsonl"
CACHE = E2E / "llm_cache.jsonl"

# ── EvalForge's prompts and refusal detector (evalforge/prompts/v2.txt, metrics.py) ──

ANSWER_PROMPT = """You are an assistant that answers questions about the company using ONLY the context below.

Rules:
- Use only facts stated in the context. Do not use outside knowledge or guess.
- If the context does not contain the answer, reply exactly: "I don't know based on the available documents."
- Keep the answer short (1-3 sentences) and include the exact numbers, limits and conditions from the context.

Context:
{context}

Question: {question}

Answer:"""

HALLU_PROMPT = """You are checking an AI assistant's answer for hallucinations.

Retrieved context (the ONLY allowed source of facts):
<context>
{context}
</context>

Question: {question}
Answer: {answer}

List every factual claim in the answer. For each, decide if it is directly supported by the context.
Saying that the information is not available is not a claim.
Return JSON: {{"claims": [{{"claim": str, "supported": bool}}], "hallucinated": bool}}
where "hallucinated" is true if ANY claim is unsupported."""

CORRECT_PROMPT = """You are grading an AI assistant's answer against a reference answer.

Question: {question}
Reference answer: {reference}
Assistant answer: {answer}

Grade the assistant answer:
- 1   = contains every key fact of the reference (numbers, limits, conditions) and contradicts nothing
- 0.5 = partly correct: some key facts present, some missing, no contradictions
- 0   = wrong, contradicts the reference, or misses the main point
Extra wording or extra correct detail is NOT a reason to lower the grade.
Return JSON: {{"grade": 0 | 0.5 | 1, "reason": str}}"""

REFUSAL_RE = re.compile(
    r"\b(i (?:do not|don'?t) know"
    r"|(?:is|are|was|were) not (?:mentioned|stated|specified|provided|available|included|covered)"
    r"|(?:does|do|did) not (?:mention|state|specify|say|provide|contain|include|cover)"
    r"|doesn'?t (?:mention|state|specify|say|provide|contain|include|cover)"
    r"|(?:no|not any) (?:mention|information|details?|data)"
    r"|not (?:in|found in) the (?:context|documents?|provided)"
    r"|(?:cannot|can'?t|unable to) (?:find|answer|determine))\b",
    re.I,
)

REFERENCE_PROMPT = """For each question, write the correct answer using ONLY the passage given with it.
One or two sentences; keep exact numbers, limits and conditions.

{items}"""


class Reference(BaseModel):
    item: int
    answer: str


class Claim(BaseModel):
    claim: str
    supported: bool


class Hallucination(BaseModel):
    claims: list[Claim]
    hallucinated: bool


class Grade(BaseModel):
    grade: float
    reason: str


# ── Cache: the same prompt is never sent twice ───────────────────────────────

class Cache:
    def __init__(self, model: str) -> None:
        self.model = model  # answers of one model are never reused for another
        self.data = {}
        if CACHE.exists():
            for line in CACHE.open(encoding="utf-8"):
                row = json.loads(line)
                self.data[row["key"]] = row["value"]

    def get_or(self, kind: str, prompt: str, compute):
        key = self.model + ":" + kind + ":" + hashlib.sha256(prompt.encode()).hexdigest()
        if key not in self.data:
            self.data[key] = compute()
            with CACHE.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "value": self.data[key]}) + "\n")
        return self.data[key]


def prepare(n: int, seed: int, model: str | None) -> None:
    text = {c["chunk_id"]: c["text"] for c in map(json.loads, CHUNKS_FILE.open(encoding="utf-8"))}
    pool = [q for q in load_queries("test") if q["kind"] == "question"]
    picked = random.Random(seed).sample(pool, min(n, len(pool)))
    llm = Gemini(model)
    for start in range(0, len(picked), 10):
        batch = picked[start : start + 10]
        items = "\n\n".join(f"Item {i}\nQuestion: {q['query']}\nPassage:\n\"\"\"\n{text[q['chunk_id']]}\n\"\"\""
                            for i, q in enumerate(batch, 1))
        refs = {r.item: r.answer for r in llm.json(REFERENCE_PROMPT.format(items=items), list[Reference])}
        for i, q in enumerate(batch, 1):
            q["reference"] = refs.get(i, "")
    E2E.mkdir(parents=True, exist_ok=True)
    with QUESTIONS.open("w", encoding="utf-8") as f:
        for q in picked:
            f.write(json.dumps(q) + "\n")
    print(f"{len(picked)} questions with references -> {QUESTIONS} ({llm.calls} LLM calls)")


def score(model: str | None) -> None:
    questions = [json.loads(line) for line in QUESTIONS.open(encoding="utf-8")]
    configs = {name: json.loads((E2E / f"contexts_{name}.json").read_text(encoding="utf-8"))
               for name in ("base", "finetuned")}
    llm, cache = Gemini(model), Cache(model or "default")
    rows = {name: [] for name in configs}
    for i, q in enumerate(questions, 1):
        for name, cfg in configs.items():
            hits = cfg["contexts"][q["query_id"]]
            context = "\n\n".join(h["content"] for h in hits)
            answer = cache.get_or("answer", ANSWER_PROMPT.format(context=context, question=q["query"]),
                                  lambda p=ANSWER_PROMPT.format(context=context, question=q["query"]): llm.text(p))
            refused = bool(REFUSAL_RE.search(answer))
            cp = CORRECT_PROMPT.format(question=q["query"], reference=q["reference"], answer=answer)
            grade = cache.get_or("grade", cp, lambda p=cp: llm.json(p, Grade).grade)
            if refused:
                hallucinated = 0.0
            else:
                hp = HALLU_PROMPT.format(context=context, question=q["query"], answer=answer)
                hallucinated = cache.get_or("hallu", hp,
                                            lambda p=hp: float(llm.json(p, Hallucination).hallucinated))
            rows[name].append({
                "query_id": q["query_id"], "doc_id": q["doc_id"],
                "context_hit": float(q["chunk_id"] in [h["chunk_id"] for h in hits]),
                "answer_correctness": float(grade) if grade in (0, 0.5, 1) else 0.0,
                "hallucination_rate": float(hallucinated),
                "refusal_rate": float(refused),
                "answer": answer,
            })
        if i % 10 == 0:
            print(f"  {i}/{len(questions)} questions, {llm.calls} LLM calls so far")

    metrics = ["context_hit", "answer_correctness", "hallucination_rate", "refusal_rate"]
    docs = [r["doc_id"] for r in rows["base"]]
    lines = [
        "# End-to-end answer quality (Agent Nexus, flag off vs on)",
        "",
        f"{len(questions)} held-out test questions; Agent Nexus indexed the "
        f"{configs['base']['n_pages']} test pages. Answer and judge model: {llm.model}. "
        "CI: paired cluster bootstrap over documents.",
        "",
        f"- base: embedder `{configs['base']['embedder']}`, reranker `{configs['base']['reranker']}`",
        f"- finetuned: embedder `{configs['finetuned']['embedder']}`, reranker `{configs['finetuned']['reranker']}`",
        "",
        "| Metric | base | finetuned | difference [95% CI] |",
        "|---|---|---|---|",
    ]
    summary = {}
    for m in metrics:
        a = [r[m] for r in rows["base"]]
        b = [r[m] for r in rows["finetuned"]]
        d = paired_cluster_bootstrap(a, b, docs)
        ca, cb = cluster_bootstrap(a, docs), cluster_bootstrap(b, docs)
        summary[m] = {"base": ca.estimate, "finetuned": cb.estimate, "diff": d.estimate,
                      "diff_lo": d.lo, "diff_hi": d.hi}
        lines.append(f"| {m} | {ca.fmt()} | {cb.fmt()} | {d.estimate:+.3f} [{d.lo:+.3f}, {d.hi:+.3f}] |")
    same = sum(configs["base"]["contexts"][q["query_id"]] == configs["finetuned"]["contexts"][q["query_id"]]
               for q in questions)
    lines += ["", f"{same} of {len(questions)} questions got exactly the same 5 chunks in both configs "
                  "(answers and judgements reused for those)."]
    (E2E / "scores.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1),
                                     encoding="utf-8")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "e2e.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n{llm.calls} LLM calls this run")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["prepare", "score"])
    parser.add_argument("--n", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default="gemini-3.5-flash-lite",
                        help="writes references, answers and grades")
    args = parser.parse_args()
    prepare(args.n, args.seed, args.model) if args.step == "prepare" else score(args.model)


if __name__ == "__main__":
    main()
