"""Write candidate queries for every chunk with an LLM (Gemini). Resumable.

For each chunk the LLM writes two queries the chunk answers:
  * "question": a natural question an employee would type into a company assistant
  * "keywords": a short search-style query (3-7 words)
Each becomes a labelled pair (query, relevant chunk). The LLM may also mark a chunk as
having nothing to ask about (a list of links, a table of names, code): those are skipped
as query sources but stay in the corpus as distractors.

Known bias of LLM-written queries: they copy the chunk's words, which makes keyword search
(BM25) look better than it is for real users. The prompt asks for paraphrases to reduce
this, and the hand check (rft.review) measures how good the labels really are.

    uv run python -m rft.querygen             # all chunks, appends to data/processed/queries.jsonl
    uv run python -m rft.querygen --limit 40  # a quick trial
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict

from pydantic import BaseModel

from rft.config import CHUNKS_FILE, QUERIES_FILE, SPLITS_FILE
from rft.llm import Gemini

BATCH = 20  # chunks per LLM call (fewer calls: the free tier counts requests per day)
DEFAULT_MODEL = "gemini-3.5-flash-lite"  # free tier of gemini-3.5-flash is only 20 requests/day
MIN_CHARS = 150  # shorter chunks (a single list line) rarely make a fair query source
PER_DOC = {"test": 8, "val": 6, "train": 8}  # query-source chunks per document
ORDER = ("test", "val", "train")  # test first: it matters most if the daily quota runs out

PROMPT = """You are building a test set for the search engine of a company's internal \
assistant. Employees ask it about policies, benefits, expenses, security and processes.

Below are {n} passages from the company handbook. For EACH passage write:
- "question": one natural question an employee might ask that this passage answers.
- "keywords": one short search query (3 to 7 words) for the same need.

Rules:
- The passage alone must contain the answer. Ask about its most specific, useful fact or rule.
- Make it specific enough that this passage, not just any page on the topic, is the best answer.
- Paraphrase like a real employee would. Do not copy phrases of more than 3 words from the passage.
- Never refer to "the passage", "this section", "the document" or "the handbook".
- Skip a passage (set "skip" to true, leave both empty) unless it states something concrete an
  employee would look up: a rule, number, limit, deadline, name, tool, step or condition.
  Skip mission statements and lists of generic goals or values, lists of links or names,
  tables of contents, code, and text too broken to read. When in doubt, skip.

{passages}"""


class Item(BaseModel):
    passage: int
    question: str
    keywords: str
    skip: bool


def format_passages(chunks: list[dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, start=1):
        head = f"Passage {i} (page: {c['title']}"
        head += f"; section: {c['section']})" if c.get("section") else ")"
        parts.append(f"{head}\n\"\"\"\n{c['text']}\n\"\"\"")
    return "\n\n".join(parts)


def select_sources(chunks: list[dict], seed: int = 0) -> list[dict]:
    """Which chunks get queries: up to PER_DOC[split] chunks of >= MIN_CHARS per document.

    Every chunk stays in the search corpus either way; this only limits LLM calls.
    The choice is seeded, so re-running picks the same chunks.
    """
    splits = json.loads(SPLITS_FILE.read_text(encoding="utf-8"))
    split_of = {d: s for s, ids in splits.items() for d in ids}
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for c in chunks:
        if len(c["text"]) >= MIN_CHARS:
            by_doc[c["doc_id"]].append(c)
    rng = random.Random(seed)
    picked: dict[str, list[dict]] = defaultdict(list)
    for doc_id in sorted(by_doc):
        split = split_of[doc_id]
        cands = by_doc[doc_id]
        picked[split] += rng.sample(cands, min(PER_DOC[split], len(cands)))
    return [dict(c, split=s) for s in ORDER for c in picked[s]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=0, help="only this many new chunks")
    parser.add_argument("--model", default=None, help=f"default: [gemini] querygen_model, "
                        f"else {DEFAULT_MODEL}")
    parser.add_argument("--batch", type=int, default=BATCH, help="chunks per LLM call")
    args = parser.parse_args()

    chunks = select_sources([json.loads(line) for line in CHUNKS_FILE.open(encoding="utf-8")])
    done = set()
    if QUERIES_FILE.exists():
        done = {json.loads(line)["chunk_id"] for line in QUERIES_FILE.open(encoding="utf-8")}
    skipped_file = QUERIES_FILE.with_name("querygen_skipped.jsonl")
    if skipped_file.exists():
        done |= {json.loads(line)["chunk_id"] for line in skipped_file.open(encoding="utf-8")}
    todo = [c for c in chunks if c["chunk_id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(chunks)} query-source chunks, {len(done)} already done, {len(todo)} to go")

    from rft.config import settings

    llm = Gemini(args.model or settings().get("gemini", {}).get("querygen_model", DEFAULT_MODEL))
    print(f"model: {llm.model}, {args.batch} chunks per call")
    n_queries = n_skipped = 0
    with QUERIES_FILE.open("a", encoding="utf-8") as out, skipped_file.open("a", encoding="utf-8") as skip:
        for start in range(0, len(todo), args.batch):
            batch = todo[start : start + args.batch]
            items = llm.json(PROMPT.format(n=len(batch), passages=format_passages(batch)),
                             list[Item], temperature=0.7)
            by_passage = {it.passage: it for it in items}
            for i, chunk in enumerate(batch, start=1):
                it = by_passage.get(i)
                if it is None or it.skip or not (it.question.strip() and it.keywords.strip()):
                    skip.write(json.dumps({"chunk_id": chunk["chunk_id"],
                                           "reason": "skip" if it else "missing"}) + "\n")
                    n_skipped += 1
                    continue
                for kind, text in (("question", it.question), ("keywords", it.keywords)):
                    out.write(json.dumps({
                        "query_id": f"{chunk['chunk_id']}::{kind[0]}",
                        "query": text.strip(),
                        "kind": kind,
                        "chunk_id": chunk["chunk_id"],
                        "doc_id": chunk["doc_id"],
                        "split": chunk["split"],
                        "model": llm.model,
                        "thinking": llm.thinking,
                    }) + "\n")
                    n_queries += 1
            out.flush()
            skip.flush()
            print(f"  {start + len(batch)}/{len(todo)} chunks -> {n_queries} queries, "
                  f"{n_skipped} skipped")


if __name__ == "__main__":
    main()
