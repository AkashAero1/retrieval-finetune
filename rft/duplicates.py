"""Near-copies: chunks on OTHER pages whose text is almost the same as a given chunk.

The handbook keeps old versions of some pages (AI Functionality Terms v1 to v4, Agile
Planning Terms, ...), so the answer to a query can sit, word for word, on several pages.
Each query is labelled with ONE chunk, so a model that returns the copy would be scored
as wrong. rft.evaluate therefore treats a near-copy of the labelled chunk as the same
answer (it keeps only the first of them in the ranking) and reports the strict score too.

Near-copy = Jaccard similarity of the two chunks' sets of 5-word phrases >= 0.8,
i.e. at least 80% of the phrases they use are shared.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict

THRESHOLD = 0.8
SHINGLE = 5


def shingles(text: str, n: int = SHINGLE) -> set[str]:
    """All runs of n consecutive lowercase words, e.g. 'a b c d e', 'b c d e f', ..."""
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i : i + n]) for i in range(max(1, len(words) - n + 1))}


def near_copies(chunks: list[dict], ids: set[str], threshold: float = THRESHOLD) -> dict[str, list[str]]:
    """For each chunk_id in `ids`: the chunk_ids on other pages that are near-copies of it."""
    sh = {c["chunk_id"]: shingles(c["text"]) for c in chunks}
    doc = {c["chunk_id"]: c["doc_id"] for c in chunks}
    index = defaultdict(set)  # phrase -> chunks that contain it, so we only compare candidates
    for cid, s in sh.items():
        for g in s:
            index[g].add(cid)
    out = {}
    for cid in ids:
        shared = Counter(o for g in sh[cid] for o in index[g] if doc[o] != doc[cid])
        out[cid] = sorted(o for o, k in shared.items() if k / len(sh[cid] | sh[o]) >= threshold)
    return out


def collapse(ranked: list[str], answer: str, copies: list[str]) -> list[str]:
    """Replace the answer's near-copies by the answer itself, keeping only the first one.

    collapse([x, copy, y, answer], answer, [copy]) == [x, answer, y]
    """
    same = {answer, *copies}
    out, seen = [], False
    for cid in ranked:
        if cid in same:
            if seen:
                continue
            seen = True
            cid = answer
        out.append(cid)
    return out
