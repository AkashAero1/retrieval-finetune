"""Checks for rft/duplicates.py: near-copy detection and collapsing them in a ranking."""

from rft.duplicates import collapse, near_copies, shingles


def test_shingles_are_five_word_runs():
    assert shingles("A b, c d e f") == {"a b c d e", "b c d e f"}
    assert shingles("too short") == {"too short"}


def test_near_copies_only_on_other_pages():
    text = "customer shall evaluate all output before relying on or otherwise using output today"
    chunks = [
        {"chunk_id": "v2#001", "doc_id": "v2", "text": text},
        {"chunk_id": "v1#001", "doc_id": "v1", "text": text + " now"},  # near-copy, other page
        {"chunk_id": "v2#002", "doc_id": "v2", "text": text},  # same page: an overlap, not a copy
        {"chunk_id": "x#000", "doc_id": "x", "text": "completely different words about vacation days"},
    ]
    assert near_copies(chunks, {"v2#001"}) == {"v2#001": ["v1#001"]}


def test_collapse_keeps_first_copy_as_the_answer():
    assert collapse(["x", "copy", "y", "ans"], "ans", ["copy"]) == ["x", "ans", "y"]
    assert collapse(["x", "y"], "ans", ["copy"]) == ["x", "y"]
    assert collapse(["ans", "copy", "y"], "ans", ["copy"]) == ["ans", "y"]
