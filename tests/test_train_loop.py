"""Checks rft/train_loop.py against sentence-transformers itself."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
try:  # sentence-transformers >= 6
    from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss
except ImportError:
    from sentence_transformers.losses import MultipleNegativesRankingLoss

from rft.config import BASE_BI_ENCODER
from rft.train_loop import embed, mean_pool, mnrl_loss

TEXTS = [
    "How many days of parental leave do new parents get?",
    "Expense reports must be submitted within 90 days.",
    "Use a password manager and enable two-factor authentication on every account.",
    "Short.",
]


@pytest.fixture(scope="module")
def st():
    return SentenceTransformer(BASE_BI_ENCODER, device="cpu")


def test_mean_pool_ignores_padding():
    hidden = torch.tensor([[[1.0, 1.0], [3.0, 3.0], [100.0, 100.0]]])  # last token is padding
    mask = torch.tensor([[1, 1, 0]])
    assert torch.allclose(mean_pool(hidden, mask), torch.tensor([[2.0, 2.0]]))


def test_embed_matches_sentence_transformers(st):
    # Your tokenizer -> encoder -> mean pool -> normalise must give the same vectors as
    # SentenceTransformer.encode, which is what Agent Nexus calls.
    ours = embed(st[0].auto_model, st.tokenizer, TEXTS).detach()
    theirs = st.encode(TEXTS, normalize_embeddings=True, convert_to_tensor=True)
    assert ours.shape == (len(TEXTS), 384)
    assert torch.allclose(ours.norm(dim=-1), torch.ones(len(TEXTS)), atol=1e-5)
    assert torch.allclose(ours, theirs.cpu(), atol=1e-4)


def test_embed_keeps_gradients(st):
    assert embed(st[0].auto_model, st.tokenizer, TEXTS[:2]).requires_grad


@pytest.mark.parametrize("with_negatives", [False, True])
def test_mnrl_loss_matches_the_library(st, with_negatives):
    torch.manual_seed(0)
    q, p, n = (F.normalize(torch.randn(8, 384), dim=-1) for _ in range(3))
    library = MultipleNegativesRankingLoss(st, scale=20.0)
    columns = [q, p, n] if with_negatives else [q, p]
    expected = library.compute_loss_from_embeddings(columns, labels=None)
    got = mnrl_loss(q, p, n if with_negatives else None, scale=20.0)
    assert torch.allclose(got, expected, atol=1e-5)


def test_mnrl_loss_is_low_when_every_query_matches_its_positive():
    p = F.normalize(torch.randn(8, 384), dim=-1)
    assert mnrl_loss(p.clone(), p) < 0.01  # each query identical to its own positive


def test_a_few_steps_lower_the_loss(st):
    torch.manual_seed(0)
    model = st[0].auto_model
    model.train()
    queries = ["parental leave length", "deadline for expense reports", "2FA rules"]
    positives = TEXTS[:3]
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    losses = []
    for _ in range(5):
        loss = mnrl_loss(embed(model, st.tokenizer, queries), embed(model, st.tokenizer, positives))
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
