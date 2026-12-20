"""Fast CPU smoke tests for long-context-sampling (`lcs`)."""

from __future__ import annotations

import os

os.environ["LCS_NO_COMPILE"] = "1"

import numpy as np
import pytest
import torch

from lcs import dry, metrics, samplers


def test_truncation_samplers_preserve_argmax_and_stats():
    torch.manual_seed(0)
    n, V = 8, 128
    logits = torch.randn(n, V, dtype=torch.float32)
    temps = torch.linspace(0.7, 1.5, n, dtype=torch.float32)
    argmax_idx = logits.argmax(dim=-1)

    for method, param in [
        ("top_p", 0.9),
        ("min_p", 0.1),
        ("top_k", 16.0),
        ("p_less", 0.0),
        ("top_h", 0.5),
        ("typical", 0.9),
        ("top_nsigma", 1.5),
        ("min_k", 3.0),
    ]:
        final, stats, *_ = samplers.process_rows(
            logits.clone(),
            temps,
            [(method, torch.full((n,), float(param)))],
            False,
            True,
        )
        assert final.shape == (n, V)
        assert stats.shape == (n, len(samplers.STAT_NAMES))
        # Raw argmax is always retained
        kept_argmax = torch.isfinite(final.gather(1, argmax_idx[:, None])).all()
        assert bool(kept_argmax)


def test_keep_top_union_minimum_kept():
    torch.manual_seed(1)
    n, V = 6, 64
    logits = torch.randn(n, V, dtype=torch.float32) * 3.0
    temps = torch.ones(n, dtype=torch.float32)
    final, *_ = samplers.process_rows(
        logits,
        temps,
        [("p_less", torch.zeros(n)), ("keep_top", torch.full((n,), 3.0))],
        False,
        True,
    )
    assert int(torch.isfinite(final).sum(dim=-1).min().item()) >= 3


def test_dry_buffer_init_matches_incremental_push():
    V = 32
    brk = torch.zeros(V, dtype=torch.bool)
    brk[[2, 5]] = True
    seq = [1, 4, 6, 7, 1, 4, 6, 7, 8, 9, 1, 4, 6]

    buf = dry.DryBuffer(rows=2, cap=64, vocab=V, device="cpu", is_breaker=brk)
    buf.init_row(0, seq[:6])
    for tok in seq[6:]:
        buf.push([0], [tok])
    buf.init_row(1, seq)

    args = (torch.tensor([0.8]), torch.tensor([1.75]), torch.tensor([2.0]))
    p_push = buf.penalty([0], *args)[0]
    p_init = buf.penalty([1], *args)[0]
    assert torch.allclose(p_push, p_init)
    # Suffix [1, 4, 6] was followed by token 7 earlier -> token 7 is penalized
    assert p_init[7].item() > 0.0
    # Breaker tokens are never penalized
    assert p_init[2].item() == 0.0


def test_repetition_and_diversity_metrics():
    unique_toks = np.arange(32, dtype=np.int64)
    loopy_toks = np.tile(np.arange(4, dtype=np.int64), 8)

    assert metrics.ngram_rep(unique_toks, 4).sum() == 0
    assert metrics.ngram_rep(loopy_toks, 4).mean() > 0.5
    assert metrics.copy_distance(loopy_toks, 4).max() == 4

    words = ["the", "quick", "brown", "fox", "jumps", "over", "a", "dog"]
    assert metrics.distinct(words, 2) == pytest.approx(1.0)
    assert metrics.mattr(words, w=4) == pytest.approx(1.0)
