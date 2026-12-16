"""Step 3 spec: causal multi-head attention."""

import torch

from trinity.model import Attention, build_rope


def setup(cfg):
    cos, sin = build_rope(cfg.dim // cfg.n_heads, cfg.max_seq_len)
    return Attention(cfg), torch.randn(2, 10, cfg.dim), cos, sin


def test_shape(cfg):
    attn, x, cos, sin = setup(cfg)
    assert attn(x, cos[:10], sin[:10]).shape == x.shape


def test_future_tokens_do_not_affect_the_past(cfg):
    attn, x, cos, sin = setup(cfg)
    changed = x.clone()
    changed[:, 6:] = torch.randn(2, 4, cfg.dim)
    before, after = attn(x, cos[:10], sin[:10]), attn(changed, cos[:10], sin[:10])
    torch.testing.assert_close(after[:, :6], before[:, :6])


def test_past_tokens_do_affect_the_future(cfg):
    attn, x, cos, sin = setup(cfg)
    changed = x.clone()
    changed[:, 0] += 1
    before, after = attn(x, cos[:10], sin[:10]), attn(changed, cos[:10], sin[:10])
    assert not torch.allclose(after[:, -1], before[:, -1])


def test_only_relative_distance_matters(cfg):
    # The same text starting at position 0 or at position 20 must give the same output.
    attn, x, cos, sin = setup(cfg)
    at_0 = attn(x, cos[:10], sin[:10])
    at_20 = attn(x, cos[20:30], sin[20:30])
    torch.testing.assert_close(at_0, at_20, atol=1e-4, rtol=1e-3)


def test_word_order_matters(cfg):
    attn, x, cos, sin = setup(cfg)
    swapped = x[:, [1, 0, *range(2, 10)]]
    before, after = attn(x, cos[:10], sin[:10]), attn(swapped, cos[:10], sin[:10])
    assert not torch.allclose(after[:, -1], before[:, -1], atol=1e-4)


def test_no_biases(cfg):
    assert all("bias" not in name for name, _ in Attention(cfg).named_parameters())
