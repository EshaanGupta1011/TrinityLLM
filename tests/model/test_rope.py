"""Step 2 spec: RoPE, which writes each token's position into its vector by rotating it."""

import math

import torch

from trinity.model import apply_rope, build_rope


def test_table_shapes():
    cos, sin = build_rope(8, 16)
    assert cos.shape == sin.shape == (16, 4)


def test_first_pair_turns_one_radian_per_position():
    cos, sin = build_rope(8, 4)
    torch.testing.assert_close(cos[:, 0], torch.tensor([math.cos(p) for p in range(4)]))
    torch.testing.assert_close(sin[:, 0], torch.tensor([math.sin(p) for p in range(4)]))


def test_later_pairs_turn_more_slowly():
    _, sin = build_rope(8, 2, theta=10_000.0)
    # Angles at position 1 should be 1, 0.1, 0.01, 0.001.
    torch.testing.assert_close(sin[1].asin(), torch.tensor([1.0, 0.1, 0.01, 0.001]))


def test_position_zero_is_not_rotated():
    cos, sin = build_rope(8, 1)
    x = torch.randn(1, 1, 1, 8)
    torch.testing.assert_close(apply_rope(x, cos, sin), x)


def test_rotation_keeps_the_length():
    cos, sin = build_rope(8, 10)
    x = torch.randn(2, 3, 10, 8)
    torch.testing.assert_close(apply_rope(x, cos, sin).norm(dim=-1), x.norm(dim=-1))


def test_quarter_turn():
    # Rotating (1, 0) by 90 degrees gives (0, 1).
    cos, sin = torch.tensor([[0.0]]), torch.tensor([[1.0]])
    out = apply_rope(torch.tensor([[[[1.0, 0.0]]]]), cos, sin)
    torch.testing.assert_close(out, torch.tensor([[[[0.0, 1.0]]]]))
