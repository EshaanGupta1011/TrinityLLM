"""Step 6 spec: one transformer block."""

from dataclasses import replace

import pytest
import torch

from trinity.model import Block, build_rope


@pytest.mark.parametrize("n_experts", [1, 4])
def test_silent_block_passes_x_through(cfg, n_experts):
    # If attention and MLP both output zero, the block must return x unchanged.
    cfg = replace(cfg, n_experts=n_experts)
    block = Block(cfg)
    for name, p in block.named_parameters():
        if name.endswith(("attn.out.weight", "down.weight")):
            torch.nn.init.zeros_(p)
    cos, sin = build_rope(cfg.dim // cfg.n_heads, 10)
    x = torch.randn(2, 10, cfg.dim)
    torch.testing.assert_close(block(x, cos, sin)[0], x)


def test_attention_and_mlp_both_contribute(cfg):
    cos, sin = build_rope(cfg.dim // cfg.n_heads, 10)
    x = torch.randn(2, 10, cfg.dim)
    block = Block(cfg)
    full = block(x, cos, sin)[0]
    torch.nn.init.zeros_(block.attn.out.weight)
    without_attention = block(x, cos, sin)[0]
    assert not torch.allclose(full, without_attention)
    assert not torch.allclose(without_attention, x)
