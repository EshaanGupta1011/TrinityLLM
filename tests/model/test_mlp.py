"""Step 4 spec: the SwiGLU MLP."""

import torch

from trinity.model import MLP


def test_shape():
    assert MLP(16, 40)(torch.randn(2, 5, 16)).shape == (2, 5, 16)


def test_no_biases():
    assert all("bias" not in name for name, _ in MLP(16, 40).named_parameters())


def test_no_content_means_no_output():
    mlp = MLP(16, 40)
    torch.nn.init.zeros_(mlp.up.weight)
    out = mlp(torch.randn(3, 16)) - mlp(torch.zeros(3, 16))
    torch.testing.assert_close(out, torch.zeros(3, 16))


def test_closed_gate_blocks_the_content():
    mlp = MLP(16, 40)
    torch.nn.init.zeros_(mlp.gate.weight)
    out = mlp(torch.randn(3, 16)) - mlp(torch.zeros(3, 16))
    torch.testing.assert_close(out, torch.zeros(3, 16))


def test_gate_is_not_linear():
    mlp = MLP(16, 40)
    x = torch.randn(3, 16)
    # Without an activation the output would be purely quadratic, so f(-x) == f(x).
    assert not torch.allclose(mlp(-x), mlp(x))
