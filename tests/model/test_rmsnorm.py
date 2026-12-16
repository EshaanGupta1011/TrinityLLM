"""Step 1 spec: RMSNorm.

Write `class RMSNorm(nn.Module)` in src/trinity/model.py with the signature
`RMSNorm(dim: int, eps: float = 1e-5)`. Every test here fails until you do.
"""

import pytest
import torch


@pytest.fixture
def make_norm():
    # Imported here so a missing model.py gives one clear error per test.
    from trinity.model import RMSNorm

    return RMSNorm


def test_shape_is_unchanged(make_norm):
    assert make_norm(16)(torch.randn(2, 5, 16)).shape == (2, 5, 16)


def test_known_values(make_norm):
    # mean(3^2, 4^2) = 12.5, sqrt(12.5) = 3.5355, so the output is 3/3.5355 and 4/3.5355.
    out = make_norm(2)(torch.tensor([[3.0, 4.0]]))
    torch.testing.assert_close(out, torch.tensor([[0.848528, 1.131371]]), atol=1e-4, rtol=0)


def test_does_not_subtract_the_mean(make_norm):
    # LayerNorm would turn a constant vector into zeros. RMSNorm gives ones.
    out = make_norm(8)(torch.full((1, 8), 5.0))
    torch.testing.assert_close(out, torch.ones(1, 8), atol=1e-4, rtol=0)


def test_each_position_is_normalised_on_its_own(make_norm):
    norm = make_norm(8)
    x = torch.randn(1, 4, 8)
    changed = x.clone()
    changed[:, 3] *= 100  # a future token
    torch.testing.assert_close(norm(changed)[:, :3], norm(x)[:, :3])


def test_only_parameter_is_a_gain_of_ones(make_norm):
    params = list(make_norm(16).parameters())
    assert len(params) == 1
    torch.testing.assert_close(params[0].detach(), torch.ones(16))


def test_gain_is_applied_and_trained(make_norm):
    norm = make_norm(4)
    x = torch.randn(3, 4)
    before = norm(x).detach()
    gain = next(norm.parameters())
    with torch.no_grad():
        gain.copy_(torch.tensor([1.0, 2.0, 3.0, 4.0]))
    out = norm(x)
    torch.testing.assert_close(out.detach(), before * torch.tensor([1.0, 2.0, 3.0, 4.0]))
    out.sum().backward()
    assert gain.grad is not None and gain.grad.abs().sum() > 0


def test_zero_vector_is_finite_forward_and_backward(make_norm):
    x = torch.zeros(1, 8, requires_grad=True)
    out = make_norm(8)(x)
    out.sum().backward()
    assert torch.equal(out.detach(), torch.zeros(1, 8))
    assert torch.isfinite(x.grad).all()


def test_survives_half_precision(make_norm):
    # The largest fp16 number is 65504. We train in fp16 on the T4s.
    out = make_norm(8)(torch.full((1, 8), 300.0, dtype=torch.float16))
    torch.testing.assert_close(out.float(), torch.ones(1, 8), atol=1e-2, rtol=0)
