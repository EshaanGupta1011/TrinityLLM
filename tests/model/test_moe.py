"""Step 5 spec: mixture of experts."""

import pytest
import torch

from trinity.model import MoE


def test_shapes(cfg):
    out, balance = MoE(cfg)(torch.randn(2, 5, cfg.dim))
    assert out.shape == (2, 5, cfg.dim)
    assert balance.shape == ()


def test_identical_experts_act_like_one_expert(cfg):
    # Mixing two copies of the same answer must give that answer back.
    moe = MoE(cfg)
    for expert in moe.experts[1:]:
        expert.load_state_dict(moe.experts[0].state_dict())
    x = torch.randn(2, 5, cfg.dim)
    torch.testing.assert_close(moe(x)[0], moe.experts[0](x))


def test_each_token_is_routed_on_its_own(cfg):
    moe = MoE(cfg)
    x = torch.randn(1, 6, cfg.dim)
    changed = x.clone()
    changed[:, 4:] = 10 * torch.randn(1, 2, cfg.dim)
    torch.testing.assert_close(moe(changed)[0][:, :4], moe(x)[0][:, :4])


def test_each_token_uses_exactly_k_experts(cfg):
    moe = MoE(cfg)
    seen = []
    for expert in moe.experts:
        expert.register_forward_hook(lambda m, args, out: seen.append(len(args[0])))
    moe(torch.randn(2, 5, cfg.dim))
    assert sum(seen) == 2 * 5 * cfg.experts_per_token


def test_balance_loss_is_one_when_even_and_larger_when_not(cfg):
    moe = MoE(cfg)
    even = torch.full((4, 4), 0.25)
    chosen_evenly = torch.tensor([[0, 1], [2, 3], [0, 1], [2, 3]])
    assert moe.balance_loss(even, chosen_evenly).item() == pytest.approx(1.0)

    favourite = torch.tensor([[0.5, 0.5, 0.0, 0.0]] * 4)
    always_same = torch.tensor([[0, 1]] * 4)
    assert moe.balance_loss(favourite, always_same).item() == pytest.approx(2.0)


def test_balance_loss_can_train_the_router(cfg):
    moe = MoE(cfg)
    _, balance = moe(torch.randn(2, 5, cfg.dim))
    assert balance.requires_grad, "balance_loss is cut off from the router"
    balance.backward()
    assert moe.router.weight.grad.abs().sum() > 0


def test_unused_expert_still_gets_a_zero_gradient(cfg):
    # With 2 GPUs, DDP fails if a parameter takes no part in the backward pass.
    moe = MoE(cfg)
    out, _ = moe(torch.randn(1, 1, cfg.dim))  # one token: at most 2 of 4 experts run
    out.sum().backward()
    assert all(p.grad is not None for p in moe.experts.parameters())
