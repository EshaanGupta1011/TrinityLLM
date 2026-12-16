"""Step 7 spec: the full model."""

import math
from dataclasses import replace

import pytest
import torch

from trinity.model import Transformer


def batch(cfg, B=4, T=32):
    data = torch.randint(cfg.vocab_size, (B, T + 1))
    return data[:, :-1], data[:, 1:]


def test_shapes(cfg):
    tokens, targets = batch(cfg)
    logits, loss, balance = Transformer(cfg)(tokens, targets)
    assert logits.shape == (4, 32, cfg.vocab_size)
    assert loss.shape == balance.shape == ()
    assert Transformer(cfg)(tokens)[1] is None


def test_initial_loss_is_a_uniform_guess(cfg):
    _, loss, _ = Transformer(cfg)(*batch(cfg, B=16))
    assert loss.item() == pytest.approx(math.log(cfg.vocab_size), abs=0.15)


def test_future_tokens_do_not_affect_the_past(cfg):
    model = Transformer(cfg)
    tokens, _ = batch(cfg)
    changed = tokens.clone()
    changed[:, 20:] = torch.randint(cfg.vocab_size, (4, 12))
    torch.testing.assert_close(model(changed)[0][:, :20], model(tokens)[0][:, :20])


def test_embedding_and_head_are_the_same_parameter(cfg):
    model = Transformer(cfg)
    assert model.head.weight is model.embed.weight


def test_every_parameter_gets_a_gradient(cfg):
    model = Transformer(cfg)
    _, loss, balance = model(*batch(cfg))
    (loss + 0.01 * balance).backward()
    missing = [name for name, p in model.named_parameters() if p.grad is None]
    assert missing == []


def test_final_norm_runs_once_after_the_last_block(cfg):
    model = Transformer(cfg)
    order = []
    for block in model.blocks:
        block.register_forward_hook(lambda m, args, out: order.append("block"))
    model.norm.register_forward_hook(lambda m, args, out: order.append("norm"))
    model(batch(cfg)[0])
    assert order == ["block"] * cfg.n_layers + ["norm"]


def test_balance_loss_is_the_average_over_layers(cfg):
    model = Transformer(cfg)
    tokens, _ = batch(cfg)
    per_layer = []
    for block in model.blocks:
        block.mlp.register_forward_hook(lambda m, args, out: per_layer.append(out[1]))
    _, _, balance = model(tokens)
    torch.testing.assert_close(balance, torch.stack(per_layer).mean())


def test_plain_mlp_version_has_no_balance_loss(cfg):
    _, _, balance = Transformer(replace(cfg, n_experts=1))(*batch(cfg))
    assert balance.item() == 0


def test_runs_in_mixed_precision(cfg):
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _, loss, balance = Transformer(cfg)(*batch(cfg))
    (loss + 0.01 * balance).backward()
    assert torch.isfinite(loss)


def test_can_memorise_one_batch(cfg):
    model = Transformer(cfg)
    tokens, targets = batch(cfg, B=2, T=16)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for _ in range(150):
        _, loss, balance = model(tokens, targets)
        opt.zero_grad()
        (loss + 0.01 * balance).backward()
        opt.step()
    assert loss.item() < 0.1
