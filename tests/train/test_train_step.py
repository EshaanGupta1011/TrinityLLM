"""One optimizer update."""

import pytest
import torch

from trinity.config import ModelConfig
from trinity.model import Transformer
from trinity.train import train_step


@pytest.fixture
def setup():
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=256, dim=32, n_layers=2, n_heads=4, mlp_hidden=48, max_seq_len=64
    )
    data = torch.randint(256, (4, 17))
    return Transformer(cfg), data[:, :-1], data[:, 1:]


def step(model, optimizer, batches, **options):
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    return train_step(model, optimizer, scaler, batches, len(batches), **options)


def sgd(model, lr):
    return torch.optim.SGD(model.parameters(), lr=lr)


def test_returns_the_plain_loss(setup):
    model, tokens, targets = setup
    expected = model(tokens, targets)[1]
    loss, _, _ = step(model, sgd(model, 0.1), [(tokens, targets)])
    torch.testing.assert_close(loss, expected.detach())


def test_old_gradients_are_cleared(setup):
    model, tokens, targets = setup
    optimizer = sgd(model, 0.0)  # the model stays the same, so gradients must repeat
    step(model, optimizer, [(tokens, targets)])
    first = model.head.weight.grad.clone()
    step(model, optimizer, [(tokens, targets)])
    torch.testing.assert_close(model.head.weight.grad, first)


def test_accumulation_equals_one_big_batch(setup):
    model, tokens, targets = setup
    optimizer = sgd(model, 0.0)
    options = {"balance_weight": 0.0, "grad_clip": 1e9}
    step(model, optimizer, [(tokens, targets)], **options)
    big = model.head.weight.grad.clone()
    step(model, optimizer, [(tokens[:2], targets[:2]), (tokens[2:], targets[2:])], **options)
    torch.testing.assert_close(model.head.weight.grad, big, atol=1e-6, rtol=1e-4)


def test_gradients_are_clipped(setup):
    model, tokens, targets = setup
    _, _, norm = step(model, sgd(model, 0.0), [(tokens, targets)], grad_clip=0.01)
    clipped = torch.stack([p.grad.norm() for p in model.parameters()]).norm()
    assert norm > 0.01
    assert clipped.item() == pytest.approx(0.01, rel=1e-3)


def test_balance_score_reaches_the_router(setup):
    model, tokens, targets = setup
    router = model.blocks[0].mlp.router.weight
    step(model, sgd(model, 0.0), [(tokens, targets)], balance_weight=0.0)
    without = router.grad.clone()
    step(model, sgd(model, 0.0), [(tokens, targets)], balance_weight=1.0)
    assert not torch.allclose(router.grad, without)
