import numpy as np
import pytest
import torch

from trinity.data.loader import TokenLoader


@pytest.fixture
def path(tmp_path):
    np.arange(1001, dtype=np.uint16).tofile(tmp_path / "t.bin")  # 100 windows of 10
    return tmp_path / "t.bin"


def test_targets_are_one_token_ahead(path):
    tokens, targets = TokenLoader(path, seq_len=10, batch_size=4).batch(0)
    assert tokens.shape == targets.shape == (4, 10)
    assert torch.equal(targets, tokens + 1)  # the file counts 0, 1, 2, ...


def test_an_epoch_visits_every_window_once(path):
    loader = TokenLoader(path, 10, 4)
    starts = torch.cat([loader.batch(s)[0][:, 0] for s in range(loader.steps_per_epoch)])
    assert sorted(starts.tolist()) == list(range(0, 1000, 10))


def test_epochs_use_different_orders(path):
    loader = TokenLoader(path, 10, 4)
    assert not torch.equal(loader.batch(0)[0], loader.batch(loader.steps_per_epoch)[0])


def test_resuming_gives_the_same_batches(path):
    first = TokenLoader(path, 10, 4)
    for step in range(30):
        expected = first.batch(step)[0]
    assert torch.equal(TokenLoader(path, 10, 4).batch(29)[0], expected)


def test_two_gpus_never_share_a_window(path):
    a, b = (TokenLoader(path, 10, 5, rank=r, world_size=2) for r in range(2))
    starts = [x.batch(s)[0][:, 0] for x in (a, b) for s in range(a.steps_per_epoch)]
    assert len(set(torch.cat(starts).tolist())) == 100


def test_too_small_file_is_an_error(path):
    with pytest.raises(ValueError):
        TokenLoader(path, 10, 101)
