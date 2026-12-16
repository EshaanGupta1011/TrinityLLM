import pytest
import torch

from trinity.config import ModelConfig


@pytest.fixture(autouse=True)
def fixed_seed():
    torch.manual_seed(0)


@pytest.fixture
def cfg():
    """A tiny model that runs in milliseconds on a CPU."""
    return ModelConfig(
        vocab_size=256, dim=32, n_layers=2, n_heads=4, mlp_hidden=48, max_seq_len=64
    )
