import pytest

from trinity.config import SplitConfig
from trinity.data.split import split_of


def test_fraction_is_respected():
    cfg = SplitConfig(val_fraction=0.1)
    val = sum(split_of(f"user/repo{i}", cfg) == "val" for i in range(20_000))
    assert val / 20_000 == pytest.approx(0.1, abs=0.01)


def test_repo_name_case_does_not_matter():
    cfg = SplitConfig(val_fraction=0.5)
    assert all(split_of(f"User/Repo{i}", cfg) == split_of(f"user/repo{i}", cfg) for i in range(100))


def test_split_is_frozen():
    """Fails if the hashing ever changes, which would leak val repos into train."""
    cfg = SplitConfig(val_fraction=0.5)
    got = "".join(split_of(f"user/repo{i}", cfg)[0] for i in range(16))
    assert got == "vvvttvvvtvvtvvvv"
