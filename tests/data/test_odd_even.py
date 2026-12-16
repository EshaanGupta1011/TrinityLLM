import numpy as np

from trinity.data.odd_even import split_numbers, to_tokens, write


def test_labels_are_right():
    assert bytes(to_tokens(np.array([1234, 4821])).astype(np.uint8)) == b"1234 even\n4821 odd\n"


def test_val_numbers_are_unseen():
    train, val = split_numbers()
    assert len(val) == 1000 and not set(train) & set(val)


def test_write(tmp_path):
    write(tmp_path)
    assert (tmp_path / "train.bin").stat().st_size > (tmp_path / "val.bin").stat().st_size > 0
