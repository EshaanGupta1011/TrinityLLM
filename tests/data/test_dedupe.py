import numpy as np
import pytest

from trinity.data.dedupe import Deduper


def words(start, count):
    return " ".join(f"w{i}" for i in range(start, start + count))


def jaccard(a, b, k=5):
    def shingles(text):
        w = text.split()
        return {tuple(w[i : i + k]) for i in range(len(w) - k + 1)}

    x, y = shingles(a), shingles(b)
    return len(x & y) / len(x | y)


def test_exact_duplicate_ignores_whitespace_noise():
    d = Deduper()
    assert d.check("a = 1\nb = 2\n") is None
    assert d.check("a = 1  \r\n\r\nb = 2") == "exact_duplicate"


def test_small_edit_is_a_near_duplicate():
    d = Deduper()
    assert d.check(words(0, 500)) is None
    assert d.check("new licence header " + words(0, 500)) == "near_duplicate"


def test_unrelated_and_half_similar_files_are_kept():
    d = Deduper()
    assert d.check(words(0, 500)) is None
    assert d.check(words(10_000, 500)) is None
    assert d.check(words(250, 500)) is None  # similarity about 0.33


@pytest.mark.parametrize("shift", [25, 100, 250])
def test_signature_estimates_jaccard(shift):
    a, b = words(0, 500), words(shift, 500)
    d = Deduper()
    estimate = np.mean(d.signature(a) == d.signature(b))
    assert estimate == pytest.approx(jaccard(a, b), abs=0.15)


def test_signature_is_reproducible():
    assert np.array_equal(Deduper().signature("a b c"), Deduper().signature("a b c"))


def test_empty_text_does_not_crash():
    assert Deduper().check("") is None
