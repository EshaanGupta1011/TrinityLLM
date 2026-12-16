import ast
from dataclasses import asdict

import pytest

from trinity.config import QualityConfig
from trinity.data.quality import features, quality_score

TEXTBOOK = '''"""Temperature conversion."""


def to_celsius(fahrenheit: float) -> float:
    """Convert degrees Fahrenheit to Celsius."""
    # Shift the freezing point to zero, then rescale.
    return (fahrenheit - 32) * 5 / 9
'''
SLOPPY = "def f(a,b):\n  x=a\n  y=b\n  return x*y\nprint(f(1,2))\n"
SCRIPT = "import os\nprint(os.getcwd())\n"


def score(source):
    return quality_score(source, ast.parse(source))


def test_weights_sum_to_one():
    assert sum(asdict(QualityConfig()).values()) == pytest.approx(1.0)


def test_textbook_code_gets_full_marks():
    assert score(TEXTBOOK) == pytest.approx(1.0)


def test_ranking():
    assert score(TEXTBOOK) > score(SLOPPY) > score(SCRIPT) >= 0


def test_hint_coverage_ignores_self_and_counts_the_return():
    source = "class A:\n    def f(self, x: int, y):\n        pass\n"
    assert features(source, ast.parse(source)).type_hints == pytest.approx(1 / 3)


def test_mostly_commented_out_file_scores_zero_for_comments():
    source = "# old = 1\n" * 9 + "x = 1\n"
    assert features(source, ast.parse(source)).comments == 0
