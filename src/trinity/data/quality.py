"""Soft quality score in [0, 1]. Files are ranked by it and only the top part is kept.

The idea comes from phi-1 ("Textbooks Are All You Need"): a small model learns more per
token from clear, self-explaining code than from average GitHub code. A docstring followed
by the function that implements it is also exactly the pattern we prompt with later.

This is a heuristic. It rewards code that *looks* well written; it cannot tell whether
the code is correct.
"""

import ast
from dataclasses import asdict, dataclass

from trinity.config import QualityConfig

_FUNCTION = (ast.FunctionDef, ast.AsyncFunctionDef)


@dataclass(frozen=True)
class Features:
    """Each value is in [0, 1], higher is better. Names match QualityConfig."""

    docstrings: float
    type_hints: float
    function_length: float
    comments: float
    structure: float


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _hint_coverage(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> float:
    args = [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs]
    args = [a for a in args if a.arg not in ("self", "cls")]
    slots = [a.annotation for a in args] + [fn.returns]
    return _mean([float(s is not None) for s in slots])


def _comment_score(source: str) -> float:
    """Best between 5% and 30% comment lines. More than that is often dead code."""
    lines = [s for s in map(str.strip, source.splitlines()) if s]
    ratio = _mean([float(s.startswith("#")) for s in lines])
    if ratio < 0.05:
        return ratio / 0.05
    if ratio <= 0.30:
        return 1.0
    return max(0.0, 1.0 - (ratio - 0.30) / 0.30)


def features(source: str, tree: ast.Module) -> Features:
    nodes = list(ast.walk(tree))
    functions = [n for n in nodes if isinstance(n, _FUNCTION)]
    documentable = [tree, *functions, *(n for n in nodes if isinstance(n, ast.ClassDef))]
    lengths = [f.end_lineno - f.lineno + 1 for f in functions]
    return Features(
        docstrings=_mean([float(bool(ast.get_docstring(n))) for n in documentable]),
        type_hints=_mean([_hint_coverage(f) for f in functions]),
        function_length=_mean([float(3 <= n <= 60) for n in lengths]),
        comments=_comment_score(source),
        structure=float(bool(functions)),
    )


def quality_score(source: str, tree: ast.Module, cfg: QualityConfig = QualityConfig()) -> float:
    values = asdict(features(source, tree))
    return sum(weight * values[name] for name, weight in asdict(cfg).items())
