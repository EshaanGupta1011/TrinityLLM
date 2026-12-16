"""Small generated functions with docstrings and tests.

Every file is a signature, a docstring, a body and asserts, which is the pattern we prompt
with. The expected values come from running the function, so they are always right.

These are templates, so they teach the format more than they teach new ideas. They stay a
small share of the mix (well under 1%) for that reason.
"""

import random
from collections.abc import Iterator

_FILTERS = [
    ("even", "{x} % 2 == 0"),
    ("odd", "{x} % 2 == 1"),
    ("positive", "{x} > 0"),
    ("negative", "{x} < 0"),
    ("greater than {n}", "{x} > {n}"),
    ("less than {n}", "{x} < {n}"),
    ("divisible by {n}", "{x} % {n} == 0"),
    ("not divisible by {n}", "{x} % {n} != 0"),
]
_MAPS = [
    ("", "{x}"),
    ("the squares of ", "{x} ** 2"),
    ("the cubes of ", "{x} ** 3"),
    ("the absolute values of ", "abs({x})"),
    ("{m} times ", "{x} * {m}"),
    ("{m} more than ", "{x} + {m}"),
]
_REDUCERS = [
    ("sum", "the sum of", "sum({gen})", "total = 0", "total += {value}", "total", "int"),
    ("count", "how many values there are among", "sum(1 for {x} in {xs} if {cond})",
     "total = 0", "total += 1", "total", "int"),
    ("list", "a list of", "[{value} for {x} in {xs} if {cond}]",
     "result = []", "result.append({value})", "result", "list[int]"),
]  # fmt: skip
_NAMES = [("numbers", "number"), ("values", "value"), ("items", "item"), ("nums", "n"), ("xs", "x")]


def _one(rng: random.Random) -> str:
    n, m = rng.randint(2, 20), rng.randint(2, 12)
    xs, x = rng.choice(_NAMES)
    kind, phrase, expression, start, step, result, returns = rng.choice(_REDUCERS)
    filter_text, cond = rng.choice(_FILTERS)
    map_text, value = rng.choice(_MAPS) if kind != "count" else _MAPS[0]
    names = {"n": n, "m": m, "x": x, "xs": xs}
    filter_text, cond = filter_text.format(**names), cond.format(**names)
    map_text, value = map_text.format(**names), value.format(**names)
    names |= {"cond": cond, "value": value, "gen": f"{value} for {x} in {xs} if {cond}"}

    words = f"{kind} {map_text.replace('the ', '').replace(' of', '')}{filter_text}".split()
    name = "_".join(words)
    if rng.random() < 0.5:
        body = f"    return {expression.format(**names)}\n"
    else:
        body = (
            f"    {start}\n    for {x} in {xs}:\n        if {cond}:\n"
            f"            {step.format(**names)}\n    return {result}\n"
        )
    function = (
        f"def {name}({xs}: list[int]) -> {returns}:\n"
        f'    """Return {phrase} {map_text}the {filter_text} {xs}."""\n{body}'
    )
    scope: dict = {}
    exec(function, scope)  # our own template text, never outside input
    tests = ""
    for _ in range(rng.randint(2, 3)):
        example = [rng.randint(-20, 40) for _ in range(rng.randint(3, 7))]
        tests += f"    assert {name}({example}) == {scope[name](example)!r}\n"
    tests += f"    assert {name}([]) == {scope[name]([])!r}\n"
    return f"{function}\n\ndef test_{name}():\n{tests}"


def generate(count: int, seed: int) -> Iterator[str]:
    """Yield `count` files. The asserts differ, so whole files practically never repeat."""
    rng = random.Random(seed)
    for _ in range(count):
        yield _one(rng)
