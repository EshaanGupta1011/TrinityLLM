"""Everything we measure.

Validation loss:    the main number, smooth and reliable.
N-gram baseline:    what simple counting achieves. A model that cannot beat it is broken.
Samples:            ten fixed prompts, to read how the model improves.
HumanEval, MBPP:    share of tasks solved on the first try (pass@1).
Fill-in-the-middle: share of hidden lines restored exactly.
"""

import ast
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from trinity.data.fim import END, MIDDLE, PREFIX, SUFFIX
from trinity.data.loader import TokenLoader
from trinity.generate import generate

PROMPTS = [
    'def add(a: int, b: int) -> int:\n    """Return the sum of a and b."""\n',
    'def is_even(n: int) -> bool:\n    """Return True if n is even."""\n',
    'def factorial(n: int) -> int:\n    """Return n factorial."""\n',
    'def reverse_string(text: str) -> str:\n    """Return text reversed."""\n',
    'def count_vowels(text: str) -> int:\n    """Count the vowels in text."""\n',
    'def find_max(numbers: list[int]) -> int:\n    """Return the largest number."""\n',
    'def read_json(path: str) -> dict:\n    """Read a JSON file and return its contents."""\n',
    'def is_palindrome(text: str) -> bool:\n    """Return True if text reads the same backwards."""\n',
    'def fibonacci(n: int) -> list[int]:\n    """Return the first n Fibonacci numbers."""\n',
    'class Stack:\n    """A simple last-in, first-out stack."""\n\n    def __init__(self):\n',
]
# Version 2 also learns English. The model continues each of these, up to the paragraph's end.
ENGLISH_PROMPTS = [
    "The water cycle is the way water moves around the Earth. First,",
    "Photosynthesis is the process by which plants",
    "The French Revolution began in 1789 because",
    "To make a good cup of tea, you should",
    "A list in Python is",
    "The main difference between a list and a tuple in Python is that",
    "Exercise is good for your health because",
    "In mathematics, a prime number is",
    "The first step in solving any problem is to",
    "Once upon a time, in a small village by the sea,",
]
# A function ends at the next line that starts at the left edge.
_STOPS = ["\ndef ", "\nclass ", "\nif ", "\nprint", "\n#", "\n@", "\nassert", "\nimport", "\nfrom"]


def perplexity(loss: float) -> float:
    """How many equally likely tokens the model is choosing between, on average."""
    return math.exp(min(loss, 20))


@torch.no_grad()
def val_loss(model, loader: TokenLoader, batches: int) -> float:
    """Average loss over the same fixed batches every time."""
    device = next(model.parameters()).device
    losses = []
    for i in range(min(batches, loader.steps_per_epoch)):
        tokens, targets = (t.to(device) for t in loader.batch(i))
        with torch.autocast(device.type, torch.float16, enabled=device.type == "cuda"):
            losses.append(model(tokens, targets)[1].item())
    return sum(losses) / len(losses)


def ngram_baseline(train: np.ndarray, val: np.ndarray, vocab_size: int) -> dict[str, float]:
    """Loss of two counting models: single tokens, and token given the previous token."""
    train, val = train.astype(np.int64), val.astype(np.int64)
    counts = np.bincount(train, minlength=vocab_size)
    p_single = (counts + 1) / (len(train) + vocab_size)

    pairs, pair_counts = np.unique(train[:-1] * vocab_size + train[1:], return_counts=True)
    wanted = val[:-1] * vocab_size + val[1:]
    where = np.searchsorted(pairs, wanted).clip(max=len(pairs) - 1)
    seen = np.where(pairs[where] == wanted, pair_counts[where], 0)
    # Mostly trust the pair, and fall back on single tokens for pairs never seen.
    p_pair = 0.9 * seen / np.maximum(counts[val[:-1]], 1) + 0.1 * p_single[val[1:]]
    return {
        "unigram_loss": float(-np.log(p_single[val[1:]]).mean()),
        "bigram_loss": float(-np.log(p_pair).mean()),
    }


def complete(model, tok, prompts: list[str], max_new: int = 256) -> list[str]:
    """Continue each prompt until the function ends. Returns what follows prompt.rstrip().

    Spaces and new lines at the end of a prompt are dropped first. The tokenizer joins a new
    line with the indent after it ("\\n    " is one piece), so in training a lone "\\n" piece
    is only ever followed by a line at the left edge. A prompt that ends in "\\n" would tell
    the model that the function is already over. Without it, the model writes the new line
    and the indent itself.
    """
    prompts = [p.rstrip() for p in prompts]
    ids = [e.ids for e in tok.encode_batch(prompts, add_special_tokens=False)]
    texts = [tok.decode(o) for o in generate(model, ids, max_new, tok.token_to_id(END))]
    return [t[: min([i for s in _STOPS if (i := t.find(s)) >= 0], default=len(t))] for t in texts]


def continue_text(model, tok, prompts: list[str], max_new: int = 96) -> list[str]:
    """Continue English text up to the end of the paragraph (a blank line) or max_new tokens."""
    ids = [e.ids for e in tok.encode_batch(prompts, add_special_tokens=False)]
    texts = [tok.decode(o) for o in generate(model, ids, max_new, tok.token_to_id(END))]
    return [t.split("\n\n", 1)[0] for t in texts]


def write_samples(model, tok, path: Path, english: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    outputs = complete(model, tok, PROMPTS, max_new=128)
    pieces = [f"{'=' * 60}\n{p.rstrip()}{o}" for p, o in zip(PROMPTS, outputs)]
    if english:
        outputs = continue_text(model, tok, ENGLISH_PROMPTS)
        pieces = [f"{'=' * 60}\n{p}{o}" for p, o in zip(ENGLISH_PROMPTS, outputs)] + pieces
    path.write_text("\n\n".join(pieces), encoding="utf-8")


def _limit_resources() -> None:
    import resource  # Linux only

    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3,) * 2)
    resource.setrlimit(resource.RLIMIT_FSIZE, (10 * 1024**2,) * 2)


def passes(program: str, timeout: float = 5.0) -> bool:
    """Run a program in a separate process. True if it finishes without an error.

    The process has a time limit, a memory limit (on Linux), an empty folder and none of our
    environment variables, so secrets stay out of reach. This protects against accidents in
    model-written code. It is not a real security boundary, so run it only on throwaway
    machines such as Kaggle.
    """
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        script = Path(folder) / "program.py"
        script.write_text(program, encoding="utf-8")
        try:
            done = subprocess.run(
                [sys.executable, "-I", str(script)],
                cwd=folder,
                env={k: v for k, v in os.environ.items() if k in ("PATH", "SYSTEMROOT")},
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout,
                preexec_fn=_limit_resources if os.name == "posix" else None,
            )
        except subprocess.TimeoutExpired:
            return False
    return done.returncode == 0


def pass_at_1(model, tok, tasks: list[dict]) -> float:
    answers = complete(model, tok, [t["prompt"] for t in tasks])
    programs = [f"{t['prompt'].rstrip()}{a}\n\n{t['test']}" for t, a in zip(tasks, answers)]
    with ThreadPoolExecutor(4) as pool:
        return sum(pool.map(passes, programs)) / len(tasks)


def fim_tasks(texts: list[str], count: int, seed: int = 0) -> list[tuple[str, str, str]]:
    """Hide one whole line inside a function. Returns (before, hidden line, after)."""
    rng = random.Random(seed)
    tasks = []
    for text in texts:
        try:
            functions = [n for n in ast.walk(ast.parse(text)) if isinstance(n, ast.FunctionDef)]
        except (SyntaxError, ValueError, RecursionError):
            continue
        functions = [f for f in functions if f.end_lineno - f.lineno >= 3]
        if not functions:
            continue
        function = rng.choice(functions)
        lines = text.split("\n")
        inside = range(function.lineno, function.end_lineno - 1)
        options = [i for i in inside if len(lines[i].strip()) > 5]
        if options:
            i = rng.choice(options)
            before = "\n".join(lines[max(0, i - 30) : i]) + "\n"
            after = "\n" + "\n".join(lines[i + 1 : i + 31])
            tasks.append((before, lines[i], after))
        if len(tasks) == count:
            break
    return tasks


def fim_exact_match(model, tok, tasks: list[tuple[str, str, str]]) -> float:
    """Share of hidden lines the model restores exactly, ignoring spaces at both ends.

    Only the first line the model writes counts, as in other single-line infilling tests.
    In training the cuts are random, so the middle part is often many lines long and the
    model rarely stops after one line. Scoring the whole output measured that habit: the
    S3 model scored 0.5% that way, while its first line was often right.
    """
    prefix, suffix, middle, end = (tok.token_to_id(t) for t in (PREFIX, SUFFIX, MIDDLE, END))
    prompts = [
        [prefix, *tok.encode(before).ids, suffix, *tok.encode(after).ids, middle]
        for before, _, after in tasks
    ]
    # Long contexts would be cut at the front, which would remove the prefix marker.
    fits = [i for i, p in enumerate(prompts) if len(p) <= model.cfg.max_seq_len - 48]
    outputs = generate(model, [prompts[i] for i in fits], 48, end)
    first_lines = [tok.decode(o).split("\n", 1)[0] for o in outputs]
    right = [line.strip() == tasks[i][1].strip() for i, line in zip(fits, first_lines)]
    return sum(right) / max(1, len(right))


def code_eval(model, tok, benchmarks: dict, val_tokens: np.ndarray) -> dict[str, float]:
    """The slow evaluation: HumanEval, MBPP and fill-in-the-middle."""
    ids = np.asarray(val_tokens[:2_000_000]).tolist()
    texts = tok.decode(ids, skip_special_tokens=False).split(END)
    return {
        "humaneval_pass1": pass_at_1(model, tok, benchmarks["humaneval"]),
        "mbpp_pass1": pass_at_1(model, tok, benchmarks["mbpp"]),
        "fim_exact_match": fim_exact_match(model, tok, fim_tasks(texts, 200)),
    }


def load_benchmarks(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
