"""Raw rows in, token files out, on a small made-up dataset."""

import json
import random

import numpy as np
import pytest
from tokenizers import Tokenizer

from trinity.config import PrepareConfig, TokenizerConfig
from trinity.data import prepare, synthetic, tokenize
from trinity.data.benchmarks import benchmark_ngrams, mbpp_prompt
from trinity.data.filters import reject_reason
from trinity.data.fim import END, MIDDLE, PREFIX, SUFFIX, split_middle

SECRET = "check whether any two numbers in the list are closer than the given limit value"
TASKS = {
    "humaneval": [{"id": "h", "prompt": f'def f(x):\n    """{SECRET}"""\n', "solution": "", "test": ""}],
    "mbpp": [],
}


def row(i, text, score=3.0):
    meta = {"repo_name": f"user/repo{i}", "license": "mit", "detected_licenses": ["MIT"]}
    return json.dumps({"text": text, "score": score, "metadata": meta}).encode()


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    folder = tmp_path_factory.mktemp("pipeline")
    good = list(synthetic.generate(300, seed=1))
    lines = [row(i, t) for i, t in enumerate(good)]
    lines.append(row(900, good[0]))  # a copy
    lines.append(row(901, f'"""{SECRET}"""\n' + good[1] + "\nx = 1\n"))  # a benchmark leak
    lines.append(row(902, "print 'python 2'\n" * 20))
    cfg = PrepareConfig(keep_fraction=1.0, synthetic_files=20, max_train_bytes=10**6, workers=1)
    manifest = prepare.run(lines, TASKS, folder / "clean", cfg)
    token_cfg = TokenizerConfig(vocab_size=600, train_bytes=10**6)
    final = tokenize.run(folder / "clean", folder / "tokens", token_cfg)
    return folder, manifest, final


def test_every_file_is_accounted_for(result):
    counts = result[1]["counts"]
    assert counts["seen"] == 303
    assert counts["syntax_error"] == counts["benchmark_overlap"] == 1
    assert counts["exact_duplicate"] >= 1
    dropped = sum(v for k, v in counts.items() if "duplicate" in k) + 2
    assert counts["train_real"] + counts.get("val_real", 0) == 303 - dropped


def test_token_files_match_the_manifest(result):
    folder, _, final = result
    for split in ("train", "val"):
        assert (folder / "tokens" / f"{split}.bin").stat().st_size == 2 * final["tokens"][split]


def test_fim_documents_can_be_put_back_together(result):
    folder = result[0]
    tok = Tokenizer.from_file(str(folder / "tokens" / "tokenizer.json"))
    ids = np.fromfile(folder / "tokens" / "train.bin", dtype=np.uint16).tolist()
    documents = tok.decode(ids, skip_special_tokens=False).split(END)[:-1]
    originals = set(tokenize.read_texts(folder / "clean" / "train.jsonl.gz"))
    fim = 0
    for d in documents:
        if d.startswith(PREFIX):
            fim += 1
            before, rest = d.removeprefix(PREFIX).split(SUFFIX)
            after, middle = rest.split(MIDDLE)
            d = before + middle + after
        assert d in originals
    assert 0.3 < fim / len(documents) < 0.7


def test_low_scores_are_dropped():
    files = [{"reason": None, "score": i / 100} for i in range(100)]
    counts = prepare.Counter()
    kept = list(prepare.select(files, PrepareConfig(keep_fraction=0.25), counts))
    assert len(kept) == 25 and min(f["score"] for f in kept) == 0.75


def test_split_middle_loses_nothing():
    rng = random.Random(0)
    assert all("".join(split_middle("def f(): pass", rng)) == "def f(): pass" for _ in range(50))


def test_synthetic_files_are_valid_and_their_tests_pass():
    for text in synthetic.generate(200, seed=0):
        assert reject_reason(text)[0] is None, text
        scope = {}
        exec(text, scope)
        next(v for k, v in scope.items() if k.startswith("test_"))()


def test_mbpp_prompt_uses_the_tested_function():
    prompt = mbpp_prompt(
        {
            "text": "Add one.",
            "code": "def helper(a):\r\n  return a\r\ndef plus(x, y=1):\r\n  return x + y",
            "test_list": np.array(["assert plus(1) == 2"]),
        }
    )
    assert prompt == 'def plus(x, y=1):\n    """Add one."""\n'


def test_benchmark_ngrams_are_found():
    assert len(benchmark_ngrams(TASKS, 10)) > 0
