"""Version 2 data: English and Python in one token file, with one tokenizer for both.

    python -m trinity.data.mix      on Kaggle (CPU). Attach the output of the v1 data notebook.

English: FineWeb-Edu, sample-10BT (license ODC-By). Web pages that a classifier rated as
educational, already filtered for English and deduplicated by its makers. We drop very short
pages, and pages with code that overlap HumanEval or MBPP.
Python: the cleaned Stack-Edu files of version 1 (clean/train.jsonl.gz and val.jsonl.gz),
already filtered, deduplicated and kept apart from HumanEval and MBPP.

Out, in OUTPUT/tokens2:
    tokenizer.json         one tokenizer for English, Python and the chat markers
    train.bin              English and Python in turns of 70 and 30 million tokens. Training
                           reads windows in a random order, so every batch is mixed anyway.
    val.bin                held-out English and Python, mixed like the training data
    val_en.bin, val_py.bin the same two parts apart, to watch each skill on its own
    manifest.json          counts and settings
benchmarks.json is copied next to the folder, so the training notebook needs only this output.

Two passes over the English: the first reads a sample to train the tokenizer, the second
turns everything into tokens. Each 2 GB English file is deleted as soon as it is used.
"""

import hashlib
import itertools
import json
import math
import os
import random
import shutil
import tempfile
import time
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import asdict, replace
from pathlib import Path
from typing import BinaryIO

import numpy as np

from trinity.config import OUTPUT, MixConfig, PrepareConfig, TokenizerConfig
from trinity.data import benchmarks
from trinity.data.chat import CHAT_TOKENS
from trinity.data.fim import END, MIDDLE, PREFIX, SPECIAL_TOKENS, SUFFIX, split_middle
from trinity.data.tokenize import read_texts, train_tokenizer
from trinity.env import find_input

FOLDER = OUTPUT / "tokens2"
GROUP = 1000  # documents turned into tokens at once; the tokenizer spreads them over all CPUs


def english_pages(path: Path) -> Iterator[tuple[str, str]]:
    """(id, text) of every page in one FineWeb-Edu parquet file, a few at a time."""
    import pyarrow.parquet as pq  # preinstalled on Kaggle

    for batch in pq.ParquetFile(path).iter_batches(batch_size=1000, columns=["id", "text"]):
        yield from zip(batch.column("id").to_pylist(), batch.column("text").to_pylist())


def is_val(key: str, per_thousand: int = 2) -> bool:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % 1000 < per_thousand


class EnglishFilter:
    """Drops short pages, and pages with code that share 10 words in a row with a benchmark.

    Checking every page would take hours; only pages that contain code ("def ") can hold a
    HumanEval or MBPP solution, and those are few.
    """

    def __init__(self, forbidden: set, cfg: MixConfig, counts: Counter):
        self.forbidden, self.cfg, self.counts = forbidden, cfg, counts

    def keep(self, text: str) -> bool:
        if len(text) < self.cfg.min_chars:
            self.counts["english_too_short"] += 1
            return False
        n = PrepareConfig().ngram_words
        if "def " in text and not self.forbidden.isdisjoint(benchmarks.ngrams(text, n)):
            self.counts["english_benchmark_overlap"] += 1
            return False
        return True


class Stream:
    """An iterator that takes back items it handed out, to hand them out again first."""

    def __init__(self, items: Iterable[str]):
        self.items, self.returned = iter(items), []

    def __iter__(self) -> "Stream":
        return self

    def __next__(self) -> str:
        return self.returned.pop() if self.returned else next(self.items)

    def put_back(self, items: list[str]) -> None:
        self.returned.extend(reversed(items))


def write_documents(
    tok,
    texts: Iterable[str],
    f: BinaryIO,
    limit: int,
    fim_fraction: float = 0.0,
    rng: random.Random | None = None,
) -> tuple[int, int]:
    """Append documents to f, each ending in <|endoftext|>, until `limit` tokens are written.

    A share of them (fim_fraction) is written in fill-in-the-middle order, as in version 1.
    Documents are read GROUP at a time. Those not needed once the limit is reached go back
    into `texts` if it is a Stream, so the next call starts with them.
    Returns (tokens written, documents written).
    """
    rng = rng or random.Random(0)
    ids = {special: tok.token_to_id(special) for special in SPECIAL_TOKENS}
    total = documents = 0
    texts = iter(texts)
    while total < limit and (batch := list(itertools.islice(texts, GROUP))):
        parts, is_fim = [], []
        for text in batch:
            is_fim.append(rng.random() < fim_fraction)
            parts.extend(split_middle(text, rng) if is_fim[-1] else [text])
        encoded = iter(tok.encode_batch(parts, add_special_tokens=False))
        rows = []
        for i, fim in enumerate(is_fim):
            if fim:
                before, middle, after = (next(encoded).ids for _ in range(3))
                row = [ids[PREFIX], *before, ids[SUFFIX], *after, ids[MIDDLE], *middle]
            else:
                row = next(encoded).ids
            rows.append(row + [ids[END]])
            total += len(rows[-1])
            documents += 1
            if total >= limit:
                if isinstance(texts, Stream):
                    texts.put_back(batch[i + 1 :])
                break
        np.fromiter(itertools.chain.from_iterable(rows), dtype=np.uint16).tofile(f)
    return total, documents


def download(cfg: MixConfig, name: str, folder: Path) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(cfg.english_repo, name, repo_type="dataset", local_dir=folder))


def tokenizer_sample(english: Iterable[str], python: Iterable[str], cfg: MixConfig) -> list[str]:
    """English and Python text in the training mix, shuffled, about cfg.tokenizer_bytes."""

    def take(texts: Iterable[str], budget: float) -> list[str]:
        out, used = [], 0
        for text in texts:
            if used >= budget:
                break
            out.append(text)
            used += len(text)
        return out

    sample = take(english, cfg.english_share * cfg.tokenizer_bytes)
    sample += take(python, (1 - cfg.english_share) * cfg.tokenizer_bytes)
    random.Random(cfg.seed).shuffle(sample)
    return sample


def run(
    english_files: Iterable[Path] | Iterator[Path],
    python_train: Path,
    python_val: Path,
    tasks: dict,
    out: Path,
    cfg: MixConfig,
) -> dict:
    """english_files yields local parquet paths; each may be deleted once the next is asked for."""
    out.mkdir(parents=True, exist_ok=True)
    counts: Counter = Counter()
    keep = EnglishFilter(benchmarks.benchmark_ngrams(tasks, PrepareConfig().ngram_words), cfg, counts)
    files = iter(english_files)
    first = next(files)
    run_started = started = time.time()

    # ---------------------------------------------------------------- 1. the tokenizer
    sample = tokenizer_sample(
        (t for _, t in english_pages(first) if len(t) >= cfg.min_chars), read_texts(python_train), cfg
    )
    tok = train_tokenizer(
        iter(sample),
        TokenizerConfig(vocab_size=cfg.vocab_size, train_bytes=cfg.tokenizer_bytes),
        special_tokens=SPECIAL_TOKENS + CHAT_TOKENS,
    )
    tok.save(str(out / "tokenizer.json"))
    del sample
    print(f"Tokenizer trained in {(time.time() - started) / 60:.0f} min", flush=True)

    # ---------------------------------------------------------------- 2. validation
    en_val_budget = int(cfg.val_tokens * cfg.english_share)
    py_val_budget = cfg.val_tokens - en_val_budget
    en_val_texts: list[str] = []

    def english_train() -> Iterator[str]:
        """Pages for training; pages chosen for validation are set aside on the way."""
        used = 0
        for path in itertools.chain([first], files):
            counts["english_files"] += 1
            for key, text in english_pages(path):
                counts["english_pages_read"] += 1
                if not keep.keep(text):
                    continue
                if is_val(key, cfg.val_per_thousand):
                    if used < en_val_budget:
                        en_val_texts.append(text)
                        used += len(text) // 4  # rough tokens, enough to stop collecting
                    continue  # never train on a validation page
                yield text
            path.unlink(missing_ok=True)

    # ---------------------------------------------------------------- 3. training tokens
    # English and Python take turns: 70 million English tokens, then 30 million Python, and
    # so on. If time runs short, the file ends after a whole turn and still has the 70/30 mix.
    started = time.time()
    rng = random.Random(cfg.seed)
    english, python = Stream(english_train()), Stream(read_texts(python_train))
    en_tokens = py_tokens = en_docs = py_docs = 0
    turns = max(1, math.ceil((cfg.english_tokens + cfg.python_tokens) / cfg.chunk_tokens))
    stopped = ""
    with open(out / "train.bin", "wb") as f:
        for turn in range(1, turns + 1):
            n, d = write_documents(tok, english, f, cfg.english_tokens * turn // turns - en_tokens)
            en_tokens, en_docs = en_tokens + n, en_docs + d
            n, d = write_documents(
                tok, python, f, cfg.python_tokens * turn // turns - py_tokens, cfg.fim_fraction, rng
            )
            py_tokens, py_docs = py_tokens + n, py_docs + d
            hours = (time.time() - run_started) / 3600
            per_turn = (time.time() - started) / 3600 / turn
            print(f"{turn}/{turns}: {en_tokens / 1e9:.2f}B English, {py_tokens / 1e9:.2f}B Python, "
                  f"{hours:.1f} h, about {per_turn * (turns - turn):.1f} h left", flush=True)  # fmt: skip
            if en_tokens < cfg.english_tokens * turn // turns:
                stopped = "the English files ran out"
            elif py_tokens < cfg.python_tokens * turn // turns:
                stopped = "the Python files ran out"
            elif turn < turns and hours + per_turn > cfg.max_hours:
                stopped = f"stopping before Kaggle's time limit ({cfg.max_hours} h)"
            if stopped:
                print(f"WARNING: {stopped}. Keeping {en_tokens + py_tokens:,} tokens.", flush=True)
                break

    with open(out / "val_en.bin", "wb") as f:
        en_val = write_documents(tok, en_val_texts, f, en_val_budget)[0]
    with open(out / "val_py.bin", "wb") as f:
        py_val = write_documents(tok, read_texts(python_val), f, py_val_budget)[0]
    with open(out / "val.bin", "wb") as f:  # both parts, one after the other
        for part in ("val_en.bin", "val_py.bin"):
            f.write((out / part).read_bytes())

    # How many characters one token holds on average: a larger number means a tokenizer that
    # suits that kind of text better.
    chars = {
        name: round(sum(map(len, texts)) / max(1, sum(len(e.ids) for e in tok.encode_batch(texts))), 2)
        for name, texts in (
            ("english", en_val_texts[:200]),
            ("python", list(itertools.islice(read_texts(python_val), 200))),
        )
    }
    manifest = {
        "english_source": cfg.english_repo,
        "english_license": "ODC-By",
        "python_source": "v1 clean Stack-Edu Python (see the v1 data notebook manifest)",
        "config": asdict(cfg),
        "vocab_size": tok.get_vocab_size(),
        "tokens": {"train": en_tokens + py_tokens, "english": en_tokens, "python": py_tokens,
                   "val_en": en_val, "val_py": py_val},  # fmt: skip
        "documents": {"english": en_docs, "python": py_docs},
        "english_share": round(en_tokens / max(1, en_tokens + py_tokens), 3),
        "chars_per_token": chars,
        "counts": dict(counts),
        "stopped_early": stopped,
        "hours": round((time.time() - run_started) / 3600, 2),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    cfg = MixConfig()
    if os.environ.get("TRINITY_TRIAL"):  # minutes, not hours: check speed and quality first
        cfg = replace(cfg, english_files=cfg.english_files[:1], english_tokens=60_000_000,
                      python_tokens=25_000_000, tokenizer_bytes=60_000_000)  # fmt: skip
    clean = find_input("clean/train.jsonl.gz").parent
    found = find_input("benchmarks.json")
    tasks = json.loads(found.read_text(encoding="utf-8"))
    if found.resolve() != (OUTPUT / "benchmarks.json").resolve():
        shutil.copy2(found, OUTPUT / "benchmarks.json")  # the training notebook looks for it

    folder = Path(tempfile.mkdtemp(prefix="fineweb-"))

    def english_files() -> Iterator[Path]:
        for name in cfg.english_files:
            started = time.time()
            path = download(cfg, name, folder)
            print(f"Downloaded {name} in {time.time() - started:.0f}s", flush=True)
            yield path

    started = time.time()
    result = run(english_files(), clean / "train.jsonl.gz", clean / "val.jsonl.gz", tasks, FOLDER, cfg)
    shutil.rmtree(folder, ignore_errors=True)
    print(json.dumps({k: v for k, v in result.items() if k != "config"}, indent=2))
    print(f"Done in {(time.time() - started) / 3600:.1f} hours")


if __name__ == "__main__":
    main()
