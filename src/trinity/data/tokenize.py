"""Train the tokenizer, then turn the clean text into token files. Run on Kaggle (CPU).

    python -m trinity.data.tokenize

Output in OUTPUT/tokens: tokenizer.json, train.bin, val.bin (uint16) and manifest.json.
"""

import gzip
import itertools
import json
import random
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from trinity.config import OUTPUT, TokenizerConfig
from trinity.data.fim import END, MIDDLE, PREFIX, SPECIAL_TOKENS, SUFFIX, split_middle
from trinity.env import find_input


def read_texts(path: Path) -> Iterator[str]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)["text"]


def train_tokenizer(
    texts: Iterator[str], cfg: TokenizerConfig, special_tokens: list[str] = SPECIAL_TOKENS
) -> Tokenizer:
    """Byte-level BPE: start from 256 bytes and keep merging the most common pair.

    The special tokens get the first ids, in the order given, and are never split.
    """

    def limited() -> Iterator[str]:
        used = 0
        for text in texts:
            yield text
            used += len(text)
            if used >= cfg.train_bytes:
                return

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=cfg.vocab_size,
        special_tokens=special_tokens,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(limited(), trainer)
    return tok


def encode_file(
    tok: Tokenizer, texts: Iterator[str], out: Path, fim_fraction: float, seed: int = 1337
) -> int:
    """Write all texts to one uint16 file, each ending in <|endoftext|>. Returns the count."""
    ids = {name: tok.token_to_id(name) for name in SPECIAL_TOKENS}
    rng = random.Random(seed)
    total = 0
    with open(out, "wb") as f:
        while group := list(itertools.islice(texts, 2000)):
            parts: list[str] = []
            is_fim = []
            for text in group:
                is_fim.append(rng.random() < fim_fraction)
                parts.extend(split_middle(text, rng) if is_fim[-1] else [text])
            encoded = iter(tok.encode_batch(parts, add_special_tokens=False))
            for fim in is_fim:
                if fim:
                    before, middle, after = (next(encoded).ids for _ in range(3))
                    row = [ids[PREFIX], *before, ids[SUFFIX], *after, ids[MIDDLE], *middle]
                else:
                    row = next(encoded).ids
                np.array([*row, ids[END]], dtype=np.uint16).tofile(f)
                total += len(row) + 1
    return total


def run(clean: Path, out: Path, cfg: TokenizerConfig = TokenizerConfig()) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    tok = train_tokenizer(read_texts(clean / "train.jsonl.gz"), cfg)  # train split only
    tok.save(str(out / "tokenizer.json"))
    counts = {
        "train": encode_file(
            tok, read_texts(clean / "train.jsonl.gz"), out / "train.bin", cfg.fim_fraction
        ),
        # Validation stays in normal order so that its loss is easy to interpret.
        "val": encode_file(tok, read_texts(clean / "val.jsonl.gz"), out / "val.bin", 0.0),
    }
    manifest = json.loads((clean / "manifest.json").read_text(encoding="utf-8"))
    manifest["tokens"] = counts
    manifest["vocab_size"] = tok.get_vocab_size()
    manifest["fim_fraction"] = cfg.fim_fraction
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    started = time.time()
    result = run(find_input("clean/manifest.json").parent, OUTPUT / "tokens")
    print(result["tokens"], "vocab", result["vocab_size"])
    print(f"Done in {(time.time() - started) / 3600:.1f} hours")
