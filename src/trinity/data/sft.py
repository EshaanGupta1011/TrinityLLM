"""Instruction data for S4: pairs of (request, code), so the model learns to answer requests.

    python -m trinity.data.sft      on Kaggle (CPU, a few minutes). Needs the data notebook attached.

Source: bigcode/self-oss-instruct-sc2-exec-filter-50k (license ODC-By: free to use if the source
is named). About 50,000 requests that StarCoder2 wrote for itself, each with an answer whose code
was run and checked. An answer is some prose plus a Python code block. We keep only the first
code block: Trinity learned code, not prose.

Every example becomes one piece of text, the same at training time and when you ask:

    # Request:
    # Write a function that returns True if n is even.
    # Answer:
    def is_even(n):
        return n % 2 == 0
    <|endoftext|>

The model learns only from the answer and the end marker. The request is context: learning to
write requests would spend the small model's capacity on the wrong thing.

The request and the answer are tokenized separately, both here and when you ask, so the model
always sees the same tokens at the seam (see evaluate.complete for why that matters).

Examples are packed several to a window of seq_len + 1 tokens, so little space is wasted on
padding. An example that does not fit in one window is dropped.
"""

import hashlib
import json
import random
import re
import shutil
import time
from pathlib import Path

import numpy as np

from trinity.config import OUTPUT, PrepareConfig
from trinity.data import benchmarks
from trinity.data.fim import END
from trinity.env import find_input
from trinity.generate import generate

SOURCE = ("bigcode/self-oss-instruct-sc2-exec-filter-50k", "data/train-00000-of-00001.parquet")
FOLDER = OUTPUT / "sft"
VAL_PERCENT = 2
_CODE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)

# Ten fixed requests, to read how the answers improve during training.
REQUESTS = [
    "give me a code for python odd even",
    "Write a function that returns the sum of a list of numbers.",
    "Write a function that checks whether a string is a palindrome.",
    "Write a function that returns the factorial of n.",
    "Write a function that counts how often each word appears in a text.",
    "Write a function that returns the n-th Fibonacci number.",
    "Write a function that reads a JSON file and returns its contents.",
    "Write a function that removes duplicates from a list but keeps the order.",
    "Write a class Stack with push, pop and is_empty methods.",
    "Write a function that checks whether a number is prime.",
]


def prompt_text(request: str) -> str:
    """The request as Python comments, followed by the line where the answer starts."""
    lines = request.strip().splitlines() or [""]
    return "# Request:\n" + "".join(f"# {line}".rstrip() + "\n" for line in lines) + "# Answer:\n"


def extract_code(response: str) -> str | None:
    """The first Python code block of an answer, or None if there is none."""
    match = _CODE.search(response)
    code = match[1].strip("\n") if match else ""
    return code + "\n" if code.strip() else None


def encode(tok, request: str, code: str) -> tuple[list[int], list[int]]:
    """(token ids, learn flags). Flag 1 marks the answer and the end marker."""
    prompt = tok.encode(prompt_text(request), add_special_tokens=False).ids
    answer = [*tok.encode(code, add_special_tokens=False).ids, tok.token_to_id(END)]
    return prompt + answer, [0] * len(prompt) + [1] * len(answer)


def pack(examples: list[tuple[list[int], list[int]]], width: int, pad: int):
    """Fill windows of `width` tokens with whole examples. Returns (tokens, learn) arrays.

    Example with width 8: examples of 3 and 4 tokens share one window, plus 1 padding token.
    Padding is never learned.
    """
    rows, flags, row, flag = [], [], [], []
    for ids, learn in examples:
        if len(row) + len(ids) > width:
            rows.append(row + [pad] * (width - len(row)))
            flags.append(flag + [0] * (width - len(flag)))
            row, flag = [], []
        row, flag = row + ids, flag + learn
    if row:
        rows.append(row + [pad] * (width - len(row)))
        flags.append(flag + [0] * (width - len(flag)))
    return np.array(rows, dtype=np.uint16), np.array(flags, dtype=np.uint8)


def is_val(request: str) -> bool:
    digest = hashlib.sha256(request.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % 100 < VAL_PERCENT


def build(rows, tok, out: Path, seq_len: int, forbidden: set, seed: int = 1337) -> dict:
    """Write {train,val}.bin and {train,val}_mask.bin to out. Returns the counts."""
    width = seq_len + 1
    n = PrepareConfig().ngram_words
    counts = {"rows": 0, "no_code": 0, "benchmark_overlap": 0, "too_long": 0}
    split = {"train": [], "val": []}
    for request, response in rows:
        counts["rows"] += 1
        code = extract_code(response)
        if code is None:
            counts["no_code"] += 1
            continue
        if not forbidden.isdisjoint(benchmarks.ngrams(f"{request}\n{code}", n)):
            counts["benchmark_overlap"] += 1
            continue
        ids, learn = encode(tok, request, code)
        if len(ids) > width:
            counts["too_long"] += 1
            continue
        split["val" if is_val(request) else "train"].append((ids, learn))

    out.mkdir(parents=True, exist_ok=True)
    for name, examples in split.items():
        random.Random(seed).shuffle(examples)
        tokens, learn = pack(examples, width, tok.token_to_id(END))
        tokens.tofile(out / f"{name}.bin")
        learn.tofile(out / f"{name}_mask.bin")
        counts[f"{name}_examples"] = len(examples)
        counts[f"{name}_windows"] = len(tokens)
        counts[f"{name}_answer_tokens"] = int(learn.sum())
    counts["used_share_of_windows"] = round(
        sum(len(ids) for ids, _ in split["train"]) / max(1, counts["train_windows"] * width), 3
    )
    return counts


def answer(model, tok, requests: list[str], max_new: int = 256) -> list[str]:
    """The model's code for each request. It stops at the end marker it learned to write."""
    prompts = [tok.encode(prompt_text(r), add_special_tokens=False).ids for r in requests]
    return [tok.decode(o) for o in generate(model, prompts, max_new, tok.token_to_id(END))]


def write_samples(model, tok, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    texts = [prompt_text(r) + a for r, a in zip(REQUESTS, answer(model, tok, REQUESTS))]
    path.write_text("\n\n".join(f"{'=' * 60}\n{t}" for t in texts), encoding="utf-8")


def run(out: Path = FOLDER, seq_len: int = 1024) -> dict:
    import pandas as pd  # preinstalled on Kaggle
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    tokens = find_input("tokens/tokenizer.json").parent
    tok = Tokenizer.from_file(str(tokens / "tokenizer.json"))
    tasks = json.loads(find_input("benchmarks.json").read_text(encoding="utf-8"))
    forbidden = benchmarks.benchmark_ngrams(tasks, PrepareConfig().ngram_words)

    frame = pd.read_parquet(
        hf_hub_download(SOURCE[0], SOURCE[1], repo_type="dataset"),
        columns=["instruction", "response"],
    )
    counts = build(zip(frame["instruction"], frame["response"]), tok, out, seq_len, forbidden)
    shutil.copy2(tokens / "tokenizer.json", out / "tokenizer.json")  # train.py looks for it here
    manifest = {"source": SOURCE[0], "license": "ODC-By", "seq_len": seq_len, **counts}
    manifest["vocab_size"] = tok.get_vocab_size()
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Three examples exactly as the model will see them, to check by eye.
    window = np.fromfile(out / "train.bin", dtype=np.uint16)[: seq_len + 1].tolist()
    print(tok.decode(window, skip_special_tokens=False).replace(END, f"{END}\n")[:3000])
    return manifest


if __name__ == "__main__":
    started = time.time()
    print(json.dumps(run(), indent=2))
    print(f"Done in {(time.time() - started) / 60:.1f} minutes")
