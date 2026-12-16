"""Turn the raw dataset into clean train and val text. Run on Kaggle, in a CPU session.

    python -m trinity.data.prepare

Each file goes through: hard filters -> quality score -> benchmark overlap -> dedupe ->
train or val by repo. Shards are downloaded one at a time and removed after use, so the
disk never holds the whole dataset. Output in OUTPUT/clean: train.jsonl.gz, val.jsonl.gz
and manifest.json.
"""

import gzip
import hashlib
import itertools
import json
import os
import tempfile
import time
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import asdict, replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from trinity.config import (
    OUTPUT, DedupeConfig, FilterConfig, PrepareConfig, QualityConfig, SplitConfig,
)  # fmt: skip
from trinity.data import benchmarks, synthetic
from trinity.data.dedupe import Deduper
from trinity.data.filters import reject_reason
from trinity.data.quality import quality_score
from trinity.data.split import split_of

_forbidden: set = set()  # benchmark n-grams, filled in each worker process
_cfg = PrepareConfig()


def _start_worker(forbidden: set, cfg: PrepareConfig) -> None:
    global _forbidden, _cfg
    _forbidden, _cfg = forbidden, cfg


def analyse(line: bytes) -> dict:
    """Everything that looks at one file alone, so it can run in parallel."""
    row = json.loads(line)
    text = row["text"]
    reason, tree = reject_reason(text)
    if reason:
        return {"reason": reason}
    if not _forbidden.isdisjoint(benchmarks.ngrams(text, _cfg.ngram_words)):
        return {"reason": "benchmark_overlap"}
    edu = min(max(row["score"] / 5, 0.0), 1.0)
    w = _cfg.edu_weight
    return {
        "reason": None,
        "score": (1 - w) * quality_score(text, tree) + w * edu,
        "text": text,
        "repo": row["metadata"]["repo_name"],
        "license": row["metadata"]["license"] or ",".join(row["metadata"]["detected_licenses"]),
    }


def download_lines(cfg: PrepareConfig) -> Iterator[bytes]:
    from huggingface_hub import hf_hub_download

    for shard in cfg.shards:
        with tempfile.TemporaryDirectory() as folder:  # removed again after this shard
            name = cfg.file_pattern.format(shard)
            path = hf_hub_download(cfg.dataset, name, repo_type="dataset", local_dir=folder)
            print(f"{time.strftime('%H:%M:%S')} reading {name}", flush=True)
            with gzip.open(path, "rb") as f:
                yield from f


def analyse_all(pool, lines: Iterable[bytes], group: int = 20_000) -> Iterator[dict]:
    """Like pool.imap, but in groups: imap alone would read the whole dataset into memory."""
    lines = iter(lines)
    while chunk := list(itertools.islice(lines, group)):
        yield from pool.imap(analyse, chunk, chunksize=64)


def select(files: Iterable[dict], cfg: PrepareConfig, counts: Counter) -> Iterator[dict]:
    """Drop rejected files and low scores. The cutoff comes from the first files seen."""

    def passed() -> Iterator[dict]:
        for f in files:
            counts["seen"] += 1
            if f["reason"]:
                counts[f["reason"]] += 1
            else:
                yield f

    stream = passed()
    first = list(itertools.islice(stream, cfg.calibration_files))
    if not first:
        raise ValueError("no file passed the filters")
    cutoff = float(np.quantile([f["score"] for f in first], 1 - cfg.keep_fraction))
    counts["score_cutoff_x1000"] = round(cutoff * 1000)
    for f in itertools.chain(first, stream):
        if f["score"] >= cutoff:
            yield f
        else:
            counts["low_quality"] += 1


def run(lines: Iterable[bytes], tasks: dict, out: Path, cfg: PrepareConfig) -> dict:
    started = time.time()
    out.mkdir(parents=True, exist_ok=True)
    counts, licenses, size = Counter(), Counter(), Counter()
    digest = hashlib.sha256()
    deduper = Deduper()
    forbidden = benchmarks.benchmark_ngrams(tasks, cfg.ngram_words)
    made_up = synthetic.generate(cfg.synthetic_files, cfg.seed)
    files = {s: gzip.open(out / f"{s}.jsonl.gz", "wt", encoding="utf-8", compresslevel=3)
             for s in ("train", "val")}  # fmt: skip

    def write(split: str, text: str, source: str) -> None:
        files[split].write(json.dumps({"text": text}) + "\n")
        digest.update(text.encode("utf-8", "surrogatepass"))
        size[split] += len(text.encode("utf-8", "surrogatepass"))
        counts[f"{split}_{source}"] += 1

    # Spread the synthetic files evenly: about one after every `gap` bytes of real code.
    gap = cfg.max_train_bytes / max(1, cfg.synthetic_files)
    next_synthetic = gap
    with Pool(cfg.workers, _start_worker, (forbidden, cfg)) as pool:
        for f in select(analyse_all(pool, lines), cfg, counts):
            duplicate = deduper.check(f["text"])
            if duplicate:
                counts[duplicate] += 1
                continue
            write(split_of(f["repo"]), f["text"], "real")
            licenses[f["license"]] += 1
            while size["train"] >= next_synthetic:
                next_synthetic += gap
                text = next(made_up, None)
                if text and forbidden.isdisjoint(benchmarks.ngrams(text, cfg.ngram_words)):
                    write("train", text, "synthetic")
            if size["train"] >= cfg.max_train_bytes:
                break
            if time.time() - started > cfg.max_minutes * 60:
                counts["stopped_early_by_time_limit"] = 1
                break
    for f in files.values():
        f.close()

    manifest = {
        "source": cfg.dataset,
        "configs": {
            type(c).__name__: asdict(c)
            for c in (cfg, FilterConfig(), QualityConfig(), DedupeConfig(), SplitConfig())
        },
        "counts": dict(counts),
        "bytes": dict(size),
        "licenses": dict(licenses.most_common()),
        "sha256": digest.hexdigest(),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    config = PrepareConfig()
    if os.environ.get("TRINITY_TRIAL"):  # a quick look at speed and quality first
        config = replace(config, shards=config.shards[:1], max_train_bytes=200_000_000)
    started = time.time()
    result = run(download_lines(config), benchmarks.download(), OUTPUT / "clean", config)
    print(json.dumps({k: result[k] for k in ("counts", "bytes")}, indent=2))
    print(f"Done in {(time.time() - started) / 3600:.1f} hours")
