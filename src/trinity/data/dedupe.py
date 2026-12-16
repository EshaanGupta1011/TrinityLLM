"""Exact and near duplicate removal.

Duplicates waste compute, push the model towards memorising, and leak training files
into validation. Exact copies are found by hash. Near copies (a changed licence header,
a renamed variable) are found with MinHash:

1. Describe a file by its set of 5-word shingles.
2. Compress the set to a short signature. For each of 128 random hash functions keep the
   minimum over the set. The chance that two files agree in one slot equals their Jaccard
   similarity, so the share of matching slots estimates it.
3. Cut the signature into bands. Files sharing a whole band become candidates, so we
   never compare every file with every other file.
"""

import hashlib
import re
import zlib

import numpy as np

from trinity.config import DedupeConfig

_WORD = re.compile(r"\w+")


def content_hash(source: str) -> bytes:
    """Hash that ignores trailing spaces, blank lines and line ending style."""
    normal = "\n".join(s for s in map(str.rstrip, source.splitlines()) if s)
    return hashlib.blake2b(normal.encode("utf-8", "surrogatepass"), digest_size=16).digest()


class Deduper:
    """Streaming deduper: the first copy seen is kept, later copies are reported.

    Feed files best first if you want the best copy of each cluster to survive.
    """

    def __init__(self, cfg: DedupeConfig = DedupeConfig()):
        self.cfg = cfg
        size = cfg.bands * cfg.rows
        rng = np.random.default_rng(cfg.seed)
        # Multiply-shift hashing: h(x) = top 32 bits of (a*x + b) mod 2**64, a odd.
        self._a = rng.integers(0, 2**64, size, dtype=np.uint64) | np.uint64(1)
        self._b = rng.integers(0, 2**64, size, dtype=np.uint64)
        self._exact: set[bytes] = set()
        self._signatures: list[np.ndarray] = []
        self._buckets: list[dict[bytes, list[int]]] = [{} for _ in range(cfg.bands)]

    def signature(self, source: str) -> np.ndarray:
        words = _WORD.findall(source)
        k = self.cfg.shingle_words
        shingles = {" ".join(words[i : i + k]) for i in range(max(1, len(words) - k + 1))}
        # crc32, not hash(): Python salts hash() per process, which breaks reproducibility.
        x = np.fromiter(
            (zlib.crc32(s.encode("utf-8", "surrogatepass")) for s in shingles),
            dtype=np.uint64,
            count=len(shingles),
        )
        hashed = (x[:, None] * self._a + self._b) >> np.uint64(32)
        return hashed.min(axis=0).astype(np.uint32)

    def check(self, source: str) -> str | None:
        """Return "exact_duplicate", "near_duplicate", or None. None also registers the file."""
        digest = content_hash(source)
        if digest in self._exact:
            return "exact_duplicate"

        sig = self.signature(source)
        keys = [band.tobytes() for band in sig.reshape(self.cfg.bands, self.cfg.rows)]
        candidates = {
            i for bucket, key in zip(self._buckets, keys) for i in bucket.get(key, ())
        }
        for i in candidates:
            if np.mean(self._signatures[i] == sig) >= self.cfg.threshold:
                return "near_duplicate"

        self._exact.add(digest)
        for bucket, key in zip(self._buckets, keys):
            bucket.setdefault(key, []).append(len(self._signatures))
        self._signatures.append(sig)
        return None
