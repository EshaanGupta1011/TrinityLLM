"""Train/val split by repository.

Files in one repo share names, helpers and style. Splitting by file would put near
relatives on both sides, and validation loss would look better than it really is.
"""

import hashlib

from trinity.config import SplitConfig


def split_of(repo: str, cfg: SplitConfig = SplitConfig()) -> str:
    """Return "train" or "val". Depends only on the repo name, so it never drifts."""
    key = f"{cfg.salt}:{repo.strip().lower()}".encode()
    value = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big") / 2**64
    return "val" if value < cfg.val_fraction else "train"
