"""Feed batches from one long file of token ids.

A token file is a flat list of uint16 numbers (2 bytes each, ids up to 65,535). np.memmap
reads only the parts we touch, so a file much larger than RAM is fine.

The file is cut into windows, and every epoch visits them all once in a new random order.
A packed file (S4) was already cut into windows of seq_len + 1 tokens, and a second file of
0/1 flags says which tokens to learn. Targets of the others become -100, which the loss skips.
The batch depends only on (seed, step, rank), so resuming at step N gives exactly the
batches that an uninterrupted run would have seen. Nothing else has to be saved.
"""

from pathlib import Path

import numpy as np
import torch


def read_once(path: str | Path, chunk: int = 64 * 2**20) -> None:
    """Read the whole file once, from start to end, and throw the bytes away.

    The operating system keeps what was read in spare RAM (its "page cache"). Training then
    reads random windows from RAM instead of from disk. On Kaggle each random read of a
    file that is not cached yet is slow: S2-dense started at 11,000 tokens/sec and only
    reached 140,000 once most of the file had been touched. Reading in order is quick.
    """
    buffer = bytearray(chunk)
    with open(path, "rb", buffering=0) as f:
        while f.readinto(buffer):
            pass


class TokenLoader:
    def __init__(
        self,
        path: str | Path,
        seq_len: int,
        batch_size: int,
        seed: int = 1337,
        rank: int = 0,
        world_size: int = 1,
        packed: bool = False,
    ):
        path = Path(path)
        self.tokens = np.memmap(path, dtype=np.uint16, mode="r")
        self.learn = None
        if packed:
            mask = path.with_name(f"{path.stem}_mask.bin")
            self.learn = np.memmap(mask, dtype=np.uint8, mode="r")
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        # Plain windows overlap by one token, because targets are shifted by one.
        self.stride = seq_len + 1 if packed else seq_len
        self.n_windows = (len(self.tokens) - (0 if packed else 1)) // self.stride
        self.steps_per_epoch = self.n_windows // (batch_size * world_size)
        if self.steps_per_epoch == 0:
            raise ValueError(f"{path} is too small for one batch")
        self._epoch = -1
        self._order = np.empty(0, dtype=np.int64)

    def batch(self, step: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (tokens, targets), each (batch_size, seq_len). Targets are one token ahead."""
        epoch, step_in_epoch = divmod(step, self.steps_per_epoch)
        if epoch != self._epoch:
            self._order = np.random.default_rng((self.seed, epoch)).permutation(self.n_windows)
            self._epoch = epoch
        first = (step_in_epoch * self.world_size + self.rank) * self.batch_size
        starts = self._order[first : first + self.batch_size] * self.stride
        rows = np.stack([self.tokens[s : s + self.seq_len + 1] for s in starts]).astype(np.int64)
        data = torch.from_numpy(rows)
        targets = data[:, 1:].clone()
        if self.learn is not None:
            learn = np.stack([self.learn[s + 1 : s + self.seq_len + 1] for s in starts])
            targets[torch.from_numpy(learn == 0)] = -100
        return data[:, :-1], targets
