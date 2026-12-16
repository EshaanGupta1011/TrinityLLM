"""Feed batches from one long file of token ids.

A token file is a flat list of uint16 numbers (2 bytes each, ids up to 65,535). np.memmap
reads only the parts we touch, so a file much larger than RAM is fine.

The file is cut into windows, and every epoch visits them all once in a new random order.
The batch depends only on (seed, step, rank), so resuming at step N gives exactly the
batches that an uninterrupted run would have seen. Nothing else has to be saved.
"""

from pathlib import Path

import numpy as np
import torch


class TokenLoader:
    def __init__(
        self,
        path: str | Path,
        seq_len: int,
        batch_size: int,
        seed: int = 1337,
        rank: int = 0,
        world_size: int = 1,
    ):
        self.tokens = np.memmap(path, dtype=np.uint16, mode="r")
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        # One extra token at the end, because targets are shifted by one.
        self.n_windows = (len(self.tokens) - 1) // seq_len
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
        starts = self._order[first : first + self.batch_size] * self.seq_len
        rows = np.stack([self.tokens[s : s + self.seq_len + 1] for s in starts]).astype(np.int64)
        data = torch.from_numpy(rows)
        return data[:, :-1], data[:, 1:]
