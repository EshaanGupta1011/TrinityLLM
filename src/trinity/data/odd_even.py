"""S0 smoke test data: lines such as "4821 odd". Token ids are plain byte values.

If the training loop works, a tiny model learns this within minutes on a CPU. If it does
not, something is broken, and we find out before spending any GPU time.
"""

from pathlib import Path

import numpy as np
import torch

from trinity.config import OUTPUT

FOLDER = OUTPUT / "odd_even"
NUMBERS = range(1000, 10_000)
VAL_NUMBERS = 1000


def split_numbers(seed: int = 1337) -> tuple[np.ndarray, np.ndarray]:
    """Return (train, val). Val numbers never appear in training."""
    numbers = np.random.default_rng(seed).permutation(np.array(NUMBERS))
    return numbers[VAL_NUMBERS:], numbers[:VAL_NUMBERS]


def to_tokens(numbers: np.ndarray) -> np.ndarray:
    text = "".join(f"{n} {'odd' if n % 2 else 'even'}\n" for n in numbers)
    return np.frombuffer(text.encode(), dtype=np.uint8).astype(np.uint16)


def write(folder: Path = FOLDER) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, numbers in zip(("train", "val"), split_numbers()):
        to_tokens(numbers).tofile(folder / f"{name}.bin")


@torch.no_grad()
def accuracy(model, numbers: np.ndarray) -> float:
    """Show the model "4821 " and check that it ranks the right word's first letter higher."""
    prompts = [list(f"{n} ".encode()) for n in numbers]
    tokens = torch.tensor(prompts, device=next(model.parameters()).device)
    last = model(tokens)[0][:, -1]
    says_odd = (last[:, ord("o")] > last[:, ord("e")]).cpu().numpy()
    return float((says_odd == (numbers % 2 == 1)).mean())

