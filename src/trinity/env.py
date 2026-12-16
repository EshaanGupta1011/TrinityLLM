"""Where are we running?"""

import os
from pathlib import Path


def on_kaggle() -> bool:
    """True inside a Kaggle notebook.

    Checking only that /kaggle/working exists is not enough: on Windows that path
    resolves to C:\\kaggle\\working, which can exist on a normal PC.
    """
    if os.environ.get("TRINITY_LOCAL"):  # set by the tests
        return False
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return True
    return os.name == "posix" and Path("/kaggle/working").is_dir()


def find_inputs(pattern: str) -> list[Path]:
    """Find files in our output folder and in everything attached to the Kaggle notebook.

    Searching means we need no hardcoded /kaggle/input/... paths, which change with the
    name of every notebook or dataset you attach.
    """
    roots = [Path("/kaggle/working"), Path("/kaggle/input")] if on_kaggle() else [Path("local")]
    return [p for root in roots if root.is_dir() for p in sorted(root.rglob(pattern))]


def find_input(pattern: str) -> Path:
    found = find_inputs(pattern)
    if not found:
        raise FileNotFoundError(f"{pattern} not found. Did you attach the data notebook's output?")
    return found[0]
