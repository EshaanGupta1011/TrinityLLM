"""Run folders and checkpoints.

A run folder holds everything needed to repeat or resume a run: run_N.json (config, code
hash, data hash, seed, versions), metrics.jsonl, samples/ and the checkpoints.
"""

import hashlib
import json
import os
import platform
import re
import secrets
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import torch

from trinity.config import OUTPUT, TrainConfig
from trinity.env import find_inputs


def new_run_id(stage: str) -> str:
    return f"{stage}-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"


def code_hash() -> str:
    """Hash of our source files. Unlike a git hash, it also notices uncommitted edits."""
    digest = hashlib.sha256()
    root = Path(__file__).parent
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:16]


def git_commit() -> str | None:
    """Read the commit from the .git folder, without needing the git program."""
    git = Path(__file__).parents[2] / ".git"
    try:
        head = (git / "HEAD").read_text().strip()
        if not head.startswith("ref: "):
            return head
        ref = head.removeprefix("ref: ")
        if (git / ref).exists():
            return (git / ref).read_text().strip()
        match = re.search(rf"^(\w+) {re.escape(ref)}$", (git / "packed-refs").read_text(), re.M)
        return match[1] if match else None
    except OSError:
        return None


def start_run(cfg: TrainConfig, run_id: str, data_manifest: dict | None, world_size: int) -> Path:
    folder = OUTPUT / "runs" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    info = {
        "run_id": run_id,
        "config": asdict(cfg),
        "seed": cfg.seed,
        "code_hash": code_hash(),
        "git_commit": git_commit(),
        "data_sha256": (data_manifest or {}).get("sha256"),
        "world_size": world_size,
        "versions": {"python": platform.python_version(), "torch": torch.__version__},
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    }
    # One file per session, named by time, so a resumed run keeps a record of each session.
    name = f"run_{time.strftime('%Y%m%d-%H%M%S')}.json"
    (folder / name).write_text(json.dumps(info, indent=2), encoding="utf-8")
    return folder


def _step_of(path: Path) -> int:
    return int(path.stem.split("_")[1])


def save_checkpoint(folder: Path, state: dict, keep: int = 2) -> None:
    """Write step_N.pt, then remove all but the newest `keep`.

    The file gets its final name only once it is complete, so a session that dies while
    saving can never leave a broken checkpoint that looks fine.
    """
    path = folder / f"step_{state['step']}.pt"
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)
    for old in sorted(folder.glob("step_*.pt"), key=_step_of)[:-keep]:
        old.unlink()


def save_best(folder: Path, model_state: dict, info: dict) -> None:
    """Weights only: this file is for using the model, not for resuming."""
    temporary = folder / "best.tmp"
    torch.save({"model": model_state, **info}, temporary)
    os.replace(temporary, folder / "best.pt")


def latest_checkpoint(stage: str) -> Path | None:
    """Newest checkpoint of this stage, here or in an attached earlier session."""
    found = [p for p in find_inputs("step_*.pt") if p.parent.name.rsplit("-", 3)[0] == stage]
    return max(found, key=_step_of, default=None)


def export_best(run_folder: Path, tokenizer: Path | None = None) -> Path:
    """Copy the files needed to use the model into one small folder, ready to download."""
    out = OUTPUT / "export" / run_folder.name
    out.mkdir(parents=True, exist_ok=True)
    files = [run_folder / "best.pt", run_folder / "metrics.jsonl", *run_folder.glob("run_*.json")]
    tokenizers = [tokenizer] if tokenizer else find_inputs("tokens/tokenizer.json")[:1]
    for path in [*files, *tokenizers]:
        if path.exists():
            shutil.copy2(path, out / path.name)
    return out
