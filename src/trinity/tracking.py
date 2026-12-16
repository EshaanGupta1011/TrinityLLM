"""Log metrics to a file always, and to Weights & Biases when it is installed.

With a WANDB_API_KEY the curves are live. Without one, W&B runs offline and writes to the
run folder; upload that later with `wandb sync`.
"""

import json
import os
import time
from dataclasses import asdict
from pathlib import Path

from trinity.config import ModelConfig, TrainConfig

T4_FP16_FLOPS = 65e12  # NVIDIA's peak figure for one T4


def active_params(cfg: ModelConfig, n_params: int) -> int:
    """Parameters one token really uses. Experts that were not picked cost nothing."""
    if cfg.n_experts == 1:
        return n_params
    idle = cfg.n_experts - cfg.experts_per_token
    return n_params - cfg.n_layers * idle * 3 * cfg.dim * cfg.mlp_hidden


def flops_per_token(cfg: ModelConfig, n_params: int, seq_len: int) -> float:
    """Training cost of one token: 6 x active parameters, plus the attention matrix."""
    return 6 * active_params(cfg, n_params) + 12 * cfg.n_layers * cfg.dim * seq_len


class Tracker:
    def __init__(self, folder: Path, cfg: TrainConfig):
        self.file = open(folder / "metrics.jsonl", "a", encoding="utf-8")
        self.wandb = None
        try:
            import wandb
        except ImportError:
            return
        self.wandb = wandb.init(
            project="trinity",
            id=folder.name,
            name=folder.name,
            resume="allow",
            config=asdict(cfg),
            dir=str(folder),
            mode="online" if os.environ.get("WANDB_API_KEY") else "offline",
        )

    def log(self, step: int, **metrics: float) -> None:
        self.file.write(json.dumps({"step": step, "time": time.time(), **metrics}) + "\n")
        self.file.flush()
        if self.wandb:
            self.wandb.log(metrics, step=step)
        shown = " | ".join(f"{name} {value:.4g}" for name, value in metrics.items())
        print(f"step {step:>6} | {shown}", flush=True)

    def close(self) -> None:
        self.file.close()
        if self.wandb:
            self.wandb.finish()
