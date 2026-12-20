"""All settings in one place. Edit values here; there are no command line flags."""

from dataclasses import dataclass, replace
from pathlib import Path

from trinity.env import on_kaggle


@dataclass(frozen=True)
class FilterConfig:
    """Hard rules. A file that breaks one is dropped."""

    min_chars: int = 100
    max_chars: int = 100_000
    max_line_chars: int = 1_000
    max_mean_line_chars: float = 100.0
    # Share of AST nodes that are plain constants. Ordinary code is far below this;
    # a file that is one big lookup table is close to 1.
    max_constant_ratio: float = 0.5
    min_nodes_for_constant_ratio: int = 200


@dataclass(frozen=True)
class QualityConfig:
    """Weights of the quality score. They sum to 1, so a score is always in [0, 1]."""

    docstrings: float = 0.35
    type_hints: float = 0.20
    function_length: float = 0.20
    comments: float = 0.15
    structure: float = 0.10


@dataclass(frozen=True)
class DedupeConfig:
    """MinHash settings. bands * rows is the signature length.

    Two files with similarity s share at least one band with probability
    1 - (1 - s**rows)**bands. With 16 x 8 that is 61% at s=0.7, 95% at s=0.8
    and over 99% at s=0.85.
    """

    shingle_words: int = 5
    bands: int = 16
    rows: int = 8
    threshold: float = 0.7
    seed: int = 1337


@dataclass(frozen=True)
class SplitConfig:
    val_fraction: float = 0.005
    salt: str = "trinity-split-v1"  # changing this reshuffles the split


@dataclass(frozen=True)
class ModelConfig:
    """Shape of the model. The defaults are the S3 model.

    With 4 experts of hidden size 1024 and 2 used per token, each token does the same
    amount of MLP work as a plain MLP of hidden size 2048. n_experts=1 gives that plain
    MLP instead (set mlp_hidden to 2048), so the two can be compared fairly.
    """

    vocab_size: int = 32_768
    dim: int = 768
    n_layers: int = 14
    n_heads: int = 12
    mlp_hidden: int = 1024
    max_seq_len: int = 1024
    rope_theta: float = 10_000.0
    norm_eps: float = 1e-5
    n_experts: int = 4
    experts_per_token: int = 2


# ------------------------------------------------------------------ data pipeline
# Everything we produce goes here. On Kaggle this folder is kept when a notebook is saved.
OUTPUT = Path("/kaggle/working") if on_kaggle() else Path("local")


@dataclass(frozen=True)
class PrepareConfig:
    dataset: str = "common-pile/stackv2_edu_filtered"
    file_pattern: str = "stack-edu-{:04d}.json.gz"
    shards: tuple[int, ...] = tuple(range(73, 85))  # the 12 Python shards out of 95
    max_train_bytes: int = 11_000_000_000  # about 2.5B to 3B tokens
    max_minutes: float = 480  # stop in time to tokenize within Kaggle's 12 hour limit
    keep_fraction: float = 0.35  # best share of the files that pass the hard filters
    # Final score = our heuristic and the dataset's own educational score, averaged.
    edu_weight: float = 0.5
    calibration_files: int = 20_000  # files used to turn keep_fraction into a score cutoff
    synthetic_files: int = 60_000
    ngram_words: int = 10  # a shared run of this many words counts as benchmark overlap
    workers: int = 4
    seed: int = 1337


@dataclass(frozen=True)
class TokenizerConfig:
    vocab_size: int = 32_768
    train_bytes: int = 500_000_000
    fim_fraction: float = 0.5


@dataclass(frozen=True)
class MixConfig:
    """Version 2 data: English and Python, 70 to 30. See data/mix.py.

    FineWeb-Edu sample-10BT has 14 files of about 2 GB, each roughly 700 million tokens.
    4.2 billion English tokens need about 6 of them; the rest are never downloaded.
    """

    english_repo: str = "HuggingFaceFW/fineweb-edu"
    english_files: tuple[str, ...] = tuple(f"sample/10BT/{i:03d}_00000.parquet" for i in range(14))
    english_tokens: int = 4_200_000_000
    python_tokens: int = 1_800_000_000
    # English and Python are written in turns, this many tokens per turn, so a run that has
    # to stop early still holds the right mix.
    chunk_tokens: int = 100_000_000
    max_hours: float = 10.5  # Kaggle stops a session at 12 hours; stop writing well before that
    val_tokens: int = 10_000_000  # 7 million English, 3 million Python
    val_per_thousand: int = 5  # English pages set aside for validation, out of every 1000
    min_chars: int = 500  # shorter English pages are mostly menus and fragments
    fim_fraction: float = 0.5  # of the Python files, as in version 1
    vocab_size: int = 32_768
    tokenizer_bytes: int = 600_000_000  # text the tokenizer learns from, mixed 70 to 30
    seed: int = 1337

    @property
    def english_share(self) -> float:
        return self.english_tokens / (self.english_tokens + self.python_tokens)


# ------------------------------------------------------------------ training
@dataclass(frozen=True)
class TrainConfig:
    stage: str
    model: ModelConfig
    total_tokens: int
    micro_batch: int  # sequences per GPU per forward pass
    grad_accum: int  # forward passes per update
    seq_len: int = 1024
    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 500
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    balance_weight: float = 0.01
    log_every: int = 10
    eval_every: int = 500
    eval_batches: int = 50
    code_eval_every: int = 0  # HumanEval, MBPP and fill-in-the-middle. 0 = only at the end
    checkpoint_every: int = 500
    max_minutes: float = 660  # stop and save cleanly before Kaggle's 12 hour limit
    data: str = "tokens"  # folder of train.bin: "tokens" is version 1 (Python), "tokens2" v2
    odd_even: bool = False  # S0 uses its own small data
    sft: bool = False  # S4: packed request/answer pairs from data/sft.py
    epochs: float = 0  # with total_tokens=0: passes over the data instead of a token count
    init_from: str = ""  # start from the best.pt of this stage instead of random weights
    save: bool = True
    seed: int = 1337


_MOE_S2 = ModelConfig(dim=384, n_layers=6, n_heads=6, mlp_hidden=512)
# Version 2: 8 experts instead of 4 and 16 layers instead of 14. Still 2 experts per token, so
# each token costs only about 14% more work (the 2 extra layers), while the model can store
# twice as much in its experts: 365M parameters in all, about 139M used for each token.
# Memory on a 16 GB T4: the weights, their gradients and AdamW's two averages take 16 bytes
# per parameter, 5.8 GB. So each GPU takes 2 sequences at a time (not 4) and adds up 32.
V2_MODEL = ModelConfig(n_layers=16, n_experts=8)
# 8 sequences at once need more than the 14.56 GiB of a T4, so use 4 and add up twice as many.
# eval_batches is doubled too, so validation still reads the same number of tokens.
_S3 = TrainConfig("S3", ModelConfig(), 2_500_000_000, micro_batch=4, grad_accum=16,
                  eval_batches=100, code_eval_every=5000)  # fmt: skip
_S2 = TrainConfig("S2-moe", _MOE_S2, 300_000_000, micro_batch=16, grad_accum=4,
                  lr=1e-3, min_lr=1e-4, warmup_steps=200, eval_every=250)  # fmt: skip

STAGES = {
    "S0": TrainConfig(
        "S0",
        ModelConfig(vocab_size=256, dim=64, n_layers=2, n_heads=4, mlp_hidden=96, max_seq_len=64),
        total_tokens=800_000,
        micro_batch=16,
        grad_accum=2,
        seq_len=64,
        lr=3e-3,
        min_lr=3e-4,
        warmup_steps=20,
        eval_every=100,
        eval_batches=2,
        checkpoint_every=100,
        odd_even=True,
    ),
    # S1: the real model on 1% of the data. The loss must fall quickly and smoothly.
    "S1": replace(_S3, stage="S1", total_tokens=25_000_000, warmup_steps=50, eval_every=50,
                  code_eval_every=0, save=False),  # fmt: skip
    # S2: the same amount of work per token with and without experts, to compare fairly.
    "S2-moe": _S2,
    "S2-dense": replace(
        _S2, stage="S2-dense", model=replace(_MOE_S2, n_experts=1, mlp_hidden=1024)
    ),
    "BENCH": replace(_S3, stage="BENCH", max_minutes=20, eval_every=10**9, save=False),
    "S3": _S3,
    # S4: teach the S3 model to answer requests. About 2 passes over ~50,000 examples.
    "S4": TrainConfig("S4", ModelConfig(), 0, micro_batch=4, grad_accum=4, sft=True, epochs=2,
                      init_from="S3", lr=1e-4, min_lr=1e-5, warmup_steps=30, eval_every=100,
                      checkpoint_every=200),  # fmt: skip
    # ---------------------------------------------------------- version 2: English + Python
    # V2-PRE: the version 2 model on 6 billion tokens, about 8 Kaggle sessions that each resume.
    "V2-PRE": TrainConfig("V2-PRE", V2_MODEL, 6_000_000_000, micro_batch=2, grad_accum=32,
                          data="tokens2", warmup_steps=1000, eval_every=1000, eval_batches=100,
                          code_eval_every=5000),  # fmt: skip
    # V2-S1: the same on 25 million tokens, nothing saved. Optional quick look.
    "V2-S1": TrainConfig("V2-S1", V2_MODEL, 25_000_000, micro_batch=2, grad_accum=32,
                         data="tokens2", warmup_steps=50, eval_every=50, save=False),  # fmt: skip
}
