"""S4 instruction data: format, packing, masking, and a whole tiny S4 run."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from trinity import runs
from trinity.config import STAGES, ModelConfig
from trinity.data import sft
from trinity.data.fim import END, SPECIAL_TOKENS
from trinity.data.loader import TokenLoader
from trinity.model import Transformer

ROWS = [
    (f"Write a function f{i} that returns {i}.", f"Here it is:\n```python\ndef f{i}():\n    return {i}\n```\nDone.")
    for i in range(60)
] + [("Explain recursion.", "Recursion is when a function calls itself.")]


@pytest.fixture
def tok():
    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400, special_tokens=SPECIAL_TOKENS, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    t.train_from_iterator([sft.prompt_text(r) + a for r, a in ROWS] * 3, trainer)
    return t


def test_request_becomes_comments():
    assert sft.prompt_text("Add two numbers.\nUse ints.") == (
        "# Request:\n# Add two numbers.\n# Use ints.\n# Answer:\n"
    )


def test_only_the_first_code_block_is_kept():
    response = "Text\n```python\ndef a():\n    pass\n```\nMore\n```python\nassert a() is None\n```"
    assert sft.extract_code(response) == "def a():\n    pass\n"
    assert sft.extract_code("No code here.") is None


def test_packing_keeps_examples_whole_and_never_learns_padding():
    examples = [([1, 2, 3], [0, 1, 1]), ([4, 5, 6, 7], [0, 0, 1, 1]), ([8, 9], [0, 1])]
    tokens, learn = sft.pack(examples, width=8, pad=0)
    assert tokens.tolist() == [[1, 2, 3, 4, 5, 6, 7, 0], [8, 9, 0, 0, 0, 0, 0, 0]]
    assert learn.tolist() == [[0, 1, 1, 0, 0, 1, 1, 0], [0, 1, 0, 0, 0, 0, 0, 0]]


def test_build_drops_bad_rows_and_masks_requests(tok, tmp_path):
    forbidden = {("returns", "7")}  # pretend "returns 7" is a benchmark phrase
    from trinity.data import benchmarks

    counts = sft.build(ROWS, tok, tmp_path, seq_len=64, forbidden=set())
    assert counts["no_code"] == 1 and counts["train_examples"] + counts["val_examples"] == 60

    original = benchmarks.ngrams
    benchmarks.ngrams = lambda text, n: original(text, 2)
    try:
        assert sft.build(ROWS, tok, tmp_path, 64, forbidden)["benchmark_overlap"] >= 1
    finally:
        benchmarks.ngrams = original

    loader = TokenLoader(tmp_path / "train.bin", 64, 2, packed=True)
    tokens, targets = loader.batch(0)
    learned = tok.decode([t for t in targets[0].tolist() if t != -100], skip_special_tokens=False)
    assert "def f" in learned and "Request" not in learned and learned.count(END) >= 1


def test_a_tiny_s4_run_starts_from_earlier_weights(tok, tmp_path, monkeypatch):
    from trinity.train import train

    monkeypatch.chdir(tmp_path)
    many = [(f"Write a function g{i} that returns {i}.", f"```python\ndef g{i}():\n    return {i}\n```") for i in range(400)]
    counts = sft.build(many, tok, tmp_path / "local" / "sft", seq_len=64, forbidden=set())
    assert counts["val_examples"] > 0  # about 2% of the requests
    tok.save(str(tmp_path / "local" / "sft" / "tokenizer.json"))
    (tmp_path / "local" / "sft" / "manifest.json").write_text(json.dumps({"vocab_size": 400}))

    model_cfg = ModelConfig(vocab_size=400, dim=32, n_layers=2, n_heads=4, mlp_hidden=48, max_seq_len=320)
    base = Transformer(model_cfg)
    folder = tmp_path / "local" / "runs" / runs.new_run_id("BASE")
    folder.mkdir(parents=True)
    info = {"step": 1, "val_loss": 9.0, "model_config": json.loads(json.dumps(model_cfg.__dict__))}
    runs.save_best(folder, base.state_dict(), info)

    cfg = replace(
        STAGES["S4"], model=model_cfg, seq_len=64, micro_batch=2, grad_accum=1, epochs=1,
        init_from="BASE", warmup_steps=2, eval_every=100, eval_batches=2, checkpoint_every=100,
    )  # fmt: skip
    result = train(cfg)
    assert result["step"] > 0 and math.isfinite(result["best_val"])
    samples = sorted((tmp_path / "local" / "runs").rglob("samples/*.txt"))
    assert samples and "# Request:" in samples[-1].read_text(encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="No best.pt of NOPE"):
        train(replace(cfg, stage="S4-other", init_from="NOPE"))
