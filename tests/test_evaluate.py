import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from trinity import evaluate
from trinity.config import ModelConfig
from trinity.data.fim import SPECIAL_TOKENS
from trinity.generate import generate
from trinity.model import Transformer
from trinity.tracking import active_params


@pytest.fixture
def model():
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=300, dim=32, n_layers=2, n_heads=4, mlp_hidden=48, max_seq_len=256
    )
    return Transformer(cfg).eval()


@pytest.fixture
def tok():
    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    trainer = trainers.BpeTrainer(
        vocab_size=300, special_tokens=SPECIAL_TOKENS, initial_alphabet=alphabet
    )
    t.train_from_iterator(evaluate.PROMPTS, trainer)
    return t


def test_batched_generation_equals_one_at_a_time(model):
    prompts = [[1, 2, 3], [9], list(range(20, 60))]
    together = generate(model, prompts, 8)
    assert together == [generate(model, [p], 8)[0] for p in prompts]
    assert all(len(o) == 8 for o in together)


def test_generation_stops_at_the_stop_token(model):
    first = generate(model, [[1, 2, 3]], 1)[0][0]
    assert generate(model, [[1, 2, 3]], 8, stop_id=first) == [[]]


def test_sandbox():
    assert evaluate.passes("assert 1 + 1 == 2")
    assert not evaluate.passes("assert 1 + 1 == 3")
    assert not evaluate.passes("while True: pass", timeout=1)
    assert not evaluate.passes("def broken(")


def test_sandbox_cannot_see_secrets(monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "secret")
    assert evaluate.passes("import os; assert 'WANDB_API_KEY' not in os.environ")


def test_pass_at_1_counts_correct_answers(monkeypatch):
    tasks = [
        {"prompt": "def f():\n", "test": "assert f() == 1"},
        {"prompt": "def g():\n", "test": "assert g() == 1"},
    ]
    monkeypatch.setattr(evaluate, "complete", lambda *a: ["\n    return 1", "\n    return 2"])
    assert evaluate.pass_at_1(None, None, tasks) == 0.5


def test_complete_cuts_at_the_end_of_the_function(monkeypatch, tok):
    text = "\n    return 1\n\ndef other():\n    pass"
    monkeypatch.setattr(evaluate, "generate", lambda *a: [tok.encode(text).ids])
    assert evaluate.complete(None, tok, ["def f():\n"]) == ["\n    return 1\n"]


def test_prompts_lose_their_last_new_line(monkeypatch, tok):
    # A prompt ending in a lone "\n" piece looks like the end of the function to the model.
    seen = []
    monkeypatch.setattr(evaluate, "generate", lambda m, ids, *a: seen.extend(ids) or [[]])
    evaluate.complete(None, tok, ['def f():\n    """Doc."""\n'])
    assert tok.decode(seen[0]) == 'def f():\n    """Doc."""'


def test_ngram_baseline_on_a_predictable_sequence():
    data = np.tile(np.array([0, 1, 2, 3], dtype=np.uint16), 1000)
    result = evaluate.ngram_baseline(data, data[:400], 4)
    assert result["unigram_loss"] == pytest.approx(math.log(4), abs=0.01)
    assert result["bigram_loss"] < 0.1


def test_fim_tasks_hide_one_line_and_lose_nothing():
    text = "def f(a, b):\n    total = a + b\n    result = total * 2\n    print(result)\n    return result\n"
    ((before, hidden, after),) = evaluate.fim_tasks([text], 1)
    assert before + hidden + after == text
    assert hidden.strip() in text and "def f" in before


def test_fim_and_samples_run(model, tok, tmp_path):
    tasks = [("def f():\n", "    return 1", "\n\nprint(f())\n")]
    assert 0 <= evaluate.fim_exact_match(model, tok, tasks) <= 1
    evaluate.write_samples(model, tok, tmp_path / "samples" / "s.txt")
    assert "def add" in (tmp_path / "samples" / "s.txt").read_text(encoding="utf-8")


def test_active_parameters(model):
    n = sum(p.numel() for p in model.parameters())
    one_expert = sum(p.numel() for p in model.blocks[0].mlp.experts[0].parameters())
    assert active_params(model.cfg, n) == n - 2 * 2 * one_expert


def test_fim_counts_only_the_first_line(monkeypatch, tok):
    # The model often keeps writing after the hidden line; only its first line is judged.
    text = "    return 1\n    print('more')"
    monkeypatch.setattr(evaluate, "generate", lambda *a: [tok.encode(text).ids])
    tasks = [("def f():\n", "    return 1", "\n")]
    model = SimpleNamespace(cfg=SimpleNamespace(max_seq_len=256))  # only its length is read
    assert evaluate.fim_exact_match(model, tok, tasks) == 1.0
