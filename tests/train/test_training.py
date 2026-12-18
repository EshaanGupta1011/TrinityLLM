"""The training loop as a whole, on the small odd/even data."""

import json
from dataclasses import replace

import pytest
import torch

from trinity import runs
from trinity.config import STAGES
from trinity.model import Transformer
from trinity.train import learning_rate, make_optimizer, train

S0 = replace(STAGES["S0"], total_tokens=40 * 64 * 16 * 2, eval_every=20, checkpoint_every=20)


def test_learning_rate_shape():
    cfg = replace(S0, lr=1.0, min_lr=0.1, warmup_steps=10)
    rates = [learning_rate(s, 110, cfg) for s in range(111)]
    assert rates[0] == pytest.approx(0.1)
    assert max(rates) == rates[10] == pytest.approx(1.0)
    assert rates[60] == pytest.approx(0.55)  # halfway down the curve
    assert rates[110] == pytest.approx(0.1)
    assert rates[10:] == sorted(rates[10:], reverse=True)


def test_gains_are_not_decayed_and_nothing_is_missed():
    model = Transformer(S0.model)
    decayed, plain = make_optimizer(model, S0).param_groups
    assert plain["weight_decay"] == 0 and all(p.dim() == 1 for p in plain["params"])
    assert len(decayed["params"]) + len(plain["params"]) == len(list(model.parameters()))


def test_resuming_gives_exactly_the_same_model(tmp_path, monkeypatch):
    for name in ("whole", "parts"):
        (tmp_path / name).mkdir()
    monkeypatch.chdir(tmp_path / "whole")
    whole = train(S0)

    # The same run, but the session "ends" after every step until step 3, then continues.
    monkeypatch.chdir(tmp_path / "parts")
    for _ in range(3):
        paused = train(replace(S0, max_minutes=0))
    assert paused["step"] == 3
    parts = train(S0)

    assert parts["run_id"] == paused["run_id"]
    assert whole["step"] == parts["step"] == 40
    assert whole["best_val"] == parts["best_val"]
    for a, b in zip(whole["model"].parameters(), parts["model"].parameters()):
        assert torch.equal(a, b)


def test_run_folder_contents(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = train(S0)
    folder = tmp_path / "local" / "runs" / result["run_id"]
    assert sorted(p.name for p in folder.glob("*.pt")) == ["best.pt", "step_20.pt", "step_40.pt"]
    info = json.loads(next(folder.glob("run_*.json")).read_text())
    assert info["config"]["stage"] == "S0" and info["code_hash"]
    assert (tmp_path / "local" / "export" / result["run_id"] / "best.pt").exists()


def test_a_different_model_is_not_resumed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train(replace(S0, max_minutes=0))
    with pytest.raises(ValueError, match="different model"):
        train(replace(S0, model=replace(S0.model, n_layers=1)))


def test_only_the_newest_checkpoints_are_kept(tmp_path):
    for step in (5, 10, 100, 20):
        runs.save_checkpoint(tmp_path, {"step": step})
    assert {p.name for p in tmp_path.iterdir()} == {"step_100.pt", "step_20.pt"}


def test_stages_do_not_pick_up_each_others_checkpoints(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for stage in ("S2-moe", "S2-dense"):
        folder = tmp_path / "local" / "runs" / runs.new_run_id(stage)
        folder.mkdir(parents=True)
        runs.save_checkpoint(folder, {"step": 7})
    assert runs.latest_checkpoint("S2-dense").parent.name.startswith("S2-dense-")
    assert runs.latest_checkpoint("S2") is None


def test_compiled_parts_give_the_same_results():
    # "aot_eager" runs the same capture as on the GPU, without needing a C compiler.
    from copy import deepcopy

    from trinity.train import compile_model

    plain = Transformer(S0.model)
    compiled = deepcopy(plain)
    compile_model(compiled, backend="aot_eager")
    assert list(compiled.state_dict()) == list(plain.state_dict())  # checkpoints still fit
    for shape in ((2, 16), (3, 9)):
        tokens = torch.randint(0, S0.model.vocab_size, shape)
        for model in (plain, compiled):
            model.zero_grad()
            _, loss, balance = model(tokens, tokens)
            (loss + balance).backward()
        for a, b in zip(plain.parameters(), compiled.parameters()):
            torch.testing.assert_close(a.grad, b.grad)
