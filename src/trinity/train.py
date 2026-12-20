"""Train the model.

    TRINITY_STAGE=S0 python -m trinity.train                                     one GPU or CPU
    TRINITY_STAGE=S3 torchrun --standalone --nproc_per_node=2 -m trinity.train   two GPUs

Stages are defined in config.py. If a checkpoint of the same stage is found, training
continues from it, exactly as if it had never stopped.
"""

import contextlib
import json
import math
import os
import time
from collections.abc import Iterable
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from trinity import evaluate, runs
from trinity.config import STAGES, TrainConfig
from trinity.data import odd_even, sft
from trinity.data.loader import TokenLoader, read_once
from trinity.env import find_input, find_inputs
from trinity.model import Transformer
from trinity.tracking import T4_FP16_FLOPS, Tracker, flops_per_token


def learning_rate(step: int, total_steps: int, cfg: TrainConfig) -> float:
    """Warm up in a straight line, then glide down along a cosine curve.

    Large steps at the very start would wreck the random weights before the optimizer knows
    the scale of the gradients. Small steps at the end let the model settle.
    """
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, total_steps - cfg.warmup_steps)
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * min(progress, 1)))


def make_optimizer(model: torch.nn.Module, cfg: TrainConfig) -> torch.optim.AdamW:
    """AdamW. Weight decay gently pulls matrices towards zero; gains are left alone."""
    params = list(model.parameters())  # the tied table appears only once
    groups = [
        {"params": [p for p in params if p.dim() >= 2], "weight_decay": cfg.weight_decay},
        {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
    ]
    on_gpu = params[0].device.type == "cuda"
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, 0.95), fused=on_gpu)


def start_weights(stage: str) -> Path:
    """The newest best.pt of an earlier stage, from an attached notebook output."""
    found = [p for p in find_inputs("best.pt") if p.parent.name.rsplit("-", 3)[0] == stage]
    if not found:
        raise FileNotFoundError(f"No best.pt of {stage} found. Attach that stage's output.")
    return max(found, key=lambda p: p.stat().st_mtime)


def compile_model(model: Transformer, backend: str = "inductor") -> torch.nn.Module:
    """Make the GPU code faster by fusing many small steps into a few big ones.

    A plain model is compiled whole. With experts, the number of tokens each expert gets
    changes every step, which a whole-model compile handles badly. So only the parts are
    compiled: attention and the norms always see the same shapes, and each expert is
    compiled once for any number of tokens. Compiling in place keeps the weights' names,
    so checkpoints are the same either way.
    """
    if model.cfg.n_experts == 1:
        return torch.compile(model, backend=backend)
    for block in model.blocks:
        for part in (block.attn_norm, block.attn, block.mlp_norm):
            part.compile(backend=backend)
        for expert in block.mlp.experts:
            expert.compile(backend=backend, dynamic=True)
    return model


def train_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
    n_batches: int,
    balance_weight: float = 0.01,
    grad_clip: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One update from several small batches. Returns (loss, balance score, gradient norm).

    Gradient accumulation: a big batch does not fit on the GPU, so we add up the gradients
    of n_batches small ones and update once. Dividing each loss by n_batches makes the sum
    equal to the gradient of the big batch.
    """
    optimizer.zero_grad(set_to_none=True)
    device = next(model.parameters()).device
    total_loss = total_balance = 0.0
    for i, (tokens, targets) in enumerate(batches):
        tokens, targets = tokens.to(device), targets.to(device)
        # Two GPUs only need to share gradients once, on the last small batch.
        wait = isinstance(model, DistributedDataParallel) and i < n_batches - 1
        with model.no_sync() if wait else contextlib.nullcontext():
            with torch.autocast(device.type, torch.float16, enabled=device.type == "cuda"):
                _, loss, balance = model(tokens, targets)
            objective = (loss + balance_weight * balance) / n_batches
            # fp16 rounds tiny gradients to zero, so the scaler makes the loss bigger first
            # and shrinks the gradients back in unscale_.
            scaler.scale(objective).backward()
        total_loss = total_loss + loss.detach() / n_batches
        total_balance = total_balance + balance.detach() / n_batches

    scaler.unscale_(optimizer)
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    scaler.step(optimizer)  # skips the update by itself if a gradient overflowed
    scaler.update()
    return total_loss, total_balance, grad_norm


def train(cfg: TrainConfig) -> dict:
    """Run one session. Returns a short summary."""
    started = time.time()
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    is_main = rank == 0
    on_gpu = torch.cuda.is_available()
    device = torch.device("cuda", rank) if on_gpu else torch.device("cpu")
    if on_gpu:
        torch.cuda.set_device(device)
    if world > 1:
        # The long timeout lets GPU 1 wait while GPU 0 runs the slow code evaluation.
        dist.init_process_group("nccl" if on_gpu else "gloo", timeout=timedelta(hours=2))
    torch.manual_seed(cfg.seed)

    # ---------------------------------------------------------------- data
    manifest = None
    if cfg.odd_even:
        folder = odd_even.FOLDER
        if is_main:
            odd_even.write()
        if world > 1:
            dist.barrier()
    else:
        folder = find_input("sft/train.bin" if cfg.sft else f"{cfg.data}/train.bin").parent
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        if manifest["vocab_size"] > cfg.model.vocab_size:
            raise ValueError("the tokenizer has more tokens than the model")
    train_data = TokenLoader(
        folder / "train.bin", cfg.seq_len, cfg.micro_batch, cfg.seed, rank, world, cfg.sft
    )
    val_data = TokenLoader(folder / "val.bin", cfg.seq_len, cfg.micro_batch, cfg.seed, packed=cfg.sft)
    # Version 2 also keeps English and Python validation apart, to follow each skill alone.
    val_parts = {
        name: TokenLoader(folder / f"val_{name}.bin", cfg.seq_len, cfg.micro_batch, cfg.seed)
        for name in ("en", "py")
        if (folder / f"val_{name}.bin").exists()
    }
    if not cfg.odd_even:
        if is_main:  # the page cache is shared, so one reader is enough
            began = time.time()
            read_once(folder / "train.bin")
            size = (folder / "train.bin").stat().st_size
            print(f"Read train.bin ({size / 1e9:.1f} GB) in {time.time() - began:.0f}s", flush=True)
        if world > 1:
            dist.barrier()
    tokens_per_step = cfg.seq_len * cfg.micro_batch * cfg.grad_accum * world
    total_tokens = cfg.total_tokens or int(cfg.epochs * train_data.n_windows) * cfg.seq_len
    total_steps = total_tokens // tokens_per_step

    # ---------------------------------------------------------------- model
    raw_model = Transformer(cfg.model).to(device)  # used for evaluation and saving
    optimizer = make_optimizer(raw_model, cfg)
    scaler = torch.amp.GradScaler(device.type, enabled=on_gpu)
    step, best_val, run_id = 0, float("inf"), runs.new_run_id(cfg.stage)

    path = runs.latest_checkpoint(cfg.stage) if cfg.save else None
    if path:
        state = torch.load(path, map_location=device, weights_only=True)
        if state["tokens_per_step"] != tokens_per_step or state["model_config"] != asdict(cfg.model):
            raise ValueError(f"{path} was made with a different model, batch size or GPU count")
        # The smoke test starts again once it has finished; every other stage stays finished.
        if not (cfg.odd_even and state["step"] >= total_steps):
            raw_model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scaler.load_state_dict(state["scaler"])
            step, best_val, run_id = state["step"], state["best_val"], state["run_id"]
        del state
    elif cfg.init_from:
        start = start_weights(cfg.init_from)
        state = torch.load(start, map_location=device, weights_only=True)
        if state["model_config"] != asdict(cfg.model):
            raise ValueError(f"{start} has a different model shape")
        raw_model.load_state_dict(state["model"])
        if is_main:
            print(f"Starting from {start} (step {state['step']}, val_loss {state['val_loss']:.3f})")
        del state
    model = compile_model(raw_model) if on_gpu else raw_model
    if world > 1:
        model = DistributedDataParallel(model, device_ids=[rank] if on_gpu else None)

    # ---------------------------------------------------------------- bookkeeping (GPU 0)
    n_params = sum(p.numel() for p in raw_model.parameters())
    flops = flops_per_token(cfg.model, n_params, cfg.seq_len)
    tracker = run_folder = tok = benchmarks = None
    if is_main:
        run_folder = runs.start_run(cfg, run_id, manifest, world)
        tracker = Tracker(run_folder, cfg)
        print(f"{run_id}: {n_params / 1e6:.1f}M parameters, step {step} of {total_steps}")
        print(f"{flops * total_tokens:.2g} FLOPs planned", flush=True)
        if not cfg.odd_even:
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
            if found := find_inputs("benchmarks.json"):
                benchmarks = evaluate.load_benchmarks(found[0])
        if step == 0 and not cfg.sft:
            train_sample = np.asarray(train_data.tokens[:20_000_000])
            val_sample = np.asarray(val_data.tokens[:2_000_000])
            vocab = cfg.model.vocab_size
            tracker.log(0, **evaluate.ngram_baseline(train_sample, val_sample, vocab))

    def run_evaluation(with_code: bool) -> None:
        nonlocal best_val
        raw_model.eval()
        loss = evaluate.val_loss(raw_model, val_data, cfg.eval_batches)
        metrics = {"val_loss": loss, "val_perplexity": evaluate.perplexity(loss)}
        for name, part in val_parts.items():
            metrics[f"val_loss_{name}"] = evaluate.val_loss(raw_model, part, max(1, cfg.eval_batches // 2))
        if cfg.odd_even:
            unseen = odd_even.split_numbers()[1]
            metrics["odd_even_accuracy"] = odd_even.accuracy(raw_model, unseen)
        else:
            samples = run_folder / "samples" / f"step_{step}.txt"
            if cfg.sft:
                sft.write_samples(raw_model, tok, samples)
            else:
                evaluate.write_samples(raw_model, tok, samples, english="en" in val_parts)
            if with_code and benchmarks:
                # Fill-in-the-middle tasks are cut from Python files, so use Python tokens.
                python = val_parts["py"].tokens if "py" in val_parts else val_data.tokens
                metrics |= evaluate.code_eval(raw_model, tok, benchmarks, python)
        raw_model.train()
        tracker.log(step, **metrics)
        if loss < best_val:
            best_val = loss
            if cfg.save:
                info = {"step": step, "val_loss": loss, "model_config": asdict(cfg.model)}
                runs.save_best(run_folder, raw_model.state_dict(), info)

    def save() -> None:
        state = {
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "step": step,
            "best_val": best_val,
            "run_id": run_id,
            "tokens_per_step": tokens_per_step,
            "model_config": asdict(cfg.model),
        }
        runs.save_checkpoint(run_folder, state)

    # ---------------------------------------------------------------- the loop
    watched = raw_model.blocks[0].attn.q.weight  # one matrix stands in for all of them
    last_log, steps_since_log, speeds = time.time(), 0, []
    out_of_time = False
    while step < total_steps and not out_of_time:
        lr = learning_rate(step, total_steps, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr
        log_now = (step + 1) % cfg.log_every == 0
        before = watched.detach().clone() if log_now and is_main else None

        first = step * cfg.grad_accum
        batches = (train_data.batch(first + i) for i in range(cfg.grad_accum))
        loss, balance, grad_norm = train_step(
            model, optimizer, scaler, batches, cfg.grad_accum, cfg.balance_weight, cfg.grad_clip
        )
        step += 1
        steps_since_log += 1

        if log_now:
            if world > 1:  # average over both GPUs
                shared = torch.stack([loss, balance])
                dist.all_reduce(shared)
                loss, balance = shared / world
            if is_main:
                loss_value = loss.item()  # also waits for the GPU, so the timing is honest
                speed = steps_since_log * tokens_per_step / (time.time() - last_log)
                speeds.append(speed)
                tracker.log(
                    step,
                    train_loss=loss_value,
                    balance=balance.item(),
                    lr=lr,
                    grad_norm=grad_norm.item(),
                    update_ratio=((watched.detach() - before).norm() / before.norm()).item(),
                    tokens_per_sec=speed,
                    mfu=speed * flops / (T4_FP16_FLOPS * world),
                    gpu_gb=torch.cuda.max_memory_allocated() / 1e9 if on_gpu else 0.0,
                    tokens_seen=step * tokens_per_step,
                )
                if not math.isfinite(loss_value):
                    raise RuntimeError("the loss is not a number; stopping before saving it")
            last_log, steps_since_log = time.time(), 0

        # All GPUs must stop at the same step, so GPU 0 decides for everyone.
        stop = torch.tensor([int(time.time() - started > cfg.max_minutes * 60)], device=device)
        if world > 1:
            dist.broadcast(stop, 0)
        out_of_time = bool(stop.item())
        finished = step == total_steps

        evaluate_now = step % cfg.eval_every == 0 or finished
        save_now = cfg.save and (step % cfg.checkpoint_every == 0 or finished or out_of_time)
        if evaluate_now or save_now:
            if is_main and evaluate_now:
                code_now = cfg.code_eval_every > 0 and step % cfg.code_eval_every == 0
                run_evaluation(with_code=code_now or finished)
            if is_main and save_now:
                save()
            if world > 1:
                dist.barrier()
            last_log, steps_since_log = time.time(), 0  # do not count this as training time

    # ---------------------------------------------------------------- the end
    if is_main:
        tracker.close()
        if cfg.save:
            tokenizer = None if cfg.odd_even else folder / "tokenizer.json"
            print("Files to download are in", runs.export_best(run_folder, tokenizer))
        if speeds:
            speed = float(np.median(speeds[len(speeds) // 4 :]))  # skip the slow start
            hours = total_tokens / speed / 3600
            print(f"{speed:,.0f} tokens/sec: {total_tokens:,} tokens take {hours:.1f} hours")
        print("Finished" if step == total_steps else f"Paused at step {step}. Run again to resume")
    if world > 1:
        dist.destroy_process_group()
    return {"run_id": run_id, "step": step, "best_val": best_val, "model": raw_model}


if __name__ == "__main__":
    train(STAGES[os.environ.get("TRINITY_STAGE", "S0")])
