# Runbook

## 0. One-time setup

1. Push this project to https://github.com/EshaanGupta1011/TrinityLLM. The notebooks clone it, so the repo must be
   public.
2. In your Kaggle account settings, verify your phone number. Kaggle requires it for GPUs and internet access.
3. Optional, for live curves: create a free account at wandb.ai. In each notebook, add your key under
   **Add-ons > Secrets** with the name `WANDB_API_KEY`.
4. In Kaggle, choose **Create > New Notebook > File > Import Notebook** and upload `kaggle/1_data.ipynb`. Do the
   same for `kaggle/2_train.ipynb`.

## 1. Prepare the data (CPU, uses no GPU quota)

1. Open the data notebook. Set Accelerator to **None** and Internet to **On**.
2. Run it with `TRIAL = True`. It uses 1 of the 12 Python shards. Check:
   - `counts`: which rules drop the most files?
   - `licenses`: are they all open ones?
   - the printed files: is this code worth imitating?
   - the time taken, to estimate the full run
3. Set `TRIAL = False`, then **Save Version > Save & Run All**. It runs in the background and stops by itself
   before Kaggle's time limit.

## 2. Train (GPU T4 x2)

Open the training notebook. Set Accelerator to **GPU T4 x2** and Internet to **On**. Attach the data notebook's
output with **Add Input > Your Work > Notebooks**. Set the stage, and run the stages in this order.

| Stage | What it is | GPU time (estimate) | Go on only if |
|---|---|---|---|
| `S0` | odd/even smoke test | minutes | `odd_even_accuracy` is 1 |
| `S1` | the real model on 1% of the data | 10-20 min | the first `train_loss` is near 10.4 and falls steadily |
| `BENCH` | 20-minute speed test | 20 min | the printed hours for 2.5B tokens are acceptable |
| `S2-moe` | 30M model, 300M tokens | 20-45 min | `val_loss` is well below `bigram_loss` |
| `S2-dense` | the same size without experts | 20-45 min | you have compared it with `S2-moe` |
| `S3` | the real model, 2.5B tokens | 16-31 h | |
| `S4` | teach S3 to answer requests | 30-60 min | samples answer the requests with code |

The times assume 15-30% of the T4s' peak speed, plus time for evaluation. `BENCH` replaces that guess with a
measurement. Write a JOURNAL.md entry for every stage.

**S2 decides S3.** If `S2-dense` has the lower `val_loss`, the experts are not helping at this size. In that case,
set `n_experts=1, mlp_hidden=2048` for S3 in `config.py`.

## 3. Run S3 over several sessions

1. Set the stage to `S3`, then **Save Version > Save & Run All**. It saves and stops after 11 hours.
2. Open the notebook again. Under **Add Input**, attach the output of the version that just finished.
3. **Save & Run All** again. It finds the newest checkpoint and continues. Repeat until it prints `Finished`.

Attach only the most recent version each time. The GPU count, batch size and model must stay the same.

## 4. Teach it to answer requests (S4)

1. Attach the data notebook's output **and** the output of the version that finished `S3`.
2. Set the stage to `S4`, then **Save Version > Save & Run All**. It first builds the request/answer data
   (a few minutes, printed with three examples), then starts from S3's `best.pt`.
3. The log should show `Starting from .../best.pt (step 19073, ...)`. If it says `No best.pt of S3 found`, the S3
   output is not attached.

## Version 2: English + Python

**Data (CPU, uses no GPU quota).** Open `kaggle/3_data_v2.ipynb` with **Accelerator: None** and **Internet: On**.
Attach the output of the version 1 data notebook, then **Save Version > Save & Run All**. It prints its progress
and stops in time if it gets close to 12 hours. The output is `tokens2/` (about 12 GB) and `benchmarks.json`.

**Training (GPU).** In `kaggle/2_train.ipynb` the stage is already `V2-PRE`. Attach the output of notebook 3 and
**Save & Run All**. Then resume it like `S3` (section 3), attaching the previous version's output each time, until it
prints `Finished`.

| | Version 1 (S3) | Version 2 (V2-PRE) |
|---|---|---|
| Data | Python | 70% English, 30% Python |
| Layers | 14 | 16 |
| Experts (used per token) | 4 (2) | 8 (2) |
| Parameters (used per token) | 190M (124M) | 365M (139M) |
| Tokens | 2.5B | 6B |
| GPU time | 28 h | about 80-90 h, 8 sessions |

In the first minutes of the first session, check `gpu_gb` (should be about 10, of 14.5) and `tokens_per_sec`.
Every evaluation logs `val_loss_en` and `val_loss_py` next to `val_loss`, and the samples start with ten English
prompts.

## 5. Get the model

Download `/kaggle/working/export/<run id>/`. It holds `best.pt` (weights), `tokenizer.json`, `metrics.jsonl` and the
settings of every session.

Without a W&B key, the curves are stored in the run folder. Upload them with
`wandb sync <run folder>/wandb/offline-run-*`.

## Reading the numbers

| Metric | Healthy | Trouble |
|---|---|---|
| `train_loss`, `val_loss` | both fall | `val_loss` rises while `train_loss` falls: memorising |
| `grad_norm` | settles down | keeps growing: lower `lr` |
| `balance` | close to 1 | towards 2: the router has favourites, raise `balance_weight` |
| `update_ratio` | about 0.001 | above 0.01: lower `lr` |

## When something breaks

| Problem | What to do |
|---|---|
| CUDA out of memory | halve `micro_batch` and double `grad_accum`, before starting the stage |
| `tokens/train.bin not found` | attach the data notebook's output |
| `made with a different model, batch size or GPU count` | restore the old settings, or detach the old checkpoint |
| `the loss is not a number` | lower `lr`, then continue from the last checkpoint |

## Paths

Nothing needs editing. Results go to `/kaggle/working`, and inputs are found by searching `/kaggle/input`.
