# Trinity

A small language model trained from scratch on free Kaggle GPUs (T4 x2), to learn how real LLMs are trained.

- **Version 1** (done): Python only, 2.5B tokens. HumanEval 12.8% after instruction tuning.
- **Version 2** (in progress): English and Python, 70 to 30, 6B tokens, 8 experts, then a chat stage. A model of this
  size reaches roughly GPT-2-small level: fluent-looking English and simple code, with facts often wrong.

Repository: https://github.com/EshaanGupta1011/TrinityLLM

## The model

A Llama-style decoder (RoPE, RMSNorm, SwiGLU) in which each MLP is a **mixture of experts**: four experts (eight in
version 2), of which a router picks two for every token.

| | Parameters stored | Used per token | Training tokens |
|---|---|---|---|
| S2, trial size | 30M | 23M | 300M |
| S3, the real model | 190M | 124M | 2.5B |
| V2-PRE, English + Python | 365M | 139M | 6B |

## Start here

- Training on Kaggle: [RUNBOOK.md](RUNBOOK.md)
- Experiment log: [JOURNAL.md](JOURNAL.md)

## Local setup (tests only)

Training data is never downloaded to the local machine.

```powershell
uv venv .venv --python 3.10
.venv\Scripts\activate
uv pip install --link-mode=copy -r requirements.txt
python -m pytest
```

Smoke test, under a minute on a laptop: the model learns to tell odd numbers from even ones.

```powershell
$env:PYTHONPATH = "src"; $env:TRINITY_STAGE = "S0"; python -m trinity.train
```

## Layout

```
kaggle/             the notebooks to run on Kaggle
src/trinity/
  config.py         every setting, including the training stages
  model.py          the transformer
  train.py          the training loop
  evaluate.py       validation loss, baselines, samples, HumanEval, MBPP, fill-in-the-middle
  generate.py       text generation
  runs.py           run folders, checkpoints, resuming
  tracking.py       metrics file and Weights & Biases
  data/
    prepare.py      raw dataset -> clean text
    filters.py      rules that drop a file
    quality.py      quality score used to rank files
    dedupe.py       exact and near duplicates
    benchmarks.py   HumanEval and MBPP, and keeping them out of the training data
    synthetic.py    small generated functions with tests
    split.py        train/val split by repository
    tokenize.py     tokenizer and token files
    fim.py          fill-in-the-middle
    sft.py          S4 request/answer pairs
    mix.py          version 2: English + Python token files and their tokenizer
    chat.py         version 2: the chat markers
    loader.py       batches
    odd_even.py     smoke test data
tests/
```

## Data

Python files from [Common Pile: Stack V2 Edu](https://huggingface.co/datasets/common-pile/stackv2_edu_filtered),
openly licensed. `manifest.json`, written next to the token files, records the filters, counts, licences and a hash.

S4 (answering requests) uses [bigcode/self-oss-instruct-sc2-exec-filter-50k](https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k),
licensed ODC-By, by the BigCode project: about 50,000 requests with checked Python answers.

Version 2 adds English from [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (sample-10BT),
licensed ODC-By, by Hugging Face: web pages rated as educational. Its Python is version 1's cleaned files.

To try a trained model on your PC: `$env:PYTHONPATH = "src"; .venv\Scripts\python -m trinity.try_model`.
