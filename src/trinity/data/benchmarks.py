"""HumanEval and MBPP: download once, and keep training files that overlap them out.

If a benchmark answer is in the training data, the score measures memory instead of skill.
"""

import json
import re
from pathlib import Path

from trinity.config import OUTPUT

FILE = OUTPUT / "benchmarks.json"
_SOURCES = {
    "humaneval": ("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet"),
    "mbpp": ("google-research-datasets/mbpp", "full/test-00000-of-00001.parquet"),
}
_WORD = re.compile(r"\w+")


def mbpp_prompt(row: dict) -> str | None:
    """Signature + docstring, the format we train for.

    Giving the signature makes this easier than the official MBPP prompt, so our MBPP
    numbers must not be compared directly with published ones.
    """
    # The solution may define helpers; we want the function that the tests call.
    for fn, args in re.findall(r"^def\s+(\w+)\s*\((.*?)\)\s*:", row["code"], re.MULTILINE):
        if re.search(rf"\b{fn}\s*\(", row["test_list"][0]):
            return f'def {fn}({args}):\n    """{row["text"].strip()}"""\n'
    return None


def download(path: Path = FILE) -> dict:
    """Return {"humaneval": [...], "mbpp": [...]}; each task has prompt, test and solution."""
    import pandas as pd  # only needed on Kaggle, where it is preinstalled
    from huggingface_hub import hf_hub_download

    rows = {
        name: pd.read_parquet(hf_hub_download(repo, file, repo_type="dataset")).to_dict("records")
        for name, (repo, file) in _SOURCES.items()
    }
    tasks = {
        "humaneval": [
            {
                "id": r["task_id"],
                "prompt": r["prompt"],
                "solution": r["canonical_solution"],
                "test": f"{r['test']}\ncheck({r['entry_point']})\n",
            }
            for r in rows["humaneval"]
        ],
        "mbpp": [
            {
                "id": f"MBPP/{r['task_id']}",
                "prompt": prompt,
                "solution": r["code"],
                "test": "\n".join([r["test_setup_code"], *r["test_list"]]) + "\n",
            }
            for r in rows["mbpp"]
            if (prompt := mbpp_prompt(r))
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(tasks), encoding="utf-8")
    return tasks


def ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    words = _WORD.findall(text.lower())
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def benchmark_ngrams(tasks: dict, n: int) -> set[tuple[str, ...]]:
    return {
        gram
        for group in tasks.values()
        for t in group
        for text in (t["prompt"], t["solution"])
        for gram in ngrams(text, n)
    }
