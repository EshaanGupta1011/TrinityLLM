"""Version 2 data: made-up English pages and Python files in, one token file out."""

import gzip
import json
import math
import random
import shutil
from dataclasses import replace

import numpy as np
import pytest
from tokenizers import Tokenizer

from trinity.config import STAGES, MixConfig, ModelConfig
from trinity.data import mix, synthetic
from trinity.data.chat import CHAT_TOKENS
from trinity.data.fim import END, PREFIX, SPECIAL_TOKENS

SECRET = "check whether any two numbers in the list are closer than the given limit value"
TASKS = {
    "humaneval": [{"id": "h", "prompt": f'def f(x):\n    """{SECRET}"""\n', "solution": "", "test": ""}],
    "mbpp": [],
}
WORDS = (
    "the a water plant river city student teacher learns grows moves light energy because "
    "and of in on with when is was are were many some every small large warm cold history "
    "science reads writes explains shows people animals earth sun rain school book idea"
).split()
CFG = MixConfig(
    english_files=("one", "two", "three"),
    english_tokens=15_000,
    python_tokens=6_400,
    val_tokens=4_000,
    val_per_thousand=100,  # one page in ten, so a small test still has validation pages
    min_chars=300,
    vocab_size=700,
    tokenizer_bytes=300_000,
    chunk_tokens=5_000,  # 5 turns of English then Python
)


def page(rng: random.Random) -> str:
    sentences = (" ".join(rng.choices(WORDS, k=rng.randint(6, 14))).capitalize() + "." for _ in range(12))
    return " ".join(sentences)


def write_jsonl(path, rows) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def make_and_run(folder, cfg):
    rng = random.Random(0)
    files = []
    for f in range(3):
        rows = [{"id": f"{f}-{i}", "text": page(rng)} for i in range(80)]
        if f == 0:
            rows.append({"id": "short", "text": "Home | About | Contact"})
            rows.append({"id": "leak", "text": page(rng) + f"\ndef f(x):\n    # {SECRET}\n"})
        files.append(folder / f"english_{f}.jsonl")
        write_jsonl(files[-1], rows)
    for split, seed in (("train", 1), ("val", 2)):
        with gzip.open(folder / f"{split}.jsonl.gz", "wt", encoding="utf-8") as out:
            for text in synthetic.generate(300, seed=seed):
                out.write(json.dumps({"text": text}) + "\n")

    def pages(path):
        for line in path.read_text(encoding="utf-8").splitlines():
            yield json.loads(line)["id"], json.loads(line)["text"]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mix, "english_pages", pages)  # parquet in real use
        patch.setattr(mix, "GROUP", 10)  # small bites, so the files are read one after another
        manifest = mix.run(
            iter(files), folder / "train.jsonl.gz", folder / "val.jsonl.gz", TASKS, folder / "tokens2", cfg
        )
    return folder, files, manifest


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    return make_and_run(tmp_path_factory.mktemp("mix"), CFG)


def documents(folder, name):
    tok = Tokenizer.from_file(str(folder / "tokens2" / "tokenizer.json"))
    ids = np.fromfile(folder / "tokens2" / name, dtype=np.uint16).tolist()
    return tok.decode(ids, skip_special_tokens=False).split(END)[:-1]


def test_files_match_the_manifest(result):
    folder, _, manifest = result
    tokens = manifest["tokens"]
    assert tokens["train"] == tokens["english"] + tokens["python"]
    for name, count in (("train", tokens["train"]), ("val_en", tokens["val_en"]), ("val_py", tokens["val_py"])):
        assert (folder / "tokens2" / f"{name}.bin").stat().st_size == 2 * count
    val = (folder / "tokens2" / "val.bin").read_bytes()
    assert val == (folder / "tokens2" / "val_en.bin").read_bytes() + (folder / "tokens2" / "val_py.bin").read_bytes()


def test_the_mix_is_about_70_30(result):
    tokens = result[2]["tokens"]
    # Each part stops at the first document that crosses its limit, so it can go a little over.
    assert CFG.english_tokens <= tokens["english"] < CFG.english_tokens + 2_000
    assert CFG.python_tokens <= tokens["python"] < CFG.python_tokens + 2_000
    assert 0.68 < result[2]["english_share"] < 0.75


def test_special_and_chat_tokens_are_single_tokens(result):
    tok = Tokenizer.from_file(str(result[0] / "tokens2" / "tokenizer.json"))
    for i, name in enumerate(SPECIAL_TOKENS + CHAT_TOKENS):
        assert tok.encode(name).ids == [i]  # the first ids, in this order


def test_bad_pages_are_dropped(result):
    counts = result[2]["counts"]
    assert counts["english_too_short"] == 1
    assert counts["english_benchmark_overlap"] == 1
    trained = set(documents(result[0], "train.bin"))
    assert not any(SECRET in d for d in trained)


def test_validation_pages_are_never_trained_on(result):
    folder = result[0]
    val = documents(folder, "val_en.bin")
    assert len(val) > 0
    assert not set(val) & set(documents(folder, "train.bin"))


def test_english_comes_whole_and_python_partly_as_fim(result):
    docs = documents(result[0], "train.bin")
    english = [d for d in docs if d[:1].isupper()]
    python = [d for d in docs if not d[:1].isupper()]
    assert len(english) > 100 and not any(PREFIX in d for d in english)
    fim = sum(d.startswith(PREFIX) for d in python)
    assert 0.3 < fim / len(python) < 0.7


def test_used_english_files_are_deleted(result):
    one, two, three = result[1]
    # 15,000 English tokens need the first two files (about 10,000 tokens each). A file is
    # deleted once it is used up; the last one goes with its whole folder in real use.
    assert not one.exists() and two.exists() and three.exists()


def test_a_tiny_v2_run_tracks_english_and_python(result, tmp_path, monkeypatch):
    from trinity.train import train

    monkeypatch.chdir(tmp_path)
    shutil.copytree(result[0] / "tokens2", tmp_path / "local" / "tokens2")
    (tmp_path / "local" / "tokens2" / "manifest.json").write_text(json.dumps(result[2]))
    model_cfg = ModelConfig(vocab_size=700, dim=32, n_layers=2, n_heads=4, mlp_hidden=48, max_seq_len=320)
    cfg = replace(
        STAGES["V2-PRE"], model=model_cfg, total_tokens=64 * 2 * 20, seq_len=64, micro_batch=2,
        grad_accum=1, warmup_steps=2, eval_every=10, eval_batches=2, checkpoint_every=10,
    )  # fmt: skip
    run = train(cfg)
    assert run["step"] == 20 and math.isfinite(run["best_val"])

    folder = next((tmp_path / "local" / "runs").glob("V2-PRE-*"))
    metrics = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
    evals = [m for m in metrics if "val_loss" in m]
    assert all("val_loss_en" in m and "val_loss_py" in m for m in evals)
    samples = sorted(folder.glob("samples/*.txt"))[-1].read_text(encoding="utf-8")
    assert "Photosynthesis is the process" in samples and "def add(" in samples

    exported = next((tmp_path / "local" / "export").glob("V2-PRE-*"))
    assert (exported / "tokenizer.json").read_bytes() == (result[0] / "tokens2" / "tokenizer.json").read_bytes()


def test_english_and_python_take_turns(result):
    docs = documents(result[0], "train.bin")
    kinds = "".join("e" if d[:1].isupper() else "p" for d in docs)
    assert kinds.count("ep") == 5  # five turns, each English first, then Python


def test_a_run_stopped_early_keeps_the_mix(tmp_path):
    manifest = make_and_run(tmp_path, replace(CFG, max_hours=0))[2]  # out of time at once
    assert "time limit" in manifest["stopped_early"]
    assert manifest["tokens"]["train"] < 6_000  # only the first of the five turns
    assert 0.6 < manifest["english_share"] < 0.8


def test_unused_documents_are_kept_for_the_next_call(result):
    tok = Tokenizer.from_file(str(result[0] / "tokens2" / "tokenizer.json"))
    stream = mix.Stream(["one two", "three", "four five six", "seven"])
    with open(result[0] / "scratch.bin", "wb") as f:
        assert mix.write_documents(tok, stream, f, limit=1)[1] == 1  # one document is enough
    assert list(stream) == ["three", "four five six", "seven"]
