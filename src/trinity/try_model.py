"""Try the trained model on your own code. Runs on the CPU, a few tokens per second.

    $env:PYTHONPATH = "src"; python -m trinity.try_model                 newest model in results*/export
    $env:PYTHONPATH = "src"; python -m trinity.try_model path/to/folder  a folder with best.pt and tokenizer.json

Type or paste some code, then a line holding only ---. The model continues the code until
the function ends. Put <FILL> somewhere in the code and the model fills in that spot instead,
using the code on both sides (fill-in-the-middle). The model's part is printed in green.

An S4 model (folder name S4-...) was taught to answer requests: type a request in plain
words, such as "give me a code for python odd even", then the --- line.
"""

import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from trinity import evaluate
from trinity.config import ModelConfig
from trinity.data import sft
from trinity.data.fim import END, MIDDLE, PREFIX, SUFFIX
from trinity.generate import generate
from trinity.model import Transformer

HOLE = "<FILL>"
DONE = "---"
GREEN, PLAIN = "\033[32m", "\033[0m"
ROOT = Path(__file__).parents[2]  # models are looked for in results*/export/<run id>/


def load(folder: Path) -> tuple[Transformer, Tokenizer]:
    state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    model = Transformer(ModelConfig(**state["model_config"]))
    model.load_state_dict(state["model"])
    print(f"Loaded {folder.name}: step {state['step']}, val_loss {state['val_loss']:.3f}")
    return model.eval(), Tokenizer.from_file(str(folder / "tokenizer.json"))


def continue_code(model, tok, prompt: str, max_new: int = 128) -> tuple[str, str]:
    """Returns (the prompt as the model saw it, the model's continuation)."""
    return prompt.rstrip(), evaluate.complete(model, tok, [prompt], max_new)[0]


def fill(model, tok, before: str, after: str, max_new: int = 64) -> str:
    """Fill-in-the-middle, in the order the model was trained on:

    <|fim_prefix|> before <|fim_suffix|> after <|fim_middle|>  -> the model writes the middle
    """
    ids = [
        tok.token_to_id(PREFIX), *tok.encode(before).ids,
        tok.token_to_id(SUFFIX), *tok.encode(after).ids,
        tok.token_to_id(MIDDLE),
    ]  # fmt: skip
    return tok.decode(generate(model, [ids], max_new, tok.token_to_id(END))[0])


def read_prompt() -> str | None:
    """Lines up to one holding only ---. None at the end of the input."""
    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            return None
        if line.strip() == DONE:
            return "\n".join(lines) + "\n"
        lines.append(line)


def main() -> None:
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else max(
        (p.parent for p in ROOT.glob("results*/export/*/best.pt")), key=lambda p: p.stat().st_mtime
    )
    model, tok = load(folder)
    asks = folder.name.startswith("S4")
    if asks:
        print(f"Type a request in plain words, then a line with only {DONE}. Ctrl+C to quit.\n")
    else:
        print(f"Type or paste code, then a line with only {DONE}")
        print(f"Put {HOLE} where the model should fill in. Ctrl+C to quit.\n")
    try:
        while (prompt := read_prompt()) is not None:
            started = time.time()
            if asks:
                text = sft.prompt_text(prompt) + GREEN + sft.answer(model, tok, [prompt])[0] + PLAIN
            elif HOLE in prompt:
                before, after = prompt.split(HOLE, 1)
                text = before + GREEN + fill(model, tok, before, after) + PLAIN + after
            else:
                shown, answer = continue_code(model, tok, prompt)
                text = shown + GREEN + answer + PLAIN
            print(f"{'=' * 60}\n{text}\n{'=' * 60} ({time.time() - started:.0f}s)\n", flush=True)
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
