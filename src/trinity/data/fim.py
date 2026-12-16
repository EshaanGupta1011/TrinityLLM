"""Fill-in-the-middle: teach the model to complete code *inside* a file.

A normal model only continues from the left. In an editor the cursor usually has code after
it too. So for about half of the files we cut out a middle part and move it to the end:

    <|fim_prefix|> before <|fim_suffix|> after <|fim_middle|> middle

The model still just predicts the next token, but now it has seen both sides. This is the
prefix-suffix-middle (PSM) order that StarCoder uses.
"""

import random

END, PREFIX, MIDDLE, SUFFIX = (
    "<|endoftext|>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>",
)  # fmt: skip
SPECIAL_TOKENS = [END, PREFIX, MIDDLE, SUFFIX]


def split_middle(text: str, rng: random.Random) -> tuple[str, str, str]:
    """Cut at two random characters, so that cuts inside a word are learned as well."""
    a, b = sorted(rng.randint(0, len(text)) for _ in range(2))
    return text[:a], text[a:b], text[b:]
