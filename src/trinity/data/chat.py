"""The chat markers. The v2 tokenizer reserves them now; the chat stage teaches their meaning.

A conversation will look like this, each marker a single token:

    <|system|>You are Trinity, a small assistant.<|end|>
    <|user|>What is a list in Python?<|end|>
    <|assistant|>A list is an ordered collection ...<|end|>

During pretraining the model never sees these tokens. They get their meaning only in the
chat stage, where the model learns to write the assistant's turns and to end them with <|end|>.
"""

SYSTEM, USER, ASSISTANT, END_TURN = "<|system|>", "<|user|>", "<|assistant|>", "<|end|>"
CHAT_TOKENS = [SYSTEM, USER, ASSISTANT, END_TURN]
