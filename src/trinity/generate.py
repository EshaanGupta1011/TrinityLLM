"""Write text with the model."""

import torch


@torch.no_grad()
def generate(
    model,
    prompts: list[list[int]],
    max_new: int,
    stop_id: int | None = None,
    batch_size: int = 32,
) -> list[list[int]]:
    """Continue each prompt, always taking the most likely token. Returns only new tokens.

    Prompts in a batch differ in length. Shorter ones are padded on the right, which is safe
    because attention is causal: a token never sees the padding after it.
    """
    device = next(model.parameters()).device
    limit = model.cfg.max_seq_len
    results = []
    for start in range(0, len(prompts), batch_size):
        group = [p[-(limit - max_new) :] for p in prompts[start : start + batch_size]]
        first = torch.tensor([len(p) for p in group], device=device)
        tokens = torch.zeros(len(group), max(map(len, group)) + max_new, dtype=torch.long)
        for row, p in zip(tokens, group):
            row[: len(p)] = torch.tensor(p)
        tokens = tokens.to(device)
        lengths = first.clone()
        rows = torch.arange(len(group), device=device)
        done = torch.zeros(len(group), dtype=torch.bool, device=device)
        for _ in range(max_new):
            with torch.autocast(device.type, torch.float16, enabled=device.type == "cuda"):
                logits = model(tokens[:, : int(lengths.max())])[0]
            best = logits[rows, lengths - 1].argmax(-1)
            if stop_id is not None:
                done |= best == stop_id
            if done.all():
                break
            tokens[rows[~done], lengths[~done]] = best[~done]
            lengths[~done] += 1
        results += [t[a:b].tolist() for t, a, b in zip(tokens, first, lengths)]
    return results
