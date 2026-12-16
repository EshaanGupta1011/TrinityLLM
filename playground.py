"""A scratch file for trying things out. Change anything here; nothing depends on it."""

import torch

# ------------------------------------------------ RoPE: how fast does each hand turn?
theta = 10000.0
head_dim = 8

# print(torch.arange(0, head_dim, 2))
speeds = theta ** (torch.arange(0, head_dim, 2).float() / head_dim)
speeds = 1/speeds

print("What we want:  1, 0.1, 0.01, 0.001")
print("What we get:  ", speeds.tolist())
