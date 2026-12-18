"""Llama-style decoder with a mixture-of-experts MLP.

Shapes used in the comments:
    B = batch, T = tokens, C = model width (dim), H = heads, D = head width (C / H)
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from trinity.config import ModelConfig


# ---------------------------------------------------------------- 1. RMSNorm
class RMSNorm(nn.Module):
    """Rescale each token's vector to a standard size, then apply a learned gain."""

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        h = x.float()
        mean_square = h.pow(2).mean(dim=-1, keepdim=True)
        return h * torch.rsqrt(mean_square + self.eps) * self.weight


# ---------------------------------------------------------------- 2. RoPE
def build_rope(head_dim, max_seq_len, theta=10_000.0):
    """Return cos and sin tables of shape (max_seq_len, head_dim / 2).

    Each pair of channels rotates at its own speed. Pair 0 turns by 1 radian per
    position, and later pairs turn more and more slowly.
    """
    speeds = theta ** (torch.arange(0, head_dim, 2).float() / head_dim)
    speeds = 1/speeds
    positions = torch.arange(max_seq_len).float()
    angles = torch.outer(positions, speeds)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """Rotate each channel pair of x by its position's angle. x is (B, H, T, D)."""
    a = x[..., 0::2]
    b = x[..., 1::2]
    rotated_a = a * cos - b * sin
    rotated_b = a * sin + b * cos
    return torch.stack((rotated_a, rotated_b), dim=-1).flatten(-2).type_as(x)


# ---------------------------------------------------------------- 3. Attention
class Attention(nn.Module):
    """Causal multi-head self-attention: each token gathers information from the past."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.q = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.k = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.v = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.out = nn.Linear(cfg.dim, cfg.dim, bias=False)

    def split_heads(self, x):
        B, T, C = x.shape
        return x.view(B, T, self.n_heads, C // self.n_heads).transpose(1, 2)

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q = self.split_heads(self.q(x))
        k = self.split_heads(self.k(x))
        v = self.split_heads(self.v(x))

        # Position goes into the matching step (who looks at whom).
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).reshape(B, T, C)
        return self.out(y)


# ---------------------------------------------------------------- 4. MLP
class MLP(nn.Module):
    """SwiGLU: one branch carries content, the other decides how much gets through."""

    def __init__(self, dim, hidden):
        super().__init__()
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


# ---------------------------------------------------------------- 5. Mixture of experts
class MoE(nn.Module):
    """Several MLPs. A small router picks the best few for each token and mixes them.

    Returns (output, balance_loss). Without the balance loss the router tends to send
    everything to one favourite expert while the others never learn.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_experts = cfg.n_experts
        self.k = cfg.experts_per_token
        self.router = nn.Linear(cfg.dim, cfg.n_experts, bias=False)
        self.experts = nn.ModuleList(
            MLP(cfg.dim, cfg.mlp_hidden) for _ in range(cfg.n_experts)
        )

    def forward(self, x):
        B, T, C = x.shape
        flat = x.reshape(B * T, C)

        # How well does each expert suit each token? float() keeps softmax safe in fp16.
        probs = F.softmax(self.router(flat).float(), dim=-1)  # (B*T, n_experts)
        weights, chosen = probs.topk(self.k, dim=-1)  # both (B*T, k)
        weights = weights/ weights.sum(dim = -1, keepdim=True)

        # Sort the (token, expert) pairs by expert, so each expert gets one block of rows.
        # Example with k=2: chosen [[2, 0], [0, 1]] gives order [1, 2, 3, 0], so the rows
        # come from tokens [0, 1, 1, 0] and go to experts [0, 0, 1, 2]: counts [2, 1, 1, 0].
        # Every expert runs, even with 0 rows, so that each one gets a gradient (DDP needs it).
        order = chosen.flatten().argsort(stable=True)
        token = order // self.k
        # The only point where the CPU waits for the GPU: it needs the counts to cut the rows.
        counts = torch.bincount(chosen.flatten(), minlength=self.n_experts).tolist()
        rows = flat[token].split(counts)
        y = torch.cat([expert(r) for expert, r in zip(self.experts, rows)])
        y = y * weights.flatten()[order, None]
        out = torch.zeros_like(flat).index_add_(0, token, y.type_as(flat))

        return out.view(B, T, C), self.balance_loss(probs, chosen)

    def balance_loss(self, probs, chosen):
        """1.0 when tokens are spread evenly over the experts, larger when they are not."""
        used = F.one_hot(chosen, self.n_experts).float().mean(dim=(0, 1))
        wanted = probs.mean(dim=0)
        return self.n_experts * (used * wanted).sum()


# ---------------------------------------------------------------- 6. Block
class Block(nn.Module):
    """Attention, then MLP. Each one adds its result to the running vector x."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.mlp_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.is_moe = cfg.n_experts > 1
        self.mlp = MoE(cfg) if self.is_moe else MLP(cfg.dim, cfg.mlp_hidden)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.attn_norm(x), cos, sin)
        y = self.mlp(self.mlp_norm(x))
        y, balance = y if self.is_moe else (y, x.new_zeros(()))
        return x + y, balance


# ---------------------------------------------------------------- 7. The full model
class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)

        # Weight tying: reading a token and predicting a token share one table.
        self.embed.weight = self.head.weight

        cos, sin = build_rope(cfg.dim // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        self.apply(self._init_weights)
        # Every block adds to x twice. Smaller output layers keep x from growing with depth.
        for name, p in self.named_parameters():
            if name.endswith(("attn.out.weight", "down.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)

    def forward(self, tokens, targets=None):
        """Return (logits, loss, balance_loss).

        targets[:, t] is the token that follows tokens[:, t]; the data loader does the
        shift. loss is plain cross-entropy, or None without targets. balance_loss is the
        average over layers; the training loop adds it with a small weight.
        """
        T = tokens.shape[1]
        cos, sin = self.cos[:T], self.sin[:T]

        x = self.embed(tokens)
        balance = x.new_zeros(())
        for block in self.blocks:
            x, block_balance = block(x, cos, sin)
            balance += block_balance
        x = self.norm(x)
        logits = self.head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), targets.reshape(-1))
        return logits, loss, balance / len(self.blocks)
