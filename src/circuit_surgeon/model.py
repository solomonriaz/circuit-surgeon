"""Hookable decoder-only Transformer built from scratch for mechanistic interpretability."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class TransformerConfig:
    """Architecture hyperparameters for HookedTransformer."""

    vocab_size: int
    output_size: int
    seq_len: int = 4
    d_model: int = 128
    n_heads: int = 4
    d_mlp: int = 512
    n_layers: int = 1
    use_layernorm: bool = False
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention exposing per-head Q/K/V, scores, patterns, and outputs."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        # Explicit per-head projections for clean OV / QK circuit analysis.
        self.W_Q = nn.Parameter(torch.empty(n_heads, d_model, self.d_head))
        self.W_K = nn.Parameter(torch.empty(n_heads, d_model, self.d_head))
        self.W_V = nn.Parameter(torch.empty(n_heads, d_model, self.d_head))
        self.W_O = nn.Parameter(torch.empty(n_heads, self.d_head, d_model))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        std = 1.0 / math.sqrt(self.d_model)
        for p in (self.W_Q, self.W_K, self.W_V):
            nn.init.normal_(p, mean=0.0, std=std)
        nn.init.normal_(self.W_O, mean=0.0, std=1.0 / math.sqrt(self.d_model * self.n_heads))

    def forward(
        self,
        x: torch.Tensor,
        layer_idx: int,
        cache: dict[str, torch.Tensor] | None = None,
        hooks: dict[str, Callable[[torch.Tensor], torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = torch.einsum("btd,hdk->bhtk", x, self.W_Q)
        k = torch.einsum("btd,hdk->bhtk", x, self.W_K)
        v = torch.einsum("btd,hdk->bhtk", x, self.W_V)

        scores = torch.einsum("bhtk,bhsk->bhts", q, k) / math.sqrt(self.d_head)
        mask = torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device), diagonal=1
        )
        scores = scores.masked_fill(mask, float("-inf"))
        pattern = F.softmax(scores, dim=-1)

        if hooks and f"blocks.{layer_idx}.attn.pattern" in hooks:
            pattern = hooks[f"blocks.{layer_idx}.attn.pattern"](pattern)

        z = torch.einsum("bhts,bhsk->bhtk", pattern, v)
        if hooks and f"blocks.{layer_idx}.attn.z" in hooks:
            z = hooks[f"blocks.{layer_idx}.attn.z"](z)

        head_out = torch.einsum("bhtk,hkd->bhtd", z, self.W_O)
        if hooks and f"blocks.{layer_idx}.attn.head_out" in hooks:
            head_out = hooks[f"blocks.{layer_idx}.attn.head_out"](head_out)

        attn_out = head_out.sum(dim=1)
        if hooks and f"blocks.{layer_idx}.attn.out" in hooks:
            attn_out = hooks[f"blocks.{layer_idx}.attn.out"](attn_out)

        if cache is not None:
            cache[f"blocks.{layer_idx}.attn.q"] = q.detach()
            cache[f"blocks.{layer_idx}.attn.k"] = k.detach()
            cache[f"blocks.{layer_idx}.attn.v"] = v.detach()
            cache[f"blocks.{layer_idx}.attn.pattern"] = pattern.detach()
            cache[f"blocks.{layer_idx}.attn.z"] = z.detach()
            cache[f"blocks.{layer_idx}.attn.head_out"] = head_out.detach()
            cache[f"blocks.{layer_idx}.attn.out"] = attn_out.detach()

        return attn_out


class MLP(nn.Module):
    """Two-layer ReLU MLP exposing pre- and post-activation tensors."""

    def __init__(self, d_model: int, d_mlp: int) -> None:
        super().__init__()
        self.W_in = nn.Parameter(torch.empty(d_model, d_mlp))
        self.b_in = nn.Parameter(torch.zeros(d_mlp))
        self.W_out = nn.Parameter(torch.empty(d_mlp, d_model))
        self.b_out = nn.Parameter(torch.zeros(d_model))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.W_in, mean=0.0, std=1.0 / math.sqrt(self.W_in.shape[0]))
        nn.init.normal_(self.W_out, mean=0.0, std=1.0 / math.sqrt(self.W_out.shape[0]))
        nn.init.zeros_(self.b_in)
        nn.init.zeros_(self.b_out)

    def forward(
        self,
        x: torch.Tensor,
        layer_idx: int,
        cache: dict[str, torch.Tensor] | None = None,
        hooks: dict[str, Callable[[torch.Tensor], torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        pre = x @ self.W_in + self.b_in
        post = F.relu(pre)
        if hooks and f"blocks.{layer_idx}.mlp.post" in hooks:
            post = hooks[f"blocks.{layer_idx}.mlp.post"](post)
        out = post @ self.W_out + self.b_out
        if hooks and f"blocks.{layer_idx}.mlp.out" in hooks:
            out = hooks[f"blocks.{layer_idx}.mlp.out"](out)

        if cache is not None:
            cache[f"blocks.{layer_idx}.mlp.pre"] = pre.detach()
            cache[f"blocks.{layer_idx}.mlp.post"] = post.detach()
            cache[f"blocks.{layer_idx}.mlp.out"] = out.detach()
        return out


class TransformerBlock(nn.Module):
    """Single residual Transformer block with optional Pre-LayerNorm."""

    def __init__(self, cfg: TransformerConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.use_layernorm = cfg.use_layernorm
        self.ln1 = nn.LayerNorm(cfg.d_model) if cfg.use_layernorm else nn.Identity()
        self.ln2 = nn.LayerNorm(cfg.d_model) if cfg.use_layernorm else nn.Identity()
        self.attn = CausalSelfAttention(cfg.d_model, cfg.n_heads)
        self.mlp = MLP(cfg.d_model, cfg.d_mlp)

    def forward(
        self,
        resid: torch.Tensor,
        cache: dict[str, torch.Tensor] | None = None,
        hooks: dict[str, Callable[[torch.Tensor], torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        if hooks and f"blocks.{self.layer_idx}.resid_pre" in hooks:
            resid = hooks[f"blocks.{self.layer_idx}.resid_pre"](resid)
        if cache is not None:
            cache[f"blocks.{self.layer_idx}.resid_pre"] = resid.detach()

        resid = resid + self.attn(self.ln1(resid), self.layer_idx, cache=cache, hooks=hooks)
        if hooks and f"blocks.{self.layer_idx}.resid_mid" in hooks:
            resid = hooks[f"blocks.{self.layer_idx}.resid_mid"](resid)
        if cache is not None:
            cache[f"blocks.{self.layer_idx}.resid_mid"] = resid.detach()

        resid = resid + self.mlp(self.ln2(resid), self.layer_idx, cache=cache, hooks=hooks)
        if hooks and f"blocks.{self.layer_idx}.resid_post" in hooks:
            resid = hooks[f"blocks.{self.layer_idx}.resid_post"](resid)
        if cache is not None:
            cache[f"blocks.{self.layer_idx}.resid_post"] = resid.detach()
        return resid


class HookedTransformer(nn.Module):
    """Minimal, transparent Transformer with first-class activation caching and intervention hooks.

    Following Nanda et al. (2023), LayerNorm is disabled by default for modular arithmetic so
    Fourier circuits and exact logit attribution stay linear and analytically clean.
    """

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        self.W_E = nn.Parameter(torch.empty(cfg.vocab_size, cfg.d_model))
        self.W_pos = nn.Parameter(torch.empty(cfg.seq_len, cfg.d_model))
        self.blocks = nn.ModuleList([TransformerBlock(cfg, i) for i in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model) if cfg.use_layernorm else nn.Identity()
        self.W_U = nn.Parameter(torch.empty(cfg.d_model, cfg.output_size))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        std = 1.0 / math.sqrt(self.cfg.d_model)
        nn.init.normal_(self.W_E, mean=0.0, std=std)
        nn.init.normal_(self.W_pos, mean=0.0, std=std)
        nn.init.normal_(self.W_U, mean=0.0, std=std)
        for block in self.blocks:
            block.attn.reset_parameters()
            block.mlp.reset_parameters()

    def forward(
        self,
        tokens: torch.Tensor,
        return_cache: bool = False,
        hooks: dict[str, Callable[[torch.Tensor], torch.Tensor]] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        cache: dict[str, torch.Tensor] | None = {} if return_cache else None
        bsz, seq_len = tokens.shape
        if seq_len > self.cfg.seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds configured {self.cfg.seq_len}")

        resid = self.W_E[tokens] + self.W_pos[:seq_len].unsqueeze(0)
        if hooks and "embed" in hooks:
            resid = hooks["embed"](resid)
        if cache is not None:
            cache["embed"] = resid.detach()

        for block in self.blocks:
            resid = block(resid, cache=cache, hooks=hooks)

        resid = self.ln_f(resid)
        if hooks and "resid_final" in hooks:
            resid = hooks["resid_final"](resid)
        logits = resid @ self.W_U
        if cache is not None:
            cache["resid_final"] = resid.detach()
            cache["logits"] = logits.detach()
            return logits, cache
        return logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
