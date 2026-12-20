"""Algorithmic datasets for grokking and mechanistic interpretability."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

Operation = Literal["add", "sub", "x2_plus_y2", "add_sq"]


@dataclass(frozen=True)
class ModularTaskConfig:
    """Configuration for a modular arithmetic sequence task: [a, op_tok, b, eq_tok] -> c."""

    p: int = 59
    operation: Operation = "add"
    train_fraction: float = 0.35
    seed: int = 42

    @property
    def op_token(self) -> int:
        return self.p

    @property
    def eq_token(self) -> int:
        return self.p + 1

    @property
    def vocab_size(self) -> int:
        return self.p + 2


def compute_target(a: torch.Tensor, b: torch.Tensor, p: int, operation: Operation) -> torch.Tensor:
    """Evaluate modular group/polynomial target label."""
    if operation == "add":
        return (a + b) % p
    if operation == "sub":
        return (a - b) % p
    if operation == "x2_plus_y2":
        return (a * a + b * b) % p
    if operation == "add_sq":
        return ((a + b) * (a + b)) % p
    raise ValueError(f"Unsupported operation: {operation}")


def build_modular_dataset(
    cfg: ModularTaskConfig, device: torch.device | str = "cpu"
) -> dict[str, torch.Tensor]:
    """Build deterministic full-table train/val split over Z_p x Z_p.

    Returns tensors:
        train_x, val_x: [N, 4] token IDs [a, op, b, =]
        train_y, val_y: [N] target integers in [0, p-1]
        all_x: [p*p, 4], all_y: [p*p]
        all_a, all_b: [p*p]
    """
    g = torch.Generator().manual_seed(cfg.seed)
    grid_a, grid_b = torch.meshgrid(
        torch.arange(cfg.p, dtype=torch.long),
        torch.arange(cfg.p, dtype=torch.long),
        indexing="ij",
    )
    all_a = grid_a.reshape(-1)
    all_b = grid_b.reshape(-1)
    all_y = compute_target(all_a, all_b, cfg.p, cfg.operation)

    n_total = cfg.p * cfg.p
    op_col = torch.full((n_total,), cfg.op_token, dtype=torch.long)
    eq_col = torch.full((n_total,), cfg.eq_token, dtype=torch.long)
    all_x = torch.stack([all_a, op_col, all_b, eq_col], dim=1)

    perm = torch.randperm(n_total, generator=g)
    n_train = int(round(cfg.train_fraction * n_total))
    train_idx = perm[:n_train]
    val_idx = perm[n_train:]

    return {
        "train_x": all_x[train_idx].to(device),
        "train_y": all_y[train_idx].to(device),
        "val_x": all_x[val_idx].to(device),
        "val_y": all_y[val_idx].to(device),
        "train_a": all_a[train_idx].to(device),
        "train_b": all_b[train_idx].to(device),
        "val_a": all_a[val_idx].to(device),
        "val_b": all_b[val_idx].to(device),
        "all_x": all_x.to(device),
        "all_y": all_y.to(device),
        "all_a": all_a.to(device),
        "all_b": all_b.to(device),
    }
