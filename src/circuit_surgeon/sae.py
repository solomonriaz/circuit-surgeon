"""TopK and L1 Sparse Autoencoders (SAEs) built from scratch for feature disentanglement."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from circuit_surgeon.model import HookedTransformer


@dataclass(frozen=True)
class SAEConfig:
    """Configuration for Sparse Autoencoder training."""

    d_in: int
    d_latent: int = 256
    k: int = 12
    l1_coeff: float = 0.05
    auxk_coeff: float = 1.0 / 32.0
    auxk_k: int = 32
    dead_steps: int = 100
    lr: float = 3e-3
    steps: int = 600
    batch_size: int = 512
    seed: int = 42


class TopKSAE(nn.Module):
    """TopK Sparse Autoencoder (Gao et al., 2024) with unit-norm decoder and AuxK revival."""

    def __init__(self, d_in: int, d_latent: int, k: int) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_latent = d_latent
        self.k = min(k, d_latent)

        self.b_pre = nn.Parameter(torch.zeros(d_in))
        self.W_enc = nn.Parameter(torch.empty(d_in, d_latent))
        self.b_enc = nn.Parameter(torch.zeros(d_latent))
        self.W_dec = nn.Parameter(torch.empty(d_latent, d_in))

        nn.init.kaiming_uniform_(self.W_enc, a=0.0)
        with torch.no_grad():
            self.W_dec.copy_(self.W_enc.T)
            self.normalize_decoder()

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        norms = self.W_dec.norm(dim=1, keepdim=True).clamp_min(1e-8)
        self.W_dec.div_(norms)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        centered = x - self.b_pre
        pre = F.relu(centered @ self.W_enc + self.b_enc)
        topk_vals, topk_idx = torch.topk(pre, k=self.k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, topk_idx, topk_vals)
        return z, pre, topk_idx

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z, pre, _ = self.encode(x)
        x_hat = z @ self.W_dec + self.b_pre
        return x_hat, z, pre


class L1SAE(nn.Module):
    """Standard ReLU Sparse Autoencoder trained with an L1 sparsity penalty."""

    def __init__(self, d_in: int, d_latent: int) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_latent = d_latent

        self.b_pre = nn.Parameter(torch.zeros(d_in))
        self.W_enc = nn.Parameter(torch.empty(d_in, d_latent))
        self.b_enc = nn.Parameter(torch.zeros(d_latent))
        self.W_dec = nn.Parameter(torch.empty(d_latent, d_in))

        nn.init.kaiming_uniform_(self.W_enc, a=0.0)
        with torch.no_grad():
            self.W_dec.copy_(self.W_enc.T)
            self.normalize_decoder()

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        norms = self.W_dec.norm(dim=1, keepdim=True).clamp_min(1e-8)
        self.W_dec.div_(norms)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = F.relu((x - self.b_pre) @ self.W_enc + self.b_enc)
        x_hat = z @ self.W_dec + self.b_pre
        return x_hat, z


@torch.no_grad()
def evaluate_sae_metrics(
    sae: TopKSAE | L1SAE, acts: torch.Tensor, dead_mask: torch.Tensor | None = None
) -> dict[str, float]:
    """Compute reconstruction quality, L0 sparsity, variance explained, and dead-latent ratio."""
    if isinstance(sae, TopKSAE):
        x_hat, z, _ = sae(acts)
    else:
        x_hat, z = sae(acts)
    mse = F.mse_loss(x_hat, acts).item()
    var = acts.var(dim=0, unbiased=False).sum().item()
    fve = 1.0 - (acts - x_hat).pow(2).sum(dim=-1).mean().item() / max(var, 1e-12)
    l0 = (z > 0).float().sum(dim=-1).mean().item()
    cos = F.cosine_similarity(x_hat, acts, dim=-1).mean().item()
    if dead_mask is None:
        dead_frac = float((z.abs().sum(dim=0) <= 1e-8).float().mean().item())
    else:
        dead_frac = float(dead_mask.float().mean().item())
    return {
        "mse": float(mse),
        "fve": float(fve),
        "l0": float(l0),
        "cosine_sim": float(cos),
        "dead_frac": dead_frac,
    }


def train_sae(
    acts: torch.Tensor, cfg: SAEConfig, kind: str = "topk"
) -> tuple[TopKSAE | L1SAE, dict[str, Any]]:
    """Train either a TopK SAE (with AuxK dead-latent revival) or an L1 ReLU SAE."""
    torch.manual_seed(cfg.seed)
    device = acts.device
    acts_mean = acts.mean(dim=0, keepdim=True)
    n_samples = acts.shape[0]
    g = torch.Generator(device="cpu").manual_seed(cfg.seed)

    if kind == "topk":
        sae: TopKSAE | L1SAE = TopKSAE(cfg.d_in, cfg.d_latent, cfg.k).to(device)
    elif kind == "l1":
        sae = L1SAE(cfg.d_in, cfg.d_latent).to(device)
    else:
        raise ValueError(f"Unknown SAE kind: {kind}")

    with torch.no_grad():
        sae.b_pre.copy_(acts_mean.squeeze(0))

    opt = torch.optim.Adam(sae.parameters(), lr=cfg.lr)
    steps_since_active = torch.zeros(cfg.d_latent, dtype=torch.long, device=device)
    history: list[dict[str, float]] = []

    for step in range(1, cfg.steps + 1):
        idx = torch.randint(0, n_samples, (min(cfg.batch_size, n_samples),), generator=g).to(device)
        batch = acts[idx]
        opt.zero_grad()

        if isinstance(sae, TopKSAE):
            x_hat, z, pre = sae(batch)
            recon_loss = (batch - x_hat).pow(2).sum(dim=-1).mean()
            active = (z > 0).any(dim=0)
            steps_since_active = torch.where(
                active, torch.zeros_like(steps_since_active), steps_since_active + 1
            )
            dead_mask = steps_since_active >= cfg.dead_steps
            aux_loss = torch.zeros((), device=device)
            if dead_mask.any():
                residual = batch - x_hat.detach()
                dead_pre = pre * dead_mask.unsqueeze(0)
                k_aux = min(cfg.auxk_k, int(dead_mask.sum().item()))
                aux_vals, aux_idx = torch.topk(dead_pre, k=k_aux, dim=-1)
                z_aux = torch.zeros_like(dead_pre)
                z_aux.scatter_(-1, aux_idx, aux_vals)
                res_hat = z_aux @ sae.W_dec
                aux_loss = (residual - res_hat).pow(2).sum(dim=-1).mean()
            loss = recon_loss + cfg.auxk_coeff * aux_loss
        else:
            x_hat, z = sae(batch)
            recon_loss = (batch - x_hat).pow(2).sum(dim=-1).mean()
            l1_loss = z.abs().sum(dim=-1).mean()
            active = (z > 0).any(dim=0)
            steps_since_active = torch.where(
                active, torch.zeros_like(steps_since_active), steps_since_active + 1
            )
            loss = recon_loss + cfg.l1_coeff * l1_loss

        loss.backward()
        # Keep decoder gradients tangent to the unit hypersphere for stable dictionary learning.
        if sae.W_dec.grad is not None:
            dot = (sae.W_dec.grad * sae.W_dec).sum(dim=1, keepdim=True)
            sae.W_dec.grad.sub_(dot * sae.W_dec)
        opt.step()
        sae.normalize_decoder()

        if step == 1 or step % 100 == 0 or step == cfg.steps:
            metrics = evaluate_sae_metrics(sae, acts)
            metrics["step"] = float(step)
            history.append(metrics)

    final_metrics = evaluate_sae_metrics(sae, acts)
    return sae, {"kind": kind, "metrics": final_metrics, "history": history}


@torch.no_grad()
def label_sae_features_by_fourier(
    sae: TopKSAE | L1SAE,
    acts: torch.Tensor,
    all_a: torch.Tensor,
    all_b: torch.Tensor,
    p: int,
    candidate_freqs: list[int],
) -> list[dict[str, Any]]:
    """Score each learned SAE latent against cos/sin harmonics of a, b, and (a+b) mod p."""
    z = sae(acts)[1].float().cpu().numpy()  # [N, d_latent]
    a_np = all_a.cpu().numpy().astype(np.float64)
    b_np = all_b.cpu().numpy().astype(np.float64)
    s_np = (a_np + b_np) % p

    basis_cols: list[np.ndarray] = []
    basis_labels: list[tuple[int, str]] = []
    for k in candidate_freqs:
        for var_name, vec in [("a", a_np), ("b", b_np), ("a+b", s_np)]:
            ang = 2.0 * np.pi * k * vec / p
            basis_cols.append(np.cos(ang))
            basis_labels.append((k, f"cos({k}*{var_name})"))
            basis_cols.append(np.sin(ang))
            basis_labels.append((k, f"sin({k}*{var_name})"))
    basis = np.stack(basis_cols, axis=1)  # [N, B]
    basis_centered = basis - basis.mean(axis=0, keepdims=True)
    basis_norm = np.linalg.norm(basis_centered, axis=0) + 1e-12

    features: list[dict[str, Any]] = []
    for j in range(z.shape[1]):
        col = z[:, j]
        fire_rate = float((col > 0).mean())
        if fire_rate <= 1e-5:
            features.append({"latent": j, "fire_rate": 0.0, "freq": None, "label": "dead", "r2": 0.0})
            continue
        col_c = col - col.mean()
        col_n = float(np.linalg.norm(col_c)) + 1e-12
        corrs = (col_c @ basis_centered) / (col_n * basis_norm)
        r2_vals = corrs**2
        best_i = int(np.argmax(r2_vals))
        freq, lbl = basis_labels[best_i]
        features.append(
            {
                "latent": j,
                "fire_rate": fire_rate,
                "freq": int(freq),
                "label": lbl,
                "r2": float(r2_vals[best_i]),
            }
        )
    features.sort(key=lambda d: d["r2"], reverse=True)
    return features


@torch.no_grad()
def sae_loss_recovered(
    model: HookedTransformer,
    sae: TopKSAE | L1SAE,
    all_x: torch.Tensor,
    all_y: torch.Tensor,
    hook_name: str = "blocks.0.mlp.post",
    pos: int = -1,
) -> dict[str, float]:
    """Measure cross-entropy loss & accuracy when splicing SAE reconstructions into the model."""
    clean_logits = model(all_x)[:, pos, :]
    clean_loss = F.cross_entropy(clean_logits, all_y).item()
    clean_acc = (clean_logits.argmax(dim=-1) == all_y).float().mean().item()

    def splice_hook(act: torch.Tensor) -> torch.Tensor:
        out = act.clone()
        x_hat = sae(act[:, pos, :])[0]
        out[:, pos, :] = x_hat
        return out

    def zero_hook(act: torch.Tensor) -> torch.Tensor:
        out = act.clone()
        out[:, pos, :] = 0.0
        return out

    sae_logits = model(all_x, hooks={hook_name: splice_hook})[:, pos, :]
    zero_logits = model(all_x, hooks={hook_name: zero_hook})[:, pos, :]

    sae_loss = F.cross_entropy(sae_logits, all_y).item()
    zero_loss = F.cross_entropy(zero_logits, all_y).item()
    sae_acc = (sae_logits.argmax(dim=-1) == all_y).float().mean().item()
    recovered = 1.0 - (sae_loss - clean_loss) / max(zero_loss - clean_loss, 1e-8)
    return {
        "clean_loss": clean_loss,
        "clean_acc": clean_acc,
        "sae_loss": sae_loss,
        "sae_acc": sae_acc,
        "zero_ablate_loss": zero_loss,
        "loss_recovered": float(recovered),
    }
