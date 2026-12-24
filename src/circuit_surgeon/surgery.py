"""Causal interventions: head ablation, activation patching, weight surgery, and phase steering."""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn.functional as F

from circuit_surgeon.fourier import dft_matrix
from circuit_surgeon.model import HookedTransformer


@torch.no_grad()
def _metrics_vs_clean(
    logits: torch.Tensor, clean_logits: torch.Tensor, targets: torch.Tensor
) -> dict[str, float]:
    loss = F.cross_entropy(logits, targets).item()
    acc = (logits.argmax(dim=-1) == targets).float().mean().item()
    log_p = F.log_softmax(logits, dim=-1)
    q = F.softmax(clean_logits, dim=-1)
    kl = F.kl_div(log_p, q, reduction="batchmean").item()
    return {"loss": float(loss), "acc": float(acc), "kl_from_clean": float(kl)}


@torch.no_grad()
def ablate_attention_heads(
    model: HookedTransformer,
    all_x: torch.Tensor,
    all_y: torch.Tensor,
    layer_idx: int = 0,
    mode: str = "mean",
) -> list[dict[str, float]]:
    """Measure causal effect of ablating each attention head individually."""
    clean_logits, cache = model(all_x, return_cache=True)
    clean_last = clean_logits[:, -1, :]
    clean_loss = F.cross_entropy(clean_last, all_y).item()
    head_out_clean = cache[f"blocks.{layer_idx}.attn.head_out"]  # [N, H, T, D]
    mean_head = head_out_clean.mean(dim=0, keepdim=True)
    results: list[dict[str, float]] = []

    for h in range(model.cfg.n_heads):

        def hook(t: torch.Tensor, head_idx: int = h) -> torch.Tensor:
            out = t.clone()
            out[:, head_idx] = 0.0 if mode == "zero" else mean_head[:, head_idx]
            return out

        abl_logits = model(all_x, hooks={f"blocks.{layer_idx}.attn.head_out": hook})[:, -1, :]
        m = _metrics_vs_clean(abl_logits, clean_last, all_y)
        m["head"] = float(h)
        m["loss_delta"] = m["loss"] - clean_loss
        results.append(m)
    return results


@torch.no_grad()
def activation_patch_head(
    model: HookedTransformer,
    clean_x: torch.Tensor,
    corrupt_x: torch.Tensor,
    clean_y: torch.Tensor,
    layer_idx: int = 0,
    together: list[int] | None = None,
) -> list[dict[str, float]]:
    """Patch each head (or the `together` heads at once) from clean_x into corrupt_x."""
    clean_logits, clean_cache = model(clean_x, return_cache=True)
    corrupt_logits = model(corrupt_x)
    clean_last = clean_logits[:, -1, :]
    corrupt_last = corrupt_logits[:, -1, :]

    idx = torch.arange(clean_y.shape[0], device=clean_y.device)
    clean_target_logit = clean_last[idx, clean_y].mean().item()
    corrupt_target_logit = corrupt_last[idx, clean_y].mean().item()
    denom = clean_target_logit - corrupt_target_logit
    clean_head_out = clean_cache[f"blocks.{layer_idx}.attn.head_out"]

    out_rows: list[dict[str, float]] = []
    for h in [together] if together else range(model.cfg.n_heads):

        def patch(t: torch.Tensor, head_idx: int | list[int] = h) -> torch.Tensor:
            patched = t.clone()
            patched[:, head_idx] = clean_head_out[:, head_idx]
            return patched

        patched_last = model(corrupt_x, hooks={f"blocks.{layer_idx}.attn.head_out": patch})[:, -1, :]
        patched_logit = patched_last[idx, clean_y].mean().item()
        recovery = (patched_logit - corrupt_target_logit) / denom if abs(denom) > 1e-8 else 0.0
        acc = (patched_last.argmax(dim=-1) == clean_y).float().mean().item()
        out_rows.append(
            {
                "head": h if together else float(h),
                "logit_recovery": float(recovery),
                "patched_acc": float(acc),
                "clean_target_logit": float(clean_target_logit),
                "corrupt_target_logit": float(corrupt_target_logit),
            }
        )
    return out_rows


@torch.no_grad()
def ablate_fourier_frequencies(
    model: HookedTransformer,
    all_x: torch.Tensor,
    all_y: torch.Tensor,
    p: int,
    freqs_to_remove: list[int],
) -> tuple[HookedTransformer, dict[str, float]]:
    """Surgically project out selected Fourier frequencies directly from W_E[:p] weights."""
    edited = copy.deepcopy(model)
    f_mat, _ = dft_matrix(p, device=edited.W_E.device)
    w_num = edited.W_E[:p].float()  # [p, d_model]
    coeffs = f_mat @ w_num
    for k in freqs_to_remove:
        if 1 <= k <= (p - 1) // 2:
            coeffs[2 * k - 1] = 0.0
            coeffs[2 * k] = 0.0
    edited.W_E[:p] = (f_mat.T @ coeffs).to(edited.W_E.dtype)

    clean_last = model(all_x)[:, -1, :]
    edited_last = edited(all_x)[:, -1, :]
    metrics = _metrics_vs_clean(edited_last, clean_last, all_y)
    metrics["removed_count"] = float(len(freqs_to_remove))
    return edited, metrics


@torch.no_grad()
def steer_modular_shift(
    model: HookedTransformer,
    p: int,
    shift: int,
    key_freqs: list[int] | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """Causally shift (a + b) mod p -> (a + b + shift) mod p via weight-space Fourier rotation.

    Rotates the Fourier (cos_k, sin_k) planes of the output unembedding W_U by angle
    theta_k = 2*pi*k*shift/p. Pass `key_freqs` to test the model: rotating every frequency only
    renames the outputs, so it works on any model, even an untrained one.
    """
    shifted = copy.deepcopy(model).to(device)
    f_mat, _ = dft_matrix(p, device=device)
    # Apply rotation directly to the unembedding W_U output circle for clean algebraic shift.
    w_u = shifted.W_U.float()  # [d_model, p]
    u_coeff = w_u @ f_mat.T  # [d_model, p]
    n_freq = (p - 1) // 2
    target_freqs = key_freqs if key_freqs is not None else list(range(1, n_freq + 1))

    for k in target_freqs:
        if not (1 <= k <= n_freq):
            continue
        theta = 2.0 * math.pi * k * shift / p
        c, s = math.cos(theta), math.sin(theta)
        # Rotate (cos(2*pi*k*x/p), sin(2*pi*k*x/p)) to evaluate at (x - shift) mod p so peaks move +shift.
        col_c = u_coeff[:, 2 * k - 1].clone()
        col_s = u_coeff[:, 2 * k].clone()
        u_coeff[:, 2 * k - 1] = c * col_c - s * col_s
        u_coeff[:, 2 * k] = s * col_c + c * col_s

    shifted.W_U.copy_((u_coeff @ f_mat).to(shifted.W_U.dtype))

    grid_a, grid_b = torch.meshgrid(
        torch.arange(p, dtype=torch.long, device=device),
        torch.arange(p, dtype=torch.long, device=device),
        indexing="ij",
    )
    all_x = torch.stack(
        [
            grid_a.reshape(-1),
            torch.full((p * p,), p, dtype=torch.long, device=device),
            grid_b.reshape(-1),
            torch.full((p * p,), p + 1, dtype=torch.long, device=device),
        ],
        dim=1,
    )
    orig_y = (grid_a + grid_b).reshape(-1) % p
    target_shifted_y = (orig_y + shift) % p

    preds = shifted(all_x)[:, -1, :].argmax(dim=-1)
    shifted_acc = (preds == target_shifted_y).float().mean().item()
    orig_acc = (preds == orig_y).float().mean().item()
    # Measure circular mean prediction error modulo p.
    diff = (preds - target_shifted_y) % p
    signed = torch.where(diff <= p // 2, diff, diff - p).float().abs().mean().item()
    return {
        "shift": float(shift),
        "shifted_acc": float(shifted_acc),
        "orig_acc": float(orig_acc),
        "mean_circular_error": float(signed),
    }


@torch.no_grad()
def steering_confusion_matrix(
    model: HookedTransformer, p: int, shifts: list[int], key_freqs: list[int] | None = None
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """Compute shift-target match matrix across several discrete phase shifts."""
    mat = np.zeros((len(shifts), len(shifts)), dtype=np.float32)
    rows: list[dict[str, float]] = []
    device = model.W_E.device
    grid_a, grid_b = torch.meshgrid(
        torch.arange(p, dtype=torch.long, device=device),
        torch.arange(p, dtype=torch.long, device=device),
        indexing="ij",
    )
    all_x = torch.stack(
        [
            grid_a.reshape(-1),
            torch.full((p * p,), p, dtype=torch.long, device=device),
            grid_b.reshape(-1),
            torch.full((p * p,), p + 1, dtype=torch.long, device=device),
        ],
        dim=1,
    )
    base_y = (grid_a + grid_b).reshape(-1) % p

    for i, s_in in enumerate(shifts):
        info = steer_modular_shift(model, p, s_in, key_freqs=key_freqs, device=device)
        rows.append(info)
        # Re-evaluate preds for full matrix against candidate shifts.
        edited = copy.deepcopy(model)
        f_mat, _ = dft_matrix(p, device=device)
        u_coeff = edited.W_U.float() @ f_mat.T
        n_freq = (p - 1) // 2
        target_freqs = key_freqs if key_freqs is not None else list(range(1, n_freq + 1))
        for k in target_freqs:
            if not (1 <= k <= n_freq):
                continue
            th = 2.0 * math.pi * k * s_in / p
            c, s = math.cos(th), math.sin(th)
            col_c = u_coeff[:, 2 * k - 1].clone()
            col_s = u_coeff[:, 2 * k].clone()
            u_coeff[:, 2 * k - 1] = c * col_c - s * col_s
            u_coeff[:, 2 * k] = s * col_c + c * col_s
        edited.W_U.copy_((u_coeff @ f_mat).to(edited.W_U.dtype))
        preds = edited(all_x)[:, -1, :].argmax(dim=-1)
        for j, s_out in enumerate(shifts):
            mat[i, j] = float((preds == ((base_y + s_out) % p)).float().mean().item())
    return mat, rows
