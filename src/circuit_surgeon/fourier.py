"""Fourier-basis mechanistic progress measures (Nanda et al., 2023)."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from circuit_surgeon.model import HookedTransformer


def dft_matrix(p: int, device: torch.device | str = "cpu") -> tuple[torch.Tensor, list[str]]:
    """Construct an orthonormal real Discrete Fourier Transform matrix F of shape [p, p].

    Row 0 is the DC component 1/sqrt(p). For each frequency k in 1..(p-1)//2, consecutive rows
    store sqrt(2/p)*cos(2*pi*k*x/p) and sqrt(2/p)*sin(2*pi*k*x/p).
    """
    xs = torch.arange(p, dtype=torch.float32, device=device)
    rows: list[torch.Tensor] = [torch.full((p,), 1.0 / math.sqrt(p), device=device)]
    names: list[str] = ["const"]
    n_freq = (p - 1) // 2
    scale = math.sqrt(2.0 / p)
    for k in range(1, n_freq + 1):
        angle = 2.0 * math.pi * k * xs / p
        rows.append(scale * torch.cos(angle))
        names.append(f"cos_{k}")
        rows.append(scale * torch.sin(angle))
        names.append(f"sin_{k}")
    if p % 2 == 0:
        rows.append((1.0 / math.sqrt(p)) * torch.cos(math.pi * xs))
        names.append(f"cos_{p // 2}")
    return torch.stack(rows, dim=0), names


def gini_coefficient(values: np.ndarray | torch.Tensor) -> float:
    """Compute Gini sparsity index in [0, 1] for non-negative values."""
    arr = values.detach().cpu().numpy() if isinstance(values, torch.Tensor) else np.asarray(values)
    arr = np.abs(arr.astype(np.float64)).ravel()
    total = arr.sum()
    if total <= 1e-12:
        return 0.0
    arr = np.sort(arr)
    n = arr.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * arr)) / (n * total) - (n + 1.0) / n)


@torch.no_grad()
def embedding_fourier_energy(model: HookedTransformer, p: int) -> torch.Tensor:
    """Return energy per integer frequency k=1..(p-1)//2 in the numeric token embeddings W_E[:p]."""
    w_e = model.W_E[:p].float()  # [p, d_model]
    f_mat, _ = dft_matrix(p, device=w_e.device)
    proj = f_mat @ w_e  # [p, d_model]
    row_energy = (proj**2).sum(dim=1)  # [p]
    n_freq = (p - 1) // 2
    energies = []
    for k in range(1, n_freq + 1):
        idx_cos = 2 * k - 1
        idx_sin = 2 * k
        energies.append(row_energy[idx_cos] + row_energy[idx_sin])
    return torch.stack(energies)


@torch.no_grad()
def identify_key_frequencies(
    model: HookedTransformer, p: int, top_k: int = 5
) -> tuple[list[int], torch.Tensor]:
    """Identify the dominant Fourier frequencies k in [1, (p-1)//2] from embedding energy."""
    energies = embedding_fourier_energy(model, p)
    k = min(top_k, energies.numel())
    top_idx = torch.topk(energies, k=k).indices
    freqs = sorted(int(i.item()) + 1 for i in top_idx)
    return freqs, energies


@torch.no_grad()
def fourier_logits_decomposition(
    model: HookedTransformer, p: int, device: torch.device | str = "cpu"
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Compute full [p, p, p] logits table on (a, b) pairs and project inputs into 2D DFT basis.

    Returns:
        logits_grid: [p, p, p] logits for final '=' token predicting c in 0..p-1
        coeff_energy: [p, p] energy of 2D Fourier coefficients summed over output classes
        names: list of length p naming each 1D DFT basis row
    """
    grid_a, grid_b = torch.meshgrid(
        torch.arange(p, dtype=torch.long, device=device),
        torch.arange(p, dtype=torch.long, device=device),
        indexing="ij",
    )
    op = torch.full_like(grid_a, p)
    eq = torch.full_like(grid_a, p + 1)
    all_x = torch.stack([grid_a, op, grid_b, eq], dim=-1).reshape(-1, 4)
    logits = model(all_x)[:, -1, :].float()  # [p*p, p]
    logits_grid = logits.reshape(p, p, p)
    f_mat, _names = dft_matrix(p, device=device)
    # Transform along a and b axes
    fourier_3d = torch.einsum("ia,jb,abc->ijc", f_mat, f_mat, logits_grid)
    coeff_energy = (fourier_3d**2).sum(dim=-1)
    return logits_grid, coeff_energy, _names


def _frequency_row_indices(freqs: list[int], p: int) -> list[int]:
    """Map integer frequencies k>=1 to DFT basis row indices (cos_k, sin_k)."""
    rows = [0]
    n_freq = (p - 1) // 2
    for k in freqs:
        if 1 <= k <= n_freq:
            rows.append(2 * k - 1)
            rows.append(2 * k)
    return sorted(set(rows))


@torch.no_grad()
def _project_logits_by_freqs(
    logits_grid: torch.Tensor, p: int, freqs: list[int], keep_only: bool
) -> torch.Tensor:
    f_mat, _ = dft_matrix(p, device=logits_grid.device)
    fourier = torch.einsum("ia,jb,abc->ijc", f_mat, f_mat, logits_grid)
    rows = _frequency_row_indices(freqs, p)
    mask = torch.zeros(p, p, dtype=torch.bool, device=logits_grid.device)
    for r in rows:
        mask[r, :] = True
        mask[:, r] = True
    if keep_only:
        # Keep only subspace spanned by (cos_k/sin_k, const) combinations for selected freqs.
        sub_mask = torch.zeros(p, p, dtype=torch.bool, device=logits_grid.device)
        for i in rows:
            for j in rows:
                sub_mask[i, j] = True
        filtered = fourier * sub_mask.unsqueeze(-1)
    else:
        # Remove diagonal/joint frequency components belonging to key frequencies (keep DC=0).
        remove_mask = torch.zeros(p, p, dtype=torch.bool, device=logits_grid.device)
        key_rows = [r for r in rows if r != 0]
        for i in key_rows:
            for j in key_rows:
                remove_mask[i, j] = True
            remove_mask[i, 0] = True
            remove_mask[0, i] = True
        filtered = fourier * (~remove_mask).unsqueeze(-1)
    return torch.einsum("ia,jb,ijc->abc", f_mat, f_mat, filtered)


@torch.no_grad()
def restricted_loss(
    model: HookedTransformer,
    all_a: torch.Tensor,
    all_b: torch.Tensor,
    targets: torch.Tensor,
    p: int,
    key_freqs: list[int],
) -> tuple[float, float]:
    """Cross-entropy loss and accuracy keeping ONLY the selected Fourier frequencies."""
    logits_grid, _, _ = fourier_logits_decomposition(model, p, device=all_a.device)
    proj = _project_logits_by_freqs(logits_grid, p, key_freqs, keep_only=True)
    selected = proj[all_a, all_b]
    loss = F.cross_entropy(selected, targets).item()
    acc = (selected.argmax(dim=-1) == targets).float().mean().item()
    return loss, acc


@torch.no_grad()
def excluded_loss(
    model: HookedTransformer,
    all_a: torch.Tensor,
    all_b: torch.Tensor,
    targets: torch.Tensor,
    p: int,
    key_freqs: list[int],
) -> tuple[float, float]:
    """Cross-entropy loss and accuracy after EXCLUDING the selected Fourier frequencies."""
    logits_grid, _, _ = fourier_logits_decomposition(model, p, device=all_a.device)
    proj = _project_logits_by_freqs(logits_grid, p, key_freqs, keep_only=False)
    selected = proj[all_a, all_b]
    loss = F.cross_entropy(selected, targets).item()
    acc = (selected.argmax(dim=-1) == targets).float().mean().item()
    return loss, acc


@torch.no_grad()
def neuron_logit_frequency_map(
    model: HookedTransformer, p: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute DFT power of the neuron->output map W_out @ W_U and return per-neuron peak freq."""
    w_logit = (model.blocks[0].mlp.W_out @ model.W_U).float()  # [d_mlp, p]
    f_mat, _ = dft_matrix(p, device=w_logit.device)
    proj = w_logit @ f_mat.T  # [d_mlp, p]
    n_freq = (p - 1) // 2
    freq_power = np.zeros((w_logit.shape[0], n_freq), dtype=np.float32)
    proj_np = proj.detach().cpu().numpy()
    for k in range(1, n_freq + 1):
        freq_power[:, k - 1] = proj_np[:, 2 * k - 1] ** 2 + proj_np[:, 2 * k] ** 2
    totals = freq_power.sum(axis=1, keepdims=True) + 1e-12
    freq_frac = freq_power / totals
    return freq_frac, np.argmax(freq_frac, axis=1) + 1
