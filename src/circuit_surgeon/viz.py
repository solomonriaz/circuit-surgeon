"""Publication-grade Matplotlib visualizations and animated GIFs for circuit-surgeon."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BG = "#0d1117"
PANEL = "#161b22"
GRID = "#30363d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
CYAN = "#39d0d8"
CORAL = "#f778ba"
AMBER = "#f0a500"
GREEN = "#3fb950"
VIOLET = "#a371f7"
RED = "#ff6b6b"


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL)
    ax.grid(True, color=GRID, alpha=0.45, linewidth=0.8)
    ax.tick_params(colors=MUTED, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(GRID)


def generate_figures(
    train_summary: dict[str, Any],
    report: dict[str, Any],
    out_dir: Path | str = "artifacts",
) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    arrays = np.load(out / "analysis_arrays.npz")
    saved: list[Path] = []

    # 1. Grokking phase transition figure.
    hist = train_summary["history"]
    prog = train_summary["progress_measures"]
    ep = [r["epoch"] for r in hist]
    tr_acc = [r["train_acc"] * 100 for r in hist]
    va_acc = [r["val_acc"] * 100 for r in hist]
    gini = [r["fourier_gini"] for r in hist]
    wnorm = [r["weight_l2"] for r in hist]
    p_ep = [r["epoch"] for r in prog]
    r_loss = [r["restricted_loss"] for r in prog]
    e_loss = [r["excluded_loss"] for r in prog]
    tr_loss = [r["train_loss"] for r in hist]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), facecolor=BG)
    fig.suptitle(
        f"Grokking Phase Transition — Modular Arithmetic (mod {train_summary['train_cfg']['p']})",
        color=TEXT,
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    _style_ax(axes[0])
    axes[0].plot(ep, tr_acc, color=CYAN, lw=2.2, label="Train Accuracy")
    axes[0].plot(ep, va_acc, color=CORAL, lw=2.4, label="Validation Accuracy")
    axes[0].set_title("Memorization -> Generalization", color=TEXT, fontsize=11, pad=10)
    axes[0].set_xlabel("Epoch", color=MUTED)
    axes[0].set_ylabel("Accuracy (%)", color=MUTED)
    axes[0].set_ylim(-3, 105)
    axes[0].legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=9)

    _style_ax(axes[1])
    axes[1].plot(ep, tr_loss, color=CYAN, lw=1.8, alpha=0.85, label="Full Train Loss")
    axes[1].plot(p_ep, r_loss, color=GREEN, lw=2.2, marker="o", ms=3, label="Restricted Loss (Key Freqs)")
    axes[1].plot(p_ep, e_loss, color=RED, lw=2.2, marker="s", ms=3, label="Excluded Loss (No Key Freqs)")
    axes[1].set_yscale("log")
    axes[1].set_title("Circuit Formation Progress Measures", color=TEXT, fontsize=11, pad=10)
    axes[1].set_xlabel("Epoch", color=MUTED)
    axes[1].set_ylabel("Cross-Entropy Loss (log)", color=MUTED)
    axes[1].legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8.5)

    _style_ax(axes[2])
    axes[2].plot(ep, gini, color=AMBER, lw=2.2, label="Embedding DFT Gini Sparsity")
    ax2 = axes[2].twinx()
    ax2.plot(ep, wnorm, color=VIOLET, lw=2.0, linestyle="--", label="Weight L2 Norm")
    ax2.tick_params(colors=VIOLET, labelsize=9)
    ax2.set_ylabel("L2 Norm", color=VIOLET)
    for sp in ax2.spines.values():
        sp.set_color(GRID)
    axes[2].set_title("Spectral Sparsification & Cleanup", color=TEXT, fontsize=11, pad=10)
    axes[2].set_xlabel("Epoch", color=MUTED)
    axes[2].set_ylabel("Gini Index", color=AMBER)
    axes[2].set_ylim(0, 1.0)
    lines1, labels1 = axes[2].get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    axes[2].legend(lines1 + lines2, labels1 + labels2, facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8.5)

    fig.tight_layout()
    p1 = out / "grokking_phase_transition.png"
    fig.savefig(p1, dpi=160, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    saved.append(p1)

    # 2. Fourier circuit anatomy figure.
    p_val = int(train_summary["train_cfg"]["p"])
    energies = np.asarray(train_summary["final_energies"])
    key_freqs = set(report["key_freqs"])
    neuron_frac = arrays["neuron_freq_frac"]
    peak_freq = arrays["neuron_peak_freq"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), facecolor=BG)
    fig.suptitle(
        f"Discovered Fourier Circuit Anatomy — Key Frequencies k = {sorted(key_freqs)}",
        color=TEXT,
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    _style_ax(axes[0])
    ks = np.arange(1, len(energies) + 1)
    colors = [CORAL if k in key_freqs else "#44546a" for k in ks]
    axes[0].bar(ks, energies, color=colors, width=0.8)
    axes[0].set_title("Embedding $W_E$ DFT Energy Spectrum", color=TEXT, fontsize=11, pad=10)
    axes[0].set_xlabel("Frequency k", color=MUTED)
    axes[0].set_ylabel("L2 Energy", color=MUTED)

    _style_ax(axes[1])
    # Sort neurons by peak frequency and focus on top 120 most specialized neurons.
    purity = neuron_frac.max(axis=1)
    top_n = min(100, neuron_frac.shape[0])
    sel = np.argsort(purity)[-top_n:]
    sel = sel[np.argsort(peak_freq[sel])]
    im = axes[1].imshow(
        neuron_frac[sel],
        aspect="auto",
        cmap="magma",
        interpolation="nearest",
    )
    axes[1].set_title(f"Top-{top_n} MLP Neurons Frequency Purity", color=TEXT, fontsize=11, pad=10)
    tick_pos = np.arange(0, neuron_frac.shape[1], 2)
    axes[1].set_xticks(tick_pos)
    axes[1].set_xticklabels([str(t + 1) for t in tick_pos], color=MUTED, fontsize=8.5)
    axes[1].set_xlabel("Frequency k", color=MUTED)
    axes[1].set_ylabel("Sorted MLP Neurons", color=MUTED)
    cb = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    cb.ax.tick_params(colors=MUTED, labelsize=8)

    # 2D logit Fourier norm (log scale) for low/key frequencies.
    _style_ax(axes[2])
    coeff_e = arrays["coeff_energy"]
    # Collapse cos/sin pairs into integer frequency magnitudes [n_freq+1, n_freq+1].
    n_f = (p_val - 1) // 2
    mag_2d = np.zeros((n_f + 1, n_f + 1), dtype=np.float32)
    mag_2d[0, 0] = coeff_e[0, 0]
    for ka in range(1, n_f + 1):
        ra = slice(2 * ka - 1, 2 * ka + 1)
        mag_2d[ka, 0] = coeff_e[ra, 0].sum()
        mag_2d[0, ka] = coeff_e[0, ra].sum()
        for kb in range(1, n_f + 1):
            rb = slice(2 * kb - 1, 2 * kb + 1)
            mag_2d[ka, kb] = coeff_e[ra, rb].sum()
    im2 = axes[2].imshow(
        np.log10(mag_2d + 1e-4),
        origin="lower",
        cmap="viridis",
        aspect="auto",
    )
    axes[2].set_title("2D Logit Fourier Power log10|F(a, b)|^2", color=TEXT, fontsize=11, pad=10)
    axes[2].set_xlabel("Frequency in b", color=MUTED)
    axes[2].set_ylabel("Frequency in a", color=MUTED)
    cb2 = fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
    cb2.ax.tick_params(colors=MUTED, labelsize=8)

    fig.tight_layout()
    p2 = out / "fourier_circuit_anatomy.png"
    fig.savefig(p2, dpi=160, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    saved.append(p2)

    # 3. SAE Pareto curve + Causal Frequency Surgery + Steering Matrix.
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), facecolor=BG)
    fig.suptitle(
        "Sparse Autoencoder Disentanglement & Causal Weight Surgery",
        color=TEXT,
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    _style_ax(axes[0])
    tk = report["sae_topk_sweep"]
    l1 = report["sae_l1_sweep"]
    axes[0].plot(
        [r["l0"] for r in tk],
        [r["fve"] * 100 for r in tk],
        color=CYAN,
        lw=2.4,
        marker="o",
        ms=6,
        label="TopK SAE (AuxK)",
    )
    l1_sorted = sorted(l1, key=lambda d: d["l0"])
    axes[0].plot(
        [r["l0"] for r in l1_sorted],
        [r["fve"] * 100 for r in l1_sorted],
        color=AMBER,
        lw=2.2,
        marker="^",
        ms=6,
        linestyle="--",
        label="L1 ReLU SAE",
    )
    axes[0].set_title("SAE Sparsity-Fidelity Pareto Frontier", color=TEXT, fontsize=11, pad=10)
    axes[0].set_xlabel("Active Latents (L0)", color=MUTED)
    axes[0].set_ylabel("Variance Explained (%)", color=MUTED)
    axes[0].legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=9)

    _style_ax(axes[1])
    abls = report["freq_ablation_cumulative"]
    labels = [f"-{len(r['removed_freqs'])} key" for r in abls] + ["Control\n(low freq)"]
    accs = [r["acc"] * 100 for r in abls] + [report["control_ablation"]["acc"] * 100]
    bar_cols = [RED] * len(abls) + [GREEN]
    x = np.arange(len(labels))
    axes[1].bar(x, accs, color=bar_cols, width=0.68)
    for xi, acc in zip(x, accs, strict=True):
        axes[1].text(xi, acc + 2.0, f"{acc:.1f}%", ha="center", color=TEXT, fontsize=8.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, color=MUTED, fontsize=8.5)
    axes[1].set_ylim(0, 112)
    axes[1].set_title("Surgical Weight Ablation ($W_E$ DFT)", color=TEXT, fontsize=11, pad=10)
    axes[1].set_ylabel("Model Accuracy (%)", color=MUTED)

    _style_ax(axes[2])
    s_mat = arrays["steer_matrix"] * 100
    shifts = report["steering_shifts"]
    im3 = axes[2].imshow(s_mat, cmap="plasma", vmin=0, vmax=100)
    axes[2].set_xticks(range(len(shifts)))
    axes[2].set_yticks(range(len(shifts)))
    axes[2].set_xticklabels([f"+{s}" for s in shifts], color=MUTED)
    axes[2].set_yticklabels([f"+{s}" for s in shifts], color=MUTED)
    for i in range(len(shifts)):
        for j in range(len(shifts)):
            val = s_mat[i, j]
            axes[2].text(
                j,
                i,
                f"{val:.0f}%",
                ha="center",
                va="center",
                color="#000000" if val > 55 else TEXT,
                fontsize=8.5,
                fontweight="bold",
            )
    axes[2].set_title("Phase-Shift Weight Steering Matrix", color=TEXT, fontsize=11, pad=10)
    axes[2].set_xlabel("Observed Shift (mod p)", color=MUTED)
    axes[2].set_ylabel("Injected Shift $\\Delta$", color=MUTED)
    cb3 = fig.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.04)
    cb3.ax.tick_params(colors=MUTED, labelsize=8)

    fig.tight_layout()
    p3 = out / "sae_pareto_and_surgery.png"
    fig.savefig(p3, dpi=160, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    saved.append(p3)

    # 4. Animated GIF showing spectral emergence during grokking.
    snaps = train_summary["spectrum_snapshots"]
    frames: list[np.ndarray] = []
    max_e = max(max(s["energies"]) for s in snaps) * 1.12
    ep_all = [r["epoch"] for r in hist]
    va_all = [r["val_acc"] * 100 for r in hist]
    tr_all = [r["train_acc"] * 100 for r in hist]
    ks = np.arange(1, len(snaps[0]["energies"]) + 1)

    for s in snaps:
        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10.5, 3.8), facecolor=BG)
        fig.suptitle(
            f"Epoch {s['epoch']:4d}   |   Train Acc: {s['train_acc']*100:5.1f}%   |   Val Acc: {s['val_acc']*100:5.1f}%",
            color=TEXT,
            fontsize=12,
            fontweight="bold",
        )
        _style_ax(ax_l)
        cur_e = np.asarray(s["energies"])
        bar_c = [CORAL if k in key_freqs else "#3d4d63" for k in ks]
        ax_l.bar(ks, cur_e, color=bar_c, width=0.8)
        ax_l.set_ylim(0, max_e)
        ax_l.set_title("Embedding DFT Spectrum", color=TEXT, fontsize=10)
        ax_l.set_xlabel("Frequency k", color=MUTED)
        ax_l.set_ylabel("Energy", color=MUTED)

        _style_ax(ax_r)
        ax_r.plot(ep_all, tr_all, color=CYAN, alpha=0.35, lw=1.5)
        ax_r.plot(ep_all, va_all, color=CORAL, alpha=0.35, lw=1.5)
        mask = [e <= s["epoch"] for e in ep_all]
        ax_r.plot(
            [e for e, m in zip(ep_all, mask, strict=True) if m],
            [v for v, m in zip(tr_all, mask, strict=True) if m],
            color=CYAN,
            lw=2.3,
            label="Train",
        )
        ax_r.plot(
            [e for e, m in zip(ep_all, mask, strict=True) if m],
            [v for v, m in zip(va_all, mask, strict=True) if m],
            color=CORAL,
            lw=2.5,
            label="Val",
        )
        ax_r.scatter([s["epoch"]], [s["val_acc"] * 100], color=AMBER, s=55, zorder=5)
        ax_r.set_ylim(-3, 105)
        ax_r.set_title("Grokking Trajectory", color=TEXT, fontsize=10)
        ax_r.set_xlabel("Epoch", color=MUTED)
        ax_r.set_ylabel("Accuracy (%)", color=MUTED)
        ax_r.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8.5, loc="lower right")

        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        frames.append(buf)
        plt.close(fig)

    # Hold final frame briefly.
    frames.extend([frames[-1]] * 6)
    p4 = out / "grokking_emergence.gif"
    imageio.mimsave(p4, frames, duration=200, loop=0)
    saved.append(p4)
    return saved
