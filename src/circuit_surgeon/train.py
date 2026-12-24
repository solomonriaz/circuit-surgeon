"""Training loop and mechanistic progress-measure logger for grokking Transformers."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from circuit_surgeon.fourier import (
    embedding_fourier_energy,
    excluded_loss,
    fourier_logits_decomposition,
    gini_coefficient,
    identify_key_frequencies,
    neuron_logit_frequency_map,
    restricted_loss,
)
from circuit_surgeon.model import HookedTransformer, TransformerConfig
from circuit_surgeon.sae import (
    SAEConfig,
    label_sae_features_by_fourier,
    sae_loss_recovered,
    train_sae,
)
from circuit_surgeon.surgery import (
    ablate_attention_heads,
    ablate_fourier_frequencies,
    activation_patch_head,
    steering_confusion_matrix,
)
from circuit_surgeon.tasks import ModularTaskConfig, build_modular_dataset


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters for inducing crisp grokking on modular arithmetic."""

    p: int = 53
    operation: str = "add"
    train_fraction: float = 0.40
    d_model: int = 96
    n_heads: int = 4
    d_mlp: int = 384
    n_layers: int = 1
    lr: float = 2e-3
    weight_decay: float = 1.0
    epochs: int = 2600
    eval_every: int = 50
    top_k_freqs: int = 5
    seed: int = 42
    device: str = "auto"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def weight_l2_norm(model: HookedTransformer) -> float:
    total = 0.0
    for p in model.parameters():
        total += float(p.detach().float().pow(2).sum().item())
    return float(np.sqrt(total))


def train_grokking_model(
    cfg: TrainConfig, out_dir: Path | str = "artifacts"
) -> tuple[HookedTransformer, dict[str, Any]]:
    """Train a 1-layer Transformer on modular arithmetic and log mechanistic phase transitions."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg.device)
    torch.manual_seed(cfg.seed)

    task_cfg = ModularTaskConfig(
        p=cfg.p,
        operation=cfg.operation,  # type: ignore[arg-type]
        train_fraction=cfg.train_fraction,
        seed=cfg.seed,
    )
    data = build_modular_dataset(task_cfg, device=device)

    model_cfg = TransformerConfig(
        vocab_size=task_cfg.vocab_size,
        output_size=cfg.p,
        seq_len=4,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        d_mlp=cfg.d_mlp,
        n_layers=cfg.n_layers,
        use_layernorm=False,
        seed=cfg.seed,
    )
    model = HookedTransformer(model_cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        betas=(0.9, 0.98),
        weight_decay=cfg.weight_decay,
    )

    train_x, train_y = data["train_x"], data["train_y"]
    val_x, val_y = data["val_x"], data["val_y"]
    all_a, all_b, all_y = data["all_a"], data["all_b"], data["all_y"]

    history: list[dict[str, Any]] = []
    spectrum_snapshots: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    # Pass 1: Train model and collect lightweight snapshots (compute restricted/excluded using final key freqs later).
    ckpt_states: list[tuple[int, dict[str, torch.Tensor]]] = []
    # Align snapshot cadence to eval_every so modulo triggers evenly (~26 snapshots).
    snapshot_every = cfg.eval_every * max(1, round((cfg.epochs / 26) / cfg.eval_every))

    for epoch in range(0, cfg.epochs + 1):
        if epoch > 0:
            model.train()
            optimizer.zero_grad()
            logits = model(train_x)[:, -1, :]
            loss = F.cross_entropy(logits, train_y)
            loss.backward()
            optimizer.step()

        if epoch % cfg.eval_every == 0 or epoch == cfg.epochs:
            model.eval()
            with torch.no_grad():
                tr_logits = model(train_x)[:, -1, :]
                va_logits = model(val_x)[:, -1, :]
                tr_loss = F.cross_entropy(tr_logits, train_y).item()
                va_loss = F.cross_entropy(va_logits, val_y).item()
                tr_acc = (tr_logits.argmax(dim=-1) == train_y).float().mean().item()
                va_acc = (va_logits.argmax(dim=-1) == val_y).float().mean().item()
                energies = embedding_fourier_energy(model, cfg.p).cpu().numpy()
                gini = gini_coefficient(energies)
                wnorm = weight_l2_norm(model)

            row: dict[str, Any] = {
                "epoch": epoch,
                "train_loss": float(tr_loss),
                "val_loss": float(va_loss),
                "train_acc": float(tr_acc),
                "val_acc": float(va_acc),
                "fourier_gini": float(gini),
                "weight_l2": float(wnorm),
            }
            history.append(row)
            if epoch == 0 or epoch % 500 == 0 or epoch == cfg.epochs:
                print(
                    f"  ep {epoch:4d}/{cfg.epochs} | tr_acc={tr_acc*100:5.1f}% | "
                    f"va_acc={va_acc*100:5.1f}% | gini={gini:.3f} | l2={wnorm:.2f} | "
                    f"{time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

            if epoch % snapshot_every == 0 or epoch == cfg.epochs:
                spectrum_snapshots.append(
                    {
                        "epoch": epoch,
                        "train_acc": float(tr_acc),
                        "val_acc": float(va_acc),
                        "energies": [float(v) for v in energies],
                    }
                )
                ckpt_states.append(
                    (epoch, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
                )

    elapsed = time.perf_counter() - t0
    key_freqs, final_energies = identify_key_frequencies(model, cfg.p, top_k=cfg.top_k_freqs)

    # Evaluate restricted/excluded loss retroactively along the trajectory using final discovered frequencies.
    probe = HookedTransformer(model_cfg).to(device)
    progress_rows: list[dict[str, Any]] = []
    for ep, state in ckpt_states:
        probe.load_state_dict({k: v.to(device) for k, v in state.items()})
        probe.eval()
        r_loss, r_acc = restricted_loss(probe, all_a, all_b, all_y, cfg.p, key_freqs)
        e_loss, e_acc = excluded_loss(probe, all_a, all_b, all_y, cfg.p, key_freqs)
        progress_rows.append(
            {
                "epoch": ep,
                "restricted_loss": float(r_loss),
                "restricted_acc": float(r_acc),
                "excluded_loss": float(e_loss),
                "excluded_acc": float(e_acc),
            }
        )

    # Save checkpoint.
    ckpt_path = out_path / "model.pt"
    torch.save(
        {
            "model_cfg": model_cfg.to_dict(),
            "train_cfg": cfg.to_dict(),
            "state_dict": model.state_dict(),
            "key_freqs": key_freqs,
        },
        ckpt_path,
    )

    summary = {
        "train_cfg": cfg.to_dict(),
        "model_cfg": model_cfg.to_dict(),
        "param_count": model.count_parameters(),
        "train_seconds": float(elapsed),
        "key_freqs": key_freqs,
        "final_energies": [float(v) for v in final_energies.cpu().numpy()],
        "final_metrics": history[-1],
        "history": history,
        "progress_measures": progress_rows,
        "spectrum_snapshots": spectrum_snapshots,
    }
    (out_path / "train_summary.json").write_text(json.dumps(summary, indent=2))
    return model, summary


def run_full_analysis(
    model: HookedTransformer,
    train_summary: dict[str, Any],
    out_dir: Path | str = "artifacts",
) -> dict[str, Any]:
    """Run Fourier circuit analysis, SAE comparison, head patching, ablation, and steering."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    cfg = train_summary["train_cfg"]
    p = int(cfg["p"])
    key_freqs: list[int] = [int(k) for k in train_summary["key_freqs"]]

    task_cfg = ModularTaskConfig(
        p=p,
        operation=cfg["operation"],
        train_fraction=float(cfg["train_fraction"]),
        seed=int(cfg["seed"]),
    )
    data = build_modular_dataset(task_cfg, device=device)
    all_x, all_y = data["all_x"], data["all_y"]
    all_a, all_b = data["all_a"], data["all_b"]

    model.eval()
    _, cache = model(all_x, return_cache=True)
    mlp_acts = cache["blocks.0.mlp.post"][:, -1, :].detach()

    # 2D Fourier logit spectrum & neuron-frequency specialization.
    _, coeff_energy, _ = fourier_logits_decomposition(model, p, device=device)
    neuron_freq_frac, neuron_peak_freq = neuron_logit_frequency_map(model, p)
    neuron_gini = [gini_coefficient(row) for row in neuron_freq_frac]

    # TopK SAE vs L1 SAE Pareto benchmark.
    topk_results: list[dict[str, Any]] = []
    best_topk_sae = None
    best_topk_k = 16
    for k in (4, 8, 12, 16, 24, 32):
        sae_cfg = SAEConfig(d_in=mlp_acts.shape[1], d_latent=256, k=k, steps=500, seed=42)
        sae, info = train_sae(mlp_acts, sae_cfg, kind="topk")
        rec = sae_loss_recovered(model, sae, all_x, all_y, hook_name="blocks.0.mlp.post", pos=-1)
        topk_results.append({"k": k, **info["metrics"], **rec})
        if k == best_topk_k:
            best_topk_sae = sae

    l1_results: list[dict[str, Any]] = []
    for coeff in (0.01, 0.03, 0.08, 0.2, 0.5, 1.0):
        sae_cfg = SAEConfig(
            d_in=mlp_acts.shape[1], d_latent=256, l1_coeff=coeff, steps=500, seed=42
        )
        sae, info = train_sae(mlp_acts, sae_cfg, kind="l1")
        rec = sae_loss_recovered(model, sae, all_x, all_y, hook_name="blocks.0.mlp.post", pos=-1)
        l1_results.append({"l1_coeff": coeff, **info["metrics"], **rec})

    assert best_topk_sae is not None
    labeled_features = label_sae_features_by_fourier(
        best_topk_sae, mlp_acts, all_a, all_b, p, key_freqs
    )

    # Attention head ablation & activation patching (corrupt token a -> (a+13) mod p).
    head_ablation = ablate_attention_heads(model, all_x, all_y, layer_idx=0, mode="mean")
    corrupt_x = all_x.clone()
    corrupt_x[:, 0] = (corrupt_x[:, 0] + 13) % p
    head_patching = activation_patch_head(model, all_x, corrupt_x, all_y, layer_idx=0)
    by_recovery = sorted(range(len(head_patching)), key=lambda h: -head_patching[h]["logit_recovery"])
    top_two = activation_patch_head(
        model, all_x, corrupt_x, all_y, layer_idx=0, together=sorted(by_recovery[:2])
    )[0]

    # Causal Fourier weight surgery: remove top frequencies cumulatively by descending energy.
    all_energies = np.asarray(train_summary["final_energies"])
    key_freqs_by_energy = sorted(key_freqs, key=lambda f: float(all_energies[f - 1]), reverse=True)
    freq_ablation: list[dict[str, Any]] = []
    for i in range(1, len(key_freqs_by_energy) + 1):
        subset = key_freqs_by_energy[:i]
        _, m = ablate_fourier_frequencies(model, all_x, all_y, p, subset)
        freq_ablation.append({"removed_freqs": subset, **m})

    # Control: remove an equal number of NON-key (lowest-energy) frequencies.
    low_order = np.argsort(all_energies)
    control_freqs = sorted(int(idx) + 1 for idx in low_order[: len(key_freqs)])
    _, control_metrics = ablate_fourier_frequencies(model, all_x, all_y, p, control_freqs)

    # Steer the key frequencies only: turning all of them just renames the outputs, for any model.
    shifts = [0, max(1, p // 7), max(2, p // 4), max(3, p // 2), max(4, (3 * p) // 4)]
    shifts = sorted(set(s % p for s in shifts))
    steer_mat, steer_rows = steering_confusion_matrix(model, p, shifts, key_freqs=key_freqs)

    # Compute exact restricted & excluded loss on final model.
    r_loss, r_acc = restricted_loss(model, all_a, all_b, all_y, p, key_freqs)
    e_loss, e_acc = excluded_loss(model, all_a, all_b, all_y, p, key_freqs)

    # Compact 2D Fourier heatmap summary (DC + top 20 freqs).
    coeff_np = coeff_energy.cpu().numpy()

    # Save arrays needed by plotting & demo export separately.
    np.savez_compressed(
        out_path / "analysis_arrays.npz",
        coeff_energy=coeff_np,
        neuron_freq_frac=neuron_freq_frac,
        neuron_peak_freq=neuron_peak_freq,
        steer_matrix=steer_mat,
    )

    report = {
        "key_freqs": key_freqs,
        "control_freqs": control_freqs,
        "restricted_final": {"loss": r_loss, "acc": r_acc},
        "excluded_final": {"loss": e_loss, "acc": e_acc},
        "mean_neuron_fourier_gini": float(np.mean(neuron_gini)),
        "high_purity_neurons_gt_0_7": int(np.sum(np.max(neuron_freq_frac, axis=1) > 0.7)),
        "total_neurons": int(neuron_freq_frac.shape[0]),
        "sae_topk_sweep": topk_results,
        "sae_l1_sweep": l1_results,
        "top_sae_features": labeled_features[:16],
        "head_ablation": head_ablation,
        "head_patching": head_patching,
        "head_patching_top_two_together": top_two,
        "freq_ablation_cumulative": freq_ablation,
        "control_ablation": control_metrics,
        "steering_shifts": shifts,
        "steering_key_freqs_only": steer_rows,
    }
    (out_path / "analysis_report.json").write_text(json.dumps(report, indent=2))
    return report
