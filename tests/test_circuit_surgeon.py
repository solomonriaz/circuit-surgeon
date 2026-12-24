"""Unit and integration tests for circuit-surgeon."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from circuit_surgeon.fourier import (
    dft_matrix,
    embedding_fourier_energy,
    gini_coefficient,
    identify_key_frequencies,
)
from circuit_surgeon.model import HookedTransformer, TransformerConfig
from circuit_surgeon.sae import SAEConfig, TopKSAE, train_sae
from circuit_surgeon.surgery import (
    ablate_attention_heads,
    ablate_fourier_frequencies,
    activation_patch_head,
    steering_confusion_matrix,
)
from circuit_surgeon.tasks import ModularTaskConfig, build_modular_dataset


def test_dft_matrix_is_orthonormal() -> None:
    for p in (11, 23, 53):
        f_mat, names = dft_matrix(p)
        assert f_mat.shape == (p, p)
        assert len(names) == p
        gram = f_mat @ f_mat.T
        assert torch.allclose(gram, torch.eye(p), atol=1e-5)


def test_gini_coefficient_bounds() -> None:
    assert abs(gini_coefficient(torch.ones(10)) - 0.0) < 1e-6
    sparse = torch.zeros(100)
    sparse[0] = 1.0
    assert gini_coefficient(sparse) > 0.98


def test_hooked_transformer_cache_and_identity_hook() -> None:
    cfg = TransformerConfig(vocab_size=19, output_size=17, d_model=32, n_heads=4, d_mlp=64)
    model = HookedTransformer(cfg)
    x = torch.tensor([[1, 17, 5, 18], [3, 17, 11, 18]])
    logits_base, cache = model(x, return_cache=True)
    assert logits_base.shape == (2, 4, 17)
    assert cache["blocks.0.attn.pattern"].shape == (2, 4, 4, 4)
    assert cache["blocks.0.mlp.post"].shape == (2, 4, 64)
    # Identity hook must preserve exact logits.
    logits_hooked = model(x, hooks={"blocks.0.mlp.post": lambda t: t})
    assert torch.allclose(logits_base, logits_hooked, atol=1e-6)


def test_modular_dataset_disjoint_and_exact() -> None:
    cfg = ModularTaskConfig(p=17, operation="add", train_fraction=0.5, seed=7)
    data = build_modular_dataset(cfg)
    assert data["train_x"].shape[0] + data["val_x"].shape[0] == 17 * 17
    assert torch.equal((data["all_a"] + data["all_b"]) % 17, data["all_y"])


def test_topk_sae_sparsity_and_unit_decoder() -> None:
    torch.manual_seed(0)
    acts = torch.randn(256, 32)
    cfg = SAEConfig(d_in=32, d_latent=64, k=6, steps=60, batch_size=128, seed=0)
    sae, info = train_sae(acts, cfg, kind="topk")
    assert isinstance(sae, TopKSAE)
    norms = sae.W_dec.norm(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
    assert info["metrics"]["l0"] <= 6.0 + 1e-5
    assert info["metrics"]["fve"] > 0.3


def test_surgery_and_head_ablation_shapes() -> None:
    cfg_task = ModularTaskConfig(p=17, train_fraction=0.5, seed=1)
    data = build_modular_dataset(cfg_task)
    model = HookedTransformer(
        TransformerConfig(vocab_size=19, output_size=17, d_model=32, n_heads=4, d_mlp=64)
    )
    freqs, energies = identify_key_frequencies(model, 17, top_k=3)
    assert len(freqs) == 3
    assert energies.shape == (8,)
    assert torch.allclose(energies, embedding_fourier_energy(model, 17))
    head_res = ablate_attention_heads(model, data["all_x"], data["all_y"])
    assert len(head_res) == 4
    _, abl_metrics = ablate_fourier_frequencies(model, data["all_x"], data["all_y"], 17, freqs[:1])
    assert 0.0 <= abl_metrics["acc"] <= 1.0


def test_published_steering_turns_only_the_key_frequencies() -> None:
    artifacts = Path(__file__).parents[1] / "artifacts"
    ckpt = torch.load(artifacts / "model.pt", weights_only=True)
    model = HookedTransformer(TransformerConfig(**ckpt["model_cfg"]))
    model.load_state_dict(ckpt["state_dict"])
    shifts = json.loads((artifacts / "analysis_report.json").read_text())["steering_shifts"]
    key_only, _ = steering_confusion_matrix(model, 37, shifts, key_freqs=ckpt["key_freqs"])
    published = np.load(artifacts / "analysis_arrays.npz")["steer_matrix"]
    assert np.allclose(published, key_only, atol=0.01)


def test_heads_can_be_patched_together() -> None:
    model = HookedTransformer(
        TransformerConfig(vocab_size=19, output_size=17, d_model=32, n_heads=4, d_mlp=64)
    )
    data = build_modular_dataset(ModularTaskConfig(p=17))
    corrupt = data["all_x"].clone()
    corrupt[:, 0] = (corrupt[:, 0] + 3) % 17
    rows = activation_patch_head(
        model, data["all_x"], corrupt, data["all_y"], together=[0, 1, 2, 3]
    )
    assert len(rows) == 1
    assert abs(rows[0]["logit_recovery"] - 1.0) < 1e-3
