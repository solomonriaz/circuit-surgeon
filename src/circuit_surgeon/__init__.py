"""circuit-surgeon: Mechanistic interpretability & causal weight surgery for algorithmic Transformers."""

from circuit_surgeon.fourier import (
    dft_matrix,
    embedding_fourier_energy,
    excluded_loss,
    gini_coefficient,
    identify_key_frequencies,
    restricted_loss,
)
from circuit_surgeon.model import HookedTransformer, TransformerConfig
from circuit_surgeon.sae import L1SAE, SAEConfig, TopKSAE, train_sae
from circuit_surgeon.surgery import (
    ablate_attention_heads,
    ablate_fourier_frequencies,
    activation_patch_head,
    steer_modular_shift,
)
from circuit_surgeon.tasks import ModularTaskConfig, build_modular_dataset

__all__ = [
    "HookedTransformer",
    "L1SAE",
    "ModularTaskConfig",
    "SAEConfig",
    "TopKSAE",
    "TransformerConfig",
    "ablate_attention_heads",
    "ablate_fourier_frequencies",
    "activation_patch_head",
    "build_modular_dataset",
    "dft_matrix",
    "embedding_fourier_energy",
    "excluded_loss",
    "gini_coefficient",
    "identify_key_frequencies",
    "restricted_loss",
    "steer_modular_shift",
    "train_sae",
]
