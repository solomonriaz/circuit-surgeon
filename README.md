# circuit-surgeon

> **Mechanistic interpretability engine for grokking Transformers: Fourier circuit discovery, TopK Sparse Autoencoders (AuxK), causal path patching, and algebraic weight surgery.**

![CI](https://github.com/solomonriaz/circuit-surgeon/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-39d0d8.svg)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3fb950.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%2F%20CUDA-f778ba.svg)

`circuit-surgeon` trains a transparent, hookable Transformer from scratch on modular arithmetic until it **groks** from memorization to perfect generalization (`100.0%` train / `100.0%` val), tracks **exact Fourier progress measures** across phase transitions and slingshots, fits custom **TopK vs. L1 Sparse Autoencoders** on its MLP activations, and performs **causal weight surgery & phase-shift steering**—proving *mechanistically* that the network learned cyclic trigonometric rotations.

<p align="center">
  <img src="artifacts/grokking_emergence.gif" alt="Grokking phase transition and embedding DFT emergence animation" width="88%" />
</p>

---

## Highlights

- **From-Scratch Hookable Transformer** ([`model.py`](src/circuit_surgeon/model.py)): Explicit per-head `W_Q`, `W_K`, `W_V`, `W_O` projections with first-class residual/attention/MLP activation caching and live forward-pass intervention hooks (zero black-box wrapper dependencies).
- **Fourier Progress Measures** ([`fourier.py`](src/circuit_surgeon/fourier.py)): Exact orthonormal real DFT basis, **Excluded Loss**, **Restricted Loss**, embedding DFT Gini sparsity, 2D logit Fourier spectra, and per-neuron spectral purity maps (following Nanda et al., 2023).
- **Custom TopK & L1 Sparse Autoencoders** ([`sae.py`](src/circuit_surgeon/sae.py)): Implements **TopK SAE with AuxK dead-latent revival** (Gao et al., 2024), tangent-space unit-norm decoder gradients, cross-entropy **loss recovered** splicing, and automated Fourier harmonic feature labeling.
- **Causal Interventions & Weight Surgery** ([`surgery.py`](src/circuit_surgeon/surgery.py)): Mean/zero head ablation, clean→corrupt **head activation patching**, surgical rank-2 DFT subspace removal from `W_E`, and closed-form **phase-shift steering** directly inside `W_U`.
- **Interactive Weight-Surgery Explorer** ([`demo/index.html`](demo/index.html)): Zero-dependency browser app running the **actual trained PyTorch weights** live in JavaScript—scrub grokking epochs, click individual key frequencies to ablate them in real time, and drag a phase-shift slider $\Delta$ to watch predictions deterministically rotate modulo $p$.

---

## Architecture

```mermaid
flowchart LR
    TOK["Tokens [a, +, b, =]"] --> WE["Embedding W_E + W_pos"]
    WE --> ATTN["1-Layer 4-Head Attention<br/>(Explicit Q/K/V/O Hooks)"]
    ATTN --> MLP["ReLU MLP (d_mlp=256)<br/>TopK / L1 SAE Hook Site"]
    MLP --> WU["Unembedding W_U<br/>(Phase-Shift Steering Site)"]
    WU --> LOG["Logits c in Z_37"]
    ATTN -. "Activation Patching" .-> LOG
    WE -. "DFT Frequency Ablation" .-> LOG
```

---

## Experimental Results (Exact Run: `mod 37`, 54,592 Params)

### 1. Grokking Phase Transition & Slingshot Tracking

<p align="center">
  <img src="artifacts/grokking_phase_transition.png" alt="Grokking phase transition, progress measures, and spectral cleanup" width="100%" />
</p>

- **Train / Validation Accuracy:** `100.00%` / `100.00%` (`train_loss = 3.73e-6`, `val_loss = 3.63e-4`, `156.8 s` on 1 CPU thread, `seed=42`).
- **Embedding DFT Gini Sparsity:** climbs from `0.070` (random init) to **`0.809`** peak (`0.783` final) as the network discards memorization noise.
- **Restricted vs. Excluded Loss** using only the 5 discovered key frequencies `k = [3, 13, 14, 15, 17]`:
  - **Restricted** (keep *only* those 5 frequencies): **`100.00%` accuracy** (`loss = 1.55e-5`), tracking the full training loss curve even through both slingshot spikes at epochs ~1,500 and ~2,900.
  - **Excluded** (remove *only* those 5 frequencies): **`1.83%` accuracy** (`loss = 10.88`, below $1/37 = 2.70\%$ random chance).

### 2. Discovered Fourier Circuit Anatomy & Neuron Monosemanticity

<p align="center">
  <img src="artifacts/fourier_circuit_anatomy.png" alt="Discovered Fourier circuit anatomy and neuron purity" width="100%" />
</p>

- **Mean MLP Neuron Fourier Gini:** **`0.899`**
- **Highly Monosemantic Neurons** (>70% output power in a single frequency): **`241 / 256` (`94.1%`)**
- **2D Logit Fourier Diagonal:** Concentrates power sharply along `(13, 13)`, `(15, 15)`, and `(17, 17)`, matching the trigonometric identity $\cos(\omega_k(a + b)) = \cos(\omega_k a)\cos(\omega_k b) - \sin(\omega_k a)\sin(\omega_k b)$.

### 3. Head Activation Patching (Clean → Corrupt `a + 13 mod 37`)

| Attention Head | Logit Recovery (Patching) | Mean-Ablation Accuracy | Mean-Ablation Loss Δ |
| :---: | :---: | :---: | :---: |
| **Head 0** | **41.0%** | 62.82% | +1.4721 |
| **Head 1** | **41.4%** | 60.56% | +1.3871 |
| Head 2 | 3.4% | 62.24% | +2.1321 |
| Head 3 | 4.2% | 58.51% | +2.2824 |

Heads 0 and 1 form the dominant operand-routing circuit, jointly recovering **82.4%** of the clean target logit under corruption.

### 4. TopK SAE (AuxK) vs. L1 ReLU SAE & Causal Weight Surgery

<p align="center">
  <img src="artifacts/sae_pareto_and_surgery.png" alt="TopK vs L1 SAE Pareto curve, surgical weight ablation, and phase-shift steering" width="100%" />
</p>

| SAE Architecture | Sparsity Setting | Active Latents ($L_0$) | Variance Explained (FVE) | CE Loss Recovered | Dead Latents |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **TopK SAE (AuxK)** | `k = 4` | **4.0** | 94.64% | 96.74% | 56.2% |
| **TopK SAE (AuxK)** | `k = 8` | **8.0** | 97.80% | 99.84% | 46.9% |
| **TopK SAE (AuxK)** | `k = 12` | **12.0** | 98.62% | 99.98% | 37.5% |
| **TopK SAE (AuxK)** | **`k = 16`** | **16.0** | **99.01%** | **100.00%** | 27.7% |
| **TopK SAE (AuxK)** | `k = 32` | 32.0 | 99.46% | 99.99% | 4.3% |
| L1 ReLU SAE | `λ = 1.0` | 27.8 | 98.89% | 99.98% | 0.0% |
| L1 ReLU SAE | `λ = 0.5` | 43.2 | 99.28% | 99.98% | 0.0% |
| L1 ReLU SAE | `λ = 0.01` | 153.3 | 99.76% | 100.00% | 0.0% |

**Surgical Weight Ablation (`W_E` DFT removal in descending energy order):**

| Frequencies Removed | Remaining Accuracy | Interpretation |
| :--- | :---: | :--- |
| `[17]` (1 key freq) | **19.1%** | Removing a single dominant circle shatters generalization |
| `[17, 13]` (2 key freqs) | **6.1%** | Near-total collapse |
| `[17, 13, 15]` (3 key freqs) | **2.6%** | Random chance ($1/37 = 2.7\%$) |
| `[17, 13, 15, 3, 14]` (5 key freqs) | **2.8%** | Complete circuit erasure |
| **Control (5 lowest-energy freqs)** | **100.0%** | `KL = 8.58e-5` — zero causal effect |

**Closed-Form Phase-Shift Weight Steering:** Rotating the Fourier `(cos_k, sin_k)` planes inside `W_U` by $\theta_k = 2\pi k \Delta / 37$ achieves **`100.0%` exact shift accuracy** for every tested shift $\Delta \in \{0, 5, 9, 18, 27\}$.

---

## Quickstart

```bash
pip install -e ".[dev]"

# Lint & test suite (DFT orthonormality, hook invariance, TopK L0, surgery APIs)
ruff check src tests
pytest -v

# Train from scratch, run full interpretability suite, generate figures & interactive HTML demo
OMP_NUM_THREADS=1 circuit-surgeon \
  --p 37 --epochs 3500 --lr 3e-3 --weight-decay 1.0 \
  --train-fraction 0.55 --d-model 64 --d-mlp 256 --n-heads 4 \
  --out-dir artifacts --demo-out demo/index.html
```

Open `demo/index.html` directly in any browser to perform live Fourier frequency ablations and phase-shift steering on the actual trained weights.

---

## Repository Layout

```text
circuit-surgeon/
├── src/circuit_surgeon/
│   ├── tasks.py         # Modular arithmetic & polynomial group tasks
│   ├── model.py         # HookedTransformer with explicit Q/K/V/O & caches
│   ├── fourier.py       # Orthonormal real DFT, Gini, restricted/excluded loss
│   ├── sae.py           # TopK (AuxK) & L1 SAEs, loss recovered, harmonic labeling
│   ├── surgery.py       # Head ablation, activation patching, DFT surgery, steering
│   ├── train.py         # Grokking trainer & full mechanistic benchmark runner
│   ├── viz.py           # Dark-theme publication plots & emergence GIF
│   ├── demo_export.py   # Live zero-dependency JS weight-surgery explorer
│   └── cli.py           # `circuit-surgeon` entrypoint
├── tests/               # Math, hook, dataset, SAE, and surgery tests
├── artifacts/           # Saved model.pt, JSON reports, plots, and GIF
└── demo/index.html      # Interactive browser circuit explorer
```

## Limitations & Next Steps

- **Dead latents in TopK SAEs**: Even with AuxK revival, `k=16` leaves `27.7%` dead latents on this very low-dimensional, highly structured task (shrinking to `4.3%` at `k=32`). Tuning `auxk_coeff` and `dead_steps` per `k` reduces dead capacity further.
- **Single-layer scope**: While `HookedTransformer` supports arbitrary `n_layers`, our hero Fourier anatomy and `demo/index.html` JS runner target the classic 1-layer modular addition regime; extending automated circuit discovery (ACDC / attribution patching) to multi-layer induction heads and non-abelian dihedral groups is the natural next step.

## License

MIT © [solomonriaz](https://github.com/solomonriaz)
