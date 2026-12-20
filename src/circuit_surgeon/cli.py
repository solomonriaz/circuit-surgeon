"""Command-line interface for circuit-surgeon."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from circuit_surgeon.demo_export import export_interactive_demo
from circuit_surgeon.train import TrainConfig, run_full_analysis, train_grokking_model
from circuit_surgeon.viz import generate_figures


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="circuit-surgeon",
        description="Train grokking Transformers, fit Sparse Autoencoders, and run causal weight surgery.",
    )
    parser.add_argument("--p", type=int, default=53, help="Prime modulus for Z_p arithmetic.")
    parser.add_argument("--epochs", type=int, default=2600, help="Training epochs.")
    parser.add_argument("--train-fraction", type=float, default=0.40)
    parser.add_argument("--d-model", type=int, default=96)
    parser.add_argument("--d-mlp", type=int, default=384)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out-dir", type=str, default="artifacts")
    parser.add_argument("--demo-out", type=str, default="demo/index.html")
    args = parser.parse_args()

    cfg = TrainConfig(
        p=args.p,
        train_fraction=args.train_fraction,
        d_model=args.d_model,
        n_heads=args.n_heads,
        d_mlp=args.d_mlp,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        seed=args.seed,
        device=args.device,
    )
    print(f"[circuit-surgeon] Training modular arithmetic (mod {cfg.p}) for {cfg.epochs} epochs...")
    model, summary = train_grokking_model(cfg, out_dir=args.out_dir)
    fin = summary["final_metrics"]
    print(
        f"[circuit-surgeon] Done in {summary['train_seconds']:.1f}s | "
        f"Train Acc={fin['train_acc']*100:.2f}% | Val Acc={fin['val_acc']*100:.2f}% | "
        f"Key freqs={summary['key_freqs']}"
    )

    print("[circuit-surgeon] Running SAE benchmark, activation patching, and causal weight surgery...")
    report = run_full_analysis(model, summary, out_dir=args.out_dir)
    print(
        f"[circuit-surgeon] Restricted Acc={report['restricted_final']['acc']*100:.2f}% | "
        f"Excluded Acc={report['excluded_final']['acc']*100:.2f}% | "
        f"Control Ablation Acc={report['control_ablation']['acc']*100:.2f}%"
    )

    saved = generate_figures(summary, report, out_dir=args.out_dir)
    demo_path = export_interactive_demo(model, summary, report, out_html=args.demo_out)
    print("[circuit-surgeon] Saved figures:", [str(p) for p in saved])
    print("[circuit-surgeon] Exported interactive demo:", str(demo_path))
    meta = Path(args.out_dir) / "analysis_report.json"
    print(json.dumps({"key_freqs": report["key_freqs"], "report": str(meta)}, indent=2))


if __name__ == "__main__":
    main()
