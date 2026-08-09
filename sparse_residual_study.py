"""
sparse_residual_study.py - row-wise residual sidecar accuracy experiment.

Column sidecars preserve a few whole input channels. This script tests a more
localized design: preserve each row's largest quantization residuals.

Example:

    python sparse_residual_study.py --group 128 --budgets 0,0.5,1,2,4 --samples 16
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path

import cudakit          # first: pins torch's cuBLAS ahead of CuPy's
import torch
from transformers import GPT2Model

from outlier import (
    choose_rowwise_residuals,
    quantized_and_residual,
    relative_output_error,
    rowwise_representation_bytes,
    rowwise_sparse_output,
)


DEV = torch.device("cuda")
RESULTS = Path("results")


def parse_budgets(text: str) -> list[float]:
    budgets = [float(x.strip()) for x in text.split(",") if x.strip()]
    for b in budgets:
        if b < 0 or b > 100:
            raise argparse.ArgumentTypeError("budgets are percentages in [0, 100]")
    return budgets


def linear_weight(layer) -> torch.Tensor:
    return layer.weight.t().contiguous().half()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--budgets", type=parse_budgets, default=parse_budgets("0,0.5,1,2,4"))
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    torch.manual_seed(0)
    RESULTS.mkdir(exist_ok=True)

    print(f"loading {args.model}...")
    model = GPT2Model.from_pretrained(args.model).to(DEV).half().eval()
    block = model.h[0]
    layers = [
        ("attn.c_attn.qkv", block.attn.c_attn),
        ("attn.c_proj", block.attn.c_proj),
        ("mlp.c_fc", block.mlp.c_fc),
        ("mlp.c_proj", block.mlp.c_proj),
    ]
    print("  loaded\n")

    rows = []
    print(
        f"{'layer':<18} {'budget':>8} {'perrow':>6} {'N':>6} {'K':>6} | "
        f"{'err':>10} {'recover':>9} {'compr':>7}"
    )
    print("-" * 84)

    for layer_name, layer in layers:
        W = linear_weight(layer)
        n, k = W.shape
        if k % args.group != 0:
            print(f"{layer_name:<18} skipped: K={k} not divisible by G={args.group}")
            continue

        X = torch.randn(args.samples, k, device=DEV, dtype=torch.float16)
        y_ref = X.float() @ W.float().t()
        qweight, scales, zeros, Wq, residual = quantized_and_residual(W, args.group)
        y_w4 = X.float() @ Wq.float().t()
        base_err = relative_output_error(y_w4, y_ref)
        fp16_b = n * k * 2

        for budget in args.budgets:
            per_row = round(k * budget / 100.0)
            sparse_idx, sparse_val = choose_rowwise_residuals(residual, per_row)
            y_mixed = rowwise_sparse_output(Wq, sparse_idx, sparse_val, X)
            err = relative_output_error(y_mixed, y_ref)
            recovery = 0.0 if base_err == 0 else (base_err - err) / base_err
            rep_b = rowwise_representation_bytes(qweight, scales, zeros, n, per_row)
            compression = fp16_b / rep_b

            print(
                f"{layer_name:<18} {budget:>7.2f}% {per_row:>6} {n:>6} {k:>6} | "
                f"{err:>10.4f} {recovery:>8.1%} {compression:>7.2f}"
            )

            rows.append({
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "gpu": cudakit.DEVICE_NAME,
                "model": args.model,
                "layer": layer_name,
                "group_size": args.group,
                "residual_budget_pct": budget,
                "residuals_per_row": per_row,
                "N": n,
                "K": k,
                "samples": args.samples,
                "output_err_rel_l2_mean": err,
                "baseline_w4_err_rel_l2_mean": base_err,
                "error_recovery_frac": recovery,
                "compression": compression,
                "representation_bytes": rep_b,
                "fp16_bytes": fp16_b,
            })

    output = Path(args.output) if args.output else RESULTS / (
        f"sparse_residual_study_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nwrote {output}")


if __name__ == "__main__":
    main()
