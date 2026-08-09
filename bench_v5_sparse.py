"""
bench_v5_sparse.py - benchmark the v5 row-wise sparse residual CUDA kernel.

This bridges the research idea and the CUDA implementation:

    W4 baseline:      y = W4_dequant @ x
    v5 sparse:        y = W4_dequant @ x + sparse_residual @ x
    FP16 reference:   y = W @ x

Example:

    python bench_v5_sparse.py --budgets 0,2,4,8 --samples 4 --iters 20
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path

import cudakit          # first: pins torch's cuBLAS ahead of CuPy's
import cupy as cp
import torch
import torch.nn.functional as F
from transformers import GPT2Model

import v2
import v5
from outlier import (
    choose_rowwise_residuals,
    quantized_and_residual,
    rowwise_representation_bytes,
    rowwise_sparse_output,
)


DEV = torch.device("cuda")
THREADS = 256
RESULTS = Path("results")


def parse_budgets(text: str) -> list[float]:
    budgets = [float(x.strip()) for x in text.split(",") if x.strip()]
    for b in budgets:
        if b < 0 or b > 100:
            raise argparse.ArgumentTypeError("budgets are percentages in [0, 100]")
    return budgets


def linear_weight(layer) -> torch.Tensor:
    return layer.weight.t().contiguous().half()


def warm_gpu() -> None:
    print("warming GPU clocks...")
    x = torch.randn(4096, 4096, device=DEV, dtype=torch.float16)
    for _ in range(50):
        _ = x @ x
    torch.cuda.synchronize()
    print("  warm")


def launch_v2(kernel, qweight, scales, zeros, x, n: int, k: int, group: int):
    d = [cp.from_dlpack(t.detach()) for t in (qweight, scales, zeros, x)]
    d_y = cp.zeros(n, dtype=cp.float16)
    blocks = (n + v2.ROWS_PER_BLOCK - 1) // v2.ROWS_PER_BLOCK

    def launch():
        kernel((blocks,), (THREADS,), (*d, d_y, n, k, group))

    return launch, d_y


def launch_v5(kernel, qweight, scales, zeros, x, residual_idx, residual_val,
              n: int, k: int, group: int, r: int):
    d = [cp.from_dlpack(t.detach()) for t in (qweight, scales, zeros, x, residual_idx, residual_val)]
    d_y = cp.zeros(n, dtype=cp.float16)
    blocks = (n + v5.ROWS_PER_BLOCK - 1) // v5.ROWS_PER_BLOCK

    def launch():
        kernel((blocks,), (THREADS,), (*d[:4], d[4], d[5], d_y, n, k, group, r))

    return launch, d_y


def bytes_fp16(n: int, k: int) -> int:
    return n * k * 2 + k * 2 + n * 2


def bytes_w4(qweight, scales, zeros, k: int, n: int) -> int:
    return qweight.numel() * 4 + scales.numel() * 2 + zeros.numel() * 2 + k * 2 + n * 2


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--budgets", type=parse_budgets, default=parse_budgets("0,2,4,8"))
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--no-clock-warmup", action="store_true")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    torch.manual_seed(0)
    RESULTS.mkdir(exist_ok=True)

    cudakit.describe()
    print()
    if not args.no_clock_warmup:
        warm_gpu()
        print()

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

    kernel_v2 = cudakit.compile_kernel(v2.SRC, "my_gemv")
    kernel_v5 = cudakit.compile_kernel(v5.SRC, "my_gemv_sparse")
    rows = []

    print(
        f"{'layer':<18} {'budget':>8} {'R':>5} {'N':>6} {'K':>6} | "
        f"{'kerr':>9} {'qerr':>9} {'recover':>8} {'compr':>7} | "
        f"{'cuBLAS':>8} {'v2':>8} {'v5':>8} {'v5/cu':>7}"
    )
    print("-" * 112)

    for layer_name, layer in layers:
        W = linear_weight(layer)
        n, k = W.shape
        if k % args.group != 0:
            print(f"{layer_name:<18} skipped: K={k} not divisible by G={args.group}")
            continue

        qweight, scales, zeros, Wq, residual = quantized_and_residual(W, args.group)
        Wl = W.contiguous()
        fp16_b = bytes_fp16(n, k)
        w4_b = bytes_w4(qweight, scales, zeros, k, n)

        for sample in range(args.samples):
            x = torch.randn(k, device=DEV, dtype=torch.float16)
            y_fp16 = W.float() @ x.float()
            y_w4_ref = Wq.float() @ x.float()

            base_ms = cudakit.bench(
                lambda: F.linear(x.unsqueeze(0), Wl),
                iters=args.iters,
                warmup=args.warmup,
            )
            v2_launch, v2_y_dev = launch_v2(kernel_v2, qweight, scales, zeros, x, n, k, args.group)
            v2_launch()
            cp.cuda.runtime.deviceSynchronize()
            v2_ms = cudakit.bench(v2_launch, iters=args.iters, warmup=args.warmup)

            for budget in args.budgets:
                r = round(k * budget / 100.0)
                residual_idx, residual_val = choose_rowwise_residuals(residual, r)
                y_v5_ref = rowwise_sparse_output(Wq, residual_idx, residual_val, x.unsqueeze(0)).squeeze(0)

                v5_launch, v5_y_dev = launch_v5(
                    kernel_v5, qweight, scales, zeros, x, residual_idx, residual_val,
                    n, k, args.group, r,
                )
                v5_launch()
                cp.cuda.runtime.deviceSynchronize()
                y_v5 = torch.from_dlpack(v5_y_dev)
                v5_ms = cudakit.bench(v5_launch, iters=args.iters, warmup=args.warmup)

                kernel_err = rel_l2(y_v5, y_v5_ref)
                qerr = rel_l2(y_v5_ref, y_fp16)
                w4_qerr = rel_l2(y_w4_ref, y_fp16)
                recovery = 0.0 if w4_qerr == 0 else (w4_qerr - qerr) / w4_qerr
                rep_b = rowwise_representation_bytes(qweight, scales, zeros, n, r) + k * 2 + n * 2
                compression = fp16_b / rep_b

                print(
                    f"{layer_name:<18} {budget:>7.2f}% {r:>5} {n:>6} {k:>6} | "
                    f"{kernel_err:>9.2e} {qerr:>9.4f} {recovery:>7.1%} {compression:>7.2f} | "
                    f"{base_ms:>7.4f}m {v2_ms:>7.4f}m {v5_ms:>7.4f}m {base_ms/v5_ms:>6.2f}x"
                )

                rows.append({
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "gpu": cudakit.DEVICE_NAME,
                    "model": args.model,
                    "layer": layer_name,
                    "sample": sample,
                    "group_size": args.group,
                    "residual_budget_pct": budget,
                    "residuals_per_row": r,
                    "N": n,
                    "K": k,
                    "kernel_err_rel_l2": kernel_err,
                    "quant_err_rel_l2": qerr,
                    "baseline_w4_quant_err_rel_l2": w4_qerr,
                    "error_recovery_frac": recovery,
                    "compression": compression,
                    "cublas_ms": base_ms,
                    "v2_ms": v2_ms,
                    "v5_ms": v5_ms,
                    "v2_speedup_vs_cublas": base_ms / v2_ms,
                    "v5_speedup_vs_cublas": base_ms / v5_ms,
                    "v5_slowdown_vs_v2": v5_ms / v2_ms,
                    "fp16_bytes": fp16_b,
                    "w4_bytes": w4_b,
                    "v5_representation_bytes": rep_b,
                })

    output = Path(args.output) if args.output else RESULTS / (
        f"v5_sparse_bench_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nwrote {output}")


if __name__ == "__main__":
    main()
