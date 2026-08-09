"""
bench_layers.py - reproducible W4A16 benchmarks on real GPT-2 layer weights.

This is the project benchmark, not a one-off demo. It writes CSV results under
results/ so README and report claims can point to saved evidence.

Example:

    python bench_layers.py --groups 32,64,128,256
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
from quant import quantize_w4, dequantize_w4


DEV = torch.device("cuda")
THREADS = 256
RESULTS = Path("results")


def parse_groups(text: str) -> list[int]:
    groups = [int(x.strip()) for x in text.split(",") if x.strip()]
    for g in groups:
        if g <= 0 or g % 8 != 0:
            raise argparse.ArgumentTypeError("group sizes must be positive multiples of 8")
    return groups


def linear_weight(layer) -> torch.Tensor:
    """GPT-2 Conv1D stores [in, out]; kernels expect [out, in]."""
    return layer.weight.t().contiguous().half()


def warm_gpu() -> None:
    print("warming GPU clocks...")
    x = torch.randn(4096, 4096, device=DEV, dtype=torch.float16)
    for _ in range(50):
        _ = x @ x
    torch.cuda.synchronize()
    print("  warm")


def launch_for(kernel, qweight, scales, zeros, x, n: int, k: int, group: int):
    d = [cp.from_dlpack(t.detach()) for t in (qweight, scales, zeros, x)]
    d_y = cp.zeros(n, dtype=cp.float16)
    blocks = (n + v2.ROWS_PER_BLOCK - 1) // v2.ROWS_PER_BLOCK

    def launch():
        kernel((blocks,), (THREADS,), (*d, d_y, n, k, group))

    return launch, d_y


def bytes_w4(qweight, scales, zeros, k: int, n: int) -> int:
    return qweight.numel() * 4 + scales.numel() * 2 + zeros.numel() * 2 + k * 2 + n * 2


def bytes_fp16(n: int, k: int) -> int:
    return n * k * 2 + k * 2 + n * 2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--groups", type=parse_groups, default=parse_groups("32,64,128,256"))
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

    kernel = cudakit.compile_kernel(v2.SRC, "my_gemv")
    rows = []

    print(
        f"{'layer':<18} {'G':>4} {'N':>6} {'K':>6} | "
        f"{'kernel err':>10} {'quant err':>10} {'compr':>7} | "
        f"{'cuBLAS':>8} {'v2':>8} {'speedup':>8}"
    )
    print("-" * 100)

    for layer_name, layer in layers:
        W = linear_weight(layer)
        n, k = W.shape
        x = torch.randn(k, device=DEV, dtype=torch.float16)
        Wl = W.contiguous()
        base_ms = cudakit.bench(
            lambda: F.linear(x.unsqueeze(0), Wl),
            iters=args.iters,
            warmup=args.warmup,
        )

        for group in args.groups:
            if k % group != 0:
                print(f"{layer_name:<18} {group:>4} skipped: K={k} not divisible by G")
                continue

            qweight, scales, zeros = quantize_w4(W, group)
            launch, d_y = launch_for(kernel, qweight, scales, zeros, x, n, k, group)
            launch()
            cp.cuda.runtime.deviceSynchronize()

            y_kernel = torch.from_dlpack(d_y).float()
            y_dequant = dequantize_w4(qweight, scales, zeros, k, group).float() @ x.float()
            y_fp16 = W.float() @ x.float()

            kernel_err = ((y_kernel - y_dequant).norm() / y_dequant.norm()).item()
            quant_err = ((y_dequant - y_fp16).norm() / y_fp16.norm()).item()
            v2_ms = cudakit.bench(launch, iters=args.iters, warmup=args.warmup)

            fp16_b = bytes_fp16(n, k)
            w4_b = bytes_w4(qweight, scales, zeros, k, n)
            speedup = base_ms / v2_ms
            compression = fp16_b / w4_b
            gbps = w4_b / (v2_ms * 1e-3) / 1e9

            print(
                f"{layer_name:<18} {group:>4} {n:>6} {k:>6} | "
                f"{kernel_err:>10.2e} {quant_err:>10.4f} {compression:>7.2f} | "
                f"{base_ms:>7.4f}m {v2_ms:>7.4f}m {speedup:>7.2f}x"
            )

            rows.append({
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "gpu": cudakit.DEVICE_NAME,
                "model": args.model,
                "kernel": "v2",
                "layer": layer_name,
                "group_size": group,
                "N": n,
                "K": k,
                "kernel_err_rel_l2": kernel_err,
                "quant_err_rel_l2": quant_err,
                "compression": compression,
                "cublas_ms": base_ms,
                "kernel_ms": v2_ms,
                "speedup": speedup,
                "kernel_gbps": gbps,
                "w4_bytes": w4_b,
                "fp16_bytes": fp16_b,
            })

    output = Path(args.output) if args.output else RESULTS / (
        f"gpt2_layer_bench_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nwrote {output}")


if __name__ == "__main__":
    main()
