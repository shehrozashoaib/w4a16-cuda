"""
sweep_quant.py - measure W4 quantization error/compression tradeoffs.

This script is intentionally kernel-free: it isolates the quality cost of the
quantizer before kernel performance enters the picture.

Example:

    python sweep_quant.py --groups 32,64,128,256 --samples 16
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path

import cudakit          # first: pins torch's cuBLAS ahead of CuPy's
import torch
from transformers import GPT2Model

from quant import quantize_w4, dequantize_w4


DEV = torch.device("cuda")
RESULTS = Path("results")


def parse_groups(text: str) -> list[int]:
    groups = [int(x.strip()) for x in text.split(",") if x.strip()]
    for g in groups:
        if g <= 0 or g % 8 != 0:
            raise argparse.ArgumentTypeError("group sizes must be positive multiples of 8")
    return groups


def linear_weight(layer) -> torch.Tensor:
    return layer.weight.t().contiguous().half()


def fp16_bytes(n: int, k: int) -> int:
    return n * k * 2


def w4_bytes(qweight, scales, zeros) -> int:
    return qweight.numel() * 4 + scales.numel() * 2 + zeros.numel() * 2


def output_error(W: torch.Tensor, Wq: torch.Tensor, samples: int) -> float:
    """Relative output error averaged over random calibration activations."""
    errs = []
    k = W.shape[1]
    for _ in range(samples):
        x = torch.randn(k, device=DEV, dtype=torch.float16)
        yq = Wq.float() @ x.float()
        yf = W.float() @ x.float()
        errs.append(((yq - yf).norm() / yf.norm()).item())
    return sum(errs) / len(errs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--groups", type=parse_groups, default=parse_groups("32,64,128,256"))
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
    print(f"{'layer':<18} {'G':>4} {'N':>6} {'K':>6} | {'w err':>10} {'y err':>10} {'compr':>7}")
    print("-" * 72)

    for layer_name, layer in layers:
        W = linear_weight(layer)
        n, k = W.shape
        for group in args.groups:
            if k % group != 0:
                print(f"{layer_name:<18} {group:>4} skipped: K={k} not divisible by G")
                continue

            qweight, scales, zeros = quantize_w4(W, group)
            Wq = dequantize_w4(qweight, scales, zeros, k, group)
            w_err = ((Wq.float() - W.float()).norm() / W.float().norm()).item()
            y_err = output_error(W, Wq, args.samples)
            compression = fp16_bytes(n, k) / w4_bytes(qweight, scales, zeros)

            print(f"{layer_name:<18} {group:>4} {n:>6} {k:>6} | {w_err:>10.4f} {y_err:>10.4f} {compression:>7.2f}")

            rows.append({
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "gpu": cudakit.DEVICE_NAME,
                "model": args.model,
                "layer": layer_name,
                "group_size": group,
                "N": n,
                "K": k,
                "weight_err_rel_fro": w_err,
                "output_err_rel_l2_mean": y_err,
                "samples": args.samples,
                "compression": compression,
            })

    output = Path(args.output) if args.output else RESULTS / (
        f"quant_sweep_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nwrote {output}")


if __name__ == "__main__":
    main()
