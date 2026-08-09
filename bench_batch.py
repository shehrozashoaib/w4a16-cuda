"""
bench_batch.py - sweep batch size, check correctness, time both variants.

Step 2/3 of the batch study. Predictions were committed first, in
results/batch_predictions.md (commit 845a2ed), and are NOT consulted here.

    python bench_batch.py
    python bench_batch.py --shape 4096x11008 --batches 1,2,4,8,16,32,64
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cudakit          # first: pins torch's cuBLAS ahead of CuPy's
import cupy as cp
import torch
import torch.nn.functional as F

import batched
from quant import quantize_w4, dequantize_w4, GROUP_SIZE

ap = argparse.ArgumentParser()
ap.add_argument("--shape", default="4096x11008", help="KxN")
ap.add_argument("--batches", default="1,2,4,8,16,32,64")
ap.add_argument("--csv", default="results/batch_sweep.csv")
ap.add_argument("--md", default="results/batch_sweep.md")
ap.add_argument("--tile-k", type=int, default=512)
ap.add_argument("--variants", default="global_x,shared_x,tiled")
args = ap.parse_args()
VARIANTS = args.variants.split(",")

K, N = (int(v) for v in args.shape.lower().split("x"))
BATCHES = [int(b) for b in args.batches.split(",")]

dev = torch.device("cuda")
torch.manual_seed(0)
cudakit.describe()
print(f"\nshape K={K} N={N}\n")

# Ada allows up to 99 KB dynamic shared memory per block, but only if the
# kernel opts in via the max_dynamic_shared_size_bytes attribute; the default
# cap is 48 KB. We opt in below, so the real ceiling is 99 KB.
SMEM_CAP = 99 * 1024

W = torch.randn(N, K, device=dev, dtype=torch.float16) * 0.02
qw, sc, zp = quantize_w4(W, GROUP_SIZE)
Wq = dequantize_w4(qw, sc, zp, K, GROUP_SIZE).float()
d_qw, d_sc, d_zp = (cp.from_dlpack(t.detach()) for t in (qw, sc, zp))

# Warm the clocks so the first measurement is not taken at idle frequency.
_w = torch.randn(4096, 4096, device=dev, dtype=torch.float16)
for _ in range(50):
    _ = _w @ _w
torch.cuda.synchronize()

rows = []
print(f"{'B':>4} {'variant':<10} {'regs':>5} {'smem_KB':>8} {'rel_err':>9} "
      f"{'ms':>9} {'vs cuBLAS':>10} {'TFLOP/s':>9}")
print("-" * 74)

for B in BATCHES:
    # x is [K, B]: the B activations for one weight are contiguous.
    x_kb = torch.randn(K, B, device=dev, dtype=torch.float16).contiguous()
    ref = Wq @ x_kb.float()                       # [N, B]

    # cuBLAS baseline on the same problem, FP16 weights.
    Wl = W.contiguous()
    xb = x_kb.t().contiguous()                    # [B, K] for F.linear
    base_ms = cudakit.bench(lambda: F.linear(xb, Wl))

    d_x = cp.from_dlpack(x_kb.detach())

    for variant in VARIANTS:
        smem = batched.shared_bytes(variant, K, B, args.tile_k)
        if smem > SMEM_CAP:
            print(f"{B:>4} {variant:<10} {'':>5} {smem/1024:>8.0f} "
                  f"{'skipped: exceeds 48 KB dynamic shared cap':>40}")
            rows.append({"K": K, "N": N, "batch": B, "variant": variant,
                         "status": "skipped_smem", "smem_bytes": smem})
            continue

        try:
            kern = cudakit.compile_kernel(
                batched.source(variant, B, args.tile_k), "gemm_w4a16")
        except Exception as e:
            print(f"{B:>4} {variant:<10} COMPILE FAILED: {str(e)[:60]}")
            rows.append({"K": K, "N": N, "batch": B, "variant": variant,
                         "status": "compile_failed"})
            continue

        if smem > 48 * 1024:
            # Opt in to Ada's larger dynamic shared allocation.
            kern.max_dynamic_shared_size_bytes = smem

        d_y = cp.zeros((N, B), dtype=cp.float16)
        blocks = (N + batched.ROWS_PER_BLOCK - 1) // batched.ROWS_PER_BLOCK
        launch = lambda k=kern, s=smem: k(
            (blocks,), (batched.THREADS,),
            (d_qw, d_sc, d_zp, d_x, d_y, N, K, GROUP_SIZE), shared_mem=s)

        launch()
        cp.cuda.runtime.deviceSynchronize()
        got = torch.from_dlpack(d_y).float()
        rel = ((got - ref).norm() / ref.norm()).item()

        if rel > 2e-2:
            print(f"{B:>4} {variant:<10} {kern.num_regs:>5} {smem/1024:>8.1f} "
                  f"{rel:>9.2e}  WRONG -- not timed")
            rows.append({"K": K, "N": N, "batch": B, "variant": variant,
                         "status": "wrong", "rel_err": rel})
            continue

        ms = cudakit.bench(launch)
        tflops = 2 * B * K * N / (ms * 1e-3) / 1e12
        print(f"{B:>4} {variant:<10} {kern.num_regs:>5} {smem/1024:>8.1f} "
              f"{rel:>9.2e} {ms:>9.4f} {base_ms/ms:>10.2f}x {tflops:>9.1f}")
        rows.append({"K": K, "N": N, "batch": B, "variant": variant,
                     "status": "ok", "regs": kern.num_regs, "smem_bytes": smem,
                     "rel_err": rel, "ms": ms, "cublas_ms": base_ms,
                     "speedup": base_ms / ms, "tflops": tflops})
    print()

Path(args.csv).parent.mkdir(exist_ok=True)
keys = sorted({k for r in rows for k in r})
with open(args.csv, "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=keys)
    wr.writeheader()
    wr.writerows(rows)
print(f"wrote {args.csv}")

ok = [r for r in rows if r.get("status") == "ok"]
L = ["# Batch sweep: MEASURED", "",
     f"K={K}, N={N}. Predictions in `batch_predictions.md`, committed first.", "",
     "| B | variant | regs | smem KB | rel err | ms | vs cuBLAS | TFLOP/s |",
     "|---:|---|---:|---:|---:|---:|---:|---:|"]
for r in ok:
    L.append(f"| {r['batch']} | {r['variant']} | {r['regs']} | "
             f"{r['smem_bytes']/1024:.1f} | {r['rel_err']:.1e} | {r['ms']:.4f} | "
             f"{r['speedup']:.2f}x | {r['tflops']:.1f} |")
skipped = [r for r in rows if r.get("status") != "ok"]
if skipped:
    L += ["", "## Not measured", "",
          "| B | variant | reason |", "|---:|---|---|"]
    for r in skipped:
        L.append(f"| {r['batch']} | {r['variant']} | {r['status']} |")
Path(args.md).write_text("\n".join(L) + "\n")
print(f"wrote {args.md}")
