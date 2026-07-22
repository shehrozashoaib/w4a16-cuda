"""
06 - The optimization progression, measured.

Runs every kernel version against the cuBLAS FP16 baseline on the same shapes,
checks each for correctness first, and prints one table. This is the artifact
that goes in the README: not a single fast number, but a sequence of changes
each with its measured effect.

Rules enforced here:
  * correctness is checked BEFORE timing -- a fast wrong kernel is worthless
  * L2 is flushed between iterations (cudakit.bench default)
  * bandwidth is quoted against MEASURED peak, not the spec sheet
"""
import cudakit          # first: pins torch's cuBLAS DLL ahead of CuPy's
import cupy as cp
import torch

import kernels
from quant import GROUP_SIZE, quantize_w4, dequantize_w4

cudakit.describe()
print()

VERSIONS = [
    # (label, source, entry point, threads/block, rows per block)
    ("v1 naive (1 thread/row)", kernels.NAIVE, "gemv_w4a16_naive", 256, 256),
    ("v2 warp/row + shuffle",   kernels.WARP,  "gemv_w4a16_warp",  256, 8),
]

compiled = [(label, cudakit.compile_kernel(src, name), tpb, rpb)
            for label, src, name, tpb, rpb in VERSIONS]

dev = torch.device("cuda")
torch.manual_seed(0)

SHAPES = [(4096, 4096), (4096, 11008), (11008, 4096)]

for K, N in SHAPES:
    W = torch.randn(N, K, device=dev, dtype=torch.float16) * 0.02
    x = torch.randn(K, device=dev, dtype=torch.float16)

    qw, sc, zp = quantize_w4(W, GROUP_SIZE)
    ref = (dequantize_w4(qw, sc, zp, K, GROUP_SIZE).float() @ x.float())

    cqw, csc, czp = (cp.from_dlpack(t.detach()) for t in (qw, sc, zp))
    cx = cp.from_dlpack(x.detach())
    cy = cp.empty(N, dtype=cp.float16)

    w4_bytes = qw.numel() * 4 + sc.numel() * 2 + zp.numel() * 2 + K * 2 + N * 2
    fp16_bytes = N * K * 2 + K * 2 + N * 2

    Wl = W.contiguous()
    base_ms = cudakit.bench(lambda: torch.nn.functional.linear(x.unsqueeze(0), Wl))

    print(f"--- K={K}  N={N}  batch 1 "
          f"({fp16_bytes/1024**2:.0f} MiB fp16 -> {w4_bytes/1024**2:.0f} MiB w4) ---")
    cudakit.report("  cuBLAS FP16 baseline", base_ms, fp16_bytes)

    for label, kern, tpb, rows_per_block in compiled:
        cy.fill(0)
        blocks = (N + rows_per_block - 1) // rows_per_block
        launch = lambda k=kern, b=blocks, t=tpb: k(
            (b,), (t,), (cqw, csc, czp, cx, cy, N, K, GROUP_SIZE))

        launch()
        cp.cuda.runtime.deviceSynchronize()
        rel = ((torch.from_dlpack(cy).float() - ref).norm() / ref.norm()).item()

        if rel > 2e-2:
            print(f"  {label:<30} REL ERR {rel:.2e} -- WRONG, not timed")
            continue

        ms = cudakit.bench(launch)
        occupancy = blocks * tpb / (cudakit.SM_COUNT * 1536) * 100
        cudakit.report(f"  {label}", ms, w4_bytes, baseline_ms=base_ms)
        print(f"  {'':<32} {blocks:>5} blocks, {occupancy:5.1f}% of resident-thread capacity")
    print()

print("""The speedup column is measured against cuBLAS FP16 on the same shape.
Anything below 1.00x is losing despite moving ~3.8x fewer bytes, which means
the kernel is failing to convert its byte advantage into time.""")
