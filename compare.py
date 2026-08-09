"""
compare.py - run v1, v2, v3 back-to-back on the same machine state.

Comparing versions from separate runs is unreliable: GPU clocks and background
load drift over minutes. Running them in one process, seconds apart, controls
for that. Each version is checked for correctness first, then timed.

    C:\\Users\\shoaibsa\\AppData\\Local\\anaconda3\\envs\\cudadev\\python.exe compare.py
"""
import csv
import argparse
from datetime import datetime
import glob
import importlib
import os
from pathlib import Path
import re

import cudakit          # first: pins torch's cuBLAS ahead of CuPy's
import cupy as cp
import torch

from quant import quantize_w4, dequantize_w4, GROUP_SIZE

# Auto-discover every vN.py in this folder, numerically sorted. To add a kernel,
# just drop in v5.py -- no edit here.
def _vnum(name):
    m = re.match(r"v(\d+)", name)
    return int(m.group(1)) if m else 0

ALL_VERSIONS = sorted(
    (os.path.splitext(os.path.basename(p))[0] for p in glob.glob("v[0-9]*.py")),
    key=_vnum,
)
THREADS = 256
RESULTS = Path("results")

dev = torch.device("cuda")
torch.manual_seed(0)
rows = []


def parse_versions(text):
    if text == "all":
        return ALL_VERSIONS
    requested = [x.strip() for x in text.split(",") if x.strip()]
    missing = [v for v in requested if v not in ALL_VERSIONS]
    if missing:
        raise argparse.ArgumentTypeError(f"unknown versions: {', '.join(missing)}")
    return sorted(requested, key=_vnum)


def parse_shapes(text):
    out = []
    for item in text.split(","):
        item = item.strip().lower()
        if not item:
            continue
        if "x" not in item:
            raise argparse.ArgumentTypeError("shapes must look like KxN, e.g. 4096x4096")
        k, n = item.split("x", 1)
        out.append((int(k), int(n)))
    return out


ap = argparse.ArgumentParser()
ap.add_argument("--versions", type=parse_versions, default=parse_versions("v1,v2,v3,v4"))
ap.add_argument("--shapes", type=parse_shapes, default=parse_shapes("4096x4096,4096x11008,11008x4096"))
ap.add_argument("--iters", type=int, default=50)
ap.add_argument("--warmup", type=int, default=15)
args = ap.parse_args()
VERSIONS = args.versions
SHAPES = args.shapes


def make_case(N, K, G):
    W = torch.randn(N, K, device=dev, dtype=torch.float16) * 0.02
    x = torch.randn(K, device=dev, dtype=torch.float16)
    qw, sc, zp = quantize_w4(W, G)
    ref = dequantize_w4(qw, sc, zp, K, G).float() @ x.float()
    return W, x, qw, sc, zp, ref


def launch_fn(mod, kernel, d, d_y, N, K, G):
    blocks = (N + mod.ROWS_PER_BLOCK - 1) // mod.ROWS_PER_BLOCK
    # kernels that stage x in shared memory need K*2 bytes of dynamic shared mem
    shbytes = K * 2 if getattr(mod, "SHARED_X", False) else 0
    return lambda: kernel((blocks,), (THREADS,), (*d, d_y, N, K, G),
                          shared_mem=shbytes), blocks


# ---- compile everything up front, report register usage -------------------
cudakit.describe()
print()

mods, kernels = {}, {}
print(f"{'version':<28} {'regs':>5} {'max warps/SM':>13}")
print("-" * 48)
for v in VERSIONS:
    m = importlib.import_module(v)
    k = cudakit.compile_kernel(m.SRC, "my_gemv")
    mods[v], kernels[v] = m, k
    regs = k.num_regs
    warps = (65536 // regs) // 32 if regs else 0
    print(f"{m.LABEL:<28} {regs:>5} {warps:>10} /48")
print()

# ---- correctness on the tiny case -----------------------------------------
print("correctness (tiny N=4 K=32 G=16):")
Nt, Kt, Gt = 4, 32, 16
_, xt, qwt, sct, zpt, reft = make_case(Nt, Kt, Gt)
dt = [cp.from_dlpack(t.detach()) for t in (qwt, sct, zpt, xt)]
for v in VERSIONS:
    d_y = cp.zeros(Nt, dtype=cp.float16)
    fn, _ = launch_fn(mods[v], kernels[v], dt, d_y, Nt, Kt, Gt)
    fn(); cp.cuda.runtime.deviceSynchronize()
    err = (torch.from_dlpack(d_y).float() - reft).abs().max().item()
    print(f"  {mods[v].LABEL:<28} max abs err {err:.2e}  "
          f"{'PASS' if err < 1e-2 else 'FAIL'}")
print()

# ---- timing on real shapes ------------------------------------------------
for K, N in SHAPES:
    W, x, qw, sc, zp, ref = make_case(N, K, GROUP_SIZE)
    d = [cp.from_dlpack(t.detach()) for t in (qw, sc, zp, x)]

    w4_bytes = qw.numel()*4 + sc.numel()*2 + zp.numel()*2 + K*2 + N*2
    fp16_bytes = N*K*2 + K*2 + N*2
    Wl = W.contiguous()
    base_ms = cudakit.bench(lambda: torch.nn.functional.linear(x.unsqueeze(0), Wl),
                            iters=args.iters, warmup=args.warmup)
    base_gbps = fp16_bytes / (base_ms * 1e-3) / 1e9

    print(f"--- K={K}  N={N}  batch 1 ---")
    cudakit.report("  cuBLAS FP16", base_ms, fp16_bytes)
    rows.append({
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "gpu": cudakit.DEVICE_NAME,
        "shape": f"K={K},N={N},batch=1",
        "K": K,
        "N": N,
        "implementation": "cuBLAS FP16",
        "version": "baseline",
        "correct": True,
        "rel_err": 0.0,
        "ms": base_ms,
        "bytes_moved": fp16_bytes,
        "gbps": base_gbps,
        "pct_measured_peak": base_gbps / cudakit.PEAK_GBPS * 100,
        "speedup_vs_cublas": 1.0,
        "compression_vs_fp16_bytes": 1.0,
        "blocks": "",
        "resident_thread_capacity_pct": "",
    })
    for v in VERSIONS:
        d_y = cp.zeros(N, dtype=cp.float16)
        fn, blocks = launch_fn(mods[v], kernels[v], d, d_y, N, K, GROUP_SIZE)
        # correctness at real size before timing
        fn(); cp.cuda.runtime.deviceSynchronize()
        rel = ((torch.from_dlpack(d_y).float() - ref).norm() / ref.norm()).item()
        if rel > 2e-2:
            print(f"  {mods[v].LABEL:<28} WRONG (rel {rel:.1e}) -- skipped")
            rows.append({
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "gpu": cudakit.DEVICE_NAME,
                "shape": f"K={K},N={N},batch=1",
                "K": K,
                "N": N,
                "implementation": mods[v].LABEL,
                "version": v,
                "correct": False,
                "rel_err": rel,
                "ms": "",
                "bytes_moved": w4_bytes,
                "gbps": "",
                "pct_measured_peak": "",
                "speedup_vs_cublas": "",
                "compression_vs_fp16_bytes": fp16_bytes / w4_bytes,
                "blocks": blocks,
                "resident_thread_capacity_pct": "",
            })
            continue
        ms = cudakit.bench(fn, iters=args.iters, warmup=args.warmup)
        gbps = w4_bytes / (ms * 1e-3) / 1e9
        occ = blocks * THREADS / (cudakit.SM_COUNT * 1536) * 100
        cudakit.report(f"  {mods[v].LABEL}", ms, w4_bytes, baseline_ms=base_ms)
        rows.append({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "gpu": cudakit.DEVICE_NAME,
            "shape": f"K={K},N={N},batch=1",
            "K": K,
            "N": N,
            "implementation": mods[v].LABEL,
            "version": v,
            "correct": True,
            "rel_err": rel,
            "ms": ms,
            "bytes_moved": w4_bytes,
            "gbps": gbps,
            "pct_measured_peak": gbps / cudakit.PEAK_GBPS * 100,
            "speedup_vs_cublas": base_ms / ms,
            "compression_vs_fp16_bytes": fp16_bytes / w4_bytes,
            "blocks": blocks,
            "resident_thread_capacity_pct": occ,
        })
    print()


def write_results() -> None:
    if not rows:
        return

    RESULTS.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = RESULTS / f"kernel_compare_{stamp}.csv"
    md_path = RESULTS / f"kernel_compare_{stamp}.md"

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Kernel Comparison Results",
        "",
        f"GPU: `{cudakit.DEVICE_NAME}`",
        "",
        "Baseline is PyTorch `torch.nn.functional.linear`, which dispatches to cuBLAS for these FP16 GEMV/GEMM-style calls.",
        "",
        "| shape | implementation | correct | rel_err | ms | GB/s | speedup_vs_cublas |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        ms = fmt(row["ms"], 4)
        gbps = fmt(row["gbps"], 1)
        speedup = fmt(row["speedup_vs_cublas"], 2)
        rel_err = fmt(row["rel_err"], 3)
        lines.append(
            f"| {row['shape']} | {row['implementation']} | {row['correct']} | "
            f"{rel_err} | {ms} | {gbps} | {speedup} |"
        )

    lines += [
        "",
        "## Notes",
        "",
        "- `cuBLAS FP16` reads FP16 weights; custom kernels read W4 quantized weights plus scales/zeros.",
        "- `speedup_vs_cublas` is wall-time speedup on the same GPU process and shape.",
        "- Wrong kernels are kept in the CSV/Markdown as skipped rows so the comparison is honest.",
    ]
    md_path.write_text("\n".join(lines) + "\n")

    print(f"wrote {csv_path}")
    print(f"wrote {md_path}")


def fmt(value, digits: int) -> str:
    if value == "":
        return ""
    if isinstance(value, bool):
        return str(value)
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


write_results()
