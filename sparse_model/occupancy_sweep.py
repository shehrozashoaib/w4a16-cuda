"""Occupancy sweep: decode latency of our three kernels vs the number of thread blocks launched per SM.

flash_bench's BLOCKS_PER_SM env var sets the grid through split-K: the 4096 x 11008 layer gives 64 row tiles,
and splits = ceil(BLOCKS_PER_SM * 128 / 64) k-slices, so the grid is 64 * splits blocks. Resident blocks are
capped by shared memory: dense / Tiled-CSL use 18 KB (5 blocks/SM), bitmap 34 KB (2 blocks/SM). Beyond the
cap, extra blocks only add waves. Little's law says DRAM bandwidth = bytes in flight / latency, so the time
should fall with more resident warps until the DRAM ceiling, and then stay flat. This is the curve the
GPU model has to predict.

    python occupancy_sweep.py            # run (about 3 min) + plot
    python occupancy_sweep.py --plot-only
"""
import argparse
import csv
import math
import os
import statistics
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH_DIR = os.path.join(HERE, "..", "flash_llm")
KERNELS = ["cuBLAS (dense)", "ours: dense", "Tiled-CSL (Flash-LLM)", "Tiled-CSL + reorder", "bitmap"]
BLOCKS = [1, 2, 3, 4, 5, 6, 8, 12, 16]
SPARSITIES = [0.5, 0.9]
M_, K_, SMS = 4096, 11008, 128
RUNS = 2

ap = argparse.ArgumentParser()
ap.add_argument("--plot-only", action="store_true")
args = ap.parse_args()
csv_path = os.path.join(HERE, "results", "occupancy_sweep.csv")


def grid_blocks(bps):  # mirrors make_plan() in main.cu
    mt, kt = M_ // 64, K_ // 64
    splits = max(1, min(kt, (bps * SMS + mt - 1) // mt))
    ktps = (kt + splits - 1) // splits
    splits = (kt + ktps - 1) // ktps
    return mt * splits


def n1_latencies(bps, s):
    env = dict(os.environ, BLOCKS_PER_SM=str(bps))
    out = subprocess.run(["./flash_bench", "--synthetic", str(M_), str(K_), str(s)], cwd=BENCH_DIR, env=env,
                         capture_output=True, text=True, check=True).stdout
    table = out.split("Latency of one pass")[1]
    lat = {}
    for line in table.splitlines():
        for k in KERNELS:
            if line.startswith(k) and line[len(k):len(k) + 2].isspace():
                lat[k] = float(line[24:].split()[0].rstrip("us"))
    assert len(lat) == len(KERNELS), out
    return lat


if not args.plot_only:
    rows = []
    for s in SPARSITIES:
        for b in BLOCKS:
            runs = [n1_latencies(b, s) for _ in range(RUNS)]
            lat = {k: statistics.median(r[k] for r in runs) for k in KERNELS}
            rows.append({"sparsity": s, "blocks_per_sm": b, "grid": grid_blocks(b), **lat})
            print(f"s={s:.0%} blocks/SM={b:2d} grid={grid_blocks(b):4d}: " +
                  "  ".join(f"{k.split()[0]} {v:.0f}us" for k, v in lat.items()), flush=True)
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sparsity", "blocks_per_sm", "grid", *KERNELS])
        w.writeheader()
        w.writerows(rows)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

with open(csv_path) as f:
    rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
BYTES = {"ours: dense": lambda s: 16, "Tiled-CSL (Flash-LLM)": lambda s: 32 * (1 - s),
         "bitmap": lambda s: 16 * (1 - s) + 1}
COL = {"ours: dense": "#2a78d6", "Tiled-CSL (Flash-LLM)": "#eb6834", "bitmap": "#1baf7a"}
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for ax, s in zip(axes, SPARSITIES):
    rs = [r for r in rows if r["sparsity"] == s]
    x = [r["blocks_per_sm"] for r in rs]
    for k, c in COL.items():
        ax.plot(x, [r[k] for r in rs], "-o", color=c, label=k.replace("ours: ", ""))
        floor = BYTES[k](s) / 8 * M_ * K_ / 911e9 * 1e6  # format bytes at the measured 911 GB/s dense ceiling
        ax.axhline(floor, color=c, linestyle=":", linewidth=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks(BLOCKS)
    ax.set_xticklabels([str(b) for b in BLOCKS])
    ax.set_xlabel("thread blocks launched per SM (4 warps each)")
    ax.set_ylabel("latency, N=1 (us)")
    ax.set_ylim(bottom=0)
    ax.set_title(f"4096 x 11008, {s:.0%} zeros  (dotted = bytes / 911 GB/s)", loc="left", fontweight="bold")
    ax.grid(True, alpha=.3)
    ax.legend(frameon=False)
fig.tight_layout()
png = os.path.join(HERE, "results", "occupancy_sweep.png")
fig.savefig(png, dpi=130)
print("wrote", csv_path, "and", png)
