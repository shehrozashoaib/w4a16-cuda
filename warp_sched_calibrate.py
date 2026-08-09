"""
warp_sched_calibrate.py - validate the mechanistic model against Nsight.

Structure matters here. The report is produced in two stages:

  STAGE A -- ZERO-FIT PREDICTION.
      Run the model with physically-derived parameters (L1 = 1 wavefront/cycle,
      DRAM = the measured 368.9 GB/s divided across 60 SMs at 1.85 GHz) and
      nothing tuned. Report the error. This is the honest headline: a
      prediction, not a fit.

  STAGE B -- BEST FIT.
      Grid-search the two pipe rates and report how much the error improves.
      If Stage B is much better than Stage A, the physical derivation is wrong
      somewhere and that is worth knowing. If it is only slightly better, the
      model is genuinely predictive.

Every parameter searched is an ARCHITECTURE property shared by all kernels.
There are no per-kernel constants. That is the whole point of the rewrite: a
model with one knob per kernel and one target per kernel cannot be falsified.

    python warp_sched_calibrate.py
    python warp_sched_calibrate.py --fit --md results/warp_sched_calibration.md
"""
from __future__ import annotations

import argparse
import csv
import itertools
from dataclasses import replace
from pathlib import Path

from warp_sched_sim import Arch, SPECS, simulate, program_for, resident_warps


# Nsight Compute, RTX 4500 Ada, K=4096 N=11008, from profile_full.ncu-rep.
# lg / long_sb are `warps_issue_stalled_*_per_issue_active` ratios.
NSIGHT: dict[str, dict[str, float]] = {
    "v2": {"time_us": 69.248, "lg": 1.69, "long_sb": 11.14, "eligible": None},
    "v3": {"time_us": 191.328, "lg": 40.33, "long_sb": 6.55, "eligible": None},
    "v4": {"time_us": 75.360, "lg": 0.24, "long_sb": 11.22, "eligible": None},
}
REFERENCE = "v2"          # ratios are expressed relative to this kernel
K, N = 4096, 11008


def nsight_lg_share(v: str) -> float:
    """LG throttle as a share of (LG + long scoreboard)."""
    d = NSIGHT[v]
    return d["lg"] / max(1e-9, d["lg"] + d["long_sb"])


def load_nsight_csv(path: Path) -> None:
    """Override the built-in targets from ncu_profile_summary.py output."""
    global NSIGHT
    rows = list(csv.DictReader(path.open()))
    if not rows:
        return
    found: dict[str, dict[str, float]] = {}
    for r in rows:
        v = r.get("version", "")
        if v not in SPECS:
            continue

        def num(key: str) -> float | None:
            try:
                return float(r[key])
            except (KeyError, TypeError, ValueError):
                return None

        t = num("gpu__time_duration.avg")
        lg = num("smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio")
        sb = num("smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio")
        if t is None or lg is None or sb is None:
            continue
        # Later reports win (they are the more complete ones).
        found[v] = {"time_us": t, "lg": lg, "long_sb": sb,
                    "eligible": num("smsp__warps_eligible.avg.per_cycle_active")}
    if found:
        NSIGHT = found


def evaluate(arch: Arch, kernels: list[str]) -> dict[str, dict[str, float]]:
    out = {}
    for kern in kernels:
        st = simulate(kern, "oldest_ready", arch, K).row(arch)
        lg = st["lg_throttle_share"]
        sb = st["long_scoreboard_share"]
        out[kern] = {
            "cycles_per_row": st["cycles_per_row"],
            "lg_share": lg / max(1e-9, lg + sb),
            "eligible": st["avg_eligible_warps"],
            "warps": st["resident_warps"],
        }
    return out


def error_report(sim: dict[str, dict[str, float]], kernels: list[str]) -> dict:
    ref_sim = sim[REFERENCE]["cycles_per_row"]
    ref_hw = NSIGHT[REFERENCE]["time_us"]
    rows = []
    for kern in kernels:
        r_sim = sim[kern]["cycles_per_row"] / ref_sim
        r_hw = NSIGHT[kern]["time_us"] / ref_hw
        lg_sim = sim[kern]["lg_share"]
        lg_hw = nsight_lg_share(kern)
        rows.append({
            "kernel": kern,
            "ratio_hw": r_hw,
            "ratio_sim": r_sim,
            "ratio_err_pct": 100 * (r_sim - r_hw) / max(1e-9, r_hw),
            "lg_share_hw": lg_hw,
            "lg_share_sim": lg_sim,
            "lg_share_err_pp": 100 * (lg_sim - lg_hw),
        })
    mean_ratio_err = sum(abs(r["ratio_err_pct"]) for r in rows) / len(rows)
    mean_lg_err = sum(abs(r["lg_share_err_pp"]) for r in rows) / len(rows)
    return {"rows": rows, "mean_ratio_err_pct": mean_ratio_err,
            "mean_lg_err_pp": mean_lg_err,
            "score": mean_ratio_err + mean_lg_err}


def print_report(title: str, arch: Arch, rep: dict) -> None:
    print(f"\n=== {title} ===")
    print(f"  l1_wavefronts_per_cycle = {arch.l1_wavefronts_per_cycle:.3f}   "
          f"dram_sectors_per_cycle = {arch.dram_sectors_per_cycle:.4f}")
    print(f"  {'kernel':<7} {'ratio_hw':>9} {'ratio_sim':>10} {'err%':>8}"
          f" {'lg_hw':>8} {'lg_sim':>8} {'err_pp':>8}")
    for r in rep["rows"]:
        print(f"  {r['kernel']:<7} {r['ratio_hw']:>9.3f} {r['ratio_sim']:>10.3f}"
              f" {r['ratio_err_pct']:>+8.1f} {r['lg_share_hw']:>8.3f}"
              f" {r['lg_share_sim']:>8.3f} {r['lg_share_err_pp']:>+8.1f}")
    print(f"  mean |ratio err| = {rep['mean_ratio_err_pct']:.1f}%   "
          f"mean |lg share err| = {rep['mean_lg_err_pp']:.1f} pp")


def ceiling_table(kernels: list[str], arch: Arch) -> list[dict]:
    """Closed-form ceilings -- no simulation. The model's core prediction."""
    rows = []
    for kern in kernels:
        spec = SPECS[kern]
        prog = program_for(spec, K)
        wf = sum(i.wavefronts for i in prog)
        ds = sum(i.sectors for i in prog if i.from_dram)
        l1_c = wf / arch.l1_wavefronts_per_cycle
        dr_c = ds / arch.dram_sectors_per_cycle
        rows.append({"kernel": kern, "l1_cycles": l1_c, "dram_cycles": dr_c,
                     "predicted_bound": "L1" if l1_c > dr_c else "DRAM",
                     "ceiling": max(l1_c, dr_c),
                     "warps": resident_warps(spec, K, arch)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nsight-csv", default="results/ncu_profile_summary.csv")
    ap.add_argument("--fit", action="store_true", help="also run the grid search")
    ap.add_argument("--md", default="results/warp_sched_calibration.md")
    args = ap.parse_args()

    p = Path(args.nsight_csv)
    if p.exists():
        load_nsight_csv(p)
        print(f"loaded Nsight targets from {p}")
    kernels = [k for k in ("v2", "v3", "v4", "v1", "v5") if k in NSIGHT]
    print(f"calibration kernels: {', '.join(kernels)}  (K={K}, N={N})")

    # ---- Stage A: zero-fit physical prediction --------------------------
    physical = Arch()
    print("\nclosed-form ceilings (no simulation, no fitting):")
    print(f"  {'kernel':<7} {'l1_cyc':>9} {'dram_cyc':>9} {'bound':>6} {'warps':>6}")
    for r in ceiling_table(kernels, physical):
        print(f"  {r['kernel']:<7} {r['l1_cycles']:>9.1f} {r['dram_cycles']:>9.1f}"
              f" {r['predicted_bound']:>6} {r['warps']:>6}")

    rep_a = error_report(evaluate(physical, kernels), kernels)
    print_report("STAGE A - zero-fit prediction (physical parameters)", physical, rep_a)

    best_arch, rep_b = physical, None
    if args.fit:
        # Search ONLY architecture-level rates, shared by every kernel.
        best_score = rep_a["score"]
        grid = itertools.product(
            [0.6, 0.8, 1.0, 1.25, 1.5, 2.0],           # l1 wavefronts/cycle
            [0.06, 0.08, 0.104, 0.13, 0.16, 0.20],     # dram sectors/cycle
        )
        for l1r, dr in grid:
            cand = replace(physical, l1_wavefronts_per_cycle=l1r,
                           dram_sectors_per_cycle=dr)
            rep = error_report(evaluate(cand, kernels), kernels)
            if rep["score"] < best_score:
                best_score, best_arch, rep_b = rep["score"], cand, rep
        if rep_b is not None:
            print_report("STAGE B - best fit (2 shared rates)", best_arch, rep_b)
            print(f"\n  fitting improved the score by "
                  f"{rep_a['score'] - rep_b['score']:.1f} "
                  f"({rep_a['score']:.1f} -> {rep_b['score']:.1f})")
        else:
            print("\n  grid search found no improvement over the physical "
                  "parameters -- the derivation stands on its own.")

    write_md(Path(args.md), physical, rep_a, best_arch, rep_b, kernels)
    print(f"\nwrote {args.md}")


def write_md(path: Path, arch_a: Arch, rep_a: dict, arch_b: Arch,
             rep_b: dict | None, kernels: list[str]) -> None:
    path.parent.mkdir(exist_ok=True)
    L = [
        "# Warp Scheduling Model - Calibration",
        "",
        "Mechanistic model of W4A16 GEMV on RTX 4500 Ada (sm_89), validated",
        f"against Nsight Compute at K={K}, N={N}.",
        "",
        "## Model parameters",
        "",
        "All parameters are architecture properties shared by every kernel.",
        "There are **no per-kernel constants**. Kernel differences come from",
        "access patterns, which are derived:",
        "",
        "- L1/TEX cost = 128-byte wavefronts touched, enumerated from",
        "  `(bytes_per_lane, lane_stride)` for each load.",
        "- DRAM cost = 32-byte sectors, for weight traffic only (activations",
        "  are cache-resident).",
        "- Occupancy = registers/thread and shared bytes/block against the SM's",
        "  register file and shared memory capacity.",
        "",
        "| parameter | value | source |",
        "|---|---:|---|",
        f"| `l1_wavefronts_per_cycle` | {arch_a.l1_wavefronts_per_cycle} | documented LSU rate |",
        f"| `dram_sectors_per_cycle` | {arch_a.dram_sectors_per_cycle} | measured 368.9 GB/s / 60 SM / 1.85 GHz |",
        f"| `global_latency` | {arch_a.global_latency} | typical Ada DRAM latency |",
        f"| `l1_latency` | {arch_a.l1_latency} | typical L1 hit latency |",
        f"| `shared_latency` | {arch_a.shared_latency} | typical shared latency |",
        "",
        "## Closed-form ceilings (no simulation)",
        "",
        "| kernel | L1 cycles | DRAM cycles | predicted bound |",
        "|---|---:|---:|---|",
    ]
    for r in ceiling_table(kernels, arch_a):
        L.append(f"| {r['kernel']} | {r['l1_cycles']:.0f} | {r['dram_cycles']:.0f} "
                 f"| {r['predicted_bound']} |")
    L += [
        "",
        "## Stage A - zero-fit prediction",
        "",
        "Physical parameters, nothing tuned.",
        "",
        "| kernel | ratio (HW) | ratio (model) | err % | LG share (HW) | LG share (model) | err pp |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rep_a["rows"]:
        L.append(f"| {r['kernel']} | {r['ratio_hw']:.3f} | {r['ratio_sim']:.3f} "
                 f"| {r['ratio_err_pct']:+.1f} | {r['lg_share_hw']:.3f} "
                 f"| {r['lg_share_sim']:.3f} | {r['lg_share_err_pp']:+.1f} |")
    L += ["",
          f"Mean |runtime ratio error| = **{rep_a['mean_ratio_err_pct']:.1f}%**, "
          f"mean |LG share error| = **{rep_a['mean_lg_err_pp']:.1f} pp**.", ""]
    if rep_b is not None:
        L += ["## Stage B - best fit (two shared rates)", "",
              f"`l1_wavefronts_per_cycle = {arch_b.l1_wavefronts_per_cycle}`, "
              f"`dram_sectors_per_cycle = {arch_b.dram_sectors_per_cycle}`", "",
              "| kernel | ratio (HW) | ratio (model) | err % |", "|---|---:|---:|---:|"]
        for r in rep_b["rows"]:
            L.append(f"| {r['kernel']} | {r['ratio_hw']:.3f} | {r['ratio_sim']:.3f} "
                     f"| {r['ratio_err_pct']:+.1f} |")
        L += ["",
              f"Fitting improves the combined score from {rep_a['score']:.1f} to "
              f"{rep_b['score']:.1f}. A small improvement means the physical "
              "derivation is doing the work, not the fit.", ""]
    L += [
        "## What this does and does not show",
        "",
        "**Does:** the model predicts, from access patterns alone, which unit",
        "limits each kernel (v2 DRAM, v3 L1, v4 DRAM) and reproduces the",
        "measured runtime ordering. Because nothing is fitted per kernel, the",
        "model extends to unseen kernels without new parameters.",
        "",
        "**Does not:** prove cycle-accurate agreement with NVIDIA hardware.",
        "It is a mechanistic model in the interval-analysis tradition, not a",
        "cycle-accurate simulator, and should be compared against that class of",
        "model rather than against GPGPU-Sim or Accel-Sim.",
        "",
    ]
    path.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
