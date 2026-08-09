"""
warp_sched_validate.py - validate the access-pattern derivation against hardware.

This is the credibility layer for the whole model, and it is deliberately
separate from any timing comparison.

The model derives, from each kernel's indexing alone, how many 128-byte L1TEX
wavefronts and 32-byte DRAM sectors a warp touches. Nsight measures exactly
those quantities (l1tex__data_pipe_lsu_wavefronts.sum, l1tex__t_sectors.sum).
Comparing them tests the derivation WITHOUT involving latency, pipe rates,
occupancy or the scheduler -- so a disagreement here localises the fault to the
memory model rather than leaving it smeared across the whole simulation.

    python warp_sched_validate.py
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from warp_sched_sim import SPECS, program_for, resident_warps, Arch


def predicted(kernel: str, k: int, n: int) -> dict[str, float]:
    """Per-kernel totals for an N-row problem. Pure derivation."""
    spec = SPECS[kernel]
    prog = program_for(spec, k)
    warps = n / spec.rows_per_warp          # warps needed to cover N rows
    return {
        "wavefronts": sum(i.wavefronts for i in prog) * warps,
        "sectors": sum(i.sectors for i in prog) * warps,
        "dram_sectors": sum(i.sectors for i in prog if i.from_dram) * warps,
        "warps_per_sm": resident_warps(spec, k, Arch()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/ncu_profile_summary.csv")
    ap.add_argument("--md", default="results/warp_sched_validation.md")
    args = ap.parse_args()

    rows = [r for r in csv.DictReader(Path(args.csv).open())
            if r["report"].startswith("prof_")]
    if not rows:
        raise SystemExit("no prof_*.ncu-rep rows; run ncu_profile_summary.py first")

    out = []
    for r in rows:
        shape = r["report"].replace("prof_", "").replace(".ncu-rep", "")
        k, n = (int(v) for v in shape.split("x"))
        kern = r["version"]
        if kern not in SPECS:
            continue

        def num(key: str) -> float | None:
            try:
                return float(r[key])
            except (KeyError, TypeError, ValueError):
                return None

        meas_wf = num("l1tex__data_pipe_lsu_wavefronts.sum")
        meas_warps = num("sm__warps_active.avg.per_cycle_active")
        if meas_wf is None:
            continue

        p = predicted(kern, k, n)
        out.append({
            "shape": shape,
            "kernel": kern,
            "pred_wf": p["wavefronts"],
            "meas_wf": meas_wf,
            "wf_err_pct": 100 * (p["wavefronts"] - meas_wf) / max(1.0, meas_wf),
            "pred_warps": p["warps_per_sm"],
            "meas_warps": meas_warps if meas_warps is not None else float("nan"),
            "uses_shared": SPECS[kern].x_in_shared,
        })

    hdr = (f"{'shape':<12} {'v':<3} {'pred_wavefronts':>16} {'meas_wavefronts':>16} "
           f"{'err%':>8} {'pred_warps':>11} {'meas_warps':>11}")
    print(hdr)
    print("-" * len(hdr))
    for o in out:
        flag = "  <- shared-mem gap" if o["uses_shared"] else ""
        print(f"{o['shape']:<12} {o['kernel']:<3} {o['pred_wf']:>16,.0f} "
              f"{o['meas_wf']:>16,.0f} {o['wf_err_pct']:>+8.1f} "
              f"{o['pred_warps']:>11} {o['meas_warps']:>11.2f}{flag}")

    globals_only = [o for o in out if not o["uses_shared"]]
    mean_err = sum(abs(o["wf_err_pct"]) for o in globals_only) / max(1, len(globals_only))
    warp_err = [abs(o["pred_warps"] - o["meas_warps"]) / max(1e-9, o["meas_warps"])
                for o in out]
    print(f"\nmean |wavefront error|, global-memory kernels only: {mean_err:.1f}% "
          f"(n={len(globals_only)})")
    print(f"mean |occupancy error|, all kernels: {100*sum(warp_err)/len(warp_err):.1f}%")

    L = ["# Derivation Validation: predicted vs measured memory traffic", "",
         "The model derives L1TEX wavefront counts from each kernel's indexing",
         "alone. Nsight measures the same quantity. This table tests the memory",
         "derivation in isolation -- no latency, pipe rate, occupancy or",
         "scheduler is involved, so any disagreement is localised.", "",
         "| shape (KxN) | kernel | predicted wavefronts | measured | err % | pred warps/SM | meas warps/SM |",
         "|---|---|---:|---:|---:|---:|---:|"]
    for o in out:
        L.append(f"| {o['shape']} | {o['kernel']} | {o['pred_wf']:,.0f} | "
                 f"{o['meas_wf']:,.0f} | {o['wf_err_pct']:+.1f} | "
                 f"{o['pred_warps']} | {o['meas_warps']:.2f} |")
    L += ["",
          f"**Mean |wavefront error| across global-memory kernels (v1, v2, v3, v5): "
          f"{mean_err:.1f}%** over {len(globals_only)} kernel/shape pairs.", "",
          "## Known gap: v4",
          "",
          "v4 stages activations in shared memory. The model charges shared",
          "accesses zero L1TEX cost, but the hardware routes them through the",
          "same unified L1TEX data path, so they do consume pipe bandwidth --",
          "hence the large v4 error. Note this is a *bandwidth accounting* gap,",
          "not a stall-classification error: v4's measured LG-throttle ratio is",
          "0.21, so the model is right that shared traffic does not throttle the",
          "local/global issue queue.",
          "",
          "Resolving it requires a bank-conflict cost rule (shared memory is 32",
          "banks x 4 B, not 128-byte lines) plus SASS inspection to determine",
          "whether the compiler merged the eight consecutive `s_x[k0+j]` reads",
          "into wider LDS instructions. Left open and stated rather than fitted.",
          ""]
    Path(args.md).parent.mkdir(exist_ok=True)
    Path(args.md).write_text("\n".join(L) + "\n")
    print(f"\nwrote {args.md}")


if __name__ == "__main__":
    main()
