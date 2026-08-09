"""
predict_batch.py - generate the batch-sweep predictions BEFORE writing the kernel.

The whole point of this file is its position in time. The mechanistic model was
validated against hardware at batch 1 (mean 1.8% wavefront error over 11 of 12
kernel/shape pairs, correct bottleneck classification 15/15). It is now used to
predict behaviour at batch sizes that have never been measured.

Committing this output before `batched.py` exists is what makes the batch study
a prediction rather than an explanation. Do not edit the model after reading
the hardware results and re-run this -- if the model needs changing, say so and
show both.

    python predict_batch.py --md results/batch_predictions.md
"""
from __future__ import annotations

import argparse
from pathlib import Path

from warp_sched_sim import (SPECS, Arch, program_for, resident_warps,
                            regs_for, shared_bytes_per_block)

BATCHES = [1, 2, 4, 8, 16, 32, 64]
K, N = 4096, 11008

# Measured on this machine. See README: 368.9 GB/s is the measured peak, and
# ~65 FLOP/byte is the achievable-compute ridge point on CUDA cores.
RIDGE_FLOP_PER_BYTE = 65.0


def ceilings(kernel: str, k: int, batch: int, arch: Arch) -> dict:
    spec = SPECS[kernel]
    prog = program_for(spec, k, batch=batch)
    wf = sum(i.wavefronts for i in prog)
    ds = sum(i.sectors for i in prog if i.from_dram)
    l1 = wf / arch.l1_wavefronts_per_cycle
    dram = ds / arch.dram_sectors_per_cycle
    return {
        "l1_cycles": l1,
        "dram_cycles": dram,
        "ceiling": max(l1, dram),
        "bound": "L1" if l1 > dram else "DRAM",
        "warps": resident_warps(spec, k, arch, batch),
        "regs": regs_for(spec, batch),
        "smem": shared_bytes_per_block(spec, k, batch),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default="results/batch_predictions.md")
    args = ap.parse_args()
    arch = Arch()

    # v2 = global-x scalar loads (the batch-1 winner)
    # v4 = shared-x, int4 loads
    lines = [
        "# Batch sweep: PREDICTIONS (committed before the kernel was written)",
        "",
        f"Model: mechanistic wavefront/sector model, validated at batch 1 to",
        f"1.8% mean wavefront error over 11/12 kernel-shape pairs, with correct",
        f"bottleneck classification in 15/15 cases. Shape K={K}, N={N}.",
        "",
        "Parameters are unchanged from the batch-1 calibration. Nothing here is",
        "tuned to batch data, because no batch data exists yet.",
        "",
        "## H1/H2: where does each variant become L1-bound?",
        "",
        "Weight traffic is constant in B (each weight fetched once, reused B",
        "times). Activation traffic scales with B. So the L1 pipe cost grows",
        "with B while the DRAM cost does not.",
        "",
        "| B | v2-style L1 cyc | v2 DRAM cyc | v2 bound | v4-style L1 cyc | v4 DRAM cyc | v4 bound | v4/v2 predicted |",
        "|---:|---:|---:|:--|---:|---:|:--|---:|",
    ]

    rows = []
    for b in BATCHES:
        c2 = ceilings("v2", K, b, arch)
        c4 = ceilings("v4", K, b, arch)
        ratio = c4["ceiling"] / c2["ceiling"]
        rows.append((b, c2, c4, ratio))
        lines.append(
            f"| {b} | {c2['l1_cycles']:.0f} | {c2['dram_cycles']:.0f} | "
            f"{c2['bound']} | {c4['l1_cycles']:.0f} | {c4['dram_cycles']:.0f} | "
            f"{c4['bound']} | {ratio:.3f} |")

    first_l1 = next((b for b, c2, _, _ in rows if c2["bound"] == "L1"), None)
    flip = next((b for b, _, _, r in rows if r < 1.0), None)

    lines += [
        "",
        "**Note the saturation at B>=8, which is a prediction in its own right.**",
        "With x stored [K, batch], the global-x variant's lane stride is 16*B",
        "bytes. At B=8 that reaches 128 bytes, so every lane already touches its",
        "own cache line and the wavefront count caps at 32 (one per lane). Past",
        "that point the access gets no *worse* -- it is already maximally",
        "scattered -- while the useful bytes per line keep rising, so efficiency",
        "improves even though cost does not. If the hardware shows v2-style L1",
        "cost still climbing beyond B=8, the line-granular cost rule is wrong.",
        "",
        "This also suggests the naive batch extension of v2 is the wrong kernel",
        "design at moderate B: a real thin GEMM would vary the batch index across",
        "lanes rather than the K index, keeping activation reads coalesced. That",
        "is a design consequence of the prediction, not a fitted excuse.",
        "",
        f"**H1 — v2-style becomes L1-bound at B = {first_l1}.**",
        "",
        f"**H2 — the shared-x variant overtakes global-x at B = {flip}** "
        f"(predicted ratio < 1.0 from there on).",
        "",
        "Sanity check on H1: at B=1 the model puts v2's L1 pipe at "
        f"{100*rows[0][1]['l1_cycles']/rows[0][1]['dram_cycles']:.0f}% of the "
        "DRAM-bound runtime, and Nsight measured 84.7% L1 throughput. v2 is "
        "already close to L1-limited at batch 1, so it takes little batching "
        "to tip it over. That is why H1 predicts such an early crossover.",
        "",
        "## H3: the compute roofline",
        "",
        "Arithmetic intensity is ~4B FLOP/byte of weight traffic (2 FLOP per",
        "MAC, 0.5 bytes per 4-bit weight). The kernel leaves the memory",
        f"roofline when that exceeds the ridge point of ~{RIDGE_FLOP_PER_BYTE:.0f}",
        "FLOP/byte on CUDA cores:",
        "",
        "| B | arithmetic intensity | vs ridge |",
        "|---:|---:|:--|",
    ]
    for b in BATCHES:
        ai = 4.0 * b
        lines.append(f"| {b} | {ai:.0f} | "
                     f"{'memory-bound' if ai < RIDGE_FLOP_PER_BYTE else 'COMPUTE-BOUND'} |")

    cross = next((b for b in BATCHES if 4.0 * b >= RIDGE_FLOP_PER_BYTE), None)
    lines += [
        "",
        f"**H3 — the kernel leaves the memory roofline at B = {cross}.**",
        "",
        "Note these are two DIFFERENT crossovers with different mechanisms:",
        f"the L1-pipe crossover at B={first_l1} (activation loads saturate",
        f"L1TEX) and the compute-roofline crossover at B={cross} (arithmetic",
        "intensity exceeds the ridge point). Separating them is itself a",
        "prediction: a single-crossover story would be wrong.",
        "",
        "## H4: when does warp scheduling policy start to matter?",
        "",
        "At B=1, policy is irrelevant: measured 0.985-1.005x across four",
        "kernels for bottleneck_adaptive vs oldest_ready. The mechanism is that",
        "a throughput resource (DRAM for v2/v4/v5, L1 for v3) is saturated, so",
        "warp *selection* cannot change the rate.",
        "",
        f"**H4 — policy differences should emerge near B = {cross}**, where the",
        "kernel stops being throughput-limited and warps begin competing for",
        "issue slots instead of bandwidth. If policy still does nothing at",
        "B=64, that is a robustness result and equally reportable.",
        "",
        "## Occupancy side-predictions",
        "",
        "Batching costs one fp32 accumulator per batch element, and the shared",
        "variant's staged tile grows to K*B halfs. Both cut occupancy:",
        "",
        "| B | v2 regs/thread | v2 warps/SM | v4 smem/block | v4 warps/SM |",
        "|---:|---:|---:|---:|---:|",
    ]
    for b in BATCHES:
        c2 = ceilings("v2", K, b, arch)
        c4 = ceilings("v4", K, b, arch)
        lines.append(f"| {b} | {c2['regs']} | {c2['warps']} | "
                     f"{c4['smem']:,} | {c4['warps']} |")

    lines += [
        "",
        "The shared-x variant runs out of shared memory well before the global-x",
        "variant runs out of registers. That is a concrete, falsifiable limit on",
        "how far H2's advantage can extend.",
        "",
    ]

    Path(args.md).parent.mkdir(exist_ok=True)
    Path(args.md).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {args.md}")


if __name__ == "__main__":
    main()
