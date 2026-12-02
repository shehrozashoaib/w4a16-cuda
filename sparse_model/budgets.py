"""Decode-budget derivation for sparse decode kernels on the RTX 4090 (numbers from PLAN.md "Machine facts").

    python budgets.py        # prints the tables pasted into BUDGETS.md

Everything is per 64 x 64 weight tile (4096 weights) unless stated. Nothing here is fitted; the machine
constants are the measured ones in MACHINE_CONSTANTS.md and sparse_model.py (this directory).
"""
import math

# ---------------------------------------------------------------- machine (measured)
SMS = 128
GHZ = 2.23                      # ncu base clock; the bench runs ~2.7 GHz boost (budgets scale with clock)
BW = 957e9                      # read-only streaming, B/s
BW_PRACT = 900e9                # what dense fp16 kernels actually reach (886-908)
LAT_CYC = 488                   # unloaded DRAM latency, cycles at 2.23 GHz (219 ns)
LAT_LOADED = 2 * LAT_CYC        # assumption for the loaded case (queueing); flagged as such
B_PER_CYC_SM = BW / SMS / (GHZ * 1e9)       # 3.35 B / cycle / SM
ISSUE_PER_CYC_SM = 4                        # 4 schedulers x 1 warp-instruction
INT_PER_CYC_SM = 4 / 2                      # IMAD-class: 2 cycles per warp-instr per scheduler (16-lane pipe)
FP32_PER_CYC_SM = 4 / 1                     # FFMA: 1 per cycle per scheduler (assumed full-rate fp32 pipe)
HFMA2_PER_CYC_SM = 4 / 2                    # fp16x2 non-tensor = fp32 TFLOPS on Ada spec sheet -> half rate (ASSUMED)
HMMA_PER_CYC_SM = 4 / 32                    # m16n8k16 f32-acc: 32 cycles per warp-instr per scheduler (measured)
L1WF_PER_CYC_SM = 1.11                      # L1TEX wavefronts / cycle (global + shared share this pipe)
XU_PER_CYC_SM = 4 / 8                       # 4-lane/SMSP conversion unit (I2F, F2F; POPC/FLO if they are XU) ASSUMED

M, K = 4096, 11008
TILES = M * K // 4096           # 11008 tiles in the reference layer


def h(p):
    return 0.0 if p in (0, 1) else -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def rice_bits(p, k):
    """Expected bits per gap for a Rice code with parameter k on geometric gaps with success prob p
    (gap g >= 0 zeros before the next nonzero): unary(g >> k) + 1 + k."""
    e = 0.0
    for g in range(0, 4000):
        pr = p * (1 - p) ** g
        e += pr * ((g >> k) + 1 + k)
    return e


def fmt_formats(s):
    """bytes per 64x64 tile for each format at sparsity s (density p)."""
    p = 1 - s
    nnz = 4096 * p
    f = {}
    f["dense fp16 (16 b/w)"] = 8192
    f["dense int4 (4 b/w, ref)"] = 2048 + 64 * 2          # + one fp16 scale per row per tile
    f["Tiled-CSL (32 b/nnz + 4 B off)"] = 4 * nnz + 4
    f["tile-CSR 16-bit idx (32 b/nnz + 64 cnt)"] = 4 * nnz + 64
    f["tile-CSR 8-bit idx (24 b/nnz + 64 cnt)"] = 3 * nnz + 64
    f["bitmap (1 b/w + 16 b/nnz + 4 B off)"] = 512 + 2 * nnz + 4
    best_k = min(range(0, 6), key=lambda k: rice_bits(p, k))
    f[f"Rice-delta idx k={best_k} ({rice_bits(p, best_k):.2f} b/nnz) + 16 b/nnz"] = (rice_bits(p, best_k) / 8 + 2) * nnz + 64
    f[f"entropy bound idx ({h(p)/p:.2f} b/nnz) + 16 b/nnz"] = (h(p) / 8) * 4096 + 2 * nnz
    f["2:4 padded (8 b/w val + 1 b/w meta = 9 b/w)"] = 4608
    f["compressed 2:4 (<=2 of 4: 1 b/w meta + 16 b/nnz)"] = 512 + 2 * min(nnz, 2048) + 4
    f["bitmap + int4 values (1 b/w + 4 b/nnz + row scales)"] = 512 + 0.5 * nnz + 128 + 4
    f["row-balanced bitmap (no offsets; 1 b/w + 16 b/nnz)"] = 512 + 2 * nnz
    return f


def budget_row(B):
    T = B / B_PER_CYC_SM                 # SM-cycles the tile may take while staying DRAM-bound
    return dict(T=T, issue=ISSUE_PER_CYC_SM * T, int=INT_PER_CYC_SM * T, fp32=FP32_PER_CYC_SM * T,
                hfma2=HFMA2_PER_CYC_SM * T, hmma=HMMA_PER_CYC_SM * T, wf=L1WF_PER_CYC_SM * T,
                xu=XU_PER_CYC_SM * T, smem_B=L1WF_PER_CYC_SM * T * 128)


def main():
    print(f"per-SM DRAM share: {B_PER_CYC_SM:.3f} B/cycle = {BW/SMS/1e9:.2f} GB/s; "
          f"issue/byte = {ISSUE_PER_CYC_SM/B_PER_CYC_SM:.2f}, int/byte = {INT_PER_CYC_SM/B_PER_CYC_SM:.2f}, "
          f"L1 wf/byte = {L1WF_PER_CYC_SM/B_PER_CYC_SM:.3f}, HMMA/byte = {HMMA_PER_CYC_SM/B_PER_CYC_SM:.4f}")
    print()
    for s in (0.5, 0.6, 0.7, 0.8, 0.9):
        print(f"## sparsity {s:.0%}  (nnz per tile {4096*(1-s):.0f})")
        print("| format | B/tile | b/w | layer MB | us @957 | us @900 | T cyc | issue | int | HMMA | L1 wf |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for name, B in fmt_formats(s).items():
            b = budget_row(B)
            mb = B * TILES / 1e6
            print(f"| {name} | {B:.0f} | {B*8/4096:.2f} | {mb:.1f} | {mb*1e6/BW*1e6:.1f} | {mb*1e6/BW_PRACT*1e6:.1f} | "
                  f"{b['T']:.0f} | {b['issue']:.0f} | {b['int']:.0f} | {b['hmma']:.1f} | {b['wf']:.0f} |")
        print()
    # Little's law
    print("## Little's law (per SM)")
    for lat, tag in ((LAT_CYC, "unloaded 488 cyc"), (LAT_LOADED, "loaded, assumed 2x = 976 cyc")):
        inflight = B_PER_CYC_SM * lat
        print(f"{tag}: bytes in flight per SM = {inflight:.0f} B = {inflight/512:.1f} warp-level cp.async (512 B each)"
              f" = {inflight/16:.0f} lane-level 16 B copies")
        for w in (4, 8, 12, 16):
            print(f"   {w:2d} warps/SM: {inflight/512/w:.2f} outstanding cp.async warp-instr per warp "
                  f"({inflight/16/w:.1f} per lane... i.e. per-thread 16 B copies)")
    print()
    print("## Tiles that must be in flight per block (duty-cycle form): depth D >= latency / (tile bytes / block share)")
    for s in (0.5, 0.7, 0.9):
        for name in ("bitmap (1 b/w + 16 b/nnz + 4 B off)", "2:4 padded (8 b/w val + 1 b/w meta = 9 b/w)",
                     "bitmap + int4 values (1 b/w + 4 b/nnz + row scales)"):
            B = fmt_formats(s)[name]
            for blocks in (1, 2, 4, 8):
                t_tile = B / (B_PER_CYC_SM / blocks)
                print(f"  {s:.0%} {name[:22]:22s} {blocks} blk/SM: tile period {t_tile:6.0f} cyc -> "
                      f"D >= {LAT_CYC/t_tile:.2f} (unloaded) / {LAT_LOADED/t_tile:.2f} (loaded)")
    print()
    print("## HMMA count per 64x64 tile vs the HMMA budget (dense expansion, m16n8k16): 16 x ceil(N/8)")
    for N in (1, 8, 16, 32):
        hm = 16 * math.ceil(N / 8)
        print(f"  N={N:2d}: {hm} HMMA (dense expand), {hm//2} HMMA.SP (mma.sp, k32 per op) ; "
              + "; ".join(f"{s:.0%} bitmap budget {budget_row(fmt_formats(s)['bitmap (1 b/w + 16 b/nnz + 4 B off)'])['hmma']:.1f}"
                          for s in (0.5, 0.7, 0.9)))


if __name__ == "__main__":
    main()
