"""Candidate sparse-decode kernels written as tile programs for the calibrated SM model (sparse_model.py in this directory,
imported unmodified) plus a static budget check for every mechanism in MECHANISMS.md.

    python model_candidates.py            # static bounds for all mechanisms + Level-3 runs for the candidates

Two levels of estimate:
  STATIC  per 64x64 tile: bytes, warp-instructions, int-pipe instructions, L1 wavefronts, HMMA, summed over the
          block's warps, from the SASS-level operation counts argued in MECHANISMS.md. Time bound = the slowest
          resource (DRAM 3.353 B/cycle/SM, issue 4/cycle, int 2/cycle, L1 1.11 wf/cycle, HMMA 1/8 per cycle),
          scaled by 1.07 (dense fp16 kernels reach 886-908 of 957 GB/s). It cannot see latency exposure.
  LEVEL 3 the cycle loop of sparse_model.run_sim with its calibrated rules (async loads, shared wavefronts,
          int/tensor pipe occupancy, 30-cycle shared latency). Sees latency, barriers and occupancy.
Nothing here is fitted to a target: instruction counts are the honest SASS counts from MECHANISMS.md.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # sparse_model.py lives beside this file
import sparse_model as sm  # noqa: E402
from sparse_model import SpAccess, SpInst, Case, A16, X16, OFF, S_LDSM4, S_LDSM2, xload  # noqa: E402

TILES = 11008                     # 64x64 tiles in the 4096 x 11008 layer
B_CYC = sm.ARCH.dram_sectors_per_cycle * 32   # 3.353 B/cycle/SM
EFF = 1.07                        # practical ceiling factor (886-908 GB/s achieved by dense fp16)


# ---------------------------------------------------------------------------- formats (bytes per 64x64 tile)
def nnz(s):
    return 4096 * (1 - s)


def bytes_bitmap(s):
    return 512 + 2 * nnz(s) + 4


def bytes_bitmap_int4(s):
    return 512 + 0.5 * nnz(s) + 128 + 4


def bytes_rice(s):
    p = 1 - s
    k = {0.5: 0, 0.7: 1, 0.9: 3}[s]
    e = sum(p * (1 - p) ** g * ((g >> k) + 1 + k) for g in range(4000))
    return (e / 8 + 2) * nnz(s) + 128          # + per-row 16-bit stream offsets per tile


def max_of_32_binomial(n, p):
    """E[max of 32 iid Binomial(n, p)]: expected per-lane trip count when rows are NOT balanced."""
    from math import comb
    pmf = [comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)]
    cdf, acc = [], 0.0
    for v in pmf:
        acc += v
        cdf.append(acc)
    e = 0.0
    prev = 0.0
    for k in range(n + 1):
        f = cdf[k] ** 32
        e += k * (f - prev)
        prev = f
    return e


# ---------------------------------------------------------------------------- static per-tile cost models
OVH = dict(issue=50, int=35)      # per warp per tile: loop, cp.async issue, wait, barriers, address updates


def cost_tiled_csl(s, N):
    # measured: 570 SASS per warp-tile at any sparsity; ~60% int-class. HMMA 16 x ceil(N/8) per tile.
    return dict(B=4 * nnz(s) + 4, issue=4 * 570, int=4 * 340, wf=4 * (4 * 4 + 32 * 3.5 + 8) + 16 * math.ceil(N / 8) * 4,
                hmma=16 * math.ceil(N / 8))


def cost_bitmap_kernel(s, N):
    it = math.ceil(math.ceil(nnz(s) / 8) / 128)
    per_warp = 442 + 31 * it
    return dict(B=bytes_bitmap(s), issue=4 * per_warp, int=4 * (32 * 5.5 + 60),
                wf=4 * (32 * 4.5 + 4 * 4 + 8) + 16 * math.ceil(N / 8) * 4, hmma=16 * math.ceil(N / 8))


def cost_a_regfrag(s, N, balanced=False):
    """(a) bitmap -> mma A fragment in registers. 32 positions per lane per warp-tile, 6.5 instr each (5.5 int)."""
    nf = math.ceil(N / 8)
    pos = 32
    per_warp_issue = pos * 6.5 + 4 * (1 + nf) + (0 if balanced else 30) + 10 + OVH["issue"] + 4 * (nf - 1)
    per_warp_int = pos * 5.5 + (0 if balanced else 20) + 8 + OVH["int"]
    gather_wf = {0.5: 3, 0.7: 2.5, 0.9: 2}[s]
    wf = 4 * (pos * gather_wf) + 16 * nf * 2 + bytes_bitmap(s) / 128 + 8 + 2 * 128 * N / 128
    return dict(B=bytes_bitmap(s), issue=4 * per_warp_issue, int=4 * per_warp_int, wf=wf, hmma=16 * nf)


def cost_b_gather(s, N, balanced=True, int4=False, rice=False, shfl=False):
    """(b) gather SpMM on CUDA cores: lane = row, x fp16 k-major in smem, fp32 FFMA accumulate.
    Per nnz-lane: find bit 3 + value fetch 3 (LDS.U16, IADD, cvt) + x: ceil(N/8) LDS.128 + N cvt + N FFMA + LEA.
    128-row block (4 warps x 32 rows) -> costs halved to express per 64x64 tile."""
    p = 1 - s
    trip = 64 * p if balanced else max_of_32_binomial(64, p)
    per_nnz_shfl = 0
    if shfl:   # x k-slice (k-tile 32) register-resident, lane j holds x[k=j][0..N); fetch by SHFL (4 B = 2 tokens)
        per_nnz_shfl = max(1, N // 2)
        per_nnz_issue, per_nnz_int, per_nnz_wf = 3 + 3 + per_nnz_shfl + N + N, 5, 3
    elif N == 1:
        per_nnz_issue, per_nnz_int, per_nnz_wf = 3 + 3 + 1 + 1 + 1 + 1, 5, 3 + 1.5
    else:
        nx = math.ceil(N / 8)
        per_nnz_issue, per_nnz_int, per_nnz_wf = 3 + 3 + nx + N + N + 1, 5, 3 + 9.6 * nx
    if int4:
        per_nnz_issue += 3
        per_nnz_int += 2
    if rice:
        per_nnz_issue += 6
        per_nnz_int += 6
    per_warp_issue = trip * per_nnz_issue + 2 * 6 + OVH["issue"]     # 2 mask halves: LDS.64 + base
    per_warp_int = trip * per_nnz_int + OVH["int"]
    B = bytes_bitmap_int4(s) if int4 else (bytes_rice(s) if rice else bytes_bitmap(s))
    wf_tile = 2 * (4 * trip * per_nnz_wf) / 2 + B / 128 + 128 * N / 128    # 4 warps, then /2 for 64x64
    return dict(B=B, issue=4 * per_warp_issue / 2, int=4 * per_warp_int / 2, wf=wf_tile, hmma=0,
                trip=trip, shfl=4 * trip * per_nnz_shfl / 2)


def cost_c_comp24(s, N, balanced=False):
    """(c) compressed 2:4 -> mma.sp m16n8k32 operands in registers from a 4-bit group-code stream + packed values.
    Per 16x32 fragment-lane: 4 groups x (nibble 1, count 2, 2 LDS.U16, 2 SEL, 2 place) + prefix 12 + meta 8."""
    nf = math.ceil(N / 8)
    frag_issue = 4 * (1 + 2 + 2 + 2 + 2) + 12 + 8
    frag_int = 4 * (1 + 2 + 2 + 2) + 8 + 4
    frag_shfl = 8
    per_warp_issue = 2 * (frag_issue + 2 * nf + nf) + (0 if balanced else 30) + 10 + OVH["issue"]
    per_warp_int = 2 * frag_int + (0 if balanced else 20) + 8 + OVH["int"]
    gather_wf = {0.5: 3, 0.7: 2.5, 0.9: 2}[s]
    wf = 4 * (16 * gather_wf) + 16 * nf * 2 + bytes_bitmap(s) / 128 + 8 + 2 * N
    return dict(B=bytes_bitmap(s), issue=4 * per_warp_issue, int=4 * per_warp_int, wf=wf, hmma=8 * nf,
                shfl=4 * 2 * frag_shfl)


def cost_hprime_swapped(s, N, balanced=False):
    """(h') x as the A operand (16 tokens), W^T as B: lane expands 4 positions of ONE row per 8x16 fragment.
    Per k-step: 2 n-frags x (4 pos x 5 int + 2 LDS.64 + 2 SHF + 2 PRMT) + 1 ldmatrix.x4 + 2 HMMA per 16 tokens."""
    na = math.ceil(N / 16)
    per_k = 2 * (4 * 5 + 2 + 2 + 2) + na + 2 * na
    per_warp_issue = 4 * per_k + (0 if balanced else 15) + 6 + OVH["issue"]
    per_warp_int = 4 * 2 * (4 * 5 + 4) + (0 if balanced else 10) + 4 + OVH["int"]
    wf = 4 * (4 * 2 * 2 * 1.5) + 4 * 4 * na * 4 + bytes_bitmap(s) / 128 + 4 + 2 * N
    return dict(B=bytes_bitmap(s), issue=4 * per_warp_issue, int=4 * per_warp_int, wf=wf, hmma=4 * 4 * 2 * na)   # 4 warps x 4 k-steps x 2 n-frags x N/16


def cost_i_int4_regfrag(s, N):
    c = cost_a_regfrag(s, N)
    c["B"] = bytes_bitmap_int4(s)
    c["issue"] += 4 * 32 * 2.5
    c["int"] += 4 * 32 * 2.5
    return c


def bound(c):
    """Slowest resource -> layer time in us (x EFF), and which resource."""
    t = {"dram": c["B"] / B_CYC, "issue": c["issue"] / 4, "int": c["int"] / 2, "L1wf": c["wf"] / 1.11,
         "tensor": c["hmma"] * 8, "shfl": c.get("shfl", 0) / 1.0}
    lim = max(t, key=t.get)
    cyc = t[lim] * EFF
    us = cyc * TILES / sm.SMS / (sm.SM_GHZ * 1e3)
    return us, lim, {k: v / t["dram"] for k, v in t.items()}


def static_table():
    rows = []
    mechs = {
        "Tiled-CSL (measured counts)": cost_tiled_csl,
        "bitmap kernel (measured counts)": cost_bitmap_kernel,
        "(a) bitmap->fragment regs": cost_a_regfrag,
        "(a)+(j) balanced": lambda s, N: cost_a_regfrag(s, N, balanced=True),
        "(b) gather SpMM, balanced": cost_b_gather,
        "(b) gather SpMM, unbalanced rows": lambda s, N: cost_b_gather(s, N, balanced=False),
        "(b-shfl) gather, x in regs via SHFL, balanced": lambda s, N: cost_b_gather(s, N, shfl=True),
        "(b-shfl) unbalanced rows": lambda s, N: cost_b_gather(s, N, shfl=True, balanced=False),
        "(b)+(d) Rice idx, balanced": lambda s, N: cost_b_gather(s, N, rice=True),
        "(b-shfl)+(d) Rice idx": lambda s, N: cost_b_gather(s, N, rice=True, shfl=True),
        "(b)+(i) int4 values, balanced": lambda s, N: cost_b_gather(s, N, int4=True),
        "(b-shfl)+(i) int4 values": lambda s, N: cost_b_gather(s, N, int4=True, shfl=True),
        "(c) compressed 2:4 mma.sp": cost_c_comp24,
        "(c)+(j) balanced": lambda s, N: cost_c_comp24(s, N, balanced=True),
        "(h') swapped-operand frag": cost_hprime_swapped,
        "(i) int4 + (a) regfrag": cost_i_int4_regfrag,
    }
    print("## STATIC bounds (us, limiter, utilisation of each resource relative to DRAM time)")
    print("| mechanism | N | 50% | 70% | 90% |")
    print("|---|---|---|---|---|")
    for name, f in mechs.items():
        for N in (1, 8, 32):
            cells = []
            for s in (0.5, 0.7, 0.9):
                c = f(s, N)
                us, lim, u = bound(c)
                cells.append(f"{us:.1f} {lim} (iss {u['issue']:.2f}, int {u['int']:.2f}, wf {u['L1wf']:.2f}, tc {u['tensor']:.2f}" + (f", shfl {u['shfl']:.2f})" if u['shfl'] else ")"))
            print(f"| {name} | {N} | " + " | ".join(cells) + " |")
            rows.append((name, N, cells))
    return rows


# ---------------------------------------------------------------------------- LEVEL 3 tile programs
def I(kind, **kw):
    return SpInst(kind, **kw)


INT = SpInst("COMPUTE", pipe="int")
FP = SpInst("COMPUTE")                 # FFMA / HADD2 conversions: 1 issue slot, not on the modelled int pipe
TC = SpInst("COMPUTE", pipe="tensor")
SHF = SpInst("SHUFFLE")
BAR = SpInst("BARRIER")


def gather16(wf):
    return SpInst("SHARED", SpAccess(2, 2, "shared", random=True, wf=wf), note="gather")


def lds(bytes_, wf):
    return SpInst("SHARED", SpAccess(bytes_, bytes_, "shared", random=True, wf=wf))


def spread(n, w):
    """n warp-level cp.async split over the 4 warps: warp w's share."""
    return n // 4 + (1 if w < n % 4 else 0)


def xloads(N, w):
    """x k-slice: N tokens x 64 halves = N x 128 B = N/4 cp.async warp-instr (min 1)."""
    return [SpInst("LOAD", X16, async_=True, note="X")] * spread(max(1, N // 4), w)


def tile_C1_regfrag(s, N, w, balanced=False):
    """C1: (a)+(f): bitmap -> A fragments in registers, 4 warps x 16 rows, values staged by cp.async."""
    nf = math.ceil(N / 8)
    vals = math.ceil(2 * nnz(s) / 512)
    p = [I("TILE")]
    p += [SpInst("LOAD", A16, async_=True, note="values")] * spread(vals, w)
    p += [SpInst("LOAD", A16, async_=True, note="masks")] * spread(1, w) + xloads(N, w)
    p += [I("WAIT", depth=1), BAR]
    p += [lds(8, 1)] * 2                                   # the lane's two row masks
    if not balanced:
        p += [INT] * 20 + [SHF] * 4                        # row-offset prefix within the tile
    gw = {0.5: 3, 0.7: 2.5, 0.9: 2}[s]
    for _ in range(4):                                     # k-steps
        for _ in range(8):                                 # positions per lane
            p += [INT, INT, INT, INT, gather16(gw), INT]   # LOP3, POPC, LOP3.pred, LEA, LDS.U16, SEL
        p += [INT] * 4 + [INT] * 2                         # PRMT pack, mask shifts
        for _ in range(nf):
            p += [SpInst("SHARED", S_LDSM2), TC]
    p += [BAR]
    return sm.pad(p, len([i for i in p if i.kind not in ("WAIT", "TILE")]) + 35)


def tile_C2_gather(s, N, w, balanced=True, int4=False, shfl=False):
    """C2: (b)+(j): 128-row block, lane = row, x fp16 k-major in smem, fp32 FFMA. One program = 128 x 64 slab."""
    p_ = 1 - s
    trip = round(64 * p_) if balanced else round(max_of_32_binomial(64, p_))
    B = (128 * 8) + (128 * 64 * p_) * (0.5 if int4 else 2)
    p = [I("TILE")]
    p += [SpInst("LOAD", A16, async_=True, note="bitmap+values")] * spread(math.ceil(B / 512), w) + xloads(N, w)
    p += [I("WAIT", depth=1), BAR]
    p += [lds(8, 1), INT, INT]                             # mask, row base
    nx = max(1, math.ceil(N / 8))
    for _ in range(trip):
        p += [INT, INT, INT]                               # FLO, SHF, LOP3: next set bit
        p += [lds(2, 3), INT, FP]                          # value LDS.U16, IADD, cvt
        if int4:
            p += [INT, INT, FP]
        if shfl:                                           # x[k] from lane k's registers (k-tile 32)
            p += [SHF] * max(1, N // 2) + [FP] * N + [FP] * N
        elif N == 1:
            p += [INT, lds(2, 1.5), FP, FP]
        else:
            p += [INT] + [lds(16, 9.6)] * nx + [FP] * N + [FP] * N
    p += [BAR]
    return sm.pad(p, len([i for i in p if i.kind not in ("WAIT", "TILE")]) + 30)


def tile_C3_comp24(s, N, w, balanced=False):
    """C3: (c)+(f): compressed 2:4 (4-bit group codes + packed values) -> mma.sp m16n8k32 in registers."""
    nf = math.ceil(N / 8)
    vals = math.ceil(2 * min(nnz(s), 2048) / 512)
    p = [I("TILE")]
    p += [SpInst("LOAD", A16, async_=True, note="values")] * spread(vals, w)
    p += [SpInst("LOAD", A16, async_=True, note="codes")] * spread(1, w) + xloads(N, w)
    p += [I("WAIT", depth=1), BAR]
    p += [lds(4, 1)] * 2
    if not balanced:
        p += [INT] * 20 + [SHF] * 4
    gw = {0.5: 3, 0.7: 2.5, 0.9: 2}[s]
    for _ in range(2):                                     # two k32 fragments per 64-wide tile
        for _ in range(4):                                 # groups per lane (2 rows x 2 groups)
            p += [INT, INT, INT, gather16(gw), gather16(gw), INT, INT, INT, INT]
        p += [SHF, SHF, INT, INT] * 2                      # count prefix across the quad, per row
        p += [SHF, SHF, INT, INT] * 2                      # metadata gather into the selector lane, per row
        for _ in range(nf):
            p += [SpInst("SHARED", S_LDSM2), SpInst("SHARED", S_LDSM2), TC]
    p += [BAR]
    return sm.pad(p, len([i for i in p if i.kind not in ("WAIT", "TILE")]) + 35)


def tile_C4_swapped(s, N, w, balanced=False):
    """C4: (h')+(a): x as the A operand (16 tokens per HMMA), W^T expanded from the bitmap as B fragments."""
    na = math.ceil(N / 16)
    vals = math.ceil(2 * nnz(s) / 512)
    p = [I("TILE")]
    p += [SpInst("LOAD", A16, async_=True, note="values")] * spread(vals, w)
    p += [SpInst("LOAD", A16, async_=True, note="masks")] * spread(1, w) + xloads(N, w)
    p += [I("WAIT", depth=1), BAR]
    p += [lds(8, 1)]
    if not balanced:
        p += [INT] * 10 + [SHF] * 4
    for _ in range(4):                                     # k-steps
        p += [SpInst("SHARED", S_LDSM4)] * na              # x fragments
        for _ in range(2):                                 # two 8-row n-fragments per warp
            p += [INT] * 20 + [lds(8, 1.5), lds(8, 1.5)] + [INT] * 4
            p += [TC] * na
        p += [INT]
    p += [BAR]
    return sm.pad(p, len([i for i in p if i.kind not in ("WAIT", "TILE")]) + 35)


def smem_bytes(s, N, staged_bytes, stages=2):
    return stages * (staged_bytes + 128 * N)


def candidates():
    out = []
    for s in (0.5, 0.7, 0.9):
        for N in (8, 32):
            tag = f"{int(s*100)}% N={N}"
            # C1: regfrag, 4 blocks (grid 512, 22 tiles) and 8 blocks (grid 1024, 11 tiles)
            vals_B = 2 * nnz(s) * 1.15 + 512
            for blocks, grid, kt in ((4, 512, 22), (8, 1024, 11)):
                out.append(Case(f"C1_{tag}_{blocks}blk", [tile_C1_regfrag(s, N, w) for w in range(4)],
                                64 if N <= 8 else 80, int(smem_bytes(s, N, vals_B)), grid, kt, None,
                                f"C1 (a)+(f) bitmap->fragment regs, {tag}, {blocks} blk/SM"))
            # C2: gather, 128-row slabs: grid = 32 row-slabs x 16 k-splits = 512 (11 tiles) -> 4 blocks/SM
            slab_B = 1024 + 128 * 64 * (1 - s) * 2 * 1.15
            out.append(Case(f"C2_{tag}", [tile_C2_gather(s, N, w) for w in range(4)], 48 if N <= 8 else 80,
                            int(smem_bytes(s, N, slab_B)), 512, 11, None,
                            f"C2 (b)+(j) gather SpMM CUDA cores, balanced rows, {tag}"))
            out.append(Case(f"C2s_{tag}", [tile_C2_gather(s, N, w, shfl=True) for w in range(4)], 48 if N <= 8 else 80,
                            int(smem_bytes(s, N, slab_B)), 512, 11, None,
                            f"C2-shfl (b)+(j) gather SpMM, x in registers via SHFL, {tag}"))
            if N == 8:
                out.append(Case(f"C2sq_{tag}", [tile_C2_gather(s, N, w, shfl=True, int4=True) for w in range(4)], 48,
                                int(smem_bytes(s, N, 1024 + 128 * 64 * (1 - s) * 0.5 * 1.15)), 512, 11, None,
                                f"C2-shfl (b)+(j)+(i) gather SpMM int4 values via SHFL, {tag}"))
                out.append(Case(f"C2u_{tag}", [tile_C2_gather(s, N, w, balanced=False) for w in range(4)], 48,
                                int(smem_bytes(s, N, slab_B)), 512, 11, None,
                                f"C2 (b) gather SpMM, UNBALANCED rows (max of 32 binomials), {tag}"))
                out.append(Case(f"C2q_{tag}", [tile_C2_gather(s, N, w, int4=True) for w in range(4)], 48,
                                int(smem_bytes(s, N, 1024 + 128 * 64 * (1 - s) * 0.5 * 1.15)), 512, 11, None,
                                f"C2 (b)+(j)+(i) gather SpMM with int4 values, {tag}"))
            # C3: compressed 2:4 mma.sp
            for blocks, grid, kt in ((4, 512, 22), (8, 1024, 11)):
                out.append(Case(f"C3_{tag}_{blocks}blk", [tile_C3_comp24(s, N, w) for w in range(4)],
                                72 if N <= 8 else 96, int(smem_bytes(s, N, 2 * min(nnz(s), 2048) * 1.15 + 512)),
                                grid, kt, None, f"C3 (c)+(f) compressed 2:4 -> mma.sp regs, {tag}, {blocks} blk/SM"))
            # C4: swapped operand
            out.append(Case(f"C4_{tag}_4blk", [tile_C4_swapped(s, N, w) for w in range(4)], 64 if N <= 16 else 80,
                            int(smem_bytes(s, N, vals_B)), 512, 22, None,
                            f"C4 (h')+(a) swapped-operand fragment expansion, {tag}, 4 blk/SM"))
    return out


def main():
    static_table()
    print()
    print("## LEVEL 3 (sparse_model.run_sim, LEVEL3 rules)")
    print("Columns: us | DRAM GB/s | DRAM % | L1 % | issue % | warps/SM | eligible | top stalls | limiter")
    print("```")
    lines = []
    for c in candidates():
        r = sm.run_sim(c, sm.LEVEL3)
        line = f"{c.label:70s} {c.inst_per_tile:5.0f} inst/warp-tile {c.resident_blocks} blk : {sm.fmt(r)}"
        print(line)
        lines.append(line)
    print("```")
    return lines


if __name__ == "__main__":
    main()
