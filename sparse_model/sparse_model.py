"""Ask the w4a16 GPU model (warp_sched_sim.py, imported unmodified) about the sparse decode kernels.

Each kernel is written down as the instruction stream of each of a block's 4 warps for one 64 x 64 k-tile,
from the CUDA source:
  * memory access patterns from the array indexing (the model's MemAccess shelf/sector counting),
  * instruction counts per tile from the SASS loop body (cuobjdump): a static property of the binary,
    like the register counts the model already takes as measured facts,
  * occupancy from registers and shared memory per block.
Nothing below is tuned to a measured time. ncu numbers are read only to print next to the predictions.

Three ways of asking, scored separately:
  LEVEL 1  your simulate() exactly as it is, through its SPECS hook, with 4090 machine constants.
           It cannot express cp.async (every load blocks the warp) and charges nothing for shared memory.
  LEVEL 2  the same cycle loop plus the two rules these kernels need and GEMV kernels did not:
             (a) async loads: cp.async / register prefetch do not block issue; WAIT(depth) blocks until the
                 loads issued `depth` tiles ago have landed (1 = double buffering, 4 = cuSPARSELt's 5 stages,
                 0 = Flash-LLM's gmem2reg, consumed after the same tile's MMAs);
             (b) shared-memory instructions cost L1TEX wavefronts: contiguous 16 B/lane = 4, broadcast = 1,
                 uncorrelated 2 B scatter = 3.5 (expected max load of 32 balls in 32 banks).
  LEVEL 3  ADDED AFTER THE FIRST COMPARISON WITH ncu (see results/model_vs_ncu.md for the before/after):
             (c) execution pipes: an integer-ALU warp instruction holds its SMSP's 16-lane pipe for 2 cycles,
                 an HMMA holds the tensor pipe for TENSOR_CYCLES (measured), so issue is not 1 per cycle;
             (d) a predicated-off LSU instruction still passes through the L1TEX pipe (1 wavefront);
             (e) the bitmap gather's bank conflicts derived from its indexing instead of the 3.5 rule;
             (f) shared-memory latency measured on this GPU instead of the model's 8 cycles.
Bookkeeping in every level: a kernel whose grid leaves SMs idle gets the DRAM bandwidth shared among the
SMs that are active (cuSPARSELt: 32 blocks on 128 SMs). Measured machine constants are listed in ARCH.

    python sparse_model.py            # prediction tables + scorecard, writes results/model_vs_ncu.md
"""
import csv
import math
import os
import sys
from dataclasses import dataclass, field

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # the repo root: warp_sched_sim.py
import warp_sched_sim as ws  # noqa: E402
from warp_sched_sim import Arch, Inst, KernelSpec, Kind, MemAccess  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
M_, K_, SMS = 4096, 11008, 128
KTILES = K_ // 64            # 172 k-tiles per row tile
SM_GHZ = 2.23                # ncu locked the SM clock at base; predictions are compared with ncu durations
DRAM_PEAK_GBS = 983.0        # what ncu's DRAM % is relative to (96 B/cycle x 10.24 GHz)

# ------------------------------------------------------------------ machine constants (all measured, none fitted)
ARCH = Arch(
    schedulers=4, max_warps_per_sm=48, regs_per_sm=65536, smem_per_sm=102400,
    l1_wavefronts_per_cycle=1.11,                       # per-SM L1TEX rate, measured on the RTX 4500 Ada (same SM)
    dram_sectors_per_cycle=957e9 / SMS / (SM_GHZ * 1e9) / 32,  # 957 GB/s read-only streaming, measured today
    global_latency=488,                                 # 219 ns pointer chase x 2.23 GHz
    l1_latency=260,                                     # L2-hit latency, 117 ns: these kernels' L1 hit rate is ~0
    shared_latency=8, barrier_latency=80, compute_latency=1, shuffle_latency=4, store_latency=20,
)
SHARED_LATENCY_MEASURED = 30   # pipes.cu, dependent LDS chain (level 3 replaces the model's 8)
ALU_CYCLES = 2                 # pipes.cu: IMAD at 1 warp/SMSP, 16-lane integer pipe
TENSOR_CYCLES = 32             # pipes.cu: HMMA m16n8k16 with f32 accumulate = 165 TFLOPS, the GeForce half rate


# ------------------------------------------------------------------ instruction stream description
@dataclass(frozen=True)
class SpAccess(MemAccess):
    random: bool = False     # data-dependent shared address per lane (scatter / gather)
    wf: float | None = None  # shared wavefronts when derived from the indexing (level 3 gather rule)

    def shared_wavefronts(self, derived=False):
        if derived and self.wf is not None:
            return self.wf
        if self.random:
            return 3.5
        if self.lane_stride == 0:
            return 1
        return math.ceil(32 * self.bytes_per_lane / 128)


@dataclass(frozen=True)
class SpInst:
    kind: str                # LOAD, SHARED, LSU_NOP, COMPUTE, SHUFFLE, BARRIER, STORE, WAIT, TILE
    access: SpAccess | None = None
    async_: bool = False     # LOAD only: does not block the warp; collected by a later WAIT
    depth: int = 0           # WAIT only: block until loads issued this many tiles ago have landed
    pipe: str = ""           # COMPUTE only: "int" or "tensor" (level 3), "" = free
    note: str = ""

    @property
    def from_dram(self):
        return bool(self.access and self.access.space == "dram")

    @property
    def sectors(self):
        return self.access.sectors() if self.access else 0

    def wavefronts(self, rules):
        if self.kind == "LSU_NOP":
            return 1 if "lsu_nop" in rules else 0
        if not self.access:
            return 0
        if self.kind == "SHARED":
            return self.access.shared_wavefronts("gather" in rules) if "smem" in rules else 0
        return self.access.wavefronts()


A16 = SpAccess(16, 16, "dram")        # cp.async 16 B per lane, lanes contiguous: 4 lines, 16 sectors
A4 = SpAccess(4, 4, "dram")           # LDG.32 coalesced: 1 line, 4 sectors
X16 = SpAccess(16, 16, "cache")       # activation tile chunk, an L2 hit (every block re-reads it)
OFF = SpAccess(4, 0, "cache")         # one tile offset, warp-uniform
S_LDSM4 = SpAccess(16, 16, "shared")  # ldmatrix.x4: 4 x 128 B, swizzled so conflict-free
S_LDSM2 = SpAccess(8, 8, "shared")    # ldmatrix.x2
S_STS128 = SpAccess(16, 16, "shared")  # zero-fill / row write, 16 B per lane
S_BCAST = SpAccess(4, 0, "shared")


def iters(n_items, warp):
    """Loop `for (c = tid; c < n; c += 128)`: warp instructions issued by warp `warp` (32 threads)."""
    left = n_items - 32 * warp
    return math.ceil(left / 128) if left > 0 else 0


def xload(warp):
    """load_x_tile: 64 chunks of 16 B for 8 tokens -> threads 0..63 -> warps 0 and 1 issue one cp.async."""
    return [SpInst("LOAD", X16, async_=True, note="X tile")] if warp < 2 else []


def mma_steps():
    out = []
    for _ in range(4):       # 4 k-steps of 16 per 64-wide tile, NFRAG = 1 (N <= 8)
        out += [SpInst("SHARED", S_LDSM4), SpInst("SHARED", S_LDSM2), SpInst("COMPUTE", pipe="tensor", note="HMMA")]
    return out


def pad(prog, sass_total):
    """The SASS loop body beyond the memory / MMA ops is address arithmetic and predicates: integer ALU."""
    n = sum(1 for i in prog if i.kind not in ("WAIT", "TILE"))
    return prog + [SpInst("COMPUTE", pipe="int", note="alu")] * max(0, sass_total - n)


def gather_wavefronts(density):
    """bitmap expand: lane l owns row l>>1, columns (l&1)*32..+31; at lookup step b it reads the value whose
    rank is ~b*density within its half-row, from the packed row-major value array. Enumerate the 32 lane
    addresses, map words to banks, and take the max distinct words per bank (lanes on the same word
    broadcast). Averaged over the 32 steps. Same method as the model's shelf counting, for banks."""
    nnz_row = 64 * density
    total = 0.0
    for b in range(32):
        words = {}
        for lane in range(32):
            row, half = lane >> 1, lane & 1
            addr = 2 * (row * nnz_row + half * nnz_row / 2 + b * density)   # bytes
            word = int(addr) // 4
            words.setdefault(word % 32, set()).add(word)
        total += max(len(s) for s in words.values())
    return total / 32


def tile_dense(w):
    """dense_gemm: 82 SASS instructions per k-tile. Prefetch next tile (cp.async), wait for this one."""
    p = [SpInst("TILE")]
    p += [SpInst("LOAD", A16, async_=True, note="W tile")] * 4 + xload(w)
    p += [SpInst("WAIT", depth=1), SpInst("BARRIER")]
    p += mma_steps() + [SpInst("BARRIER")]
    return pad(p, 82)


def tile_csl(sparsity, w, reordered=False):
    """tiledcsl_spmm: 570 SASS instructions per k-tile at any sparsity: the 32-slot gmem2reg / extract loops
    are unrolled with predicates, so inactive slots still issue."""
    nnz = round(64 * 64 * (1 - sparsity))
    active = iters(nnz, w)
    p = [SpInst("TILE")]
    p += [SpInst("SHARED", S_STS128, note="zero tile")] * 4
    p += [SpInst("LOAD", OFF, note="tile offset")]
    p += [SpInst("LOAD", A4, async_=True, note="nz word")] * active
    p += [SpInst("LSU_NOP", note="predicated-off LDG")] * (32 - active)
    p += xload(w)
    p += mma_steps()
    p += [SpInst("BARRIER"), SpInst("WAIT", depth=0)]
    scatter = SpAccess(2, 2, "shared", random=not reordered)
    p += [SpInst("SHARED", scatter, note="scatter")] * active
    p += [SpInst("LSU_NOP", note="predicated-off STS")] * (32 - active)
    p += [SpInst("BARRIER")]
    return pad(p, 570)


def tile_bitmap(sparsity, w):
    """bitmap_spmm: 442 SASS instructions in the loop body plus a 31-instruction inner loop per 16 B chunk."""
    density = 1 - sparsity
    nnz = round(64 * 64 * density)
    chunks = math.ceil(nnz / 8)
    it = iters(chunks, w)
    gather = SpAccess(2, 2, "shared", random=True, wf=gather_wavefronts(density))
    p = [SpInst("TILE")]
    p += [SpInst("LOAD", A4, async_=True, note="mask word"), SpInst("LOAD", OFF, note="val offset")]
    p += [SpInst("LOAD", A16, async_=True, note="packed values")] * it + xload(w)
    p += mma_steps()
    p += [SpInst("WAIT", depth=0), SpInst("BARRIER")]
    p += [SpInst("SHUFFLE")] * 5 + [SpInst("SHARED", S_BCAST, note="wsum st"), SpInst("BARRIER")]
    p += [SpInst("SHARED", S_BCAST, note="wsum ld")] * 4
    for _ in range(32):
        p += [SpInst("COMPUTE", pipe="int", note="popc"), SpInst("SHARED", gather, note="v[]")]
    p += [SpInst("SHARED", S_STS128, note="row write")] * 4 + [SpInst("BARRIER")]
    return pad(p, 442 + 31 * it)


def tile_cusparselt(w):
    """sm86_xmma_sparse_gemm 128x64x64, 5-stage cp.async pipeline, 2x2 warps. Per tile from DRAM: compressed
    A (128 x 32 halves = 8 KB) + metadata (2 KB) = 10 KB, 2.5 KB per warp = 5 cp.async of 512 B. B is the
    8-column activation (64 x 8 halves = 1 KB, L2-resident). Each warp: 64x32 of the output = 16 fragments x
    2 k32 steps = 32 HMMA.SP. Instruction count 137 per warp-tile comes from ncu (library SASS not dumped)."""
    p = [SpInst("TILE")]
    p += [SpInst("LOAD", A16, async_=True)] * 5 + xload(w)
    p += [SpInst("WAIT", depth=4), SpInst("BARRIER")]
    p += [SpInst("SHARED", S_LDSM4)] * 24 + [SpInst("COMPUTE", pipe="tensor", note="HMMA.SP")] * 32
    return pad(p, 137)


@dataclass
class Case:
    name: str
    tiles: list              # per warp in the block: 4 instruction lists for one k-tile
    regs: int
    smem: int
    grid: int
    ktiles: int              # per block
    measured_key: tuple | None = None   # (kernel, sparsity) in results/bottleneck_table.csv
    label: str = ""

    @property
    def resident_blocks(self):
        by_regs = ARCH.regs_per_sm // (self.regs * 128)
        by_smem = ARCH.smem_per_sm // self.smem if self.smem else 99
        by_grid = max(1, math.ceil(self.grid / SMS))
        return max(1, min(by_regs, by_smem, 12, by_grid))

    @property
    def active_sm_frac(self):
        return min(1.0, self.grid / SMS)

    @property
    def warps_per_sm(self):  # total warps one active SM must run
        return math.ceil(self.grid / (SMS * self.active_sm_frac)) * 4

    def program(self, w):
        return self.tiles[w % 4] * self.ktiles

    @property
    def inst_per_tile(self):
        return sum(sum(1 for i in t if i.kind not in ("WAIT", "TILE")) for t in self.tiles) / 4


def cases():
    ktps = math.ceil(KTILES / 8)   # BLOCKS_PER_SM=4 -> 8 k-splits -> 22 tiles per block, grid 512
    cs = [Case("dense", [tile_dense(w) for w in range(4)], 52, 18432, 512, ktps, ("dense", "50"), "dense")]
    for s in (0.5, 0.7, 0.9):
        cs.append(Case(f"csl{int(s*100)}", [tile_csl(s, w) for w in range(4)], 80, 18432, 512, ktps,
                       ("Tiled-CSL", str(int(s*100))), f"Tiled-CSL {s:.0%}"))
    cs.append(Case("csl90r", [tile_csl(0.9, w, True) for w in range(4)], 80, 18432, 512, ktps,
                   ("Tiled-CSL+reorder", "90"), "Tiled-CSL+reorder 90%"))
    for s in (0.5, 0.7, 0.9):
        cs.append(Case(f"bm{int(s*100)}", [tile_bitmap(s, w) for w in range(4)], 54, 34832, 512, ktps,
                       ("bitmap", str(int(s*100))), f"bitmap {s:.0%}"))
    cs.append(Case("cusparselt", [tile_cusparselt(w) for w in range(4)], 168, 88064, 32, KTILES,
                   ("cusparselt_best", "2:4"), "cuSPARSELt 2:4 (best alg)"))
    return cs


def interventions():
    """Kernels that do not exist yet. Predictions to test later, written down now."""
    ktps = math.ceil(KTILES / 8)

    def tile_ours24(w):
        # dense_gemm pipeline + mma.sp: 64 x 64 tile = 2048 values (4 KB) + 2-bit metadata (1 KB) per tile,
        # 1.25 KB per warp = 2.5 cp.async of 512 B (3 for warps 0-1, 2 for warps 2-3), ~40 instructions to
        # feed mma.sp, 2 HMMA.SP (k32) per k-tile per 16 rows.
        p = [SpInst("TILE")]
        p += [SpInst("LOAD", A16, async_=True)] * (3 if w < 2 else 2) + xload(w)
        p += [SpInst("WAIT", depth=1), SpInst("BARRIER")]
        p += [SpInst("SHARED", S_LDSM4)] * 4 + [SpInst("SHARED", S_LDSM2)] * 2
        p += [SpInst("COMPUTE", pipe="tensor")] * 2 + [SpInst("BARRIER")]
        return pad(p, 120)

    return [
        Case("bm90_4blk", [tile_bitmap(0.9, w) for w in range(4)], 54, 18432, 512, ktps, None,
             "bitmap 90%, staging buffer trimmed so 4 blocks fit per SM"),
        Case("bm50_4blk", [tile_bitmap(0.5, w) for w in range(4)], 54, 18432, 512, ktps, None,
             "bitmap 50%, same change"),
        Case("cusparselt_fullgrid", [tile_cusparselt(w) for w in range(4)], 168, 88064, 128, KTILES, None,
             "cuSPARSELt tile, but one block on EVERY SM (grid 128)"),
        Case("ours24", [tile_ours24(w) for w in range(4)], 60, 12288, 512, ktps, None,
             "our 2:4 kernel: dense pipeline + mma.sp, 9 bits/weight, grid 512"),
    ]


# ------------------------------------------------------------------ LEVEL 1: the model exactly as it is
def to_level1(prog):
    out = []
    for i in prog:
        if i.kind in ("WAIT", "TILE"):
            continue
        if i.kind == "LOAD":
            out.append(Inst(Kind.LOAD, MemAccess(i.access.bytes_per_lane, i.access.lane_stride, i.access.space)))
        elif i.kind == "SHARED":
            out.append(Inst(Kind.LOAD_SHARED, MemAccess(i.access.bytes_per_lane, i.access.lane_stride, "shared")))
        elif i.kind == "LSU_NOP":
            out.append(Inst(Kind.COMPUTE))
        else:
            out.append(Inst(Kind[i.kind]))
    return out


_L1_PROGRAMS, _L1_RESIDENT = {}, {}
_orig_program_for, _orig_resident = ws.program_for, ws.resident_warps
ws.program_for = lambda spec, k, group=128, batch=1: _L1_PROGRAMS.get(spec.name) or _orig_program_for(spec, k, group, batch)
ws.resident_warps = lambda spec, k, arch, batch=1: _L1_RESIDENT.get(spec.name) or _orig_resident(spec, k, arch, batch)


def run_level1(c: Case):
    name = "sp_" + c.name
    ws.SPECS[name] = KernelSpec(name, c.label, c.regs, 128, 16, 1, True)
    _L1_PROGRAMS[name] = to_level1(c.program(0))        # the model runs one program for all warps: warp 0's
    _L1_RESIDENT[name] = c.resident_blocks * 4
    arch = Arch(**{**ARCH.__dict__, "dram_sectors_per_cycle": ARCH.dram_sectors_per_cycle / c.active_sm_frac,
                   "max_cycles": 50_000_000})
    st = ws.simulate(name, "oldest_ready", arch, K_, warps_to_run=c.warps_per_sm)
    r = st.row(arch)
    return summarize_pred(c, r["cycles"], r["issued"], r["dram_sectors"], r["l1_wavefronts"], 0,
                          r["avg_eligible_warps"], {k[:-6]: v for k, v in r.items() if k.endswith("_share")})


# ------------------------------------------------------------------ LEVELS 2 and 3: same loop + rules
@dataclass
class W:
    wid: int
    sp: int
    prog: list
    pc: int = 0
    tile: int = 0
    ready: int = 0
    reason: str = "ready"
    last: int = -1
    outstanding: list = field(default_factory=list)

    @property
    def done(self):
        return self.pc >= len(self.prog)


LEVEL2 = frozenset({"async", "smem"})
LEVEL3 = LEVEL2 | {"lsu_nop", "pipes", "gather", "shared_latency"}


def run_sim(c: Case, rules=LEVEL2):
    n_res, total = c.resident_blocks * 4, c.warps_per_sm
    dram_rate = ARCH.dram_sectors_per_cycle / c.active_sm_frac
    shared_lat = SHARED_LATENCY_MEASURED if "shared_latency" in rules else ARCH.shared_latency
    warps, nxt, done = [], 0, 0
    l1_free = dram_free = 0.0
    int_free, tensor_free = [0.0] * 4, [0.0] * 4
    issued = dram_sectors = 0
    wf_global = wf_shared = 0.0
    elig_sum = 0.0
    stall = {}

    def spawn():
        nonlocal nxt
        while nxt < total and len(warps) < n_res:
            warps.append(W(nxt, nxt % 4, c.program(nxt)))
            nxt += 1

    def blocked(w, cycle):   # structural hazards: the instruction cannot issue this cycle
        i = w.prog[w.pc]
        if i.kind in ("LOAD", "SHARED", "LSU_NOP") and cycle < l1_free:
            return "mio_throttle" if i.kind in ("SHARED", "LSU_NOP") else "lg_throttle"
        if "pipes" in rules and i.kind == "COMPUTE":
            if i.pipe == "int" and cycle < int_free[w.sp]:
                return "math_pipe_throttle"
            if i.pipe == "tensor" and cycle < tensor_free[w.sp]:
                return "math_pipe_throttle"
        return ""

    spawn()
    for cycle in range(1, 60_000_000):
        alive = []
        for w in warps:
            if w.done:
                done += 1
            else:
                alive.append(w)
        warps[:] = alive
        spawn()
        if done >= total:
            break
        for w in warps:                      # free markers
            while not w.done and w.prog[w.pc].kind == "TILE":
                w.tile += 1
                w.pc += 1
        issued_now = set()
        for sp in range(4):
            ready = [w for w in warps if w.sp == sp and w.ready <= cycle and not w.done]
            issuable = [w for w in ready if not blocked(w, cycle)]
            elig_sum += len(issuable) / 4
            if not issuable:
                continue
            w = min(issuable, key=lambda x: (x.last, x.wid))
            i = w.prog[w.pc]
            if i.kind == "WAIT":
                if "async" in rules:
                    due = [r for r, t in w.outstanding if t <= w.tile - i.depth]
                    w.outstanding = [(r, t) for r, t in w.outstanding if t > w.tile - i.depth]
                    w.ready, w.reason = max([cycle + 1] + due), "long_scoreboard"
                else:
                    w.ready = cycle + 1
            elif i.kind in ("LOAD", "SHARED", "LSU_NOP"):
                wf = i.wavefronts(rules)
                l1_free = max(cycle, l1_free) + wf / ARCH.l1_wavefronts_per_cycle
                if i.kind == "SHARED":
                    wf_shared += wf
                    w.ready, w.reason = cycle + shared_lat, "short_scoreboard"
                elif i.kind == "LSU_NOP":
                    wf_shared += wf
                    w.ready = cycle + 1
                else:
                    wf_global += wf
                    if i.from_dram:
                        dram_sectors += i.sectors
                        dram_free = max(cycle, dram_free) + i.sectors / dram_rate
                        data_at = max(cycle + ARCH.global_latency, dram_free)
                    else:
                        data_at = cycle + ARCH.l1_latency
                    if i.async_ and "async" in rules:
                        w.outstanding.append((data_at, w.tile))
                        w.ready, w.reason = cycle + 1, "ready"
                    else:
                        w.ready, w.reason = data_at, "long_scoreboard"
            else:
                lat = {"COMPUTE": ARCH.compute_latency, "SHUFFLE": ARCH.shuffle_latency,
                       "BARRIER": ARCH.barrier_latency, "STORE": ARCH.store_latency}[i.kind]
                if "pipes" in rules and i.kind == "COMPUTE":
                    if i.pipe == "int":
                        int_free[sp] = max(cycle, int_free[sp]) + ALU_CYCLES
                    elif i.pipe == "tensor":
                        tensor_free[sp] = max(cycle, tensor_free[sp]) + TENSOR_CYCLES
                        lat = TENSOR_CYCLES
                w.ready, w.reason = cycle + lat, {"BARRIER": "barrier"}.get(i.kind, "wait")
            w.pc += 1
            w.last = cycle
            issued += 1
            issued_now.add(w.wid)
        for w in warps:
            if w.wid in issued_now or w.done:
                continue
            if w.ready > cycle:
                stall[w.reason] = stall.get(w.reason, 0) + 1
            else:
                stall[blocked(w, cycle) or "not_selected"] = stall.get(blocked(w, cycle) or "not_selected", 0) + 1
    tot = max(1, sum(stall.values()))
    return summarize_pred(c, cycle, issued, dram_sectors, wf_global, wf_shared, elig_sum / cycle,
                          {k: v / tot for k, v in stall.items()})


def summarize_pred(c: Case, cycles, issued, dram_sectors, wf_global, wf_shared, elig, stall_share):
    us = cycles / (SM_GHZ * 1e3)
    sms_active = SMS * c.active_sm_frac
    gbs = dram_sectors * 32 * sms_active / (us * 1e-6) / 1e9
    r = {
        "us": us, "GB/s": gbs, "dram%": 100 * gbs / DRAM_PEAK_GBS,
        "issue%": 100 * issued / (cycles * 4),
        "l1%": 100 * (wf_global + wf_shared) / ARCH.l1_wavefronts_per_cycle / cycles,
        "warps": c.resident_blocks * 4, "elig": elig, "SMact%": 100 * c.active_sm_frac,
        "stalls": sorted(stall_share.items(), key=lambda t: -t[1])[:2],
        "inst_M": issued * sms_active / 1e6, "dram_sectors_M": dram_sectors * sms_active / 1e6,
        "shared_wf_M": wf_shared * sms_active / 1e6,
    }
    r["verdict"] = classify(r)
    return r


def classify(r):
    top = r["stalls"][0][0] if r.get("stalls") else ""
    if r["dram%"] >= 75:
        return "DRAM"
    if r["l1%"] >= 60 or r["issue%"] >= 60 or top == "math_pipe_throttle":
        return "L1/issue pipe"
    if r["SMact%"] < 50:
        return "idle SMs"
    if r["warps"] <= 8 or r["elig"] < 0.3:
        return "latency (low occupancy)"
    return "latency"


# ------------------------------------------------------------------ measured
def measured():
    out = {}
    path = os.path.join(HERE, "results", "bottleneck_table.csv")
    if not os.path.exists(path):
        return out
    for r in csv.DictReader(open(path)):
        if r["N"] not in ("1", "8"):
            continue
        key = (r["kernel"], r["sparsity"])
        if key in out and r["N"] != "1":
            continue
        out[key] = {"us": float(r["us"]), "GB/s": float(r["GB/s"]), "dram%": float(r["dram%"]),
                    "issue%": float(r["issue%"]), "l1%": float(r["l1tex%"]), "warps": float(r["warps/SM"]),
                    "elig": float(r["eligible"]), "SMact%": float(r["sm_act%"]),
                    "inst_M": float(r["inst"]) / 1e6, "dram_sectors_M": float(r["dram_rd_B"]) / 32 / 1e6,
                    "shared_wf_M": float(r["shared_wf"]) / 1e6, "verdict": r["verdict"],
                    "stalls": [(r["stall1"].split("=")[0], 0), (r["stall2"].split("=")[0], 0)]}
    return out


def fmt(r):
    st = ",".join(s for s, _ in r["stalls"][:2]) if r.get("stalls") else "-"
    return (f"{r['us']:6.1f} | {r['GB/s']:4.0f} | {r['dram%']:3.0f} | {r['l1%']:3.0f} | {r['issue%']:3.0f} | "
            f"{r['warps']:4.1f} | {r['elig']:4.2f} | {st:<34s} | {r['verdict']}")


def main():
    meas = measured()
    lines = ["# Model vs Nsight Compute (N=1 decode, one 4096 x 11008 layer, 2.23 GHz, 957 GB/s)", "",
             "Columns: us | DRAM GB/s | DRAM % | L1 % | issue % | warps/SM | eligible/scheduler | top stalls | limiter",
             "Level 1 = warp_sched_sim.py unchanged. Level 2 = + async loads, shared-memory wavefronts. "
             "Level 3 = + execution pipes, predicated-off LSU ops, derived gather conflicts, measured shared latency "
             "(added after seeing the level 1/2 comparison).", ""]
    score = {"L1": [0, 0], "L2": [0, 0], "L3": [0, 0]}
    err = {"L1": [], "L2": [], "L3": []}
    for c in cases():
        preds = {"L1": run_level1(c), "L2": run_sim(c, LEVEL2), "L3": run_sim(c, LEVEL3)}
        m = meas.get(c.measured_key)
        lines.append(f"## {c.label}  (grid {c.grid}, {c.resident_blocks} resident blocks/SM, "
                     f"{c.inst_per_tile:.0f} inst/warp-tile)")
        lines.append("```")
        for lvl, p in preds.items():
            lines.append(f"  {lvl} predicted : {fmt(p)}")
        if m:
            lines.append(f"  measured     : {fmt(m)}")
            p = preds["L3"]
            lines.append(f"  counters L3/ncu: instructions {p['inst_M']:.1f}/{m['inst_M']:.1f}M  "
                         f"DRAM sectors {p['dram_sectors_M']:.2f}/{m['dram_sectors_M']:.2f}M  "
                         f"shared wavefronts {p['shared_wf_M']:.1f}/{m['shared_wf_M']:.1f}M")
            for lvl, p in preds.items():
                score[lvl][1] += 1
                score[lvl][0] += int(p["verdict"].split()[0] == m["verdict"].split()[0])
                err[lvl].append(abs(p["us"] - m["us"]) / m["us"])
        lines.append("```")
    lines += ["", "## Scorecard", "", "| level | limiter named correctly | mean abs. time error |", "|---|---|---|"]
    for lvl in ("L1", "L2", "L3"):
        lines.append(f"| {lvl} | {score[lvl][0]}/{score[lvl][1]} | {100*sum(err[lvl])/len(err[lvl]):.0f}% |")
    lines += ["", "## Predictions for kernels that do not exist yet (level 3)", "", "```"]
    for c in interventions():
        lines.append(f"  {c.label}")
        lines.append(f"      {fmt(run_sim(c, LEVEL3))}")
    lines.append("```")
    md = "\n".join(lines)
    print(md)
    with open(os.path.join(HERE, "results", "model_vs_ncu.md"), "w") as fh:
        fh.write(md + "\n")


if __name__ == "__main__":
    main()
