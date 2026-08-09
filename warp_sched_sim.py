"""
warp_sched_sim.py - mechanistic warp-scheduling model for W4A16 GEMV.

This is NOT a cycle-accurate simulator and does not try to be. It is a
mechanistic performance model in the sense of interval-analysis / Hong & Kim /
GPUMech: a small number of ARCHITECTURE parameters, plus a per-kernel
instruction stream whose memory behaviour is DERIVED from the access pattern.

The distinction that matters
----------------------------
An earlier version of this model had knobs named `v3_l1_replay_rounds`,
`v4_stage_rounds` and `v4_warps`. Those are fitted per-kernel constants, not
model parameters: with one knob per kernel and one calibration target per
kernel, the model cannot fail, which means it also cannot be validated.

Everything kernel-specific is now computed:

  * L1/TEX sector counts come from (bytes_per_lane, lane_stride) via exact
    sector-set enumeration -- the same calculation the memory coalescer does.
  * The v4 staging loop length is K / threads_per_block.
  * Occupancy comes from registers/thread and shared bytes/block against the
    SM's register file and shared memory capacity.

What is left is a handful of parameters that describe the MACHINE and are held
fixed while the workload varies:

    schedulers, l1_sectors_per_cycle, dram_sectors_per_cycle,
    global_latency, l1_latency, shared_latency, compute/shuffle/barrier latency

Modelled mechanism
------------------
Weights stream from DRAM: they consume both L1/TEX pipe sectors and DRAM
bandwidth. The activation vector x is small (K*2 bytes, a few KB) and is
cache-resident after first touch, so it consumes L1/TEX sectors only. That
single distinction, plus computed sector counts, is what separates v2/v3/v4.

Run:
    python warp_sched_sim.py
    python warp_sched_sim.py --kernel v3 --policy oldest_ready --sectors
"""
from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Iterable

SECTOR_BYTES = 32       # DRAM transaction granularity
LINE_BYTES = 128        # L1TEX wavefront granularity
LANES = 32


# ---------------------------------------------------------------------------
# Memory access model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MemAccess:
    """Per-lane access pattern of one warp-wide memory instruction.

    space:
      "dram"   - streams from device memory (weights). Costs L1 sectors AND
                 DRAM bandwidth, and returns at global latency.
      "cache"  - resident in L1/L2 after first touch (activations, small
                 metadata). Costs L1 sectors only, returns at L1 latency.
      "shared" - shared memory. Separate pipe: costs no L1/TEX sectors.
      "gather" - data-dependent addresses (v5's sparse residual). Modelled as
                 one sector per lane, which is the worst case and what an
                 uncorrelated index stream actually produces.
    """
    bytes_per_lane: int
    lane_stride: float      # float: metadata strides can be sub-byte per lane
    space: str

    def _granules(self, size: int) -> int:
        """Distinct aligned blocks of `size` bytes touched by one warp-wide
        access. Enumerated exactly rather than approximated.

        KNOWN GAP: shared-memory accesses return 0 here, but the hardware
        routes them through the same unified L1TEX data path, so they do
        consume pipe bandwidth. Measured v4 wavefronts are 19x higher than this
        model predicts. Shared memory is banked (32 banks x 4 B), not
        line-granular, so it needs its own cost rule, and pinning that rule
        down requires reading the SASS to see whether the compiler merged the
        eight consecutive s_x[k0+j] reads into wider LDS instructions.
        This gap affects v4 only; v1/v2/v3/v5 use no shared memory and their
        wavefront predictions are validated to within 7%.
        """
        if self.space == "shared":
            return 0
        if self.space == "gather":
            return LANES        # uncorrelated indices: one block per lane
        touched: set[int] = set()
        for lane in range(LANES):
            start = int(lane * self.lane_stride)
            end = start + self.bytes_per_lane
            addr = start - (start % size)
            while addr < end:
                touched.add(addr // size)
                addr += size
        return len(touched)

    def sectors(self) -> int:
        """32-byte sectors -- the DRAM transaction unit."""
        return self._granules(SECTOR_BYTES)

    def wavefronts(self) -> int:
        """128-byte lines -- the L1TEX/LSU processing unit.

        This is the primary L1 cost. It is also directly comparable to the
        hardware counter l1tex__data_pipe_lsu_wavefronts, which makes the
        derivation falsifiable rather than merely plausible.
        """
        return self._granules(LINE_BYTES)

    @property
    def from_dram(self) -> bool:
        return self.space == "dram"


class Kind(str, Enum):
    LOAD = "LOAD"
    LOAD_SHARED = "LOAD_SHARED"
    COMPUTE = "COMPUTE"
    SHUFFLE = "SHUFFLE"
    BARRIER = "BARRIER"
    STORE = "STORE"


@dataclass(frozen=True)
class Inst:
    kind: Kind
    access: MemAccess | None = None
    note: str = ""

    @property
    def sectors(self) -> int:
        return self.access.sectors() if self.access else 0

    @property
    def wavefronts(self) -> int:
        return self.access.wavefronts() if self.access else 0

    @property
    def from_dram(self) -> bool:
        return bool(self.access and self.access.from_dram)


# ---------------------------------------------------------------------------
# Architecture parameters -- these are the ONLY calibration knobs, and they are
# shared across every kernel.
# ---------------------------------------------------------------------------

@dataclass
class Arch:
    schedulers: int = 4
    max_warps_per_sm: int = 48
    regs_per_sm: int = 65536
    smem_per_sm: int = 102400

    # L1/TEX pipe rate, in wavefronts per cycle.
    #
    # MEASURED, not fitted. v3 saturates the L1 pipe (98.6% of peak), so its
    # trace pins the rate directly:
    #     23,158,559 wavefronts / 60 SMs / (191.3 us * 1.85 GHz) = 1.09 wf/cyc
    #     / 0.986 utilisation                                    = 1.11 wf/cyc
    # Any kernel could have been used for this had it saturated the pipe; v3 is
    # simply the one that does. This is a machine constant, applied uniformly.
    l1_wavefronts_per_cycle: float = 1.11
    # DRAM: per-SM share of measured device bandwidth, in sectors/cycle.
    #   368.9 GB/s / 60 SMs / 1.85 GHz = 3.32 B/cycle/SM = 0.104 sectors/cycle
    dram_sectors_per_cycle: float = 0.104

    global_latency: int = 400
    l1_latency: int = 30
    shared_latency: int = 8
    # ALU ops issue one per cycle and pipeline. The dequant inner loop is fully
    # unrolled (#pragma unroll over j), so successive weights are independent
    # and there is ample ILP to cover the ~4-cycle ALU latency. Modelling each
    # ALU op as latency 1 reflects throughput-limited, not latency-limited,
    # arithmetic. The serial `acc +=` chain is the exception and is a small
    # fraction of the op count.
    compute_latency: int = 1
    shuffle_latency: int = 4
    barrier_latency: int = 80
    store_latency: int = 20

    # Policy parameters (not fitted against runtime; they define the policies).
    adaptive_lg_cooldown: int = 64
    scoreboard_high_watermark: int = 32
    low_eligible_warps: int = 4

    max_cycles: int = 20_000_000


# ---------------------------------------------------------------------------
# Kernel specifications -- measured facts only, no fitted constants.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class KernelSpec:
    name: str
    label: str
    regs_per_thread: int        # measured: cupy RawKernel.num_regs
    threads_per_block: int
    rows_per_warp: int          # v1 maps 32 rows to a warp; v2+ map 1
    words_per_load: int         # 1 = scalar uint32, 4 = int4
    x_in_shared: bool
    sparse_residuals: int = 0   # v5 only
    # ALU instructions per dequantised weight, counted from the CUDA source:
    #   (packed >> 4j)     shift
    #   & 0xF              and
    #   float(q)           I2F
    #   - z                sub
    #   * s                mul
    #   __half2float(x)    cvt
    #   acc +=             fma
    # An earlier version modelled this as a single COMPUTE, which starved warps
    # of issuable work and made every kernel look far more stalled than Nsight
    # measured.
    alu_ops_per_weight: int = 7


SPECS: dict[str, KernelSpec] = {
    # regs measured on RTX 4500 Ada, sm_89, via prof.py
    "v1": KernelSpec("v1", "v1 naive (1 thread/row)", 31, 256, 32, 1, False),
    "v2": KernelSpec("v2", "v2 warp/row + shuffle", 31, 256, 1, 1, False),
    "v3": KernelSpec("v3", "v3 int4 vectorized loads", 39, 256, 1, 4, False),
    "v4": KernelSpec("v4", "v4 int4 + shared-mem x", 36, 256, 1, 4, True),
    "v5": KernelSpec("v5", "v5 W4 + sparse residual", 40, 256, 1, 1, False,
                     sparse_residuals=31),
}


def shared_bytes_per_block(spec: KernelSpec, k: int, batch: int = 1) -> int:
    """Staged activations are [K, batch] halfs."""
    return k * batch * 2 if spec.x_in_shared else 0


def regs_for(spec: KernelSpec, batch: int) -> int:
    """Batching needs one fp32 accumulator per batch element, held in
    registers for the whole inner loop. Measured base + batch."""
    return spec.regs_per_thread + max(0, batch - 1)


def resident_warps(spec: KernelSpec, k: int, arch: Arch, batch: int = 1) -> int:
    """Occupancy from registers and shared memory. Derived, not fitted."""
    warps_per_block = spec.threads_per_block // LANES

    reg_threads = arch.regs_per_sm // max(1, regs_for(spec, batch))
    reg_warps = reg_threads // LANES

    smem = shared_bytes_per_block(spec, k, batch)
    if smem > 0:
        blocks = arch.smem_per_sm // smem
        smem_warps = blocks * warps_per_block
    else:
        smem_warps = arch.max_warps_per_sm

    return max(warps_per_block, min(arch.max_warps_per_sm, reg_warps, smem_warps))


def program_for(spec: KernelSpec, k: int, group: int = 128,
                batch: int = 1) -> list[Inst]:
    """One warp's instruction stream, with access patterns derived from the
    actual CUDA source's indexing.

    batch > 1 models the thin-GEMM form: the warp computes `batch` outputs for
    its row instead of one. Three things change and one does not:

      * WEIGHT traffic is UNCHANGED -- each weight is fetched once and reused
        across all `batch` activations. This is the entire premise of batching.
      * ACTIVATION traffic scales with batch. With x stored [K, batch], the
        batch values for a weight are contiguous, so one load fetches all of
        them: 2*batch bytes per lane, lane stride scaled by batch.
      * ALU work scales with batch (one FMA chain per batch element).
      * Shared staging, if used, grows to K*batch halfs.
    """
    k8 = k // 8                       # packed uint32 words per row
    n_groups = k // group             # quantisation groups per row
    prog: list[Inst] = []

    if spec.name == "v1":
        # One thread per row: lane i works on row n+i, so consecutive lanes are
        # a full row apart -> k8*4 bytes. This is the uncoalesced case.
        # x[k0+j] is warp-uniform here (kk does not depend on lane), so the x
        # access is a broadcast: one line.
        # scales/zeros are indexed [n*n_groups + g] with n lane-dependent and g
        # warp-uniform, so they inherit the same row-strided pattern -> costly.
        w = MemAccess(4, k8 * 4, "dram")
        meta = MemAccess(2, n_groups * 2, "cache")
        xa = MemAccess(2 * batch, 0, "cache")   # all lanes same address
        for _ in range(k8):
            prog.append(Inst(Kind.LOAD, w, "weight word (row-strided)"))
            prog.append(Inst(Kind.LOAD, meta, "scale"))
            prog.append(Inst(Kind.LOAD, meta, "zero"))
            for _ in range(8):
                prog.append(Inst(Kind.LOAD, xa, "x broadcast"))
                for _ in range(spec.alu_ops_per_weight * batch):
                    prog.append(Inst(Kind.COMPUTE))
        prog.append(Inst(Kind.STORE))
        return prog

    words = spec.words_per_load
    iters = max(1, k8 // (LANES * words))

    # Weight load: lane i reads word/chunk (lane + iter*32) -> contiguous.
    weight = MemAccess(4 * words, 4 * words, "dram")

    # scales/zeros: [n*n_groups + g] with n warp-uniform and g = k0/G, so the
    # group index advances only every G/(8*words) lanes. Sub-byte lane stride.
    meta = MemAccess(2, 2 * (8 * words) / group, "cache")

    if spec.x_in_shared:
        # Staging prologue: thread t reads x[t], x[t+blockDim], ... Consecutive
        # lanes read consecutive halfs -> 2 B stride. Length is DERIVED, and
        # grows with batch because the staged tile is [K, batch].
        stage_iters = max(1, k * batch // spec.threads_per_block)
        stage = MemAccess(2, 2, "cache")
        for _ in range(stage_iters):
            prog.append(Inst(Kind.LOAD, stage, "stage x -> shared"))
        prog.append(Inst(Kind.BARRIER, note="after shared staging"))
        xa = None
    else:
        # x[(k0+j)*batch + b] with k0 = (lane*words + w)*8. The batch values for
        # one weight are contiguous, so one load fetches 2*batch bytes; the lane
        # stride scales by batch too.
        xa = MemAccess(2 * batch, 2 * 8 * words * batch, "cache")

    for _ in range(iters):
        prog.append(Inst(Kind.LOAD, weight, "W4 weight load"))
        # The scale/zero lookup sits in the per-WORD loop, so a vectorised
        # kernel that loads `words` words per instruction still performs
        # `words` metadata lookups per iteration.
        for _ in range(words):
            prog.append(Inst(Kind.LOAD, meta, "scale"))
            prog.append(Inst(Kind.LOAD, meta, "zero"))
            for _ in range(8):
                if spec.x_in_shared:
                    prog.append(Inst(Kind.LOAD_SHARED,
                                     MemAccess(2 * batch, 2, "shared")))
                else:
                    prog.append(Inst(Kind.LOAD, xa, "x"))
                for _ in range(spec.alu_ops_per_weight * batch):
                    prog.append(Inst(Kind.COMPUTE))

    if spec.sparse_residuals:
        # Row-wise sparse FP16 sidecar: read index + value (contiguous), then a
        # data-dependent gather into x.
        rounds = math.ceil(spec.sparse_residuals / LANES)
        idx = MemAccess(4, 4, "dram")
        val = MemAccess(2, 2, "dram")
        gather = MemAccess(2, 0, "gather")
        for _ in range(rounds):
            prog.append(Inst(Kind.LOAD, idx, "residual idx"))
            prog.append(Inst(Kind.LOAD, val, "residual val"))
            prog.append(Inst(Kind.LOAD, gather, "x gather"))
            prog.append(Inst(Kind.COMPUTE))

    prog.extend(Inst(Kind.SHUFFLE) for _ in range(5))
    prog.append(Inst(Kind.STORE))
    return prog


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

@dataclass
class Warp:
    wid: int
    program: list[Inst]
    subpartition: int = 0       # a warp is bound to one SM sub-partition
    pc: int = 0
    ready_cycle: int = 0
    wait_reason: str = "ready"
    last_issue_cycle: int = -1

    @property
    def done(self) -> bool:
        return self.pc >= len(self.program)

    def next_inst(self) -> Inst | None:
        return None if self.done else self.program[self.pc]


@dataclass
class Stats:
    kernel: str
    policy: str
    resident_warps: int
    rows_per_warp: int
    total_warps: int
    cycles: int = 0
    issued: int = 0
    l1_sectors: int = 0
    l1_wavefronts: int = 0
    dram_sectors: int = 0
    eligible_warp_sum: float = 0.0
    stall: dict[str, int] = field(default_factory=dict)

    def bump(self, reason: str) -> None:
        self.stall[reason] = self.stall.get(reason, 0) + 1

    def row(self, arch: Arch) -> dict[str, float | int | str]:
        warp_cycles = max(1, self.cycles * self.resident_warps)
        rows = max(1, self.total_warps * self.rows_per_warp)
        total_stall = max(1, sum(self.stall.values()))
        out: dict[str, float | int | str] = {
            "kernel": self.kernel,
            "policy": self.policy,
            "resident_warps": self.resident_warps,
            "cycles": self.cycles,
            "cycles_per_row": self.cycles / rows,
            "issued": self.issued,
            "scheduler_util": self.issued / max(1, self.cycles * arch.schedulers),
            "avg_eligible_warps": self.eligible_warp_sum / max(1, self.cycles),
            "l1_sectors": self.l1_sectors,
            "l1_wavefronts": self.l1_wavefronts,
            "dram_sectors": self.dram_sectors,
        }
        for reason in ("long_scoreboard", "lg_throttle", "short_scoreboard",
                       "barrier", "wait", "not_selected"):
            n = self.stall.get(reason, 0)
            out[f"{reason}_frac"] = n / warp_cycles
            out[f"{reason}_share"] = n / total_stall
        return out


def latency_for(inst: Inst, arch: Arch) -> tuple[int, str]:
    if inst.kind == Kind.LOAD:
        if inst.from_dram:
            return arch.global_latency, "long_scoreboard"
        return arch.l1_latency, "long_scoreboard"
    if inst.kind == Kind.LOAD_SHARED:
        return arch.shared_latency, "short_scoreboard"
    if inst.kind == Kind.COMPUTE:
        return arch.compute_latency, "wait"
    if inst.kind == Kind.SHUFFLE:
        return arch.shuffle_latency, "wait"
    if inst.kind == Kind.BARRIER:
        return arch.barrier_latency, "barrier"
    if inst.kind == Kind.STORE:
        return arch.store_latency, "wait"
    raise AssertionError(inst.kind)


def choose_warp(policy: str, candidates: list[Warp], arch: Arch,
                lg_pressure: bool, long_waiting: int) -> Warp | None:
    if not candidates:
        return None

    def oldest(ws: list[Warp]) -> Warp:
        return min(ws, key=lambda w: (w.last_issue_cycle, w.wid))

    def is_x_load(w: Warp) -> bool:
        i = w.next_inst()
        return i.kind == Kind.LOAD and not i.from_dram

    def is_weight_load(w: Warp) -> bool:
        i = w.next_inst()
        return i.kind == Kind.LOAD and i.from_dram

    if policy == "oldest_ready":
        return oldest(candidates)

    if policy == "round_robin":
        return min(candidates, key=lambda w: (w.wid,))

    if policy == "l1_throttle_aware":
        return min(candidates, key=lambda w: (
            2 if is_x_load(w) else (1 if is_weight_load(w) else 0),
            w.last_issue_cycle, w.wid))

    if policy == "scoreboard_aware":
        pressure = long_waiting >= arch.scoreboard_high_watermark
        return min(candidates, key=lambda w: (
            2 if (pressure and is_weight_load(w)) else (1 if is_x_load(w) else 0),
            w.last_issue_cycle, w.wid))

    if policy == "bottleneck_adaptive":
        if len(candidates) <= arch.low_eligible_warps:
            return oldest(candidates)
        sb_pressure = long_waiting >= arch.scoreboard_high_watermark

        def score(w: Warp) -> tuple[int, int, int]:
            penalty = 0
            if lg_pressure and is_x_load(w):
                penalty += 3
            elif lg_pressure and is_weight_load(w):
                penalty += 1
            if sb_pressure and is_weight_load(w):
                penalty += 3
            elif sb_pressure and is_x_load(w):
                penalty += 1
            return penalty, w.last_issue_cycle, w.wid

        return min(candidates, key=score)

    raise ValueError(f"unknown policy {policy!r}")


POLICIES = ["round_robin", "oldest_ready", "l1_throttle_aware",
            "scoreboard_aware", "bottleneck_adaptive"]


def simulate(kernel: str, policy: str, arch: Arch, k: int,
             warps_to_run: int | None = None) -> Stats:
    spec = SPECS[kernel]
    program = program_for(spec, k)
    n_resident = resident_warps(spec, k, arch)
    total = warps_to_run if warps_to_run is not None else n_resident * 4

    stats = Stats(kernel=kernel, policy=policy, resident_warps=n_resident,
                  rows_per_warp=spec.rows_per_warp, total_warps=total)

    warps: list[Warp] = []
    next_wid = 0
    completed = 0
    while next_wid < total and len(warps) < n_resident:
        warps.append(Warp(next_wid, program, next_wid % arch.schedulers))
        next_wid += 1

    # Pipe occupancy: a load makes the pipe busy for ceil(sectors / rate)
    # cycles. This is wavefront serialisation, and it is what produces LG
    # throttle in the model -- not a per-kernel replay constant.
    l1_free_at = 0.0
    dram_free_at = 0.0
    lg_pressure_until = -1

    for cycle in range(arch.max_cycles):
        alive = []
        for w in warps:
            if w.done:
                completed += 1
            else:
                alive.append(w)
        warps = alive
        while next_wid < total and len(warps) < n_resident:
            warps.append(Warp(next_wid, program, next_wid % arch.schedulers))
            next_wid += 1

        if completed >= total:
            stats.cycles = cycle
            return stats

        long_waiting = sum(1 for w in warps
                           if w.ready_cycle > cycle and w.wait_reason == "long_scoreboard")

        issued_this_cycle: set[int] = set()
        eligible_total = 0

        def can_issue(w: Warp) -> bool:
            # Only the L1/LSU pipe blocks ISSUE -- that is what LG Throttle
            # means. DRAM congestion does not stop a warp from issuing; it
            # delays the data's return, which surfaces as Long Scoreboard.
            i = w.next_inst()
            return not (i.kind == Kind.LOAD and cycle < l1_free_at)

        # Each sub-partition schedules only its OWN warps. Letting all four
        # schedulers draw from all 48 warps overstates scheduling freedom.
        for sp in range(arch.schedulers):
            ready = [w for w in warps
                     if not w.done and w.subpartition == sp
                     and w.ready_cycle <= cycle]
            issuable = [w for w in ready if can_issue(w)]
            eligible_total += len(issuable)

            chosen = choose_warp(policy, issuable, arch,
                                 cycle <= lg_pressure_until, long_waiting)
            if chosen is None:
                if any(w.next_inst().kind == Kind.LOAD for w in ready):
                    lg_pressure_until = max(lg_pressure_until,
                                            cycle + arch.adaptive_lg_cooldown)
                continue

            inst = chosen.next_inst()
            lat, reason = latency_for(inst, arch)
            ready_at = cycle + lat

            if inst.kind == Kind.LOAD:
                stats.l1_sectors += inst.sectors
                stats.l1_wavefronts += inst.wavefronts
                # L1/LSU pipe occupancy: wavefront serialisation.
                l1_free_at = max(cycle, l1_free_at) + inst.wavefronts / arch.l1_wavefronts_per_cycle
                if inst.from_dram:
                    stats.dram_sectors += inst.sectors
                    # Queue at DRAM. Data returns no earlier than the fixed
                    # global latency, and no earlier than bandwidth allows.
                    dram_free_at = max(cycle, dram_free_at) + inst.sectors / arch.dram_sectors_per_cycle
                    ready_at = max(ready_at, dram_free_at)

            chosen.pc += 1
            chosen.last_issue_cycle = cycle
            chosen.ready_cycle = math.ceil(ready_at)
            chosen.wait_reason = reason
            issued_this_cycle.add(chosen.wid)
            stats.issued += 1

        # Per-SUB-PARTITION average, to match Nsight's
        # smsp__warps_eligible.avg.per_cycle_active (an SMSP metric).
        stats.eligible_warp_sum += eligible_total / arch.schedulers

        # Attribute this cycle's stalls, one per non-issuing resident warp.
        for w in warps:
            if w.wid in issued_this_cycle or w.done:
                continue
            if w.ready_cycle > cycle:
                stats.bump(w.wait_reason)
            elif w.next_inst().kind == Kind.LOAD and cycle < l1_free_at:
                stats.bump("lg_throttle")
            else:
                stats.bump("not_selected")

    raise RuntimeError(f"exceeded max_cycles={arch.max_cycles}")


# ---------------------------------------------------------------------------

def sector_table(k: int) -> list[dict[str, float | int | str]]:
    """Per-kernel sector accounting, derived. No simulation involved."""
    rows = []
    for name, spec in SPECS.items():
        prog = program_for(spec, k)
        wf = sum(i.wavefronts for i in prog)
        dram = sum(i.sectors for i in prog if i.from_dram)
        weights = (k // 8) * 8 * spec.rows_per_warp
        arch = Arch()
        rows.append({
            "kernel": name,
            "rows/warp": spec.rows_per_warp,
            "insts": len(prog),
            "l1_wavefronts": wf,
            "dram_sectors": dram,
            "wf_per_weight": wf / max(1, weights),
            # The two ceilings, in cycles per warp. Whichever is larger is the
            # predicted bottleneck -- this is the roofline, per kernel.
            "l1_cycles": wf / arch.l1_wavefronts_per_cycle,
            "dram_cycles": dram / arch.dram_sectors_per_cycle,
            "bound_by": "L1" if wf / arch.l1_wavefronts_per_cycle >
                                dram / arch.dram_sectors_per_cycle else "DRAM",
            "warps": resident_warps(spec, k, arch),
            "smem/block": shared_bytes_per_block(spec, k),
        })
    return rows


def print_table(rows: list[dict], headers: list[str]) -> None:
    def f(v):
        if isinstance(v, float):
            return f"{v:.4f}" if abs(v) < 10 else f"{v:.1f}"
        return str(v)
    w = {h: max(len(h), *(len(f(r[h])) for r in rows)) for h in headers}
    print(" ".join(h.ljust(w[h]) for h in headers))
    print(" ".join("-" * w[h] for h in headers))
    for r in rows:
        print(" ".join(f(r[h]).ljust(w[h]) for h in headers))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", default="all")
    ap.add_argument("--policy", default="oldest_ready")
    ap.add_argument("--k", type=int, default=4096)
    ap.add_argument("--warps", type=int, default=None,
                    help="warps to run (default: 4 waves of resident warps)")
    ap.add_argument("--sectors", action="store_true",
                    help="print the derived sector table and exit")
    ap.add_argument("--l1-wavefronts-per-cycle", type=float, default=1.0)
    ap.add_argument("--dram-sectors-per-cycle", type=float, default=0.104)
    ap.add_argument("--global-latency", type=int, default=400)
    ap.add_argument("--l1-latency", type=int, default=30)
    ap.add_argument("--shared-latency", type=int, default=8)
    ap.add_argument("--barrier-latency", type=int, default=80)
    ap.add_argument("--csv", default="")
    args = ap.parse_args()

    if args.sectors:
        rows = sector_table(args.k)
        print(f"derived memory accounting (no simulation), K={args.k}\n")
        print_table(rows, ["kernel", "rows/warp", "insts", "l1_wavefronts",
                           "dram_sectors", "wf_per_weight", "l1_cycles",
                           "dram_cycles", "bound_by", "warps", "smem/block"])
        return

    arch = Arch(
        l1_wavefronts_per_cycle=args.l1_wavefronts_per_cycle,
        dram_sectors_per_cycle=args.dram_sectors_per_cycle,
        global_latency=args.global_latency,
        l1_latency=args.l1_latency,
        shared_latency=args.shared_latency,
        barrier_latency=args.barrier_latency,
    )
    kernels = list(SPECS) if args.kernel == "all" else [args.kernel]
    policies = POLICIES if args.policy == "all" else [args.policy]

    rows = []
    for kern in kernels:
        for pol in policies:
            rows.append(simulate(kern, pol, arch, args.k, args.warps).row(arch))

    print_table(rows, ["kernel", "policy", "resident_warps", "cycles",
                       "cycles_per_row", "avg_eligible_warps",
                       "long_scoreboard_share", "lg_throttle_share",
                       "barrier_share", "not_selected_share"])
    if args.csv:
        Path(args.csv).parent.mkdir(exist_ok=True)
        with open(args.csv, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
