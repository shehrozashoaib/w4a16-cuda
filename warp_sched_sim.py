"""
warp_sched_sim.py - tiny SM-level warp scheduling simulator.

This is not Accel-Sim/GPGPU-Sim. It is a learning simulator for one question:

    how do different warp scheduling policies behave when a W4A16 GEMV kernel
    is limited by long memory latency or by the L1/TEX load pipe?

The model is deliberately small:

  - an SM has several warp schedulers,
  - each scheduler can issue one warp instruction per cycle,
  - global/L1/shared/compute/shuffle instructions have simple latencies,
  - L1/TEX has a limited number of load instructions it can accept per cycle,
  - warps become ineligible while waiting for a dependency.

Run:

    python warp_sched_sim.py
    python warp_sched_sim.py --kernel v3 --policy l1_throttle_aware --trace 40
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Iterable


class Kind(str, Enum):
    LOAD_WEIGHT = "LOAD_WEIGHT"
    LOAD_WEIGHT_VEC = "LOAD_WEIGHT_VEC"
    LOAD_X = "LOAD_X"
    LOAD_X_SHARED = "LOAD_X_SHARED"
    COMPUTE = "COMPUTE"
    SHUFFLE = "SHUFFLE"
    BARRIER = "BARRIER"
    STORE = "STORE"


LOAD_KINDS = {Kind.LOAD_WEIGHT, Kind.LOAD_WEIGHT_VEC, Kind.LOAD_X}


@dataclass(frozen=True)
class Inst:
    kind: Kind
    note: str = ""


@dataclass
class SimConfig:
    warps: int = 48
    schedulers: int = 4
    l1_issue_per_cycle: int = 2
    compute_issue_per_cycle: int = 4
    shuffle_issue_per_cycle: int = 4
    store_issue_per_cycle: int = 2
    global_latency: int = 400
    l1_latency: int = 30
    shared_latency: int = 8
    compute_latency: int = 4
    shuffle_latency: int = 4
    barrier_latency: int = 80
    store_latency: int = 20
    global_inflight_limit: int = 0
    l1_inflight_limit: int = 0
    model_v4_overheads: bool = True
    v4_warps: int = 32
    v4_stage_rounds: int = 16
    v3_l1_replay_rounds: int = 0
    adaptive_lg_cooldown: int = 64
    scoreboard_high_watermark: int = 32
    low_eligible_warps: int = 4
    max_cycles: int = 2_000_000


@dataclass
class Warp:
    wid: int
    program: list[Inst]
    pc: int = 0
    ready_cycle: int = 0
    wait_reason: str = "ready"
    last_issue_cycle: int = -1
    issued: int = 0

    @property
    def done(self) -> bool:
        return self.pc >= len(self.program)

    def next_inst(self) -> Inst | None:
        if self.done:
            return None
        return self.program[self.pc]


@dataclass
class Stats:
    kernel: str
    policy: str
    resident_warps: int
    cycles: int = 0
    issued: int = 0
    full_idle_cycles: int = 0
    idle_scheduler_slots: int = 0
    ready_warp_sum: int = 0
    eligible_warp_sum: int = 0
    long_scoreboard_warp_cycles: int = 0
    lg_throttle_warp_cycles: int = 0
    dependency_warp_cycles: int = 0
    mem_queue_warp_cycles: int = 0
    issue_by_kind: dict[str, int] = field(default_factory=dict)

    def row(self, config: SimConfig) -> dict[str, float | int | str]:
        sched_slots = max(1, self.cycles * config.schedulers)
        warp_cycles = max(1, self.cycles * self.resident_warps)
        return {
            "kernel": self.kernel,
            "policy": self.policy,
            "resident_warps": self.resident_warps,
            "cycles": self.cycles,
            "issued": self.issued,
            "ipc_per_sm": self.issued / max(1, self.cycles),
            "scheduler_util": self.issued / sched_slots,
            "avg_ready_warps": self.ready_warp_sum / max(1, self.cycles),
            "avg_eligible_warps": self.eligible_warp_sum / max(1, self.cycles),
            "full_idle_cycles": self.full_idle_cycles,
            "long_scoreboard_frac": self.long_scoreboard_warp_cycles / warp_cycles,
            "lg_throttle_frac": self.lg_throttle_warp_cycles / warp_cycles,
            "mem_queue_frac": self.mem_queue_warp_cycles / warp_cycles,
            "dependency_frac": self.dependency_warp_cycles / warp_cycles,
        }


def repeat(block: Iterable[Inst], n: int) -> list[Inst]:
    out: list[Inst] = []
    for _ in range(n):
        out.extend(block)
    return out


def program_for_kernel(name: str, k: int, config: SimConfig) -> list[Inst]:
    """Build one warp's instruction stream for a simplified GEMV row."""
    k8 = k // 8
    if name == "v2":
        # v2: each warp iteration loads 1 packed word per lane, then uses 8 x
        # values. It has enough warps and coalesced weight loads, so it tends to
        # wait on long memory latency.
        iters = max(1, k8 // 32)
        body = [Inst(Kind.LOAD_WEIGHT, "coalesced W4 weight word")]
        body += repeat([Inst(Kind.LOAD_X), Inst(Kind.COMPUTE)], 8)
        return repeat(body, iters) + repeat([Inst(Kind.SHUFFLE)], 5) + [Inst(Kind.STORE)]

    if name == "v3":
        # v3: fewer, wider weight-load instructions, but each issue round then
        # performs many x loads. This should increase L1/TEX issue pressure.
        iters = max(1, k8 // (32 * 4))
        body = [Inst(Kind.LOAD_WEIGHT_VEC, "int4 vectorized weight load")]
        body += repeat([Inst(Kind.LOAD_X), Inst(Kind.COMPUTE)], 32)
        body += repeat([Inst(Kind.LOAD_X, "modeled L1 replay / extra wavefront")], config.v3_l1_replay_rounds)
        return repeat(body, iters) + repeat([Inst(Kind.SHUFFLE)], 5) + [Inst(Kind.STORE)]

    if name == "v4":
        # v4: model x as already staged in shared memory. We add a small prefix
        # cost to represent the block-level global staging work, then replace
        # most x loads with shared loads.
        iters = max(1, k8 // (32 * 4))
        stage_rounds = config.v4_stage_rounds if config.model_v4_overheads else 4
        stage = repeat([Inst(Kind.LOAD_X), Inst(Kind.COMPUTE, "stage x")], stage_rounds)
        barrier = [Inst(Kind.BARRIER, "block sync after shared-memory x staging")]
        body = [Inst(Kind.LOAD_WEIGHT_VEC, "int4 vectorized weight load")]
        body += repeat([Inst(Kind.LOAD_X_SHARED), Inst(Kind.COMPUTE)], 32)
        return stage + barrier + repeat(body, iters) + repeat([Inst(Kind.SHUFFLE)], 5) + [Inst(Kind.STORE)]

    raise ValueError(f"unknown kernel {name!r}")


def latency(inst: Inst, config: SimConfig) -> tuple[int, str]:
    if inst.kind in {Kind.LOAD_WEIGHT, Kind.LOAD_WEIGHT_VEC}:
        return config.global_latency, "long_scoreboard"
    if inst.kind == Kind.LOAD_X:
        return config.l1_latency, "long_scoreboard"
    if inst.kind == Kind.LOAD_X_SHARED:
        return config.shared_latency, "dependency"
    if inst.kind == Kind.COMPUTE:
        return config.compute_latency, "dependency"
    if inst.kind == Kind.SHUFFLE:
        return config.shuffle_latency, "dependency"
    if inst.kind == Kind.BARRIER:
        return config.barrier_latency, "dependency"
    if inst.kind == Kind.STORE:
        return config.store_latency, "dependency"
    raise AssertionError(inst.kind)


@dataclass
class Resources:
    l1: int
    compute: int
    shuffle: int
    store: int
    global_inflight: int = 0
    l1_inflight: int = 0
    global_inflight_limit: int = 0
    l1_inflight_limit: int = 0


@dataclass
class InflightLoads:
    global_done_cycles: list[int] = field(default_factory=list)
    l1_done_cycles: list[int] = field(default_factory=list)

    def advance(self, cycle: int) -> None:
        self.global_done_cycles = [t for t in self.global_done_cycles if t > cycle]
        self.l1_done_cycles = [t for t in self.l1_done_cycles if t > cycle]


def new_resources(config: SimConfig, inflight: InflightLoads) -> Resources:
    return Resources(
        l1=config.l1_issue_per_cycle,
        compute=config.compute_issue_per_cycle,
        shuffle=config.shuffle_issue_per_cycle,
        store=config.store_issue_per_cycle,
        global_inflight=len(inflight.global_done_cycles),
        l1_inflight=len(inflight.l1_done_cycles),
        global_inflight_limit=config.global_inflight_limit,
        l1_inflight_limit=config.l1_inflight_limit,
    )


def is_global_load(inst: Inst) -> bool:
    return inst.kind in {Kind.LOAD_WEIGHT, Kind.LOAD_WEIGHT_VEC}


def is_l1_data_load(inst: Inst) -> bool:
    return inst.kind == Kind.LOAD_X


def inflight_full(inst: Inst, res: Resources) -> bool:
    if is_global_load(inst) and res.global_inflight_limit:
        return res.global_inflight >= res.global_inflight_limit
    if is_l1_data_load(inst) and res.l1_inflight_limit:
        return res.l1_inflight >= res.l1_inflight_limit
    return False


def resource_available(inst: Inst, res: Resources) -> bool:
    if inst.kind in LOAD_KINDS:
        return res.l1 > 0 and not inflight_full(inst, res)
    if inst.kind in {Kind.COMPUTE, Kind.LOAD_X_SHARED}:
        return res.compute > 0
    if inst.kind in {Kind.SHUFFLE, Kind.BARRIER}:
        return res.shuffle > 0
    if inst.kind == Kind.STORE:
        return res.store > 0
    return True


def consume_resource(inst: Inst, res: Resources) -> None:
    if inst.kind in LOAD_KINDS:
        res.l1 -= 1
        if is_global_load(inst):
            res.global_inflight += 1
        elif is_l1_data_load(inst):
            res.l1_inflight += 1
    elif inst.kind in {Kind.COMPUTE, Kind.LOAD_X_SHARED}:
        res.compute -= 1
    elif inst.kind in {Kind.SHUFFLE, Kind.BARRIER}:
        res.shuffle -= 1
    elif inst.kind == Kind.STORE:
        res.store -= 1


def remember_inflight(inst: Inst, inflight: InflightLoads, done_cycle: int) -> None:
    if is_global_load(inst):
        inflight.global_done_cycles.append(done_cycle)
    elif is_l1_data_load(inst):
        inflight.l1_done_cycles.append(done_cycle)


def choose_warp(
    policy: str,
    candidates: list[Warp],
    cycle: int,
    rr_ptr: int,
    config: SimConfig,
    lg_pressure: bool,
    long_waiting: int,
) -> Warp | None:
    if not candidates:
        return None

    if policy == "round_robin":
        ordered = sorted(candidates, key=lambda w: (w.wid - rr_ptr) % 10_000)
        return ordered[0]

    if policy == "oldest_ready":
        return min(candidates, key=lambda w: (w.last_issue_cycle, w.wid))

    if policy == "memory_aware":
        # Prefer useful non-load work when it is ready. This is a simple model
        # for not overfeeding memory when many warps already have memory in
        # flight.
        return min(
            candidates,
            key=lambda w: (
                1 if w.next_inst().kind in LOAD_KINDS else 0,
                w.last_issue_cycle,
                w.wid,
            ),
        )

    if policy == "l1_throttle_aware":
        # Prefer instructions that do not consume the L1/TEX issue pipe, and
        # deprioritize narrow x loads more than coalesced/vector weight loads.
        def score(w: Warp) -> tuple[int, int, int]:
            inst = w.next_inst()
            if inst.kind == Kind.LOAD_X:
                pri = 2
            elif inst.kind in {Kind.LOAD_WEIGHT, Kind.LOAD_WEIGHT_VEC}:
                pri = 1
            else:
                pri = 0
            return pri, w.last_issue_cycle, w.wid

        return min(candidates, key=score)

    if policy == "adaptive_lg":
        # Behave like oldest-ready normally. If recent cycles showed L1/TEX
        # pressure, temporarily switch to the L1-throttle-aware priority.
        if not lg_pressure:
            return min(candidates, key=lambda w: (w.last_issue_cycle, w.wid))

        def score(w: Warp) -> tuple[int, int, int]:
            inst = w.next_inst()
            if inst.kind == Kind.LOAD_X:
                pri = 2
            elif inst.kind in {Kind.LOAD_WEIGHT, Kind.LOAD_WEIGHT_VEC}:
                pri = 1
            else:
                pri = 0
            return pri, w.last_issue_cycle, w.wid

        return min(candidates, key=score)

    if policy == "scoreboard_aware":
        # If many warps are already waiting on long-latency memory, avoid
        # injecting more global/weight loads when other useful work is ready.
        pressure = long_waiting >= config.scoreboard_high_watermark

        def score(w: Warp) -> tuple[int, int, int]:
            inst = w.next_inst()
            if pressure and inst.kind in {Kind.LOAD_WEIGHT, Kind.LOAD_WEIGHT_VEC}:
                pri = 2
            elif inst.kind == Kind.LOAD_X:
                pri = 1
            else:
                pri = 0
            return pri, w.last_issue_cycle, w.wid

        return min(candidates, key=score)

    if policy == "two_queue":
        # A simple memory/compute two-queue model: prefer compute-like work, but
        # still allow a load when the L1 issue pipe has not been consumed.
        compute_like = [
            w for w in candidates
            if w.next_inst().kind not in LOAD_KINDS
        ]
        if compute_like:
            return min(compute_like, key=lambda w: (w.last_issue_cycle, w.wid))
        return min(candidates, key=lambda w: (w.last_issue_cycle, w.wid))

    if policy == "bottleneck_adaptive":
        # Pseudocode:
        #
        #   if very few warps can issue:
        #       oldest_ready
        #   else:
        #       penalize LOAD_X when recent cycles showed LG throttle
        #       penalize weight/global loads when many warps wait on memory
        #       otherwise oldest_ready
        #
        # The hardware idea is simple: do not feed the bottleneck that is
        # already limiting issue. When scheduling freedom is low, avoid clever
        # steering and just keep the oldest ready warp moving.
        if len(candidates) <= config.low_eligible_warps:
            return min(candidates, key=lambda w: (w.last_issue_cycle, w.wid))

        scoreboard_pressure = long_waiting >= config.scoreboard_high_watermark

        def score(w: Warp) -> tuple[int, int, int]:
            inst = w.next_inst()
            penalty = 0
            if lg_pressure and inst.kind == Kind.LOAD_X:
                penalty += 3
            elif lg_pressure and inst.kind in {Kind.LOAD_WEIGHT, Kind.LOAD_WEIGHT_VEC}:
                penalty += 1

            if scoreboard_pressure and inst.kind in {Kind.LOAD_WEIGHT, Kind.LOAD_WEIGHT_VEC}:
                penalty += 3
            elif scoreboard_pressure and inst.kind == Kind.LOAD_X:
                penalty += 1

            return penalty, w.last_issue_cycle, w.wid

        return min(candidates, key=score)

    raise ValueError(f"unknown policy {policy!r}")


def collect_wait_stats(warps: list[Warp], cycle: int, res: Resources, stats: Stats) -> None:
    ready = 0
    eligible = 0
    for warp in warps:
        if warp.done:
            continue
        inst = warp.next_inst()
        if warp.ready_cycle > cycle:
            if warp.wait_reason == "long_scoreboard":
                stats.long_scoreboard_warp_cycles += 1
            else:
                stats.dependency_warp_cycles += 1
            continue
        ready += 1
        if resource_available(inst, res):
            eligible += 1
        elif inst.kind in LOAD_KINDS:
            if inflight_full(inst, res):
                stats.mem_queue_warp_cycles += 1
            else:
                stats.lg_throttle_warp_cycles += 1
        else:
            stats.dependency_warp_cycles += 1

    stats.ready_warp_sum += ready
    stats.eligible_warp_sum += eligible


def resident_warps_for_kernel(kernel: str, config: SimConfig) -> int:
    if kernel == "v4" and config.model_v4_overheads:
        return min(config.warps, config.v4_warps)
    return config.warps


def simulate(kernel: str, policy: str, config: SimConfig, k: int, trace: int = 0) -> Stats:
    program = program_for_kernel(kernel, k, config)
    resident_warps = resident_warps_for_kernel(kernel, config)
    total_warps = config.warps
    next_wid = 0
    completed = 0
    warps: list[Warp] = []
    while next_wid < total_warps and len(warps) < resident_warps:
        warps.append(Warp(wid=next_wid, program=list(program)))
        next_wid += 1
    stats = Stats(kernel=kernel, policy=policy, resident_warps=resident_warps)
    rr_ptr = 0
    lg_pressure_until = -1
    inflight = InflightLoads()

    for cycle in range(config.max_cycles):
        inflight.advance(cycle)
        still_active = []
        for warp in warps:
            if warp.done:
                completed += 1
            else:
                still_active.append(warp)
        warps = still_active
        while next_wid < total_warps and len(warps) < resident_warps:
            warps.append(Warp(wid=next_wid, program=list(program)))
            next_wid += 1

        if completed >= total_warps:
            stats.cycles = cycle
            return stats

        res = new_resources(config, inflight)
        issued_this_cycle: set[int] = set()
        collect_wait_stats(warps, cycle, res, stats)
        issued_names: list[str] = []
        blocked_lg_this_cycle: set[int] = set()
        long_waiting = sum(
            1 for w in warps
            if not w.done and w.ready_cycle > cycle and w.wait_reason == "long_scoreboard"
        )

        for _slot in range(config.schedulers):
            ready_any = [
                w for w in warps
                if not w.done
                and w.wid not in issued_this_cycle
                and w.ready_cycle <= cycle
            ]
            ready = [w for w in ready_any if resource_available(w.next_inst(), res)]
            chosen = choose_warp(
                policy,
                ready,
                cycle,
                rr_ptr,
                config,
                lg_pressure=cycle <= lg_pressure_until,
                long_waiting=long_waiting,
            )
            if chosen is None:
                # This is where LG Throttle appears in the toy model: earlier
                # schedulers in this same cycle may have consumed the L1/TEX
                # issue slots, leaving otherwise-ready load warps unable to
                # dispatch.
                blocked_loads = [
                    w for w in ready_any
                    if w.next_inst().kind in LOAD_KINDS
                    and not resource_available(w.next_inst(), res)
                    and not inflight_full(w.next_inst(), res)
                ]
                blocked_lg_this_cycle.update(w.wid for w in blocked_loads)
                stats.idle_scheduler_slots += 1
                continue

            inst = chosen.next_inst()
            consume_resource(inst, res)
            lat, reason = latency(inst, config)
            remember_inflight(inst, inflight, cycle + lat)
            chosen.pc += 1
            chosen.issued += 1
            chosen.last_issue_cycle = cycle
            chosen.ready_cycle = cycle + lat
            chosen.wait_reason = reason
            issued_this_cycle.add(chosen.wid)
            rr_ptr = (chosen.wid + 1) % total_warps

            stats.issued += 1
            stats.issue_by_kind[inst.kind.value] = stats.issue_by_kind.get(inst.kind.value, 0) + 1
            issued_names.append(f"W{chosen.wid}:{inst.kind.value}")

        if not issued_this_cycle:
            stats.full_idle_cycles += 1

        stats.lg_throttle_warp_cycles += len(blocked_lg_this_cycle)
        if blocked_lg_this_cycle:
            lg_pressure_until = max(lg_pressure_until, cycle + config.adaptive_lg_cooldown)

        if trace and cycle < trace:
            line = ", ".join(issued_names) if issued_names else "idle"
            print(f"cycle {cycle:04d}: {line}")

    raise RuntimeError(f"simulation exceeded max_cycles={config.max_cycles}")


def print_table(rows: list[dict[str, float | int | str]]) -> None:
    headers = [
        "kernel", "policy", "resident_warps", "cycles", "ipc_per_sm", "scheduler_util",
        "avg_eligible_warps", "long_scoreboard_frac", "lg_throttle_frac",
        "mem_queue_frac", "dependency_frac",
    ]
    widths = {h: max(len(h), *(len(format_value(r[h])) for r in rows)) for h in headers}
    print(" ".join(h.ljust(widths[h]) for h in headers))
    print(" ".join("-" * widths[h] for h in headers))
    for row in rows:
        print(" ".join(format_value(row[h]).ljust(widths[h]) for h in headers))


def format_value(v: float | int | str) -> str:
    if isinstance(v, float):
        if 0 <= v <= 1:
            return f"{v:.3f}"
        return f"{v:.2f}"
    return str(v)


def write_csv(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", choices=["v2", "v3", "v4", "all"], default="all")
    ap.add_argument(
        "--policy",
        choices=[
            "round_robin",
            "oldest_ready",
            "memory_aware",
            "l1_throttle_aware",
            "adaptive_lg",
            "scoreboard_aware",
            "two_queue",
            "bottleneck_adaptive",
            "all",
        ],
        default="all",
    )
    ap.add_argument("--k", type=int, default=4096)
    ap.add_argument("--warps", type=int, default=48)
    ap.add_argument("--schedulers", type=int, default=4)
    ap.add_argument("--l1-issue", type=int, default=2)
    ap.add_argument("--global-latency", type=int, default=400)
    ap.add_argument("--l1-latency", type=int, default=30)
    ap.add_argument("--shared-latency", type=int, default=8)
    ap.add_argument("--global-inflight-limit", type=int, default=0)
    ap.add_argument("--l1-inflight-limit", type=int, default=0)
    ap.add_argument("--barrier-latency", type=int, default=80)
    ap.add_argument("--v4-warps", type=int, default=32)
    ap.add_argument("--v4-stage-rounds", type=int, default=16)
    ap.add_argument("--v3-l1-replay-rounds", type=int, default=0)
    ap.add_argument("--adaptive-lg-cooldown", type=int, default=64)
    ap.add_argument("--scoreboard-high-watermark", type=int, default=32)
    ap.add_argument("--low-eligible-warps", type=int, default=4)
    ap.add_argument("--no-v4-overheads", action="store_true")
    ap.add_argument("--trace", type=int, default=0)
    ap.add_argument("--csv", default="")
    args = ap.parse_args()

    config = SimConfig(
        warps=args.warps,
        schedulers=args.schedulers,
        l1_issue_per_cycle=args.l1_issue,
        global_latency=args.global_latency,
        l1_latency=args.l1_latency,
        shared_latency=args.shared_latency,
        global_inflight_limit=args.global_inflight_limit,
        l1_inflight_limit=args.l1_inflight_limit,
        barrier_latency=args.barrier_latency,
        model_v4_overheads=not args.no_v4_overheads,
        v4_warps=args.v4_warps,
        v4_stage_rounds=args.v4_stage_rounds,
        v3_l1_replay_rounds=args.v3_l1_replay_rounds,
        adaptive_lg_cooldown=args.adaptive_lg_cooldown,
        scoreboard_high_watermark=args.scoreboard_high_watermark,
        low_eligible_warps=args.low_eligible_warps,
    )
    kernels = ["v2", "v3", "v4"] if args.kernel == "all" else [args.kernel]
    policies = (
        [
            "round_robin",
            "oldest_ready",
            "memory_aware",
            "l1_throttle_aware",
            "adaptive_lg",
            "scoreboard_aware",
            "two_queue",
            "bottleneck_adaptive",
        ]
        if args.policy == "all"
        else [args.policy]
    )

    rows = []
    for kernel in kernels:
        for policy in policies:
            stats = simulate(kernel, policy, config, args.k, trace=args.trace)
            rows.append(stats.row(config))

    print_table(rows)
    if args.csv:
        write_csv(Path(args.csv), rows)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
