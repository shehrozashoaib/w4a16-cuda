"""
warp_sched_experiments.py - run repeatable scheduler strategy experiments.

This script is the project-facing wrapper around warp_sched_sim.py. The
simulator models one SM. This runner asks the research question:

    which scheduling policy helps which GEMV kernel shape, under which
    bottleneck assumption?

Run:

    python warp_sched_experiments.py
    python warp_sched_experiments.py --scenario all
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from warp_sched_sim import SimConfig, simulate


POLICIES = [
    "round_robin",
    "oldest_ready",
    "memory_aware",
    "l1_throttle_aware",
    "adaptive_lg",
    "scoreboard_aware",
    "two_queue",
    "bottleneck_adaptive",
]

KERNELS = ["v2", "v3", "v4"]


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    config: SimConfig
    k: int = 11008


def scenarios() -> dict[str, Scenario]:
    calibrated = SimConfig(
        warps=48,
        l1_latency=4,
        l1_issue_per_cycle=1,
        shared_latency=72,
        v3_l1_replay_rounds=144,
        v4_warps=48,
        v4_stage_rounds=32,
        barrier_latency=80,
    )
    return {
        "calibrated": Scenario(
            name="calibrated",
            description="Nsight-calibrated setup: v3 is high-LG/slow, v4 is near v2 with lower LG pressure.",
            config=calibrated,
            k=4096,
        ),
        "relaxed_l1": Scenario(
            name="relaxed_l1",
            description="Same workload with a wider L1 issue pipe; scheduler choices should matter less.",
            config=replace(calibrated, l1_issue_per_cycle=2),
            k=4096,
        ),
        "tight_mem_queue": Scenario(
            name="tight_mem_queue",
            description="Adds outstanding-load limits to expose memory-queue pressure beyond per-cycle L1 issue.",
            config=replace(calibrated, global_inflight_limit=24, l1_inflight_limit=48),
            k=4096,
        ),
        "v4_low_shared_cost": Scenario(
            name="v4_low_shared_cost",
            description="Ablates calibrated shared-memory cost; v4 should look unrealistically strong.",
            config=replace(calibrated, shared_latency=8),
            k=4096,
        ),
    }


def run_scenario(scenario: Scenario) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for kernel in KERNELS:
        for policy in POLICIES:
            stats = simulate(kernel, policy, scenario.config, scenario.k)
            row = stats.row(scenario.config)
            row["scenario"] = scenario.name
            row["description"] = scenario.description
            row["k"] = scenario.k
            row["l1_issue"] = scenario.config.l1_issue_per_cycle
            row["l1_latency"] = scenario.config.l1_latency
            row["global_inflight_limit"] = scenario.config.global_inflight_limit
            row["l1_inflight_limit"] = scenario.config.l1_inflight_limit
            row["v4_warps"] = scenario.config.v4_warps
            row["v4_stage_rounds"] = scenario.config.v4_stage_rounds
            row["barrier_latency"] = scenario.config.barrier_latency
            row["shared_latency"] = scenario.config.shared_latency
            row["v3_l1_replay_rounds"] = scenario.config.v3_l1_replay_rounds
            rows.append(row)
    add_speedups(rows)
    return rows


def add_speedups(rows: list[dict[str, float | int | str]]) -> None:
    baseline: dict[tuple[str, str], int] = {}
    for row in rows:
        if row["policy"] == "oldest_ready":
            baseline[(str(row["scenario"]), str(row["kernel"]))] = int(row["cycles"])

    for row in rows:
        key = (str(row["scenario"]), str(row["kernel"]))
        base = baseline.get(key, int(row["cycles"]))
        row["speedup_vs_oldest"] = base / max(1, int(row["cycles"]))


def write_csv(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    path.parent.mkdir(exist_ok=True)
    try:
        f = path.open("w", newline="")
    except PermissionError:
        fallback = path.with_name(f"{path.stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}{path.suffix}")
        print(f"\n{path} is locked; writing {fallback} instead")
        f = fallback.open("w", newline="")

    with f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    path.parent.mkdir(exist_ok=True)
    lines = [
        "# Warp Scheduler Experiment Summary",
        "",
        "Lower cycles are better. `speedup_vs_oldest` compares each policy against `oldest_ready` for the same scenario and kernel.",
        "",
        "| scenario | kernel | best_policy | cycles | speedup_vs_oldest | lg_throttle | long_scoreboard | dependency | avg_eligible |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for scenario in sorted({str(r["scenario"]) for r in rows}):
        for kernel in KERNELS:
            subset = [
                r for r in rows
                if str(r["scenario"]) == scenario and str(r["kernel"]) == kernel
            ]
            if not subset:
                continue
            best = min(subset, key=lambda r: int(r["cycles"]))
            lines.append(
                "| {scenario} | {kernel} | {policy} | {cycles} | {speedup:.3f} | {lg:.3f} | {long:.3f} | {dep:.3f} | {eligible:.2f} |".format(
                    scenario=scenario,
                    kernel=kernel,
                    policy=best["policy"],
                    cycles=best["cycles"],
                    speedup=float(best["speedup_vs_oldest"]),
                    lg=float(best["lg_throttle_frac"]),
                    long=float(best["long_scoreboard_frac"]),
                    dep=float(best["dependency_frac"]),
                    eligible=float(best["avg_eligible_warps"]),
                )
            )

    lines += [
        "",
        "## Bottleneck-Adaptive Policy",
        "",
        "Pseudocode:",
        "",
        "```text",
        "if eligible_warps <= low_eligible_threshold:",
        "    choose oldest_ready",
        "elif recent_lg_throttle:",
        "    prefer compute/shared work, avoid LOAD_X",
        "elif many_warps_waiting_on_long_scoreboard:",
        "    prefer compute/shared work, avoid new global weight loads",
        "else:",
        "    choose oldest_ready",
        "```",
        "",
        "## Interpretation Checklist",
        "",
        "- If `lg_throttle` is high, the policy is fighting L1/TEX issue pressure.",
        "- If `mem_queue` is high, the model has too many outstanding loads in flight.",
        "- If `avg_eligible` is low, the scheduler has little freedom; policy changes should have small impact.",
        "- If v4 improves strongly when shared-memory cost is removed, the calibrated v4 cost is mostly dependency/shared-memory overhead.",
    ]
    text = "\n".join(lines) + "\n"
    try:
        path.write_text(text)
    except PermissionError:
        fallback = path.with_name(f"{path.stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}{path.suffix}")
        print(f"{path} is locked; writing {fallback} instead")
        fallback.write_text(text)


def print_summary(rows: list[dict[str, float | int | str]]) -> None:
    print("scenario kernel best_policy       cycles speedup_vs_oldest lg_throttle mem_queue avg_eligible")
    print("-------- ------ ----------------- ------ ----------------- ----------- --------- ------------")
    for scenario in sorted({str(r["scenario"]) for r in rows}):
        for kernel in KERNELS:
            subset = [
                r for r in rows
                if str(r["scenario"]) == scenario and str(r["kernel"]) == kernel
            ]
            best = min(subset, key=lambda r: int(r["cycles"]))
            print(
                f"{scenario:<8} {kernel:<6} {str(best['policy']):<17} "
                f"{int(best['cycles']):<6} {float(best['speedup_vs_oldest']):<17.3f} "
                f"{float(best['lg_throttle_frac']):<11.3f} "
                f"{float(best['mem_queue_frac']):<9.3f} "
                f"{float(best['avg_eligible_warps']):.2f}"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="calibrated", help="scenario name or all")
    ap.add_argument("--csv", default="results/warp_sched_experiments.csv")
    ap.add_argument("--md", default="results/warp_sched_experiments.md")
    args = ap.parse_args()

    available = scenarios()
    if args.scenario == "all":
        selected = list(available.values())
    else:
        if args.scenario not in available:
            choices = ", ".join(sorted(available))
            raise SystemExit(f"unknown scenario {args.scenario!r}; choices: {choices}, all")
        selected = [available[args.scenario]]

    rows: list[dict[str, float | int | str]] = []
    for scenario in selected:
        rows.extend(run_scenario(scenario))

    print_summary(rows)
    write_csv(Path(args.csv), rows)
    write_markdown(Path(args.md), rows)
    print(f"\nwrote {args.csv}")
    print(f"wrote {args.md}")


if __name__ == "__main__":
    main()
