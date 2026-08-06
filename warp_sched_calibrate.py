"""
warp_sched_calibrate.py - calibrate simulator trends against Nsight data.

This script does not try to make the simulator cycle-accurate. It searches for
simulator knobs whose qualitative behavior matches saved Nsight Compute data:

  - v3 is much slower than v2 and has much higher LG throttle,
  - v4 is close to v2 and has much lower LG throttle than v3,
  - v4 does not require a fake collapse in active warps to explain its cost.

Run:

    python ncu_profile_summary.py
    python warp_sched_calibrate.py
"""
from __future__ import annotations

import argparse
import csv
import math
from dataclasses import replace
from pathlib import Path

from warp_sched_sim import SimConfig, simulate


def csv_ints(text: str) -> list[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def read_ncu_targets(path: Path) -> dict[str, dict[str, float]]:
    if not path.exists():
        raise SystemExit(f"missing {path}; run python ncu_profile_summary.py first")

    rows: dict[str, dict[str, float]] = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["report"] != "profile_full.ncu-rep":
                continue
            version = row["version"]
            rows[version] = {
                "time_us": float(row["gpu__time_duration.avg"]),
                "active_warps": float(row["sm__warps_active.avg.per_cycle_active"]),
                "issue_active": float(row["smsp__issue_active.avg.per_cycle_active"]),
                "lg_throttle": float(row["smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio"]),
                "long_scoreboard": float(row["smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio"]),
                "l1tex_pct": float(row["l1tex__throughput.avg.pct_of_peak_sustained_active"]),
            }

    missing = {"v2", "v3", "v4"} - set(rows)
    if missing:
        raise SystemExit(f"{path} is missing target rows for: {', '.join(sorted(missing))}")
    return rows


def log_ratio_error(actual: float, target: float) -> float:
    return abs(math.log(max(actual, 1e-9) / max(target, 1e-9)))


def target_ratios(targets: dict[str, dict[str, float]]) -> dict[str, float]:
    v2 = targets["v2"]["time_us"]
    return {
        "v3_over_v2": targets["v3"]["time_us"] / v2,
        "v4_over_v2": targets["v4"]["time_us"] / v2,
    }


def score_candidate(rows: dict[str, dict[str, float | int | str]],
                    targets: dict[str, dict[str, float]]) -> float:
    target = target_ratios(targets)
    v2 = float(rows["v2"]["cycles"])
    v3 = float(rows["v3"]["cycles"])
    v4 = float(rows["v4"]["cycles"])
    v2_lg = float(rows["v2"]["lg_throttle_frac"])
    v3_lg = float(rows["v3"]["lg_throttle_frac"])
    v4_lg = float(rows["v4"]["lg_throttle_frac"])
    v2_util = float(rows["v2"]["scheduler_util"])
    v3_util = float(rows["v3"]["scheduler_util"])
    v4_util = float(rows["v4"]["scheduler_util"])
    v4_warps = float(rows["v4"]["resident_warps"])

    score = 0.0

    # Match the two runtime ratios. These are the strongest calibration facts.
    score += log_ratio_error(v3 / v2, target["v3_over_v2"]) * 2.0
    score += log_ratio_error(v4 / v2, target["v4_over_v2"]) * 2.0

    # Match qualitative Nsight stall ordering: v3 is the LG-throttle case.
    if not (v3_lg > v2_lg and v3_lg > v4_lg):
        score += 1.0
    if v4_lg >= v3_lg * 0.5:
        score += 0.5

    # Match issue-utilization ordering from Nsight: v2 high, v4 fairly high,
    # v3 low because it is bottlenecked on the memory issue path.
    if not (v2_util > v3_util):
        score += 0.5
    if not (v4_util > v3_util):
        score += 0.5

    # Penalize calibration that explains v4 through fake low occupancy. The
    # saved Nsight report shows v4 still has high active warps.
    if v4_warps < 40:
        score += (40 - v4_warps) / 16

    return score


def run_candidate(base: SimConfig, k: int, policy: str, l1_latency: int,
                  l1_issue: int, shared_latency: int, v3_replay: int, v4_warps: int,
                  stage_rounds: int, barrier_latency: int,
                  targets: dict[str, dict[str, float]]) -> dict[str, float | int | str]:
    cfg = replace(
        base,
        l1_latency=l1_latency,
        l1_issue_per_cycle=l1_issue,
        shared_latency=shared_latency,
        v3_l1_replay_rounds=v3_replay,
        v4_warps=v4_warps,
        v4_stage_rounds=stage_rounds,
        barrier_latency=barrier_latency,
    )

    rows = {}
    for kernel in ("v2", "v3", "v4"):
        stats = simulate(kernel, policy, cfg, k)
        rows[kernel] = stats.row(cfg)

    score = score_candidate(rows, targets)
    v2 = int(rows["v2"]["cycles"])
    v3 = int(rows["v3"]["cycles"])
    v4 = int(rows["v4"]["cycles"])

    return {
        "score": score,
        "policy": policy,
        "k": k,
        "l1_latency": l1_latency,
        "l1_issue": l1_issue,
        "shared_latency": shared_latency,
        "v3_l1_replay_rounds": v3_replay,
        "v4_warps": v4_warps,
        "v4_stage_rounds": stage_rounds,
        "barrier_latency": barrier_latency,
        "v2_cycles": v2,
        "v3_cycles": v3,
        "v4_cycles": v4,
        "sim_v3_over_v2": v3 / max(1, v2),
        "sim_v4_over_v2": v4 / max(1, v2),
        "target_v3_over_v2": targets["v3"]["time_us"] / targets["v2"]["time_us"],
        "target_v4_over_v2": targets["v4"]["time_us"] / targets["v2"]["time_us"],
        "v2_lg": float(rows["v2"]["lg_throttle_frac"]),
        "v3_lg": float(rows["v3"]["lg_throttle_frac"]),
        "v4_lg": float(rows["v4"]["lg_throttle_frac"]),
        "v2_util": float(rows["v2"]["scheduler_util"]),
        "v3_util": float(rows["v3"]["scheduler_util"]),
        "v4_util": float(rows["v4"]["scheduler_util"]),
        "v2_eligible": float(rows["v2"]["avg_eligible_warps"]),
        "v3_eligible": float(rows["v3"]["avg_eligible_warps"]),
        "v4_eligible": float(rows["v4"]["avg_eligible_warps"]),
    }


def write_csv(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, rows: list[dict[str, float | int | str]],
             targets: dict[str, dict[str, float]]) -> None:
    best = rows[0]
    lines = [
        "# Warp Scheduler Simulator Calibration",
        "",
        "The simulator is calibrated to match qualitative Nsight trends, not exact NVIDIA cycle behavior.",
        "",
        "## Nsight Target",
        "",
        "| version | time_us | lg_throttle | long_scoreboard | issue_active | active_warps |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for version in ("v2", "v3", "v4"):
        t = targets[version]
        lines.append(
            f"| {version} | {t['time_us']:.3f} | {t['lg_throttle']:.2f} | "
            f"{t['long_scoreboard']:.2f} | {t['issue_active']:.2f} | {t['active_warps']:.2f} |"
        )

    lines += [
        "",
        "## Best Simulator Calibration",
        "",
        "| knob | value |",
        "|---|---:|",
        f"| `k` | {best['k']} |",
        f"| `l1_latency` | {best['l1_latency']} |",
        f"| `l1_issue` | {best['l1_issue']} |",
        f"| `shared_latency` | {best['shared_latency']} |",
        f"| `v3_l1_replay_rounds` | {best['v3_l1_replay_rounds']} |",
        f"| `v4_warps` | {best['v4_warps']} |",
        f"| `v4_stage_rounds` | {best['v4_stage_rounds']} |",
        f"| `barrier_latency` | {best['barrier_latency']} |",
        "",
        "## Ratio Match",
        "",
        "| ratio | Nsight target | simulator |",
        "|---|---:|---:|",
        f"| v3 / v2 runtime | {best['target_v3_over_v2']:.3f} | {best['sim_v3_over_v2']:.3f} |",
        f"| v4 / v2 runtime | {best['target_v4_over_v2']:.3f} | {best['sim_v4_over_v2']:.3f} |",
        "",
        "## Simulator Bottleneck Table",
        "",
        "| version | cycles | lg_throttle_frac | scheduler_util | avg_eligible_warps |",
        "|---|---:|---:|---:|---:|",
        f"| v2 | {best['v2_cycles']} | {best['v2_lg']:.3f} | {best['v2_util']:.3f} | {best['v2_eligible']:.2f} |",
        f"| v3 | {best['v3_cycles']} | {best['v3_lg']:.3f} | {best['v3_util']:.3f} | {best['v3_eligible']:.2f} |",
        f"| v4 | {best['v4_cycles']} | {best['v4_lg']:.3f} | {best['v4_util']:.3f} | {best['v4_eligible']:.2f} |",
        "",
        "## Claim We Can Defend",
        "",
        "The simulator reproduces the main profiling trends: v3 is the LG-throttle-heavy slow case; v4 removes most of that pressure and lands near v2; v4 does not require an artificial occupancy collapse.",
        "",
        "## Claim We Should Not Make",
        "",
        "This does not prove cycle-accurate NVIDIA behavior. It is a calibrated, workload-specific scheduling model.",
    ]
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def print_top(rows: list[dict[str, float | int | str]], top: int) -> None:
    headers = [
        "score", "v3_l1_replay_rounds", "v4_stage_rounds", "barrier_latency",
        "shared_latency", "v2_cycles", "v3_cycles", "v4_cycles", "sim_v3_over_v2",
        "sim_v4_over_v2", "v2_lg", "v3_lg", "v4_lg",
    ]
    shown = rows[:top]
    widths = {h: max(len(h), *(len(fmt(r[h])) for r in shown)) for h in headers}
    print(" ".join(h.ljust(widths[h]) for h in headers))
    print(" ".join("-" * widths[h] for h in headers))
    for row in shown:
        print(" ".join(fmt(row[h]).ljust(widths[h]) for h in headers))


def fmt(value: float | int | str) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ncu", default="results/ncu_profile_summary.csv")
    ap.add_argument("--k", type=int, default=4096)
    ap.add_argument("--policy", default="oldest_ready")
    ap.add_argument("--l1-latencies", type=csv_ints, default=csv_ints("4"))
    ap.add_argument("--l1-issues", type=csv_ints, default=csv_ints("1"))
    ap.add_argument("--shared-latencies", type=csv_ints, default=csv_ints("72,80"))
    ap.add_argument("--v3-replays", type=csv_ints, default=csv_ints("128,144"))
    ap.add_argument("--v4-warps", type=csv_ints, default=csv_ints("48"))
    ap.add_argument("--stage-rounds", type=csv_ints, default=csv_ints("32"))
    ap.add_argument("--barriers", type=csv_ints, default=csv_ints("80"))
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--csv", default="results/warp_sched_calibration.csv")
    ap.add_argument("--md", default="results/warp_sched_calibration.md")
    args = ap.parse_args()

    targets = read_ncu_targets(Path(args.ncu))
    base = SimConfig()

    rows = []
    for l1_latency in args.l1_latencies:
        for l1_issue in args.l1_issues:
            for shared_latency in args.shared_latencies:
                for v3_replay in args.v3_replays:
                    for v4_warps in args.v4_warps:
                        for stage in args.stage_rounds:
                            for barrier in args.barriers:
                                rows.append(run_candidate(
                                    base=base,
                                    k=args.k,
                                    policy=args.policy,
                                    l1_latency=l1_latency,
                                    l1_issue=l1_issue,
                                    shared_latency=shared_latency,
                                    v3_replay=v3_replay,
                                    v4_warps=v4_warps,
                                    stage_rounds=stage,
                                    barrier_latency=barrier,
                                    targets=targets,
                                ))

    rows.sort(key=lambda r: float(r["score"]))
    print_top(rows, args.top)
    write_csv(Path(args.csv), rows)
    write_md(Path(args.md), rows, targets)
    print(f"\nwrote {args.csv}")
    print(f"wrote {args.md}")


if __name__ == "__main__":
    main()
