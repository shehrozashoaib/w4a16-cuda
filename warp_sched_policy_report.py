"""
warp_sched_policy_report.py - compact report for scheduler policy contribution.

This is the final experiment table we want for the simulator portion:

    baseline policies vs our bottleneck_adaptive policy

Run:

    python warp_sched_policy_report.py
"""
from __future__ import annotations

import csv
from pathlib import Path

from warp_sched_experiments import scenarios
from warp_sched_sim import simulate


POLICIES = [
    "oldest_ready",
    "l1_throttle_aware",
    "scoreboard_aware",
    "bottleneck_adaptive",
]
KERNELS = ["v2", "v3", "v4"]


def run() -> list[dict[str, float | int | str]]:
    scenario = scenarios()["calibrated"]
    rows: list[dict[str, float | int | str]] = []
    baselines: dict[str, int] = {}

    for kernel in KERNELS:
        for policy in POLICIES:
            stats = simulate(kernel, policy, scenario.config, scenario.k)
            row = stats.row(scenario.config)
            row["scenario"] = scenario.name
            row["k"] = scenario.k
            rows.append(row)
            if policy == "oldest_ready":
                baselines[kernel] = int(row["cycles"])

    for row in rows:
        baseline = baselines[str(row["kernel"])]
        row["speedup_vs_oldest"] = baseline / max(1, int(row["cycles"]))

    return rows


def write_csv(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    path.parent.mkdir(exist_ok=True)
    lines = [
        "# Scheduler Policy Contribution Report",
        "",
        "Scenario: `calibrated`, using the Nsight-backed simulator configuration.",
        "",
        "| kernel | policy | cycles | speedup_vs_oldest | lg_throttle | long_scoreboard | dependency | avg_eligible |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for kernel in KERNELS:
        for policy in POLICIES:
            row = next(r for r in rows if r["kernel"] == kernel and r["policy"] == policy)
            lines.append(
                f"| {kernel} | {policy} | {int(row['cycles'])} | "
                f"{float(row['speedup_vs_oldest']):.3f} | "
                f"{float(row['lg_throttle_frac']):.3f} | "
                f"{float(row['long_scoreboard_frac']):.3f} | "
                f"{float(row['dependency_frac']):.3f} | "
                f"{float(row['avg_eligible_warps']):.2f} |"
            )

    lines += [
        "",
        "## Bottleneck-Adaptive Pseudocode",
        "",
        "```text",
        "if eligible_warps <= low_eligible_threshold:",
        "    choose oldest_ready",
        "else:",
        "    penalty = 0",
        "    if recent_lg_throttle and next_inst is LOAD_X:",
        "        penalty += high",
        "    if many_warps_waiting_on_long_scoreboard and next_inst is LOAD_WEIGHT:",
        "        penalty += high",
        "    choose ready warp with lowest penalty, then oldest_ready tie-break",
        "```",
        "",
        "## Interpretation",
        "",
        "- On `v2`, the adaptive policy reduces LG throttle and improves over oldest-ready.",
        "- On `v3`, the adaptive policy mostly ties the best L1-aware strategy because v3 is dominated by LG pressure.",
        "- On `v4`, scheduling has little room to help because the calibrated bottleneck is dependency/shared-memory cost, not L1 issue choice.",
    ]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    rows = run()
    write_csv(Path("results/warp_sched_policy_report.csv"), rows)
    write_md(Path("results/warp_sched_policy_report.md"), rows)
    print("wrote results/warp_sched_policy_report.csv")
    print("wrote results/warp_sched_policy_report.md")


if __name__ == "__main__":
    main()
