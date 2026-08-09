"""
ncu_profile_summary.py - extract calibration-relevant Nsight Compute metrics.

This reads saved .ncu-rep reports and writes a compact table that we can compare
against the warp-scheduler simulator. It does not launch or profile kernels.

Run:

    python ncu_profile_summary.py
"""
from __future__ import annotations

import argparse
import csv
import subprocess
from dataclasses import dataclass
from pathlib import Path


NCU = Path(r"C:\Program Files\NVIDIA Corporation\Nsight Compute 2025.2.1\ncu.bat")

METRICS = [
    "ID",
    "Kernel Name",
    "gpu__time_duration.avg",
    "launch__registers_per_thread",
    "launch__shared_mem_per_block_dynamic",
    "launch__occupancy_limit_warps",
    "launch__occupancy_limit_registers",
    "launch__occupancy_limit_shared_mem",
    "sm__warps_active.avg.per_cycle_active",
    # THE metric the simulator's avg_eligible_warps maps onto. "Active" means
    # resident; "eligible" means ready-to-issue this cycle, which is what a
    # scheduling policy actually operates on. Without this the headline
    # simulator quantity has no hardware counterpart.
    "smsp__warps_eligible.avg.per_cycle_active",
    "smsp__issue_active.avg.per_cycle_active",
    # Stall taxonomy. Calibrating on composition (not just runtime) is what
    # prevents a right-answer-for-wrong-reasons fit.
    "smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_wait_per_issue_active.ratio",
    # Sector counts: the direct hardware analogue of the simulator's computed
    # per-instruction sector model. If these do not match, the access-pattern
    # derivation is wrong and everything downstream is suspect.
    "l1tex__t_sectors.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    # The model PREDICTS a wavefront count from access patterns. This is the
    # measured one. Comparing them validates the derivation independently of
    # any timing or rate constant -- if they agree, an error in predicted
    # runtime is an error in the rate; if they disagree, the program model is
    # wrong (e.g. the compiler merged loads we modelled separately).
    "l1tex__data_pipe_lsu_wavefronts.sum",
    "l1tex__throughput.avg.pct_of_peak_sustained_active",
    "l1tex__data_pipe_lsu_wavefronts.avg.pct_of_peak_sustained_elapsed",
    "dram__bytes_read.sum",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
]


@dataclass(frozen=True)
class ReportSpec:
    path: Path
    versions: tuple[str, ...]


def parse_number(value: str) -> float | str:
    value = value.strip()
    if value == "":
        return ""
    try:
        return float(value.replace(",", ""))
    except ValueError:
        return value


def import_report(path: Path) -> list[dict[str, str]]:
    cmd = [str(NCU), "--import", str(path), "--page", "raw", "--csv"]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    lines = proc.stdout.splitlines()
    reader = csv.DictReader(lines)
    rows = list(reader)
    if rows:
        # Nsight emits a units row immediately after the header.
        rows = rows[1:]
    return rows


def summarize_report(spec: ReportSpec) -> list[dict[str, float | str]]:
    raw_rows = import_report(spec.path)
    out = []
    for idx, raw in enumerate(raw_rows):
        version = spec.versions[idx] if idx < len(spec.versions) else f"unknown_{idx}"
        row: dict[str, float | str] = {
            "report": spec.path.name,
            "version": version,
        }
        for metric in METRICS:
            row[metric] = parse_number(raw.get(metric, ""))
        out.append(row)
    return out


def write_csv(path: Path, rows: list[dict[str, float | str]]) -> None:
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, rows: list[dict[str, float | str]]) -> None:
    path.parent.mkdir(exist_ok=True)
    lines = [
        "# Nsight Compute Calibration Summary",
        "",
        "These metrics are extracted from saved `.ncu-rep` files. They are used as qualitative calibration targets for the simulator.",
        "",
        "| report | version | time_us | regs | dyn_smem_B | active_warps | elig_warps "
        "| lg_throttle | long_sb | barrier | not_sel | l1tex_pct | dram_pct | l1_sectors |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {report} | {version} | {time_us} | {regs} | {smem} | {active_warps} | {elig} "
            "| {lg} | {long} | {barrier} | {notsel} | {l1} | {dram} | {sectors} |".format(
                report=row["report"],
                version=row["version"],
                time_us=fmt(row["gpu__time_duration.avg"], 3),
                regs=fmt(row["launch__registers_per_thread"], 0),
                smem=fmt(row["launch__shared_mem_per_block_dynamic"], 0),
                active_warps=fmt(row["sm__warps_active.avg.per_cycle_active"], 2),
                elig=fmt(row["smsp__warps_eligible.avg.per_cycle_active"], 3),
                lg=fmt(row["smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio"], 2),
                long=fmt(row["smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio"], 2),
                barrier=fmt(row["smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio"], 2),
                notsel=fmt(row["smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio"], 2),
                l1=fmt(row["l1tex__throughput.avg.pct_of_peak_sustained_active"], 1),
                dram=fmt(row["dram__throughput.avg.pct_of_peak_sustained_elapsed"], 1),
                sectors=fmt(row["l1tex__t_sectors.sum"], 0),
            )
        )
    path.write_text("\n".join(lines) + "\n")


def fmt(value: float | str, digits: int) -> str:
    if value == "":
        return ""
    if isinstance(value, str):
        return value
    return f"{value:.{digits}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/ncu_profile_summary.csv")
    ap.add_argument("--md", default="results/ncu_profile_summary.md")
    ap.add_argument(
        "--report",
        action="append",
        default=[],
        metavar="PATH:v1,v2,...",
        help="extra .ncu-rep with its launch order, e.g. "
             "prof_all_4096x11008.ncu-rep:v1,v2,v3,v4,v5. Repeatable.",
    )
    args = ap.parse_args()

    specs = [
        ReportSpec(Path("profile_v2_v3.ncu-rep"), ("v2", "v3")),
        ReportSpec(Path("profile_full.ncu-rep"), ("v2", "v3", "v4")),
    ]
    for item in args.report:
        path_str, _, versions = item.rpartition(":")
        if not path_str:
            raise SystemExit(f"--report needs PATH:versions, got {item!r}")
        specs.append(ReportSpec(Path(path_str), tuple(versions.split(","))))
    rows: list[dict[str, float | str]] = []
    for spec in specs:
        if spec.path.exists():
            rows.extend(summarize_report(spec))

    if not rows:
        raise SystemExit("no .ncu-rep rows found")

    write_csv(Path(args.csv), rows)
    write_md(Path(args.md), rows)
    print(f"wrote {args.csv}")
    print(f"wrote {args.md}")


if __name__ == "__main__":
    main()
