"""Turn the ncu raw-metric CSVs from profile_all.sh into one bottleneck table.

    python summarize.py                 # prints the table, writes results/bottleneck_table.md and .csv

Each profiled kernel gets: time, DRAM GB/s and % of peak, L2 %, L1TEX %, issue-slot %, tensor-pipe %,
fraction of SMs active, achieved warps/SM, eligible warps per scheduler, shared-memory bank conflicts,
the top stall reasons, and a one-word verdict on what limits it. The verdict rule is in classify().

ncu's raw CSV scales units (Mbyte, Gbyte/second, usecond, ...); the units row is read and byte-prefixed
values are converted back to plain bytes. Time stays in microseconds.
"""
import csv
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
Ns_BENCH = [1, 8, 16, 32]
VARIANTS = ["dense", "Tiled-CSL", "Tiled-CSL+reorder", "bitmap"]
OURS = {"dense_gemm": "dense", "tiledcsl_spmm": "Tiled-CSL", "bitmap_spmm": "bitmap"}
TORCH_SEQ = ["cublas", "cublas_linear", "cusparselt", "cusparselt_best", "cutlass"]
TORCH_NS = [8, 16, 32]

M = {  # column name -> ncu metric (raw page)
    "us": "gpu__time_duration.sum",
    "dram_rd_B": "dram__bytes_read.sum",
    "dram_wr_B": "dram__bytes_write.sum",
    "dram_Bps": "dram__bytes.sum.per_second",
    "dram_peak_Bpc": "dram__bytes.sum.peak_sustained",     # bytes per DRAM cycle, all controllers
    "dram_Hz": "dram__cycles_elapsed.avg.per_second",       # DRAM clock
    "l2%": "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "l1tex%": "l1tex__throughput.avg.pct_of_peak_sustained_active",
    "sm%": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "issue%": "smsp__issue_active.avg.pct_of_peak_sustained_active",
    "tensor%": "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
    "warps/SM": "sm__warps_active.avg.per_cycle_active",
    "eligible": "smsp__warps_eligible.avg.per_cycle_active",
    "occ_th%": "sm__maximum_warps_per_active_cycle_pct",
    "sm_cyc_act": "sm__cycles_active.avg",
    "sm_cyc_el": "sm__cycles_elapsed.avg",
    "regs": "launch__registers_per_thread",
    "smem_B": "launch__shared_mem_per_block_static",
    "grid": "launch__grid_size",
    "waves": "launch__waves_per_multiprocessor",
    "inst": "smsp__inst_executed.sum",
    "shared_wf": "l1tex__data_pipe_lsu_wavefronts_mem_shared.sum",
    "bank_conf_ld": "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "bank_conf_st": "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
    "gld_sectors": "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "gld_requests": "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
}
STALL_PREFIX = "smsp__average_warps_issue_stalled_"
STALL_SUFFIX = "_per_issue_active.ratio"
SCALE = {"Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "Tbyte": 1e12, "Kbyte/block": 1e3, "Mbyte/block": 1e6,
         "Kbyte/second": 1e3, "Mbyte/second": 1e6, "Gbyte/second": 1e9, "Tbyte/second": 1e12,
         "cycle/nsecond": 1e9, "cycle/usecond": 1e6, "sector/nsecond": 1e9}
UNITS: dict = {}


def to_float(s):
    try:
        return float(str(s).replace(",", ""))
    except ValueError:
        return None


def read_raw(path):
    """ncu --csv --page raw: header row of metric names, a units row, then one row per kernel."""
    global UNITS
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r and not r[0].startswith("==")]
    if len(rows) < 3:
        return []
    hdr, units = rows[0], rows[1]
    UNITS = dict(zip(hdr, units))
    return [dict(zip(hdr, r)) for r in rows[2:] if to_float(r[0]) is not None]


def get(k, col):
    name = M[col]
    v = to_float(k.get(name, ""))
    if v is None:
        return None
    return v * SCALE.get(UNITS.get(name, ""), 1.0)


def stalls(k, top=3):
    out = []
    for name, v in k.items():
        if name.startswith(STALL_PREFIX) and name.endswith(STALL_SUFFIX):
            f = to_float(v)
            if f is not None:
                out.append((name[len(STALL_PREFIX):-len(STALL_SUFFIX)], f))
    out.sort(key=lambda t: -t[1])
    return out[:top]


def classify(r):
    """What limits the kernel? Thresholds are on %-of-peak metrics; the stall mix and occupancy break ties."""
    dram, l1, issue = r.get("dram%") or 0, r.get("l1tex%") or 0, r.get("issue%") or 0
    top = [s for s, _ in r["stalls"]]
    if dram >= 75:
        return "DRAM"
    if l1 >= 60 or issue >= 60:
        return "L1/issue pipe"
    if top and top[0] in ("mio_throttle", "short_scoreboard", "lg_throttle"):
        return "L1/MIO queue"
    if (r.get("sm_act%") or 100) < 50:
        return "idle SMs"
    if (r.get("warps/SM") or 48) <= 8 or (r.get("eligible") or 1) < 0.3:
        return "latency (low occupancy)"
    if top and top[0] == "barrier":
        return "sync"
    return "latency"


def short_name(name):
    return re.sub(r"\(.*", "", name).replace("void ", "")[:60]


def label_bench(kernels, sparsity):
    """flash_bench correctness pass: for each of 4 variants, for N in {1,8,16,32}: cuBLAS kernel(s), ours."""
    labelled, pending_cublas, i = [], [], 0
    for k in kernels:
        base = re.sub(r"<.*", "", short_name(k["Kernel Name"]))
        if base in OURS:
            if i >= 16:
                break
            v, N = VARIANTS[i // 4], Ns_BENCH[i % 4]
            for c in pending_cublas:
                labelled.append(("cuBLAS", N, sparsity, c))
            pending_cublas = []
            labelled.append((v, N, sparsity, k))
            i += 1
        else:
            pending_cublas.append(k)
    return labelled


def label_torch(kernels):
    """profile_24.py --profile: for N in {8,16,32}, one launch per backend in TORCH_SEQ. A backend may launch
    more than one kernel (split-K reduce); a kernel of the same family as the previous backend stays with it."""
    fam = {"cublas": "cublas", "cublas_linear": "cublas", "cusparselt": "sparse", "cusparselt_best": "sparse",
           "cutlass": "cutlass"}

    def family(name):
        n = name.lower()
        if "cutlass" in n and "sparse" in n:
            return "cutlass"
        if "sparse" in n or "cusparse" in n or "spmm" in n:
            return "sparse"
        return "cublas"

    seq = [(b, N) for N in TORCH_NS for b in TORCH_SEQ]
    labelled, j = [], 0
    for k in kernels:
        f = family(k["Kernel Name"])
        if j > 0 and j < len(seq) and f == fam[seq[j - 1][0]] and f != fam[seq[j][0]]:
            labelled.append((*seq[j - 1], k))
            continue
        if j >= len(seq):
            break
        labelled.append((*seq[j], k))
        j += 1
    return labelled


def row_of(label, N, sparsity, k):
    r = {"kernel": label, "N": N, "sparsity": sparsity, "name": short_name(k["Kernel Name"])}
    for col in M:
        r[col] = get(k, col)
    if r["sm_cyc_act"] and r["sm_cyc_el"]:
        r["sm_act%"] = 100 * r["sm_cyc_act"] / r["sm_cyc_el"]
    if r["dram_Bps"] is not None:
        r["GB/s"] = r["dram_Bps"] / 1e9
        if r["dram_peak_Bpc"] and r["dram_Hz"]:
            r["dram%"] = 100 * r["dram_Bps"] / (r["dram_peak_Bpc"] * r["dram_Hz"])
    r["stalls"] = stalls(k)
    r["verdict"] = classify(r)
    return r


def main():
    rows = []
    for path in sorted(glob.glob(os.path.join(OUT, "ncu", "synth_s*.raw.csv"))):
        s = int(re.search(r"synth_s(\d+)", path).group(1))
        for lab in label_bench(read_raw(path), s):
            rows.append(row_of(*lab))
    tp = os.path.join(OUT, "ncu", "torch_24.raw.csv")
    if os.path.exists(tp):
        for b, N, k in label_torch(read_raw(tp)):
            rows.append(row_of(b, N, "2:4" if ("sparse" in b or "cutlass" in b) else 0, k))
    if not rows:
        sys.exit("no results/ncu/*.raw.csv yet: run `sudo bash profile_all.sh` first")

    def f(v, fmt):
        return "-" if v is None else format(v, fmt)

    hdr = ["kernel", "N", "sp", "us", "GB/s", "dram%", "l2%", "l1tex%", "issue%", "tensor%", "SMact%",
           "warps/SM", "elig", "bankconf ld/st", "top stalls", "verdict"]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for r in rows:
        st = ", ".join(f"{n} {v:.1f}" for n, v in r["stalls"])
        bc = f"{f(r['bank_conf_ld'], '.1e')}/{f(r['bank_conf_st'], '.1e')}"
        lines.append("| " + " | ".join([r["kernel"], str(r["N"]), str(r["sparsity"]), f(r["us"], ".1f"),
                                        f(r.get("GB/s"), ".0f"), f(r.get("dram%"), ".0f"), f(r["l2%"], ".0f"),
                                        f(r["l1tex%"], ".0f"), f(r["issue%"], ".0f"), f(r["tensor%"], ".0f"),
                                        f(r.get("sm_act%"), ".0f"), f(r["warps/SM"], ".1f"),
                                        f(r["eligible"], ".2f"), bc, st, r["verdict"]]) + " |")
    md = "\n".join(lines)
    print(md)
    with open(os.path.join(OUT, "bottleneck_table.md"), "w") as fh:
        fh.write(md + "\n")
    cols = ["kernel", "N", "sparsity", "name", *M, "GB/s", "dram%", "sm_act%", "verdict"]
    with open(os.path.join(OUT, "bottleneck_table.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols + ["stall1", "stall2", "stall3"])
        for r in rows:
            w.writerow([r.get(c) for c in cols] + [f"{n}={v:.2f}" for n, v in r["stalls"]] +
                       [""] * (3 - len(r["stalls"])))
    print(f"\nwrote {OUT}/bottleneck_table.md and .csv ({len(rows)} kernels)")


if __name__ == "__main__":
    main()
