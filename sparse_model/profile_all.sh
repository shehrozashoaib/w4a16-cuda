#!/usr/bin/env bash
# Nsight Compute profiles for the "where does the bottleneck move" study: dense -> 2:4 -> unstructured.
#
#   sudo bash profile_all.sh          (this machine has RmProfilingAdminOnly=1, so GPU counters need root)
#
# Writes results/ncu/*.ncu-rep plus a raw-metrics CSV and a human-readable details dump for each, then
# hands the files back to the invoking user. summarize.py turns the CSVs into the bottleneck table.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
NCU=/home/shehroz/anaconda3/bin/ncu
PY=/home/shehroz/anaconda3/envs/py312/bin/python
BENCH=/home/shehroz/sparse_llm/flash_llm/flash_bench
OUT=$HERE/results/ncu
mkdir -p "$OUT"
# --set full: every section (SOL, memory, warp stalls, scheduler, occupancy, instruction mix).
# --cache-control all: flush L2 before every replay pass, so weights come from DRAM as in real decode.
# --clock-control base: lock clocks for reproducible percent-of-peak numbers (same setting as the
#                       w4a16 profiles; absolute durations are therefore a bit longer than flash_bench's).
COMMON=(--set full --cache-control all --clock-control base --import-source no -f)

# 1) Our kernels and cuBLAS, one random 4096 x 11008 layer (LLaMA-7B MLP shape), at 50 / 70 / 90 % zeros.
#    flash_bench's correctness pass launches, in this order, (cuBLAS, ours) for each of the 4 variants
#    {dense, Tiled-CSL, Tiled-CSL+reorder, bitmap} x N in {1, 8, 16, 32}. 48 launches covers those 32 even
#    if a cuBLAS call is more than one kernel; summarize.py identifies kernels by name, not position.
for s in 0.50 0.70 0.90; do
  tag="synth_s${s#0.}"
  echo "== $tag"
  "$NCU" "${COMMON[@]}" --launch-count 48 -o "$OUT/$tag" "$BENCH" --synthetic 4096 11008 "$s" > "$OUT/$tag.stdout" 2>&1
done

# 2) 2:4 structured via torch (cuSPARSELt default alg, cuSPARSELt best alg, CUTLASS) and torch's dense
#    cuBLAS, at N = 8, 16, 32. Each launch sits in an NVTX range p_<backend>_N<N>; only those are profiled.
echo "== torch_24"
INC=()
for N in 8 16 32; do
  for b in cublas cublas_linear cusparselt cusparselt_best cutlass; do
    INC+=(--nvtx-include "p_${b}_N${N}/")
  done
done
"$NCU" "${COMMON[@]}" --nvtx "${INC[@]}" --target-processes all -o "$OUT/torch_24" \
  "$PY" "$HERE/profile_24.py" --N 8,16,32 --profile > "$OUT/torch_24.stdout" 2>&1

# 3) Export: one CSV row per profiled kernel with every metric (raw page), plus the sectioned text report.
for rep in "$OUT"/*.ncu-rep; do
  "$NCU" --import "$rep" --csv --page raw > "${rep%.ncu-rep}.raw.csv"
  "$NCU" --import "$rep" --page details > "${rep%.ncu-rep}.details.txt"
done
chown -R "${SUDO_USER:-$USER}": "$HERE/results"
echo "done: $(ls "$OUT"/*.ncu-rep | wc -l) reports in $OUT"
