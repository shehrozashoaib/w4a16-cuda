#!/bin/bash
# Warp-scheduler sweep in Accel-Sim.
#
# THE EXPERIMENT: hold the workload fixed (one trace of the v2 kernel) and vary
# ONLY the simulated warp scheduler. Our own mechanistic model concluded policy
# has no effect on this workload, because some throughput resource is always
# saturated. This tests that claim on an independent, far more detailed model
# that we did not write.
#
# Both outcomes are results:
#   cycles flat      -> independent confirmation of our null result
#   cycles differ    -> our model missed a mechanism
export CUDA_INSTALL_PATH=/usr/local/cuda-12.4
export PATH=/usr/local/cuda-12.4/bin:$PATH

ACCEL=~/accel-sim-framework
T=$HOME/w4a16_trace/traces86/traces
OUT=$HOME/w4a16_trace/sweep
mkdir -p "$OUT"

cd "$ACCEL" && source ./gpu-simulator/setup_environment.sh >/dev/null 2>&1
CFG="$ACCEL/gpu-simulator/gpgpu-sim/configs/tested-cfgs/SM86_RTX3070"
TCFG="$ACCEL/gpu-simulator/configs/tested-cfgs/SM86_RTX3070/trace.config"

cd "$T" || exit 1

# Find the traceg holding the v2 kernel.
echo "=== kernels available in the trace ==="
V2=""
for f in *.traceg*; do
    if [[ "$f" == *.xz ]]; then NAME=$(xzcat "$f" 2>/dev/null | grep -m1 'kernel name')
    else NAME=$(grep -m1 'kernel name' "$f" 2>/dev/null); fi
    echo "  $f -> $NAME"
    [[ "$NAME" == *"v2_warp"* && -z "$V2" ]] && V2="$f"
done
[ -z "$V2" ] && { echo "could not find v2 kernel"; exit 1; }
echo
echo "using: $V2"

# Single-kernel list so each simulator run is short.
# MUST live alongside the traceg files: the simulator resolves entries relative
# to the kernel-list's own directory. Putting it elsewhere yields
# "unsupported binary version: 0" -- it is reading a file that isn't there.
KLIST="$T/kernelslist_v2.g"
echo "$V2" > "$KLIST"

echo
echo "=== sweeping schedulers (workload identical, hardware varied) ==="
printf '%-20s %14s %14s %10s %12s\n' scheduler gpu_sim_cycle gpu_sim_insn gpu_ipc occupancy
printf '%s\n' "---------------------------------------------------------------------------"

for SCHED in lrr gto rrr badapt; do
    LOG="$OUT/sim_$SCHED.log"
    timeout 1800 "$ACCEL/gpu-simulator/bin/release/accel-sim.out" \
        -trace "$KLIST" \
        -config "$CFG/gpgpusim.config" \
        -config "$TCFG" \
        -gpgpu_scheduler "$SCHED" > "$LOG" 2>&1
    RC=$?
    CYC=$(grep -m1 '^gpu_sim_cycle' "$LOG" | awk '{print $3}')
    INS=$(grep -m1 '^gpu_sim_insn'  "$LOG" | awk '{print $3}')
    IPC=$(grep -m1 '^gpu_ipc'       "$LOG" | awk '{print $3}')
    OCC=$(grep -m1 '^gpu_occupancy' "$LOG" | awk '{print $3}')
    if [ -z "$CYC" ]; then
        printf '%-20s %14s (rc=%d)\n' "$SCHED" "FAILED" "$RC"
        grep -m2 -iE 'error|invalid|unsupported' "$LOG" | sed 's/^/      /'
    else
        printf '%-20s %14s %14s %10s %12s\n' "$SCHED" "$CYC" "$INS" "$IPC" "$OCC"
    fi
done

echo
echo "logs in $OUT"
