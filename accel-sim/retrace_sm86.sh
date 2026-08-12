#!/bin/bash
# Recompile for sm_86 and re-trace.
#
# WHY: Accel-Sim rejects "binary version = 89" -- it cannot decode Ada SASS.
# Targeting sm_86 produces Ampere SASS, which it can decode AND which matches
# the SM86_RTX3070 config we are simulating against. So this makes the
# experiment more internally consistent, not less: Ampere instructions on an
# Ampere machine model.
#
# The cost, stated plainly: the traces are no longer from Ada. We are studying
# our kernels on a modelled Ampere GPU, not our own hardware.
export CUDA_INSTALL_PATH=/usr/local/cuda-12.4
export PATH=/usr/local/cuda-12.4/bin:$PATH

ACCEL=~/accel-sim-framework
cd ~/w4a16_trace || exit 1

echo "=== recompiling for sm_86 ==="
# code=sm_86 only, no PTX: if the driver had PTX available it could JIT to
# sm_89 at load time, and we would be back to binary version 89.
nvcc -O3 -gencode arch=compute_86,code=sm_86 \
     -o bench_sm86 bench_w4a16.cu w4a16_kernels.cu -lcublas 2>&1 | tail -8
echo "nvcc exit: ${PIPESTATUS[0]}"
[ -x ./bench_sm86 ] || { echo "NO BINARY"; exit 1; }

rm -rf traces86 && mkdir -p traces86
cd traces86 || exit 1

echo
echo "=== tracing (K=512 N=512, 1 iteration) ==="
LD_PRELOAD="$ACCEL/util/tracer_nvbit/tracer_tool/tracer_tool.so" \
    ../bench_sm86 --K=512 --N=512 --iters=1 --warmup=0 2>&1 | grep -E "implementation|v1 |v2 |cuBLAS|error|ERROR" | head -8
echo "trace exit: ${PIPESTATUS[0]}"

echo
echo "=== binary version actually recorded ==="
KL=$(ls kernelslist_ctx_* 2>/dev/null | head -1)
PP="$ACCEL/util/tracer_nvbit/tracer_tool/traces-processing/post-traces-processing"
"$PP" "$PWD/$KL" >/dev/null 2>&1
xzcat "$(ls *.traceg.xz 2>/dev/null | sed -n 2p)" 2>/dev/null | grep -m1 "binary version"

echo
echo "=== simulating ==="
cd ~/accel-sim-framework && source ./gpu-simulator/setup_environment.sh >/dev/null 2>&1
cd ~/w4a16_trace/traces86 || exit 1
KLG=$(ls *.g 2>/dev/null | head -1)
CFG="$ACCEL/gpu-simulator/gpgpu-sim/configs/tested-cfgs/SM86_RTX3070"
timeout 1500 "$ACCEL/gpu-simulator/bin/release/accel-sim.out" \
    -trace "$PWD/$KLG" \
    -config "$CFG/gpgpusim.config" \
    -config "$ACCEL/gpu-simulator/configs/tested-cfgs/SM86_RTX3070/trace.config" \
    2>&1 | grep -E "kernel name|binary version|unsupported|gpu_sim_cycle|gpu_sim_insn|gpu_tot_sim|gpgpu_simulation_rate|L2_total.*access|dram.*bwutil|Total_core_cache|gpu_occupancy" | head -40
echo "sim exit: ${PIPESTATUS[0]}"
