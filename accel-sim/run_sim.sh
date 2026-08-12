#!/bin/bash
# Post-process NVBit traces and run them through Accel-Sim.
#
# Two things that bit us:
#  1. post-traces-processing derives the trace directory from the path you give
#     it, so the argument needs a directory component. Passing a bare filename
#     makes it look for traces inside a directory named after the file.
#  2. accel-sim.out must run with setup_environment.sh sourced. It links
#     against GPGPU-Sim's OWN libcudart.so; without the right LD_LIBRARY_PATH
#     it finds the real CUDA runtime and dies on undefined internal symbols.
export CUDA_INSTALL_PATH=/usr/local/cuda-12.4
export PATH=/usr/local/cuda-12.4/bin:$PATH

ACCEL=~/accel-sim-framework
TRACES=$HOME/w4a16_trace/traces

cd "$ACCEL" || exit 1
source ./gpu-simulator/setup_environment.sh >/dev/null 2>&1
echo "LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
echo

PP="$ACCEL/util/tracer_nvbit/tracer_tool/traces-processing/post-traces-processing"
KL=$(ls "$TRACES"/kernelslist_ctx_* 2>/dev/null | head -1)
echo "=== post-processing (absolute path): $KL ==="
"$PP" "$KL" 2>&1 | tail -8
echo "pp exit: ${PIPESTATUS[0]}"

echo
echo "=== processed output ==="
ls "$TRACES"/*.traceg* 2>/dev/null | head -5
ls "$TRACES"/*.g 2>/dev/null | head -3

# The processed list is named after the input, e.g. kernelslist_ctx_....g
KLG=$(ls "$TRACES"/*.g 2>/dev/null | head -1)
if [ -z "$KLG" ]; then
    echo "NO PROCESSED KERNEL LIST -- stopping"
    exit 1
fi

CFG="$ACCEL/gpu-simulator/gpgpu-sim/configs/tested-cfgs/SM86_RTX3070"
TCFG="$ACCEL/gpu-simulator/configs/tested-cfgs/SM86_RTX3070/trace.config"
echo
echo "=== running Accel-Sim: $KLG ==="
echo "    config: SM86_RTX3070 (no SM89/Ada config exists)"
cd "$TRACES" || exit 1
timeout 1200 "$ACCEL/gpu-simulator/bin/release/accel-sim.out" \
    -trace "$KLG" \
    -config "$CFG/gpgpusim.config" \
    -config "$TCFG" 2>&1 | tail -45
echo "sim exit: ${PIPESTATUS[0]}"
