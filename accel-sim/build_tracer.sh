#!/bin/bash
# Build Accel-Sim's NVBit tracer.
#
# NVBit is NVIDIA's binary instrumentation framework. It hooks a running CUDA
# process and records every executed instruction. That trace is then replayed
# through the simulator -- which is why trace-driven mode does not require
# linking the application against GPGPU-Sim.
export CUDA_INSTALL_PATH=/usr/local/cuda-12.4
export PATH=/usr/local/cuda-12.4/bin:$PATH

cd ~/accel-sim-framework || exit 1

echo "=== downloading NVBit ==="
./util/tracer_nvbit/install_nvbit.sh 2>&1 | tail -12

echo
echo "=== building tracer ==="
make -C ./util/tracer_nvbit/ 2>&1 | tail -30
echo "make exit: ${PIPESTATUS[0]}"

echo
echo "=== tracer artifacts ==="
find ./util/tracer_nvbit -name "*.so" 2>/dev/null | head
