#!/bin/bash
# Compile the native W4A16 benchmark under WSL and trace one kernel launch.
export CUDA_INSTALL_PATH=/usr/local/cuda-12.4
export PATH=/usr/local/cuda-12.4/bin:$PATH

SRC=/mnt/c/Users/shoaibsa/cuda-accel/native
WORK=~/w4a16_trace
mkdir -p "$WORK" && cd "$WORK" || exit 1

# Copy out of /mnt/c: the WSL<->Windows filesystem bridge is slow, and NVBit
# writes trace files next to the working directory.
cp "$SRC"/*.cu "$SRC"/*.cuh . 2>/dev/null

echo "=== compiling for sm_89 (real Ada target) ==="
nvcc -O3 -arch=sm_89 -o bench_w4a16 bench_w4a16.cu w4a16_kernels.cu -lcublas 2>&1 | tail -15
echo "nvcc exit: ${PIPESTATUS[0]}"
[ -x ./bench_w4a16 ] || { echo "NO BINARY -- stopping"; exit 1; }

echo
echo "=== does it run natively under WSL? (1 iteration) ==="
./bench_w4a16 K=4096 N=4096 iters=1 warmup=0 2>&1 | tail -12
echo "run exit: ${PIPESTATUS[0]}"
