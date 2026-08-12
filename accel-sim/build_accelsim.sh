#!/bin/bash
# Build Accel-Sim's simulator core (GPGPU-Sim) under WSL.
export CUDA_INSTALL_PATH=/usr/local/cuda-12.4
export PATH=/usr/local/cuda-12.4/bin:$PATH

cd ~/accel-sim-framework || exit 1

echo "=== gcc/nvcc versions ==="
gcc --version | head -1
nvcc --version | tail -2 | head -1

echo
echo "=== sourcing setup_environment.sh ==="
source ./gpu-simulator/setup_environment.sh
echo "setup exit: $?"
echo "GPGPUSIM_ROOT=$GPGPUSIM_ROOT"
echo "GPGPUSIM_CONFIG=$GPGPUSIM_CONFIG"

echo
echo "=== building simulator (this takes several minutes) ==="
make -j"$(nproc)" -C ./gpu-simulator/ 2>&1 | tail -45
echo "make exit: ${PIPESTATUS[0]}"

echo
echo "=== did we produce a library? ==="
find ./gpu-simulator -name "libcudart.so*" -o -name "*.so" 2>/dev/null | head -5
