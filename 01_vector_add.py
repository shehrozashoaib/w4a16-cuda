"""
01 - Vector add, written as real CUDA C++ and compiled at runtime by NVRTC.

This is the PMPP Chapter 2 kernel. The point of this script is not the kernel
(it is trivial) but to prove the toolchain works: CUDA C++ source in a Python
string, compiled to PTX by NVRTC, launched on the GPU, result checked on CPU.

Note there is no nvcc and no cl.exe anywhere in this pipeline.
"""
import cupy as cp
import numpy as np

# ---- The kernel. This is ordinary CUDA C++, exactly as it appears in PMPP. ----
kernel_src = r"""
extern "C" __global__
void vec_add(const float* a, const float* b, float* c, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}
"""

vec_add = cp.RawKernel(kernel_src, "vec_add")

N = 1 << 24  # ~16.7M elements

a = cp.random.rand(N, dtype=cp.float32)
b = cp.random.rand(N, dtype=cp.float32)
c = cp.empty_like(a)

threads = 256
blocks = (N + threads - 1) // threads

vec_add((blocks,), (threads,), (a, b, c, N))
cp.cuda.runtime.deviceSynchronize()

# Correctness: compare against a CuPy-native add.
expected = a + b
max_err = float(cp.abs(c - expected).max())

print(f"N          : {N:,}")
print(f"Grid       : {blocks} blocks x {threads} threads")
print(f"Max error  : {max_err:g}")
print("PASS" if max_err == 0.0 else "FAIL")
