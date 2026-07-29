"""
prof.py - launch v2 once, then v3 once, on ONE shape. Nothing else.

Meant to be run under Nsight Compute so exactly two kernels get profiled:
the first my_gemv launch is v2, the second is v3.

    & "C:\\Program Files\\NVIDIA Corporation\\Nsight Compute 2025.2.1\\target\\windows-desktop-win7-x64\\ncu.exe" `
        -k my_gemv -c 2 `
        --section SpeedOfLight --section Occupancy --section WarpStateStats `
        C:\\Users\\shoaibsa\\AppData\\Local\\anaconda3\\envs\\cudadev\\python.exe prof.py
"""
import cudakit          # first: pins torch's cuBLAS ahead of CuPy's
import cupy as cp
import torch

import v2, v3
from quant import quantize_w4, GROUP_SIZE

dev = torch.device("cuda")
torch.manual_seed(0)

K, N = 4096, 11008
W = torch.randn(N, K, device=dev, dtype=torch.float16) * 0.02
x = torch.randn(K, device=dev, dtype=torch.float16)
qw, sc, zp = quantize_w4(W, GROUP_SIZE)

d = [cp.from_dlpack(t.detach()) for t in (qw, sc, zp, x)]
d_y = cp.zeros(N, dtype=cp.float16)

k2 = cudakit.compile_kernel(v2.SRC, "my_gemv")
k3 = cudakit.compile_kernel(v3.SRC, "my_gemv")

THREADS = 256

def launch(k, rows_per_block):
    blocks = (N + rows_per_block - 1) // rows_per_block
    k((blocks,), (THREADS,), (*d, d_y, N, K, GROUP_SIZE))
    cp.cuda.runtime.deviceSynchronize()

# warm up compilation/allocation OUTSIDE the profiled region is not possible
# under ncu (it profiles every launch), so we just do one launch each and rely
# on -c 2 to capture exactly these two.
print("launch 1: v2")
launch(k2, v2.ROWS_PER_BLOCK)
print("launch 2: v3")
launch(k3, v3.ROWS_PER_BLOCK)
print("done")
