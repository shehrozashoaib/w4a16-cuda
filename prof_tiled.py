"""prof_tiled.py [B] - launch the tiled kernel once, for Nsight."""
import sys
import cudakit
import cupy as cp
import torch

import batched
from quant import quantize_w4, GROUP_SIZE

B = int(sys.argv[1]) if len(sys.argv) > 1 else 16
K, N = 4096, 11008
dev = torch.device("cuda")
torch.manual_seed(0)

W = torch.randn(N, K, device=dev, dtype=torch.float16) * 0.02
x = torch.randn(K, B, device=dev, dtype=torch.float16).contiguous()
qw, sc, zp = quantize_w4(W, GROUP_SIZE)
d = [cp.from_dlpack(t.detach()) for t in (qw, sc, zp, x)]
d_y = cp.zeros((N, B), dtype=cp.float16)

smem = batched.shared_bytes("tiled", K, B)
k = cudakit.compile_kernel(batched.source("tiled", B), "gemm_w4a16")
if smem > 48 * 1024:
    k.max_dynamic_shared_size_bytes = smem
blocks = (N + batched.ROWS_PER_BLOCK - 1) // batched.ROWS_PER_BLOCK
print(f"B={B} smem={smem} regs={k.num_regs}")
k((blocks,), (batched.THREADS,), (*d, d_y, N, K, GROUP_SIZE), shared_mem=smem)
cp.cuda.runtime.deviceSynchronize()
print("done")
