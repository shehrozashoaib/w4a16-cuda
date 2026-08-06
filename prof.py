"""
prof.py [versions...] - launch the given kernels once each on ONE shape.

Defaults to v2 v3 v4. Pass names to profile a subset or a new kernel:

    python prof.py v5              # just v5
    python prof.py v2 v5           # v2 (baseline) then v5

Under Nsight Compute, use -c N to match the number of kernels launched:

    ncu -k my_gemv -c 1 --set full -o prof_v5 python prof.py v5
    ncu -k my_gemv -c 2 --set full -o prof_v2_v5 python prof.py v2 v5
"""
import importlib
import sys

import cudakit          # first: pins torch's cuBLAS ahead of CuPy's
import cupy as cp
import torch

from quant import quantize_w4, GROUP_SIZE

NAMES = sys.argv[1:] or ["v2", "v3", "v4"]
MODS = [(n, importlib.import_module(n)) for n in NAMES]

dev = torch.device("cuda")
torch.manual_seed(0)

K, N = 4096, 11008
W = torch.randn(N, K, device=dev, dtype=torch.float16) * 0.02
x = torch.randn(K, device=dev, dtype=torch.float16)
qw, sc, zp = quantize_w4(W, GROUP_SIZE)

d = [cp.from_dlpack(t.detach()) for t in (qw, sc, zp, x)]
d_y = cp.zeros(N, dtype=cp.float16)

THREADS = 256

def launch(mod):
    k = cudakit.compile_kernel(mod.SRC, "my_gemv")
    blocks = (N + mod.ROWS_PER_BLOCK - 1) // mod.ROWS_PER_BLOCK
    shbytes = K * 2 if getattr(mod, "SHARED_X", False) else 0
    k((blocks,), (THREADS,), (*d, d_y, N, K, GROUP_SIZE), shared_mem=shbytes)
    cp.cuda.runtime.deviceSynchronize()

for label, mod in MODS:
    print(f"launch: {label}")
    launch(mod)
print("done")
