"""
prof.py [--shape KxN] [versions...] - launch each kernel once. Nothing else.

Defaults to all five versions on 4096x11008. One launch per kernel keeps the
Nsight replay count minimal -- timing loops are for benchmarking, not profiling.

    python prof.py                             # v1..v5 on 4096x11008
    python prof.py --shape 4096x4096           # same, different shape
    python prof.py v2 v3                       # subset

Under Nsight, -c must match the number of kernels launched. Note v5's entry
point is `my_gemv_sparse`, so the -k filter must be a regex covering both:

    ncu -k regex:my_gemv -c 5 --set full --import-source yes ^
        -o prof_4096x11008 python prof.py --shape 4096x11008
"""
import argparse
import importlib

import cudakit          # first: pins torch's cuBLAS ahead of CuPy's
import cupy as cp
import torch

from quant import quantize_w4, GROUP_SIZE

ap = argparse.ArgumentParser()
ap.add_argument("--shape", default="4096x11008", help="KxN")
ap.add_argument("--residuals", type=int, default=31,
                help="v5 only: sparse FP16 residuals per row (~4%% budget)")
ap.add_argument("versions", nargs="*", default=["v1", "v2", "v3", "v4", "v5"])
args = ap.parse_args()

K, N = (int(v) for v in args.shape.lower().split("x"))
THREADS = 256

dev = torch.device("cuda")
torch.manual_seed(0)

W = torch.randn(N, K, device=dev, dtype=torch.float16) * 0.02
x = torch.randn(K, device=dev, dtype=torch.float16)
qw, sc, zp = quantize_w4(W, GROUP_SIZE)

d = [cp.from_dlpack(t.detach()) for t in (qw, sc, zp, x)]
d_y = cp.zeros(N, dtype=cp.float16)

# v5's sparse sidecar: R residuals per row. Indices are into [0, K); values are
# the FP16 corrections. Content does not affect the scheduling behaviour we are
# profiling, only the access pattern, which is a gather either way.
R = args.residuals
res_idx = torch.randint(0, K, (N, R), device=dev, dtype=torch.int32).contiguous()
res_val = (torch.randn(N, R, device=dev, dtype=torch.float16) * 0.01).contiguous()
d_res = [cp.from_dlpack(t.detach()) for t in (res_idx, res_val)]


def launch(mod):
    entry = getattr(mod, "ENTRY", None)
    sparse = getattr(mod, "SPARSE_RESIDUAL", False)
    if entry is None:
        entry = "my_gemv_sparse" if sparse else "my_gemv"

    k = cudakit.compile_kernel(mod.SRC, entry)
    blocks = (N + mod.ROWS_PER_BLOCK - 1) // mod.ROWS_PER_BLOCK
    shbytes = K * 2 if getattr(mod, "SHARED_X", False) else 0

    if sparse:
        params = (*d, *d_res, d_y, N, K, GROUP_SIZE, R)
    else:
        params = (*d, d_y, N, K, GROUP_SIZE)

    k((blocks,), (THREADS,), params, shared_mem=shbytes)
    cp.cuda.runtime.deviceSynchronize()
    return k


print(f"shape K={K} N={N}  (v5 residuals/row={R})")
for name in args.versions:
    mod = importlib.import_module(name)
    print(f"launch: {name}")
    k = launch(mod)
    print(f"  {mod.LABEL}: {k.num_regs} regs/thread")
print("done")
