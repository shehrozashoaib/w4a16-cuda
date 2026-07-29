"""
compare.py - run v1, v2, v3 back-to-back on the same machine state.

Comparing versions from separate runs is unreliable: GPU clocks and background
load drift over minutes. Running them in one process, seconds apart, controls
for that. Each version is checked for correctness first, then timed.

    C:\\Users\\shoaibsa\\AppData\\Local\\anaconda3\\envs\\cudadev\\python.exe compare.py
"""
import importlib

import cudakit          # first: pins torch's cuBLAS ahead of CuPy's
import cupy as cp
import torch

from quant import quantize_w4, dequantize_w4, GROUP_SIZE

VERSIONS = ["v1", "v2", "v3", "v4"]
THREADS = 256
SHAPES = [(4096, 4096), (4096, 11008), (11008, 4096)]

dev = torch.device("cuda")
torch.manual_seed(0)


def make_case(N, K, G):
    W = torch.randn(N, K, device=dev, dtype=torch.float16) * 0.02
    x = torch.randn(K, device=dev, dtype=torch.float16)
    qw, sc, zp = quantize_w4(W, G)
    ref = dequantize_w4(qw, sc, zp, K, G).float() @ x.float()
    return W, x, qw, sc, zp, ref


def launch_fn(mod, kernel, d, d_y, N, K, G):
    blocks = (N + mod.ROWS_PER_BLOCK - 1) // mod.ROWS_PER_BLOCK
    # kernels that stage x in shared memory need K*2 bytes of dynamic shared mem
    shbytes = K * 2 if getattr(mod, "SHARED_X", False) else 0
    return lambda: kernel((blocks,), (THREADS,), (*d, d_y, N, K, G),
                          shared_mem=shbytes), blocks


# ---- compile everything up front, report register usage -------------------
cudakit.describe()
print()

mods, kernels = {}, {}
print(f"{'version':<28} {'regs':>5} {'max warps/SM':>13}")
print("-" * 48)
for v in VERSIONS:
    m = importlib.import_module(v)
    k = cudakit.compile_kernel(m.SRC, "my_gemv")
    mods[v], kernels[v] = m, k
    regs = k.num_regs
    warps = (65536 // regs) // 32 if regs else 0
    print(f"{m.LABEL:<28} {regs:>5} {warps:>10} /48")
print()

# ---- correctness on the tiny case -----------------------------------------
print("correctness (tiny N=4 K=32 G=16):")
Nt, Kt, Gt = 4, 32, 16
_, xt, qwt, sct, zpt, reft = make_case(Nt, Kt, Gt)
dt = [cp.from_dlpack(t.detach()) for t in (qwt, sct, zpt, xt)]
for v in VERSIONS:
    d_y = cp.zeros(Nt, dtype=cp.float16)
    fn, _ = launch_fn(mods[v], kernels[v], dt, d_y, Nt, Kt, Gt)
    fn(); cp.cuda.runtime.deviceSynchronize()
    err = (torch.from_dlpack(d_y).float() - reft).abs().max().item()
    print(f"  {mods[v].LABEL:<28} max abs err {err:.2e}  "
          f"{'PASS' if err < 1e-2 else 'FAIL'}")
print()

# ---- timing on real shapes ------------------------------------------------
for K, N in SHAPES:
    W, x, qw, sc, zp, ref = make_case(N, K, GROUP_SIZE)
    d = [cp.from_dlpack(t.detach()) for t in (qw, sc, zp, x)]

    w4_bytes = qw.numel()*4 + sc.numel()*2 + zp.numel()*2 + K*2 + N*2
    fp16_bytes = N*K*2 + K*2 + N*2
    Wl = W.contiguous()
    base_ms = cudakit.bench(lambda: torch.nn.functional.linear(x.unsqueeze(0), Wl))

    print(f"--- K={K}  N={N}  batch 1 ---")
    cudakit.report("  cuBLAS FP16", base_ms, fp16_bytes)
    for v in VERSIONS:
        d_y = cp.zeros(N, dtype=cp.float16)
        fn, blocks = launch_fn(mods[v], kernels[v], d, d_y, N, K, GROUP_SIZE)
        # correctness at real size before timing
        fn(); cp.cuda.runtime.deviceSynchronize()
        rel = ((torch.from_dlpack(d_y).float() - ref).norm() / ref.norm()).item()
        if rel > 2e-2:
            print(f"  {mods[v].LABEL:<28} WRONG (rel {rel:.1e}) -- skipped")
            continue
        ms = cudakit.bench(fn)
        cudakit.report(f"  {mods[v].LABEL}", ms, w4_bytes, baseline_ms=base_ms)
    print()
