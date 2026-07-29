"""
run_mine.py - compile, check and time whatever is in my_kernels.py

Two stages, deliberately in this order:

  STAGE 1  tiny (N=4, K=32, G=16). Small enough to print every output element
           side by side with the expected one. Debug indexing here -- at this
           size you can hand-check any value with layout_lab.locate().

  STAGE 2  real Llama shapes. Only runs if stage 1 passes, because timing a
           wrong kernel is a waste of time.

Run:
    C:\\Users\\shoaibsa\\AppData\\Local\\anaconda3\\envs\\cudadev\\python.exe run_mine.py
"""
import importlib
import sys

import cudakit          # first: pins torch's cuBLAS ahead of CuPy's
import cupy as cp
import torch

from quant import quantize_w4, dequantize_w4, GROUP_SIZE

import my_kernels
importlib.reload(my_kernels)      # pick up edits without stale bytecode

dev = torch.device("cuda")
torch.manual_seed(0)


# ---------------------------------------------------------------------------
# The host side: this is the part your kernel does NOT do.
# ---------------------------------------------------------------------------

def run_kernel(kernel, qw, sc, zp, x, N, K, G):
    """Launch the kernel and return y as a torch tensor.

    Step by step, because this is the plumbing worth understanding:

      1. The tensors already live in GPU memory -- torch put them there when
         they were created with device='cuda'. There is no explicit cudaMemcpy
         in this workflow; that is what the Python layer is hiding from you.

      2. CuPy and torch are different libraries, so the pointers have to be
         handed across. cp.from_dlpack() does that with NO COPY: both objects
         end up describing the same bytes on the GPU.

      3. The output buffer must be allocated before launch. A CUDA kernel
         cannot allocate or return anything -- it can only write into memory
         you already gave it. That is why y is an argument, not a return value.

      4. The launch config decides how many threads exist. It is NOT derived
         from the data; you choose it, and it must cover every output row.
    """
    # 2. zero-copy handoff to CuPy
    d_qw = cp.from_dlpack(qw.detach())
    d_sc = cp.from_dlpack(sc.detach())
    d_zp = cp.from_dlpack(zp.detach())
    d_x = cp.from_dlpack(x.detach())

    # 3. allocate the output the kernel will write into
    d_y = cp.zeros(N, dtype=cp.float16)

    # 4. grid shape: enough blocks that every row is covered
    threads = my_kernels.THREADS
    blocks = (N + my_kernels.ROWS_PER_BLOCK - 1) // my_kernels.ROWS_PER_BLOCK

    kernel((blocks,), (threads,), (d_qw, d_sc, d_zp, d_x, d_y, N, K, G))
    cp.cuda.runtime.deviceSynchronize()   # kernel launches are ASYNC; wait for it

    return torch.from_dlpack(d_y), blocks, threads


def make_case(N, K, G):
    """Build one test case: quantized weights, activations, and the answer."""
    W = torch.randn(N, K, device=dev, dtype=torch.float16) * 0.02
    x = torch.randn(K, device=dev, dtype=torch.float16)
    qw, sc, zp = quantize_w4(W, G)

    # Ground truth is the DEQUANTIZED matmul, not the original one. Your kernel
    # is supposed to reproduce (q - z) * s exactly; the gap between that and W
    # is quantization error and is not your kernel's fault.
    ref = dequantize_w4(qw, sc, zp, K, G).float() @ x.float()
    return W, x, qw, sc, zp, ref


# ---------------------------------------------------------------------------

print(f"compiling {my_kernels.ENTRY} ...")
try:
    kernel = cudakit.compile_kernel(my_kernels.ACTIVE, my_kernels.ENTRY)
except Exception as e:
    print("\nCOMPILE FAILED\n")
    print(str(e)[:3000])
    sys.exit(1)

# Registers per thread. This is the number that governs achieved occupancy:
# more registers -> fewer warps fit on an SM at once -> worse latency hiding.
# 65536 registers per SM / regs-per-thread = max resident threads.
try:
    regs = kernel.num_regs
    max_threads = 65536 // regs if regs else 0
    max_warps = max_threads // 32
    print(f"  ok  ({regs} regs/thread -> up to {max_warps} warps/SM resident, "
          f"of 48 max)")
except Exception:
    print("  ok")
print()


# ---- STAGE 1 : tiny -------------------------------------------------------
print("=" * 70)
print("STAGE 1  tiny case  N=4 K=32 G=16")
print("=" * 70)

N, K, G = 4, 32, 16
W, x, qw, sc, zp, ref = make_case(N, K, G)
got, blocks, threads = run_kernel(kernel, qw, sc, zp, x, N, K, G)

print(f"launch: {blocks} block(s) x {threads} threads\n")
print(f"  {'row':>4} {'yours':>12} {'expected':>12} {'diff':>12}")
for n in range(N):
    a, b = float(got[n]), float(ref[n])
    print(f"  {n:>4} {a:>12.5f} {b:>12.5f} {a-b:>12.2e}")

err = (got.float() - ref).abs().max().item()
scale = ref.abs().max().item()
print()

if got.abs().max().item() == 0.0:
    print("  All zeros. The kernel wrote nothing -- is the body still empty,")
    print("  or did every thread hit the `return` guard?")
    sys.exit(1)

if err > 1e-2 * max(scale, 1e-6):
    print(f"  MISMATCH  max abs error {err:.3e}\n")
    print("  Debug hints:")
    print("    * one row wrong, others right -> row indexing (n)")
    print("    * every row wrong by a similar factor -> scale/zero lookup (g)")
    print("    * values look like a permutation -> nibble order (j) reversed")
    print("    * use layout_lab.locate(row, k) to hand-check any single weight")
    sys.exit(1)

print(f"  PASS  max abs error {err:.3e}\n")


# ---- STAGE 2 : real shapes ------------------------------------------------
print("=" * 70)
print("STAGE 2  real shapes")
print("=" * 70)
cudakit.describe()
print()

for K, N in [(4096, 4096), (4096, 11008), (11008, 4096)]:
    W, x, qw, sc, zp, ref = make_case(N, K, GROUP_SIZE)
    got, blocks, threads = run_kernel(kernel, qw, sc, zp, x, N, K, GROUP_SIZE)

    rel = ((got.float() - ref).norm() / ref.norm()).item()
    print(f"--- K={K} N={N} ---")
    if rel > 2e-2:
        print(f"  WRONG (rel err {rel:.2e}) -- not timing it\n")
        continue

    # bytes your kernel must move, and what cuBLAS must move
    w4_bytes = qw.numel() * 4 + sc.numel() * 2 + zp.numel() * 2 + K * 2 + N * 2
    fp16_bytes = N * K * 2 + K * 2 + N * 2

    Wl = W.contiguous()
    base_ms = cudakit.bench(lambda: torch.nn.functional.linear(x.unsqueeze(0), Wl))

    d = [cp.from_dlpack(t.detach()) for t in (qw, sc, zp, x)]
    d_y = cp.zeros(N, dtype=cp.float16)
    launch = lambda: kernel((blocks,), (threads,), (*d, d_y, N, K, GROUP_SIZE))
    ms = cudakit.bench(launch)

    occ = blocks * threads / (cudakit.SM_COUNT * 1536) * 100
    print(f"  correct (rel err {rel:.2e})")
    cudakit.report("  cuBLAS FP16", base_ms, fp16_bytes)
    cudakit.report("  yours", ms, w4_bytes, baseline_ms=base_ms)
    print(f"  {'':<32} {blocks:>5} blocks, {occ:5.1f}% of resident-thread capacity\n")
