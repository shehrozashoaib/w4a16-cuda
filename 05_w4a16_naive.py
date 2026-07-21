"""
05 - The first W4A16 kernel. Deliberately naive.

One thread computes one output row. It walks that row's weights, unpacks eight
4-bit values from each uint32, dequantizes them, and accumulates a dot product
against the activation vector.

This is the obvious way to write it, and it will be SLOW -- probably slower than
the FP16 baseline it is meant to beat, despite moving 4x fewer bytes. Two
reasons, both worth seeing in the measurement before reading the fix:

  1. UNCOALESCED ACCESS. Thread n reads qweight[n * K/8 + kk]. Adjacent threads
     are K/8 words apart, so each one triggers its own memory transaction and
     nearly all the bytes in every fetched cache line are discarded. This is the
     single biggest beginner cliff in CUDA -- PMPP Chapter 5.

  2. NOT ENOUGH PARALLELISM. N=11008 rows / 256 threads = 43 blocks, on a GPU
     with 60 SMs. Some SMs get no work at all, and each thread serially grinds
     through 512 iterations.

Establishing this number matters. "My optimized kernel is 3x faster than
PyTorch" is a weak claim on its own; "here is the naive version, here is what
the hardware did to it, and here is each fix with its measured effect" is the
part that shows you understand the machine.
"""
import cudakit          # must come first: it fixes the torch/CuPy cuBLAS DLL order
import cupy as cp
import torch

from quant import GROUP_SIZE, quantize_w4, dequantize_w4, quantization_error

KERNEL = r"""
#include <cuda_fp16.h>

extern "C" __global__
void gemv_w4a16_naive(
    const unsigned int* __restrict__ qweight,  // [N, K/8]  packed 4-bit
    const __half*       __restrict__ scales,   // [N, K/G]
    const __half*       __restrict__ zeros,    // [N, K/G]
    const __half*       __restrict__ x,        // [K]       activations
    __half*             __restrict__ y,        // [N]       output
    int N, int K, int G)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;

    const int K8 = K / 8;          // packed words per row
    const int n_groups = K / G;    // quantization groups per row

    float acc = 0.0f;

    for (int kk = 0; kk < K8; ++kk) {
        // Uncoalesced: neighbouring threads are K8 words apart.
        unsigned int packed = qweight[n * K8 + kk];

        const int k0 = kk * 8;
        const int g  = k0 / G;     // safe: G is a multiple of 8, so no straddling
        const float s = __half2float(scales[n * n_groups + g]);
        const float z = __half2float(zeros [n * n_groups + g]);

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int   q = (packed >> (4 * j)) & 0xF;
            float w = (static_cast<float>(q) - z) * s;
            acc += w * __half2float(x[k0 + j]);
        }
    }

    y[n] = __float2half(acc);
}
"""

kernel = cudakit.compile_kernel(KERNEL, "gemv_w4a16_naive")

cudakit.describe()
print()

dev = torch.device("cuda")
torch.manual_seed(0)

SHAPES = [(4096, 4096), (4096, 11008), (11008, 4096)]

for K, N in SHAPES:
    # Weight matrix as PyTorch stores it for a linear layer: [out, in] = [N, K].
    W = (torch.randn(N, K, device=dev, dtype=torch.float16) * 0.02)
    x = torch.randn(K, device=dev, dtype=torch.float16)

    qw, sc, zp = quantize_w4(W, GROUP_SIZE)

    # ---- correctness --------------------------------------------------
    # The kernel must reproduce the DEQUANTIZED matmul, not the original one.
    # Those are different targets: the gap to the original is quantization
    # error (an accuracy question), the gap to the dequantized reference is a
    # kernel bug (a correctness question). Conflating them hides real bugs.
    Wq = dequantize_w4(qw, sc, zp, K, GROUP_SIZE)
    ref = (Wq.float() @ x.float())

    cqw = cp.from_dlpack(qw.detach())
    csc = cp.from_dlpack(sc.detach())
    czp = cp.from_dlpack(zp.detach())
    cx = cp.from_dlpack(x.detach())
    cy = cp.empty(N, dtype=cp.float16)

    threads = 256
    blocks = (N + threads - 1) // threads
    launch = lambda: kernel((blocks,), (threads,), (cqw, csc, czp, cx, cy, N, K, GROUP_SIZE))

    launch()
    cp.cuda.runtime.deviceSynchronize()

    got = torch.from_dlpack(cy).float()
    rel = ((got - ref).norm() / ref.norm()).item()

    # ---- how much accuracy did 4-bit cost? ----------------------------
    qerr = quantization_error(W, GROUP_SIZE)

    # ---- performance --------------------------------------------------
    ms = cudakit.bench(launch)

    w4_bytes = qw.numel() * 4 + sc.numel() * 2 + zp.numel() * 2 + K * 2 + N * 2
    fp16_bytes = N * K * 2 + K * 2 + N * 2

    Wl = W.contiguous()
    base_ms = cudakit.bench(lambda: torch.nn.functional.linear(x.unsqueeze(0), Wl))

    print(f"--- K={K}  N={N}  (batch 1) ---")
    print(f"  kernel vs dequantized reference : rel err {rel:.2e}  "
          f"{'OK' if rel < 2e-2 else 'MISMATCH -- BUG'}")
    print(f"  4-bit quantization error        : rel {qerr['rel_frobenius']:.4f}  "
          f"compression {qerr['compression']:.2f}x")
    cudakit.report("  FP16 baseline (cuBLAS)", base_ms, fp16_bytes)
    cudakit.report("  W4A16 naive", ms, w4_bytes, baseline_ms=base_ms)
    print()

print("""Read the speedup column. If it is below 1.0x, the naive kernel is
LOSING to cuBLAS while moving ~3.8x fewer bytes -- which means it is achieving a
small fraction of peak bandwidth. That gap is the whole of weeks 2 and 3.""")
