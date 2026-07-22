"""
Kernel sources, in the order they were developed.

Each one is kept after being superseded. The progression is the deliverable:
"here is the naive version, here is what the hardware did to it, here is each
fix and its measured effect" says far more than a single fast kernel does.

Shared conventions
------------------
  qweight [N, K/8] int32   eight 4-bit values per word, low nibble first
  scales  [N, K/G] fp16    one scale per group of G weights along K
  zeros   [N, K/G] fp16    matching zero-points
  x       [K]      fp16    activations (batch 1)
  y       [N]      fp16    output

  dequantized weight = (q - zero) * scale
"""

# ---------------------------------------------------------------------------
# v1 - naive: one thread per output row.
#
# Measured 13-23% of peak, 0.67-0.92x vs cuBLAS. Two problems:
#   * only N/256 blocks (16 for N=4096) on a 60-SM GPU -> ~4% occupancy, so
#     there are no spare warps to hide DRAM latency and the SMs simply stall.
#   * thread n reads qweight[n*K8 + kk]; neighbouring threads are K8 words
#     apart, so a warp's 32 loads touch 32 different cache lines.
# ---------------------------------------------------------------------------
NAIVE = r"""
#include <cuda_fp16.h>

extern "C" __global__
void gemv_w4a16_naive(
    const unsigned int* __restrict__ qweight,
    const __half*       __restrict__ scales,
    const __half*       __restrict__ zeros,
    const __half*       __restrict__ x,
    __half*             __restrict__ y,
    int N, int K, int G)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;

    const int K8 = K / 8;
    const int n_groups = K / G;

    float acc = 0.0f;

    for (int kk = 0; kk < K8; ++kk) {
        unsigned int packed = qweight[n * K8 + kk];

        const int k0 = kk * 8;
        const int g  = k0 / G;
        const float s = __half2float(scales[n * n_groups + g]);
        const float z = __half2float(zeros [n * n_groups + g]);

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int   q = (packed >> (4 * j)) & 0xF;
            acc += (static_cast<float>(q) - z) * s * __half2float(x[k0 + j]);
        }
    }

    y[n] = __float2half(acc);
}
"""

# ---------------------------------------------------------------------------
# v2 - one WARP per output row.
#
# A single change that fixes both of v1's problems at once:
#
#   PARALLELISM. 32x more threads. N=4096 goes from 4,096 threads (4.4% of the
#   92,160 this GPU holds) to 131,072 -- enough to saturate it. A memory-bound
#   kernel needs many warps resident so that while one waits ~400 cycles on
#   DRAM, others are still issuing loads. Occupancy is not a vanity metric
#   here; it is literally what generates memory traffic.
#
#   COALESCING, for free. Lane l now reads word (l, l+32, l+64, ...), so the
#   warp's 32 loads cover 32 CONSECUTIVE uint32 = 128 bytes = exactly one cache
#   line, in one transaction. The access pattern becomes perfect as a side
#   effect of parallelising, not as a separate fix.
#
# The 32 partial sums then combine with __shfl_down_sync -- a warp-level
# reduction that needs no shared memory and no __syncthreads, because lanes
# within a warp already execute in lockstep (PMPP ch. 12).
#
# Note `n` is warp-uniform (it depends on warp_id, never on lane), so the early
# return cannot split a warp. That matters: __shfl_down_sync with a 0xffffffff
# mask requires all 32 lanes to participate, and a partially-exited warp would
# be undefined behaviour.
# ---------------------------------------------------------------------------
WARP = r"""
#include <cuda_fp16.h>

#define WARP_SIZE 32

extern "C" __global__
void gemv_w4a16_warp(
    const unsigned int* __restrict__ qweight,
    const __half*       __restrict__ scales,
    const __half*       __restrict__ zeros,
    const __half*       __restrict__ x,
    __half*             __restrict__ y,
    int N, int K, int G)
{
    const int lane            = threadIdx.x & (WARP_SIZE - 1);
    const int warp_id         = threadIdx.x / WARP_SIZE;
    const int warps_per_block = blockDim.x  / WARP_SIZE;

    const int n = blockIdx.x * warps_per_block + warp_id;   // warp-uniform
    if (n >= N) return;

    const int K8 = K / 8;
    const int n_groups = K / G;

    const unsigned int* __restrict__ row   = qweight + (size_t)n * K8;
    const __half*       __restrict__ s_row = scales  + (size_t)n * n_groups;
    const __half*       __restrict__ z_row = zeros   + (size_t)n * n_groups;

    float acc = 0.0f;

    // Strided by WARP_SIZE so the warp's loads stay contiguous each iteration.
    for (int kk = lane; kk < K8; kk += WARP_SIZE) {
        unsigned int packed = row[kk];

        const int k0 = kk * 8;
        const int g  = k0 / G;
        const float s = __half2float(s_row[g]);
        const float z = __half2float(z_row[g]);

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int   q = (packed >> (4 * j)) & 0xF;
            acc += (static_cast<float>(q) - z) * s * __half2float(x[k0 + j]);
        }
    }

    // Butterfly reduction across the warp: 5 steps for 32 lanes.
    #pragma unroll
    for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffff, acc, off);

    if (lane == 0) y[n] = __float2half(acc);
}
"""
