"""
batched.py - W4A16 thin GEMM: one kernel, parameterised by batch size B.

Extends v2/v4 from GEMV (one output per row) to thin GEMM (B outputs per row).
Two variants, because the comparison between them IS the experiment:

    global_x   activations read from global memory each time (batched v2)
    shared_x   activations staged in shared memory once per block (batched v4)

Layouts
    qweight [N, K/8] int32     unchanged from batch 1
    x       [K, B]   half      TRANSPOSED: the B values for one weight are
                               contiguous, so a single load fetches all of them
    y       [N, B]   half

B is injected as a compile-time #define so `float acc[B]` lives in registers.
NVRTC recompiles per B, which is free here (sub-second).

The weight load is byte-for-byte identical to batch 1. That is the premise:
each weight is fetched once and reused across all B activations, so arithmetic
intensity scales with B while DRAM traffic does not.
"""

THREADS = 256
ROWS_PER_BLOCK = 8          # 8 warps per 256-thread block, one row each

_COMMON = r"""
#include <cuda_fp16.h>
#define WARP 32

extern "C" __global__
void gemm_w4a16(const unsigned int* __restrict__ qweight,
                const __half*       __restrict__ scales,
                const __half*       __restrict__ zeros,
                const __half*       __restrict__ x,     // [K, BATCH]
                __half*             __restrict__ y,     // [N, BATCH]
                int N, int K, int G)
{
"""

_GLOBAL_X = r"""
    const int lane            = threadIdx.x % WARP;
    const int warp_id         = threadIdx.x / WARP;
    const int warps_per_block = blockDim.x  / WARP;
    const int n = blockIdx.x * warps_per_block + warp_id;
    if (n >= N) return;

    const int K8 = K / 8;
    const int n_groups = K / G;

    float acc[BATCH];
    #pragma unroll
    for (int b = 0; b < BATCH; ++b) acc[b] = 0.0f;

    for (int kk = lane; kk < K8; kk += WARP) {
        unsigned int packed = qweight[n*K8 + kk];
        int k0 = kk * 8;
        int g  = k0 / G;
        float s = __half2float(scales[n*n_groups + g]);
        float z = __half2float(zeros [n*n_groups + g]);

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = (packed >> (4*j)) & 0xF;
            float w = (static_cast<float>(q) - z) * s;
            const __half* xk = x + (size_t)(k0 + j) * BATCH;
            #pragma unroll
            for (int b = 0; b < BATCH; ++b)
                acc[b] += w * __half2float(xk[b]);
        }
    }

    #pragma unroll
    for (int b = 0; b < BATCH; ++b)
        #pragma unroll
        for (int off = WARP/2; off > 0; off >>= 1)
            acc[b] += __shfl_down_sync(0xffffffff, acc[b], off);

    if (lane == 0) {
        #pragma unroll
        for (int b = 0; b < BATCH; ++b)
            y[(size_t)n * BATCH + b] = __float2half(acc[b]);
    }
}
"""

_SHARED_X = r"""
    extern __shared__ __half s_x[];              // K * BATCH halfs
    const int total = K * BATCH;
    for (int t = threadIdx.x; t < total; t += blockDim.x)
        s_x[t] = x[t];
    __syncthreads();

    const int lane            = threadIdx.x % WARP;
    const int warp_id         = threadIdx.x / WARP;
    const int warps_per_block = blockDim.x  / WARP;
    const int n = blockIdx.x * warps_per_block + warp_id;
    if (n >= N) return;

    const int K8 = K / 8;
    const int n_groups = K / G;

    float acc[BATCH];
    #pragma unroll
    for (int b = 0; b < BATCH; ++b) acc[b] = 0.0f;

    for (int kk = lane; kk < K8; kk += WARP) {
        unsigned int packed = qweight[n*K8 + kk];
        int k0 = kk * 8;
        int g  = k0 / G;
        float s = __half2float(scales[n*n_groups + g]);
        float z = __half2float(zeros [n*n_groups + g]);

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = (packed >> (4*j)) & 0xF;
            float w = (static_cast<float>(q) - z) * s;
            const __half* xk = s_x + (size_t)(k0 + j) * BATCH;
            #pragma unroll
            for (int b = 0; b < BATCH; ++b)
                acc[b] += w * __half2float(xk[b]);
        }
    }

    #pragma unroll
    for (int b = 0; b < BATCH; ++b)
        #pragma unroll
        for (int off = WARP/2; off > 0; off >>= 1)
            acc[b] += __shfl_down_sync(0xffffffff, acc[b], off);

    if (lane == 0) {
        #pragma unroll
        for (int b = 0; b < BATCH; ++b)
            y[(size_t)n * BATCH + b] = __float2half(acc[b]);
    }
}
"""

_TILED = r"""
    // K-tiled: stage only TILE_K activations at a time, so shared memory is
    // TILE_K*SXS*2 bytes -- INDEPENDENT of K. That is the fix: shared_x needed
    // K*B*2 bytes, which hit the 99 KB ceiling at B=16 and collapsed occupancy
    // to one block per SM at B=8.
    //
    // SXS pads the batch stride by one half. Without it, lane l reads
    // s_x[(8*l)*BATCH + b]; at BATCH=8 that is a 128-byte lane stride, which
    // maps all 32 lanes onto the same shared-memory bank -- a 32-way conflict.
    extern __shared__ __half s_x[];

    const int lane            = threadIdx.x % WARP;
    const int warp_id         = threadIdx.x / WARP;
    const int warps_per_block = blockDim.x  / WARP;
    const int n = blockIdx.x * warps_per_block + warp_id;

    const int K8 = K / 8;
    const int n_groups = K / G;

    float acc[BATCH];
    #pragma unroll
    for (int b = 0; b < BATCH; ++b) acc[b] = 0.0f;

    for (int kt = 0; kt < K; kt += TILE_K) {
        // Every thread stages, including warps whose row is out of range --
        // they must still reach the barriers below.
        for (int t = threadIdx.x; t < TILE_K * BATCH; t += blockDim.x) {
            int kk_local = t / BATCH;
            int b        = t - kk_local * BATCH;
            s_x[kk_local * SXS + b] = x[(size_t)(kt + kk_local) * BATCH + b];
        }
        __syncthreads();

        if (n < N) {
            const int w_begin = kt / 8;
            const int w_end   = (kt + TILE_K) / 8;
            for (int kk = w_begin + lane; kk < w_end; kk += WARP) {
                unsigned int packed = qweight[n*K8 + kk];
                int k0 = kk * 8;
                int g  = k0 / G;
                float s = __half2float(scales[n*n_groups + g]);
                float z = __half2float(zeros [n*n_groups + g]);

                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int q = (packed >> (4*j)) & 0xF;
                    float w = (static_cast<float>(q) - z) * s;
                    const __half* xk = s_x + (size_t)(k0 + j - kt) * SXS;
                    #pragma unroll
                    for (int b = 0; b < BATCH; ++b)
                        acc[b] += w * __half2float(xk[b]);
                }
            }
        }
        __syncthreads();   // before the next tile overwrites s_x
    }

    if (n < N) {
        #pragma unroll
        for (int b = 0; b < BATCH; ++b)
            #pragma unroll
            for (int off = WARP/2; off > 0; off >>= 1)
                acc[b] += __shfl_down_sync(0xffffffff, acc[b], off);

        if (lane == 0) {
            #pragma unroll
            for (int b = 0; b < BATCH; ++b)
                y[(size_t)n * BATCH + b] = __float2half(acc[b]);
        }
    }
}
"""

VARIANTS = {"global_x": _GLOBAL_X, "shared_x": _SHARED_X, "tiled": _TILED}

DEFAULT_TILE_K = 512


def source(variant: str, batch: int, tile_k: int = DEFAULT_TILE_K) -> str:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    head = f"#define BATCH {batch}\n"
    if variant == "tiled":
        head += f"#define TILE_K {tile_k}\n#define SXS ({batch} + 1)\n"
    return head + _COMMON + VARIANTS[variant]


def shared_bytes(variant: str, k: int, batch: int,
                 tile_k: int = DEFAULT_TILE_K) -> int:
    if variant == "shared_x":
        return k * batch * 2
    if variant == "tiled":
        return tile_k * (batch + 1) * 2
    return 0
