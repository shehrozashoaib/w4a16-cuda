"""v5 - W4A16 plus row-wise sparse FP16 residual sidecar."""

LABEL = "v5 W4 + sparse residual"
ROWS_PER_BLOCK = 8            # 256-thread block = 8 warps = 8 rows
SPARSE_RESIDUAL = True

SRC = r"""
#include <cuda_fp16.h>
#define WARP 32

extern "C" __global__
void my_gemv_sparse(const unsigned int* __restrict__ qweight,
                    const __half*       __restrict__ scales,
                    const __half*       __restrict__ zeros,
                    const __half*       __restrict__ x,
                    const int*          __restrict__ residual_idx,
                    const __half*       __restrict__ residual_val,
                    __half*             __restrict__ y,
                    int N, int K, int G, int R)
{
    const int lane            = threadIdx.x % WARP;
    const int warp_id         = threadIdx.x / WARP;
    const int warps_per_block = blockDim.x  / WARP;
    const int n = blockIdx.x * warps_per_block + warp_id;
    if (n >= N) return;

    const int K8 = K / 8;
    const int n_groups = K / G;

    float acc = 0.0f;

    // Main W4A16 path, identical to v2.
    for (int kk = lane; kk < K8; kk += WARP) {
        unsigned int packed = qweight[n*K8 + kk];
        int k0 = kk * 8;
        int g  = k0 / G;
        float s = __half2float(scales[n*n_groups + g]);
        float z = __half2float(zeros [n*n_groups + g]);
        for (int j = 0; j < 8; ++j) {
            int q = (packed >> (4*j)) & 0xF;
            acc += (static_cast<float>(q) - z) * s * __half2float(x[k0+j]);
        }
    }

    // Sparse FP16 residual correction for this output row:
    // y += sum_r residual_val[n, r] * x[residual_idx[n, r]]
    for (int r = lane; r < R; r += WARP) {
        int k = residual_idx[n*R + r];
        float rv = __half2float(residual_val[n*R + r]);
        acc += rv * __half2float(x[k]);
    }

    for (int off = WARP/2; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffff, acc, off);

    if (lane == 0) y[n] = __float2half(acc);
}
"""
