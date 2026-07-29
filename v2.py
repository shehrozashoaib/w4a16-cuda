"""v2 - one warp per output row + shuffle reduction."""

LABEL = "v2 warp/row + shuffle"
ROWS_PER_BLOCK = 8            # 256-thread block = 8 warps = 8 rows

SRC = r"""
#include <cuda_fp16.h>
#define WARP 32

extern "C" __global__
void my_gemv(const unsigned int* __restrict__ qweight,
             const __half*       __restrict__ scales,
             const __half*       __restrict__ zeros,
             const __half*       __restrict__ x,
             __half*             __restrict__ y,
             int N, int K, int G)
{
    const int lane            = threadIdx.x % WARP;
    const int warp_id         = threadIdx.x / WARP;
    const int warps_per_block = blockDim.x  / WARP;
    const int n = blockIdx.x * warps_per_block + warp_id;
    if (n >= N) return;

    const int K8 = K / 8;
    const int n_groups = K / G;

    float acc = 0.0f;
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

    for (int off = WARP/2; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffff, acc, off);

    if (lane == 0) y[n] = __float2half(acc);
}
"""
