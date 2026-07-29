"""v3 - v2 with vectorized int4 loads (4 words per instruction)."""

LABEL = "v3 int4 vectorized loads"
ROWS_PER_BLOCK = 8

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
    const int K4 = K8 / 4;
    const int n_groups = K / G;

    const int4* __restrict__ row4 =
        reinterpret_cast<const int4*>(qweight + (size_t)n * K8);

    float acc = 0.0f;
    for (int i = lane; i < K4; i += WARP) {
        int4 chunk = row4[i];
        unsigned int words[4] = {
            (unsigned int)chunk.x, (unsigned int)chunk.y,
            (unsigned int)chunk.z, (unsigned int)chunk.w
        };
        int base_word = i * 4;

        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            unsigned int packed = words[w];
            int k0 = (base_word + w) * 8;
            int g  = k0 / G;
            float s = __half2float(scales[n*n_groups + g]);
            float z = __half2float(zeros [n*n_groups + g]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int q = (packed >> (4*j)) & 0xF;
                acc += (static_cast<float>(q) - z) * s * __half2float(x[k0+j]);
            }
        }
    }

    for (int off = WARP/2; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffff, acc, off);

    if (lane == 0) y[n] = __float2half(acc);
}
"""
