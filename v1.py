"""v1 - naive: one thread per output row."""

LABEL = "v1 naive (1 thread/row)"
ROWS_PER_BLOCK = 256          # a 256-thread block covers 256 rows

SRC = r"""
#include <cuda_fp16.h>

extern "C" __global__
void my_gemv(const unsigned int* __restrict__ qweight,
             const __half*       __restrict__ scales,
             const __half*       __restrict__ zeros,
             const __half*       __restrict__ x,
             __half*             __restrict__ y,
             int N, int K, int G)
{
    int n = threadIdx.x + blockIdx.x*blockDim.x;
    if (n >= N) return;

    const int K8 = K / 8;
    const int n_groups = K / G;

    float acc = 0.0f;
    for (int kk = 0; kk < K8; ++kk) {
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
    y[n] = __float2half(acc);
}
"""
