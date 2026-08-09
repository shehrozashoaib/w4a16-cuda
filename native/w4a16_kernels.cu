#include "w4a16_kernels.cuh"

#define WARP 32

__global__ void w4a16_v1_naive(const unsigned int* __restrict__ qweight,
                               const __half* __restrict__ scales,
                               const __half* __restrict__ zeros,
                               const __half* __restrict__ x,
                               __half* __restrict__ y,
                               int N, int K, int G)
{
    int n = threadIdx.x + blockIdx.x * blockDim.x;
    if (n >= N) return;

    const int K8 = K / 8;
    const int n_groups = K / G;

    float acc = 0.0f;
    for (int kk = 0; kk < K8; ++kk) {
        unsigned int packed = qweight[n * K8 + kk];
        int k0 = kk * 8;
        int g = k0 / G;
        float s = __half2float(scales[n * n_groups + g]);
        float z = __half2float(zeros[n * n_groups + g]);
        for (int j = 0; j < 8; ++j) {
            int q = (packed >> (4 * j)) & 0xF;
            acc += (static_cast<float>(q) - z) * s * __half2float(x[k0 + j]);
        }
    }
    y[n] = __float2half(acc);
}

__global__ void w4a16_v2_warp_row(const unsigned int* __restrict__ qweight,
                                  const __half* __restrict__ scales,
                                  const __half* __restrict__ zeros,
                                  const __half* __restrict__ x,
                                  __half* __restrict__ y,
                                  int N, int K, int G)
{
    const int lane = threadIdx.x % WARP;
    const int warp_id = threadIdx.x / WARP;
    const int warps_per_block = blockDim.x / WARP;
    const int n = blockIdx.x * warps_per_block + warp_id;
    if (n >= N) return;

    const int K8 = K / 8;
    const int n_groups = K / G;

    float acc = 0.0f;
    for (int kk = lane; kk < K8; kk += WARP) {
        unsigned int packed = qweight[n * K8 + kk];
        int k0 = kk * 8;
        int g = k0 / G;
        float s = __half2float(scales[n * n_groups + g]);
        float z = __half2float(zeros[n * n_groups + g]);
        for (int j = 0; j < 8; ++j) {
            int q = (packed >> (4 * j)) & 0xF;
            acc += (static_cast<float>(q) - z) * s * __half2float(x[k0 + j]);
        }
    }

    for (int off = WARP / 2; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, off);
    }

    if (lane == 0) y[n] = __float2half(acc);
}

__global__ void w4a16_v3_int4(const unsigned int* __restrict__ qweight,
                              const __half* __restrict__ scales,
                              const __half* __restrict__ zeros,
                              const __half* __restrict__ x,
                              __half* __restrict__ y,
                              int N, int K, int G)
{
    const int lane = threadIdx.x % WARP;
    const int warp_id = threadIdx.x / WARP;
    const int warps_per_block = blockDim.x / WARP;
    const int n = blockIdx.x * warps_per_block + warp_id;
    if (n >= N) return;

    const int K8 = K / 8;
    const int K4 = K8 / 4;
    const int n_groups = K / G;

    const int4* __restrict__ row4 =
        reinterpret_cast<const int4*>(qweight + static_cast<size_t>(n) * K8);

    float acc = 0.0f;
    for (int i = lane; i < K4; i += WARP) {
        int4 chunk = row4[i];
        unsigned int words[4] = {
            static_cast<unsigned int>(chunk.x), static_cast<unsigned int>(chunk.y),
            static_cast<unsigned int>(chunk.z), static_cast<unsigned int>(chunk.w)
        };
        int base_word = i * 4;

        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            unsigned int packed = words[w];
            int k0 = (base_word + w) * 8;
            int g = k0 / G;
            float s = __half2float(scales[n * n_groups + g]);
            float z = __half2float(zeros[n * n_groups + g]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int q = (packed >> (4 * j)) & 0xF;
                acc += (static_cast<float>(q) - z) * s * __half2float(x[k0 + j]);
            }
        }
    }

    for (int off = WARP / 2; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, off);
    }

    if (lane == 0) y[n] = __float2half(acc);
}

__global__ void w4a16_v4_shared_x(const unsigned int* __restrict__ qweight,
                                  const __half* __restrict__ scales,
                                  const __half* __restrict__ zeros,
                                  const __half* __restrict__ x,
                                  __half* __restrict__ y,
                                  int N, int K, int G)
{
    extern __shared__ __half s_x[];
    for (int t = threadIdx.x; t < K; t += blockDim.x) {
        s_x[t] = x[t];
    }
    __syncthreads();

    const int lane = threadIdx.x % WARP;
    const int warp_id = threadIdx.x / WARP;
    const int warps_per_block = blockDim.x / WARP;
    const int n = blockIdx.x * warps_per_block + warp_id;
    if (n >= N) return;

    const int K8 = K / 8;
    const int K4 = K8 / 4;
    const int n_groups = K / G;

    const int4* __restrict__ row4 =
        reinterpret_cast<const int4*>(qweight + static_cast<size_t>(n) * K8);

    float acc = 0.0f;
    for (int i = lane; i < K4; i += WARP) {
        int4 chunk = row4[i];
        unsigned int words[4] = {
            static_cast<unsigned int>(chunk.x), static_cast<unsigned int>(chunk.y),
            static_cast<unsigned int>(chunk.z), static_cast<unsigned int>(chunk.w)
        };
        int base_word = i * 4;

        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            unsigned int packed = words[w];
            int k0 = (base_word + w) * 8;
            int g = k0 / G;
            float s = __half2float(scales[n * n_groups + g]);
            float z = __half2float(zeros[n * n_groups + g]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int q = (packed >> (4 * j)) & 0xF;
                acc += (static_cast<float>(q) - z) * s * __half2float(s_x[k0 + j]);
            }
        }
    }

    for (int off = WARP / 2; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, off);
    }

    if (lane == 0) y[n] = __float2half(acc);
}
