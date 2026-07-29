"""
v4 - v3 (int4 loads) + activations x staged in shared memory.

The profiler showed v3 was not DRAM-bound (30%) but bottlenecked on the L1
memory pipe (98%), stalling on "LG Throttle": too many narrow global loads.
Most of those are the scalar 2-byte x[k] reads, repeated by every warp.

Fix: load x into shared memory ONCE per block; all 8 warps then read it from
the shared-memory pipe instead of hammering the global/L1 pipe.

WATCH: shared memory costs occupancy. K=11008 needs 22 KB/block, which may cap
blocks-per-SM and claw back some of the win. That trade-off is the thing to
read in the next profile.
"""

LABEL = "v4 int4 + shared-mem x"
ROWS_PER_BLOCK = 8
SHARED_X = True          # tells the harness to launch with shared_mem = K*2 bytes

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
    // ---- NEW: stage x into shared memory, once per block ----
    extern __shared__ __half s_x[];
    for (int t = threadIdx.x; t < K; t += blockDim.x)
        s_x[t] = x[t];
    __syncthreads();                     // all loads done before any read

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
                acc += (static_cast<float>(q) - z) * s * __half2float(s_x[k0+j]);
            }
        }
    }

    // reduction (unchanged from v2/v3)
    for (int off = WARP/2; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffff, acc, off);

    if (lane == 0) y[n] = __float2half(acc);
}
"""
