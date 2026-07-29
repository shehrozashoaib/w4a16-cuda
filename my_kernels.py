"""
my_kernels.py - your kernels. Write them here.

Validate with:
    C:\\Users\\shoaibsa\\AppData\\Local\\anaconda3\\envs\\cudadev\\python.exe run_mine.py

The runner reads ENTRY, THREADS and ROWS_PER_BLOCK from this file, so if you
change the launch shape (you will, for v2), change it here and the runner
follows automatically.
"""

# Name of the __global__ function the runner should launch.
ENTRY = "my_gemv"

# Threads per block.
THREADS = 256

# How many output rows one BLOCK is responsible for.
#   v1 (one thread per row): a 256-thread block covers 256 rows -> 256
#   v2 (one warp per row)  : a 256-thread block has 8 warps      -> 8
# The runner computes: blocks = ceil(N / ROWS_PER_BLOCK)
ROWS_PER_BLOCK = 8      # v2/v3: one warp per row, 8 warps per 256-thread block

# The runner launches whatever ACTIVE points at. Flip this to test a version.
# (defined at the bottom, after the kernels)


V1 = r"""
#include <cuda_fp16.h>

extern "C" __device__ int printf(const char*, ...);

// ---------------------------------------------------------------------------
// Inputs
//   qweight [N, K/8] uint32  eight 4-bit weights per word, low nibble = low k
//   scales  [N, K/G] half    one scale per group of G weights
//   zeros   [N, K/G] half    matching zero-points
//   x       [K]      half    activations
//   y       [N]      half    output   <- you write this
//
//   dequantized weight = (q - zero) * scale
//
// Reminders
//   row-major:  A[row][col]  ==  A[row * ncols + col]
//   K  = weights per row          K/8 = uint32 words per row
//   k  = a weight index           kk  = a word index
//   nibble j of a word:  (packed >> (4*j)) & 0xF
// ---------------------------------------------------------------------------

extern "C" __global__
void my_gemv(const unsigned int* __restrict__ qweight,
             const __half*       __restrict__ scales,
             const __half*       __restrict__ zeros,
             const __half*       __restrict__ x,
             __half*             __restrict__ y,
             int N, int K, int G)
{
    int n = threadIdx.x+blockIdx.x*blockDim.x;
    if (n>=N) return;
    const int K8 = K/8;
    const int n_groups = K/G;
    // Print the setup once, from a single thread.
    if (n == 0) {
        printf("[setup] N=%d K=%d G=%d  ->  K8=%d  n_groups=%d\n",
               N, K, G, K8, n_groups);
        printf("[setup] g must be in 0..%d\n", n_groups - 1);
    }
    float acc = 0.0f;
    for (int kk=0;kk<K8;++kk) {
        unsigned int packed = qweight[n*K8 + kk];
        unsigned int k0 = kk*8;
        const int g = k0 / G;;
        const float s = __half2float(scales[n*n_groups+g]);
        const float z = __half2float(zeros[n*n_groups+g]);
        // What is this thread actually computing on each word?
        if (n == 0 && kk<3) {
            printf("  kk=%d  k0=%2u  g=%d  ->  scales[%d]  s=%+.6f  z=%+.1f\n",
                   kk, k0, g, n*n_groups+g, s, z);
        }
        for (int j = 0;j<8; ++j){
            int q = (packed>>(4*j))&0xF;
            acc+=(static_cast<float>(q)-z)*s*__half2float(x[k0+j]);
        }
    }
    if (n == 0) printf("[result] y[0] = %+.6f\n", acc);
    y[n] = __float2half(acc);
}
"""


# ---------------------------------------------------------------------------
# v2 - one WARP per output row.
#
# The 32 lanes of a warp split one row's 512 words between them (lane l does
# words l, l+32, l+64, ...). This gives 32x more threads (occupancy) AND makes
# each warp's 32 loads land on consecutive addresses (coalescing), for free.
# The 32 partial sums combine with a __shfl_down_sync tree -- no shared memory,
# no __syncthreads, because a warp is already in lockstep.
#
# Launch with ROWS_PER_BLOCK = 8 (a 256-thread block = 8 warps = 8 rows).
# ---------------------------------------------------------------------------
V2 = r"""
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
    const int n = blockIdx.x * warps_per_block + warp_id;   // row this warp owns
    if (n >= N) return;                                     // warp-uniform: safe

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

    // reduce 32 partial sums into lane 0
    for (int off = WARP/2; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffff, acc, off);

    if (lane == 0) y[n] = __float2half(acc);
}
"""


# ---------------------------------------------------------------------------
# v3 - v2 with VECTORIZED (int4) loads.
#
# Each lane loads four consecutive words (16 bytes) per instruction instead of
# one (4 bytes), by viewing the row as an array of int4. Same coalescing (32
# lanes x 16 B = 512 contiguous bytes = 16 sectors, fully used), but 1/4 the
# load instructions and deeper memory-level parallelism.
#
# g is recomputed per WORD, not per chunk: a 32-weight chunk straddles two
# groups when G < 32 (e.g. the G=16 validation case), so hoisting the scale
# lookup would silently break the tiny test.
#
# Launch with ROWS_PER_BLOCK = 8 (unchanged from v2).
# ---------------------------------------------------------------------------
V3 = r"""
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

    const int K8 = K / 8;          // words per row
    const int K4 = K8 / 4;         // int4 chunks (4 words each) per row
    const int n_groups = K / G;

    // view this row's words as 128-bit chunks (safe: K8 is a multiple of 4)
    const int4* __restrict__ row4 =
        reinterpret_cast<const int4*>(qweight + (size_t)n * K8);

    float acc = 0.0f;

    for (int i = lane; i < K4; i += WARP) {
        int4 chunk = row4[i];                    // one 16-byte load = 4 words
        unsigned int words[4] = {
            (unsigned int)chunk.x, (unsigned int)chunk.y,
            (unsigned int)chunk.z, (unsigned int)chunk.w
        };
        int base_word = i * 4;

        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            unsigned int packed = words[w];
            int k0 = (base_word + w) * 8;
            int g  = k0 / G;                      // per word -- correct for any G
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


# Which kernel the runner compiles and launches. Change this line to switch.
ACTIVE = V3