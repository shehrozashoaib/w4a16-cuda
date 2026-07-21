"""
04 - Confirm every CUDA feature this project will need actually compiles.

Run once after any environment change. Cheap insurance: it is much better to
learn in week 1 that tensor-core intrinsics do not compile than in week 3.
"""
import cudakit

cudakit.describe()
print()

TESTS = {
    "half arithmetic (cuda_fp16.h)": r"""
#include <cuda_fp16.h>
extern "C" __global__ void k(const __half* a, const __half* b, __half* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = __hadd(a[i], b[i]);
}""",

    "half2 vectorised": r"""
#include <cuda_fp16.h>
extern "C" __global__ void k(const __half2* a, const __half2* b, __half2* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = __hmul2(a[i], b[i]);
}""",

    "tensor core WMMA (mma.h)": r"""
#include <mma.h>
using namespace nvcuda;
extern "C" __global__ void k(const __half* a, const __half* b, float* c) {
    wmma::fragment<wmma::matrix_a, 16,16,16, __half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16,16,16, __half, wmma::col_major> fb;
    wmma::fragment<wmma::accumulator, 16,16,16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    wmma::load_matrix_sync(fa, a, 16);
    wmma::load_matrix_sync(fb, b, 16);
    wmma::mma_sync(acc, fa, fb, acc);
    wmma::store_matrix_sync(c, acc, 16, wmma::mem_row_major);
}""",

    "FP8 e4m3 (Ada sm_89)": r"""
#include <cuda_fp8.h>
extern "C" __global__ void k(const __nv_fp8_e4m3* a, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = float(a[i]);
}""",

    "inline PTX mma.m16n8k16": r"""
extern "C" __global__ void k(unsigned* A, unsigned* B, float* D) {
    float d[4] = {0,0,0,0};
    asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[0]), "r"(B[1]));
    D[threadIdx.x] = d[0];
}""",

    "cp.async pipelined copy": r"""
extern "C" __global__ void k(const float* g, float* out) {
    __shared__ float s[32];
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&s[threadIdx.x]));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(addr), "l"(g + threadIdx.x));
    asm volatile("cp.async.commit_group;\n");
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();
    out[threadIdx.x] = s[threadIdx.x];
}""",

    "warp shuffle reduction": r"""
extern "C" __global__ void k(const float* in, float* out) {
    float v = in[threadIdx.x];
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffff, v, off);
    if (threadIdx.x == 0) out[0] = v;
}""",

    "dp4a INT8 dot product": r"""
extern "C" __global__ void k(const int* a, const int* b, int* c) {
    c[threadIdx.x] = __dp4a(a[threadIdx.x], b[threadIdx.x], 0);
}""",
}

fails = []
for label, src in TESTS.items():
    try:
        cudakit.compile_kernel(src, "k")
        print(f"  OK    {label}")
    except Exception as e:
        fails.append(label)
        print(f"  FAIL  {label}")
        for line in str(e).strip().splitlines()[:4]:
            print(f"          {line}")

print()
if fails:
    print(f"{len(fails)} FAILED: {', '.join(fails)}")
else:
    print("All features available. Nothing in the project plan is blocked.")
