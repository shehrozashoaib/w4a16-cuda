"""
02 - Measured peak memory bandwidth.

This produces the single most important number in the whole project: the
bandwidth you can ACTUALLY reach, not the number on the spec sheet. Every
later performance claim is stated as a percentage of this.

Real kernels typically reach 80-90% of theoretical. If you quote your results
against the theoretical number instead of this one, you will understate your
own kernel's quality -- and anyone who knows GPUs will notice.
"""
import cupy as cp

# A pure streaming copy: read one array, write another. No arithmetic at all,
# so runtime is bounded entirely by how fast memory can move.
copy_src = r"""
extern "C" __global__
void stream_copy(const float4* __restrict__ src, float4* __restrict__ dst, int n4)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    // Grid-stride loop: a fixed grid sweeps the whole array.
    for (; i < n4; i += stride) {
        dst[i] = src[i];   // 128-bit loads/stores -> fewest possible transactions
    }
}
"""

stream_copy = cp.RawKernel(copy_src, "stream_copy")


def time_kernel(fn, iters=50, warmup=10):
    """Time a callable with CUDA events, discarding warmup runs."""
    for _ in range(warmup):
        fn()
    start, end = cp.cuda.Event(), cp.cuda.Event()
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return cp.cuda.get_elapsed_time(start, end) / iters  # ms


BYTES = 512 * 1024**2          # 512 MiB per buffer -- far larger than L2
N = BYTES // 4                 # float32 elements
N4 = N // 4                    # float4 elements

src = cp.zeros(N, dtype=cp.float32)
dst = cp.empty_like(src)

props = cp.cuda.runtime.getDeviceProperties(0)
sm_count = props["multiProcessorCount"]

threads = 256
blocks = sm_count * 32         # enough waves to saturate the memory system

ms = time_kernel(lambda: stream_copy((blocks,), (threads,), (src, dst, N4)))

# A copy touches each byte twice: once read, once written.
moved = 2 * BYTES
gbps = moved / (ms * 1e-3) / 1e9

theoretical = props["memoryClockRate"] * 1e3 * 2 * (props["memoryBusWidth"] / 8) / 1e9

print(f"Buffer size    : {BYTES / 1024**2:.0f} MiB each")
print(f"Launch config  : {blocks} blocks x {threads} threads")
print(f"Time           : {ms:.3f} ms")
print()
print(f"Theoretical BW : {theoretical:7.1f} GB/s")
print(f"MEASURED BW    : {gbps:7.1f} GB/s   <-- use THIS as your roofline")
print(f"Efficiency     : {gbps / theoretical * 100:5.1f}% of theoretical")
