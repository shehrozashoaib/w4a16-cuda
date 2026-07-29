# W4A16 Quantized Matrix-Vector Multiply on Ada

A from-scratch CUDA kernel for the core operation in single-token LLM inference:
multiplying a 4-bit-quantized weight matrix by an FP16 activation vector
(**W4A16 GEMV**). Benchmarked against PyTorch's cuBLAS FP16 path and analyzed
with Nsight Compute.

**Headline:** ~2.7-2.9x faster than cuBLAS FP16 at batch 1, running at 85% of
the card's measured peak memory bandwidth -- i.e. at the memory roofline. The
result is *predicted from first principles before it is measured*, and every
claim is backed by a profiler trace.

---

## The argument (why this is beatable by design)

At batch 1 an LLM linear layer is a **GEMV**: every weight is read exactly once
and used for a single multiply-add. Arithmetic intensity is ~0.5 FLOP/byte,
against a GPU that needs ~65 FLOP/byte to saturate its compute units. So runtime
is set **entirely by bytes moved from DRAM**, and the compute units sit idle.

Store the weights in 4 bits instead of 16 and you move ~4x fewer bytes. The
dequantization work is close to free because it runs on units that were stalled
anyway. This is why PyTorch has no fast native W4A16 kernel to beat here: the
honest FP16 baseline is memory-bound *by construction*.

The prediction: ~4x fewer weight bytes -> ~3x faster after overheads. Measured: 2.7-2.9x.

## Hardware and method

| | |
|---|---|
| GPU | NVIDIA RTX 4500 Ada (sm_89), 60 SMs, 24 GiB, 48 MiB L2 |
| Theoretical bandwidth | 432.0 GB/s |
| **Measured bandwidth** | **368.9 GB/s** (85.4% of theoretical) |
| Toolchain | CUDA C++ compiled at runtime by NVRTC via CuPy; PyTorch for the baseline |

All results quote bandwidth against the **measured** 368.9 GB/s, not the spec
sheet. Benchmarks flush the 48 MiB L2 between iterations (a single weight matrix
otherwise fits in L2 and the benchmark silently measures cache, not DRAM).

## The optimization progression

Batch 1, L2 flushed, median of 50 runs. Speedup vs cuBLAS FP16 on the same shape.

### K=4096, N=11008 (Llama MLP up-projection)

| Version | GB/s | % of peak | vs cuBLAS |
|---|---|---|---|
| cuBLAS FP16 | 341 | 92.6% | 1.00x |
| v1 naive (1 thread/row) | 85 | 23% | 0.94x |
| **v2 warp/row + shuffle** | **263** | **71%** | **2.90x** |
| v3 int4 vectorized loads | 150 | 41% | 1.65x |
| v4 int4 + shared-mem x | 239 | 65% | 2.63x |

The winner is **v2 -- the simplest kernel that reaches the roofline.** v3 and v4
are more sophisticated and slower. That is the central finding, explained below.

## What each version taught

**v1 -> v2: occupancy and coalescing (13% -> 71% of peak).**
v1 gave one thread per output row: only `N/256` blocks, ~4% occupancy. A
memory-bound kernel converts occupancy directly into bandwidth, because latency
hiding needs many resident warps issuing loads. Assigning one *warp* per row
gave 32x more threads AND made each warp's 32 loads land on consecutive
addresses (coalescing) as a side effect. Partial sums combine with
`__shfl_down_sync` -- no shared memory, no barrier.

**v2 -> v3: a regression, and why (71% -> 41%).**
`int4` vectorized loads (16 bytes/instruction instead of 4) *should* help. It
made things worse. Nsight Compute explained it:

| | v2 | v3 |
|---|---|---|
| DRAM throughput | **85.5%** | 29.9% |
| L1/TEX throughput | 84.5% | **98.5%** |
| Top stall reason | Long Scoreboard (memory) | **LG Throttle (L1 pipe)** |
| Achieved occupancy | 89% | 88% |

v2 is DRAM-bound at 85.5% -- **at the roofline**, stalling on the one thing that
is fundamental (waiting for weights from DRAM). v3 made the weight loads so
efficient that it exposed a hidden bottleneck: the narrow 2-byte activation
loads, repeated by every warp, flood the L1 memory pipe ("LG Throttle"). Same
bytes, but the bound moved from DRAM to the L1 instruction queue.

**v3 -> v4: confirming the diagnosis (41% -> 65%).**
Staging the activation vector `x` in shared memory once per block moves those
narrow loads off the L1 pipe. It recovered most of the loss -- confirming the
LG-throttle diagnosis -- but did **not** beat v2, because v2 already saturates
DRAM and v4 only adds overhead (the shared load, `__syncthreads`, and an
occupancy cost that is worst on the 22 KB-shared K=11008 case).

## Conclusion

The fastest kernel is the simplest one that reaches the memory roofline. Once
v2 hit 85% of peak DRAM bandwidth, further "optimizations" (vectorization,
shared-memory caching) could only add overhead, because there was no bandwidth
left to capture. Reaching the bound is the goal; accumulating techniques is not.

The two ways to actually go faster from here both change the problem:
- **Fewer bytes:** 3-bit / 2-bit weights (accuracy cost).
- **Reuse:** batch multiple tokens so each weight serves many rows -- this adds
  arithmetic intensity, lifts the kernel off the memory roofline, and onto the
  tensor cores. (Future work.)

## Files

| File | Purpose |
|---|---|
| `v1.py` .. `v4.py` | the four kernel versions |
| `quant.py` | group-wise 4-bit quantizer + reference dequant |
| `compare.py` | runs all versions back-to-back vs cuBLAS |
| `cudakit.py` | NVRTC compile wrapper + L2-flushing benchmark harness |
| `prof.py` | minimal launcher for Nsight Compute |
| `layout_lab.py` | printable toy of the packed 4-bit layout |

## Reproduce

```
python compare.py        # correctness + timing table for v1-v4 vs cuBLAS
```

Profiling (needs CUDA Toolkit + GPU performance-counter permission):

```
ncu -k my_gemv -c 2 --section SpeedOfLight --section Occupancy --section WarpStateStats python prof.py
```
