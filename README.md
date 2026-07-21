# W4A16 Quantized Matmul on Ada

A 4-bit-weight / FP16-activation matrix-multiply kernel for LLM inference,
written in CUDA C++ and benchmarked against PyTorch's cuBLAS FP16 path.

## The claim

At low batch sizes an LLM linear layer is a **GEMV**: every weight is read
exactly once and used for a single multiply-add. Arithmetic intensity is about
0.5 FLOP/byte, against a GPU that needs roughly 40+ FLOP/byte to saturate its
FP32 units. Runtime is therefore set entirely by **bytes moved**, and the
compute units sit idle.

Storing weights in 4 bits instead of 16 moves 4x fewer bytes. The dequantization
work needed to unpack them is close to free, because it runs on units that were
stalled anyway.

The speedup is predicted from a roofline argument before it is measured, not
discovered by tuning.

## Hardware

| | |
|---|---|
| GPU | NVIDIA RTX 4500 Ada Generation (sm_89) |
| SMs | 60 |
| Memory | 24 GiB, 192-bit @ 9 GHz |
| L2 | 48 MiB |
| Theoretical bandwidth | 432.0 GB/s |
| **Measured bandwidth** | **368.9 GB/s** (85.4% of theoretical) |

All results are quoted against the **measured** figure. Quoting against the spec
sheet would understate kernel quality.

## Toolchain

No CUDA Toolkit and no MSVC are installed on this machine (no admin rights).
Kernels are ordinary CUDA C++ compiled at runtime by **NVRTC**, reached through
CuPy's `RawKernel`. Verified working: FP16/FP16x2 arithmetic, WMMA, FP8 (e4m3),
inline PTX `mma.m16n8k16`, `cp.async`, warp shuffles, `dp4a`.

```powershell
# every script runs under this interpreter
C:\Users\shoaibsa\AppData\Local\anaconda3\envs\cudadev\python.exe 04_feature_check.py
```

## Layout

| File | Purpose |
|---|---|
| `cudakit.py` | Shared NVRTC compile wrapper + honest benchmarking harness |
| `00_device_query.py` | Hardware limits |
| `01_vector_add.py` | Toolchain smoke test |
| `02_bandwidth.py` | Measures peak bandwidth — the roofline denominator |
| `03_baseline.py` | PyTorch FP16 baseline, in both cache regimes |
| `04_feature_check.py` | Confirms every CUDA feature the plan depends on |

## Baseline results

FP16 `F.linear`, L2 flushed between iterations, median of 50 runs:

| Shape (K x N) | Batch | Time | GB/s | % peak | TFLOP/s |
|---|---|---|---|---|---|
| 4096 x 11008 | 1 | 0.264 ms | 341.4 | 92.6% | 0.3 |
| 4096 x 11008 | 4 | 0.322 ms | 280.8 | 76.1% | 1.1 |
| 4096 x 11008 | 64 | 0.330 ms | 279.4 | 75.7% | 17.5 |
| 11008 x 4096 | 1 | 0.267 ms | 337.5 | 91.5% | 0.3 |

Two observations that shape the work:

1. **Time is nearly flat from batch 1 to 64** (0.264 -> 0.330 ms) while
   throughput rises from 0.3 to 17.5 TFLOP/s. 64x the arithmetic for 25% more
   time. The layer is comprehensively memory-bound; the compute budget for
   dequantization is already paid for.

2. **cuBLAS is excellent at batch 1 (92.6% of peak) but drops to ~76% at batch
   4-64.** It switches from a dedicated GEMV kernel to a tiled GEMM kernel
   poorly matched to a 4-row problem — note batch=4 is *slower* than batch=1
   despite doing more work. That gap is exploitable headroom beyond the 4x byte
   reduction.

### A benchmarking trap worth documenting

The first version of `03_baseline.py` reported **1721 GB/s — 466% of peak**,
which is physically impossible. A 4096x4096 FP16 weight matrix is 32 MiB and
fits inside this GPU's 48 MiB L2, so after the first call it never touched DRAM
again. The benchmark was measuring cache bandwidth.

Real inference has dozens of layers and gigabytes of weights, so nothing stays
resident. `cudakit.bench()` now flushes L2 between iterations by default.

Optimising against the un-flushed baseline would have meant chasing a target 4x
faster than reality and concluding the kernel was worthless.

## Targets

For `4096 x 11008`, batch 1, against a 0.264 ms baseline:

| | Bytes moved | Time | Speedup |
|---|---|---|---|
| FP16 baseline (measured) | 90.2 MB | 0.264 ms | 1.00x |
| INT4 + group-128 scales (ideal) | 23.3 MB | 0.068 ms | 3.9x |
| **Realistic target** | 23.3 MB | **~0.080 ms** | **~3.3x** |

Goal: **3.0-3.5x at batch 1**, with additional upside at batch 4-64 where the
baseline is weaker.

## Status

- [x] Toolchain without admin rights
- [x] Measured roofline
- [x] Honest baseline, both cache regimes
- [ ] Naive W4A16 GEMV kernel
- [ ] Coalescing + vectorized loads
- [ ] Warp-shuffle reduction
- [ ] `cp.async` double buffering
- [ ] Packaged as an importable module
