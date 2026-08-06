# Native CUDA/C++ Build

The original project used Python only as the host harness: CUDA C++ kernel
source lived inside `v1.py` through `v4.py` and was compiled at runtime with
NVRTC/CuPy.

This directory contains the native CUDA/C++ version:

- `w4a16_kernels.cuh`: declarations and shared constants.
- `w4a16_kernels.cu`: v1-v4 CUDA kernels as normal compiled symbols.
- `bench_w4a16.cu`: C++/CUDA benchmark and correctness harness.
- `build_native.ps1`: Windows build script using Visual Studio Build Tools and
  `nvcc`.

Build:

```powershell
powershell -ExecutionPolicy Bypass -File native\build_native.ps1
```

Run a quick smoke test:

```powershell
build\native\bench_w4a16.exe --N=256 --K=512 --iters=5 --warmup=2
```

Run a real benchmark shape:

```powershell
build\native\bench_w4a16.exe --N=4096 --K=4096 --iters=10 --warmup=3
```

Representative output on the RTX 4500 Ada:

```text
native W4A16 benchmark: N=4096 K=4096 G=128
implementation        rel_err         ms       GB/s    speedup
cuBLAS FP16                 -     0.1260      266.5       1.00
v1 naive             2.01e-04     0.1833       48.7       0.69
v2 warp/row          2.01e-04     0.0440      202.8       2.86
v3 int4              2.01e-04     0.0666      134.2       1.89
v4 shared-x          2.01e-04     0.0440      202.8       2.86
```

Notes:

- The native harness generates random FP16 weights, quantizes them on the CPU,
  checks each kernel against a CPU dequantized GEMV reference, and times with
  CUDA events.
- It flushes L2 between timed iterations so the timing methodology matches the
  Python benchmark harness.
- The Python files remain useful for rapid experiments, tokenizer/model work,
  and Nsight scripting. The native files are the cleaner compiled CUDA path.
