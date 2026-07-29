# Setup

The distinctive constraint of this project: it was built on a machine with
**no administrator rights**, so the usual CUDA workflow (`nvcc` + Visual Studio
`cl.exe`) was unavailable. The kernels are written in ordinary CUDA C++ and
compiled **at runtime by NVRTC** through CuPy, which needs no system CUDA
install and no host compiler.

## To run the kernels (no admin required)

1. Create a Python 3.12 environment (conda or venv).
2. Install PyTorch (CUDA 12.8 build) and the rest:

   ```
   pip install torch --index-url https://download.pytorch.org/whl/cu128
   pip install -r requirements.txt
   ```

3. Run the benchmark:

   ```
   python compare.py
   ```

That's the entire runtime dependency. NVRTC (the runtime CUDA compiler) and the
CUDA math libraries arrive as the `nvidia-*-cu12` pip wheels; no CUDA Toolkit is
installed.

### Import order matters

`cudakit.py` imports `torch` before `cupy` on purpose. Both ship their own
`cublas64_12.dll` (different versions); on Windows the first one loaded wins for
the whole process, and getting it backwards makes torch matmuls fail with
`CUBLAS_STATUS_INVALID_VALUE`. Always `import cudakit` first.

## To profile (needs admin, one time)

Nsight Compute reads hardware performance counters, which require:

1. **CUDA Toolkit** (for `ncu`, `nvcc`, cuBLAS):

   ```
   winget install --id Nvidia.CUDA --version 12.9
   ```

2. **GPU performance-counter permission** (one-time admin action): NVIDIA App or
   Control Panel -> System -> Advanced -> Developer -> *Manage GPU Performance
   Counters* -> **Allow access to all users**. Without this, `ncu` fails with
   `ERR_NVGPUCTRPERM`.

After those two one-time steps, profiling runs as a normal user:

```
ncu -k my_gemv -c 2 --section SpeedOfLight --section Occupancy --section WarpStateStats python prof.py
```

## Hardware this was measured on

NVIDIA RTX 4500 Ada Generation (sm_89), 60 SMs, 24 GiB, 48 MiB L2. Measured peak
memory bandwidth 368.9 GB/s (85.4% of the 432 GB/s theoretical).
