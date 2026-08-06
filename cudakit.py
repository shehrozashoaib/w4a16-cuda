"""
cudakit - shared foundation for the project.

Two jobs:

  1. Compile CUDA C++ through NVRTC with the right include paths. The CUDA
     headers arrive via pip wheels rather than a system CUDA install, so they
     are scattered across site-packages/nvidia/*/include and NVRTC has to be
     told where they are. Centralised here so no kernel file has to care.

  2. Benchmark honestly. `bench()` flushes L2 between iterations by default,
     because this GPU has a 48 MiB L2 and most single weight matrices fit
     inside it -- benchmarking without a flush silently measures cache
     bandwidth and overstates performance by up to 4x.

Import this instead of using cupy.RawKernel directly.
"""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import uuid
import warnings

# ---------------------------------------------------------------------------
# IMPORT ORDER IS LOAD-BEARING. Do not reorder these two imports.
#
# PyTorch bundles cuBLAS 12.8 in torch\lib; the nvidia-cublas-cu12 wheel that
# CuPy uses ships 12.9. On Windows, LoadLibrary resolves by base name, so
# whichever package loads cublas64_12.dll FIRST wins for the whole process --
# and the loser then issues calls against a handle built by a version it does
# not match. Symptom: torch matmuls fail with CUBLAS_STATUS_INVALID_VALUE, but
# only when CuPy happened to be imported first.
#
# Importing torch here pins its cuBLAS as the process-wide one no matter what
# order a script imports things in. Torch must win: it is the benchmark
# baseline and has to be trustworthy. CuPy is used only for NVRTC compilation,
# kernel launches and device memory, none of which touch cuBLAS.
# ---------------------------------------------------------------------------
import torch  # noqa: F401  (imported for its side effect on DLL load order)


def _patch_tempfile_mkdtemp_on_windows() -> None:
    """Avoid Windows ACLs that make tempfile-created dirs unreadable to Python.

    Some Windows/conda combinations create `tempfile.mkdtemp()` directories that
    immediately deny writes inside the directory. CuPy/NVRTC relies on
    TemporaryDirectory during compilation, so route mkdtemp through normal
    Path.mkdir, which preserves the parent directory's usable ACLs.
    """
    if os.name != "nt" or getattr(tempfile, "_cuda_accel_patch", False):
        return

    def mkdtemp(suffix=None, prefix=None, dir=None):  # noqa: A002 - stdlib API
        suffix = "" if suffix is None else suffix
        prefix = "tmp" if prefix is None else prefix
        root = Path(tempfile.gettempdir() if dir is None else dir)
        for _ in range(100):
            path = root / f"{prefix}{uuid.uuid4().hex}{suffix}"
            try:
                path.mkdir()
                return str(path)
            except FileExistsError:
                continue
        raise FileExistsError("could not create a unique temporary directory")

    tempfile.mkdtemp = mkdtemp
    tempfile._cuda_accel_patch = True


_patch_tempfile_mkdtemp_on_windows()

# CuPy warns that CUDA_PATH is unset. It is unset deliberately: there is no
# system CUDA install, and the headers/libs come from pip wheels which CuPy's
# pathfinder locates on its own. The warning is cosmetic and everything works,
# so it is silenced here rather than papered over with a bogus CUDA_PATH.
warnings.filterwarnings("ignore", message="CUDA path could not be detected")

import cupy as cp  # noqa: E402

# --------------------------------------------------------------------------
# Include paths
# --------------------------------------------------------------------------

def _discover_includes() -> list[str]:
    """CUDA headers from the pip wheels.

    cuda_runtime  -> cuda_fp16.h, cuda_fp8.h, mma.h, ...
    cuda_nvcc     -> crt/*.h, which mma.h includes internally
    """
    import nvidia
    base = os.path.dirname(nvidia.__file__)
    found = []
    for pkg in ("cuda_runtime", "cuda_nvcc"):
        d = os.path.join(base, pkg, "include")
        if os.path.isdir(d):
            found.append(d)
    if not found:
        raise RuntimeError(
            "No CUDA headers found. Expected pip packages "
            "nvidia-cuda-runtime-cu12 and nvidia-cuda-nvcc-cu12."
        )
    return found


INCLUDE_DIRS = _discover_includes()

# --use_fast_math is deliberately NOT on by default: it changes numerics, and
# this project's whole credibility rests on matching the FP16 baseline. Opt in
# per-kernel if you ever want it, and re-check accuracy when you do.
BASE_OPTIONS: tuple[str, ...] = tuple(f"-I{d}" for d in INCLUDE_DIRS) + (
    "-std=c++17",
    # Line-number metadata so Nsight Compute can attribute stalls to source lines
    # (the GUI "Source" page). Performance-neutral: -lineinfo adds debug info
    # WITHOUT disabling optimization -- unlike -G (full debug), which cripples it.
    # Never use -G for a kernel you intend to benchmark.
    "--generate-line-info",
)


def compile_kernel(source: str, name: str, extra_options: tuple[str, ...] = ()) -> cp.RawKernel:
    """Compile one __global__ function and return a launchable kernel."""
    k = cp.RawKernel(source, name, options=BASE_OPTIONS + extra_options, backend="nvrtc")
    k.compile()          # fail loudly here, not at first launch
    return k


def compile_module(source: str, extra_options: tuple[str, ...] = ()) -> cp.RawModule:
    """Compile a translation unit containing several kernels."""
    m = cp.RawModule(code=source, options=BASE_OPTIONS + extra_options, backend="nvrtc")
    m.compile()
    return m


# --------------------------------------------------------------------------
# Device facts
# --------------------------------------------------------------------------

_props = cp.cuda.runtime.getDeviceProperties(0)

DEVICE_NAME = _props["name"].decode()
SM_COUNT = _props["multiProcessorCount"]
L2_BYTES = _props["l2CacheSize"]
SHARED_PER_SM = _props["sharedMemPerMultiprocessor"]
COMPUTE_CAP = (_props["major"], _props["minor"])

THEORETICAL_GBPS = _props["memoryClockRate"] * 1e3 * 2 * (_props["memoryBusWidth"] / 8) / 1e9

# Measured by 02_bandwidth.py. Quote results against THIS, not the spec sheet.
PEAK_GBPS = 368.9


# --------------------------------------------------------------------------
# Benchmarking
# --------------------------------------------------------------------------

# Buffer larger than L2; writing it evicts whatever was resident.
_flush_buf = cp.empty(int(L2_BYTES * 1.5) // 4, dtype=cp.float32)


def bench(fn, iters: int = 50, warmup: int = 15, flush_l2: bool = True) -> float:
    """Median per-call time in milliseconds.

    Every iteration gets its own event pair so the L2 flush can sit between
    iterations without being timed. Median, not mean: occasional scheduler
    hiccups skew a mean upward and make results irreproducible.

    flush_l2=False measures the cache-resident case. That is sometimes worth
    knowing, but it is never the number you report.
    """
    for _ in range(warmup):
        fn()
    cp.cuda.runtime.deviceSynchronize()

    starts = [cp.cuda.Event() for _ in range(iters)]
    ends = [cp.cuda.Event() for _ in range(iters)]

    for i in range(iters):
        if flush_l2:
            _flush_buf.fill(0)
        starts[i].record()
        fn()
        ends[i].record()

    cp.cuda.runtime.deviceSynchronize()
    times = sorted(cp.cuda.get_elapsed_time(s, e) for s, e in zip(starts, ends))
    return times[len(times) // 2]


def report(label: str, ms: float, bytes_moved: int, flops: int | None = None,
           baseline_ms: float | None = None) -> None:
    """One consistently-formatted result line."""
    gbps = bytes_moved / (ms * 1e-3) / 1e9
    line = f"{label:<34} {ms:8.4f} ms  {gbps:7.1f} GB/s  {gbps / PEAK_GBPS * 100:5.1f}% peak"
    if flops:
        line += f"  {flops / (ms * 1e-3) / 1e12:6.1f} TFLOP/s"
    if baseline_ms:
        line += f"  {baseline_ms / ms:5.2f}x"
    print(line)


def describe() -> None:
    print(f"{DEVICE_NAME}  (sm_{COMPUTE_CAP[0]}{COMPUTE_CAP[1]})")
    print(f"  SMs {SM_COUNT} | L2 {L2_BYTES/1024**2:.0f} MiB | shared/SM {SHARED_PER_SM/1024:.0f} KiB")
    print(f"  bandwidth: {PEAK_GBPS:.1f} GB/s measured / {THEORETICAL_GBPS:.1f} GB/s theoretical")
    print(f"  NVRTC {'.'.join(map(str, cp.cuda.nvrtc.getVersion()))}")
