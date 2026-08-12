# Accel-Sim cross-check

Independent validation of this project's scheduling conclusion, using
[Accel-Sim](https://github.com/accel-sim/accel-sim-framework) — the
trace-driven GPU simulator from Aamodt and Rogers' groups, built on GPGPU-Sim.

## Why

This project's own mechanistic model concluded that **warp scheduling policy
has no effect on W4A16 decode**, because some throughput resource is always
saturated and warp *selection* cannot change the rate of a full pipe. That
conclusion rested entirely on a model written by the same person making the
claim — which is its weakness.

Accel-Sim tests the identical question on a far more detailed model built by
someone else.

## Result

Same trace (v2 kernel, K=512, N=512), only the simulated scheduler varied:

| scheduler | cycles | IPC | occupancy |
|---|---:|---:|---:|
| `lrr` (loose round-robin) | 9,479 | 420.6 | 23.29% |
| `gto` (greedy-then-oldest) | 9,496 | 419.9 | 23.17% |
| `rrr` | 10,019 | 397.9 | 22.59% |

Instruction count was identical across all three (3,986,944), confirming the
workload was fixed and only the hardware changed.

**`lrr` and `gto` — the two mainstream policies — differ by 0.18%.**

Side by side with this project's own model:

| | policy effect on v2 |
|---|---|
| mechanistic model (`warp_sched_sim.py`) | 0.985x → **1.5%** |
| Accel-Sim (`lrr` vs `gto`) | 0.998x → **0.18%** |

Two independently written simulators agree that scheduling policy does not
matter for this workload. The mechanistic model, if anything, slightly
*over*-estimated the effect.

## Honest caveats

**`rrr` is 5.7% slower** than `lrr` — more than either model's headline. It is
a less standard policy, so it does not undermine the `lrr`/`gto` agreement, but
the full spread is 0.18% between mainstream schedulers and 5.7% including
`rrr`. Both numbers belong in any writeup.

**Occupancy reads 23%, not the 89% measured on Ada.** This trace uses K=512,
N=512 — deliberately tiny, to keep trace size manageable. There is not enough
work to fill the machine. Conclusions from this sweep are about *relative*
scheduler behaviour, not absolute occupancy.

**The simulated GPU is Ampere, not Ada.** See below.

**The project's own `bottleneck_adaptive` policy was NOT tested here.** Only
GPGPU-Sim's built-in schedulers were swept. Implementing the adaptive policy in
GPGPU-Sim's C++ is described below and remains open work.

## The Ada limitation, measured rather than assumed

Accel-Sim's newest validated configurations are Ampere:

```
SM2_GTX480  SM3_KEPLER_TITAN  SM6_TITANX
SM7_GV100   SM7_QV100  SM7_TITANV        <- Volta
SM75_RTX2060  SM75_RTX2060_S             <- Turing
SM80_A100  SM86_RTX3070                  <- Ampere, newest
```

There is no SM89. And the limitation is deeper than a missing config file —
tracing kernels compiled for the real hardware and feeding them in produces:

```
-binary version = 89
unsupported binary version: 89
```

**Accel-Sim cannot decode Ada SASS at all.** The workaround is to compile for
`sm_86`, which makes the experiment internally consistent (Ampere instructions
on an Ampere machine model) at the cost of no longer being this machine's
hardware.

This is the empirical justification for building a separate mechanistic model
calibrated against Nsight on Ada: the established tool does not support the
target architecture.

## Pipeline

```
   your .cu file
        |  nvcc -gencode arch=compute_86,code=sm_86
        v
   binary
        |  LD_PRELOAD=tracer_tool.so ./binary
        v                     ^
   traces/                    +-- NVBit injects itself before CUDA loads
   (every executed                and intercepts the driver
    instruction)
        |  post-traces-processing
        v
   .traceg + kernelslist.g
        |  accel-sim.out -trace ... -config ... -gpgpu_scheduler X
        v
   simulated cycles + microarchitecture stats
```

## Scripts

| script | purpose |
|---|---|
| `build_accelsim.sh` | build GPGPU-Sim + Accel-Sim |
| `build_tracer.sh` | download NVBit and build the tracer |
| `trace_kernel.sh` | compile the native benchmark and check it runs |
| `retrace_sm86.sh` | recompile for sm_86 and trace (the Ada workaround) |
| `run_sim.sh` | post-process traces and simulate |
| `sched_sweep.sh` | the scheduler sweep above |

## Setup notes (WSL2, Ubuntu 24.04, no admin beyond apt)

Packages beyond the obvious, each of which caused a failure:

| package | failure it fixes |
|---|---|
| `xutils-dev` | `makedepend: command not found` (error 127) |
| `libgl1-mesa-dev` | `cannot find -lGL` at final link |
| `cuda-nvdisasm-12-4` | `ERROR: nvdisasm not found on PATH` during tracing |

Install CUDA **without** the `cuda-toolkit-12-4` meta-package: it pulls in
Nsight Systems, which depends on `libtinfo5`, removed in Ubuntu 24.04. Install
`cuda-compiler-12-4 cuda-cudart-dev-12-4 cuda-driver-dev-12-4
cuda-libraries-dev-12-4 cuda-nvdisasm-12-4` instead.

GPGPU-Sim compiled cleanly against **GCC 13.3 and CUDA 12.4** with no source
changes, despite being primarily tested on older toolchains.

Two path traps that produce misleading errors:

- `accel-sim.out` must run with `setup_environment.sh` sourced. It links
  against GPGPU-Sim's *own* `libcudart.so`; without the right
  `LD_LIBRARY_PATH` it loads the real CUDA runtime and dies with
  `undefined symbol: _ZTI10shd_warp_t`.
- The kernel list must sit **in the same directory as the `.traceg` files**.
  Trace paths resolve relative to the list, so a misplaced list yields
  `unsupported binary version: 0` — it is reading a file that is not there.

## Open work: implementing a custom scheduler

GPGPU-Sim's schedulers live in
`gpu-simulator/gpgpu-sim/src/gpgpu-sim/shader.h`. Every scheduler derives from
`scheduler_unit` and implements one pure-virtual method:

```cpp
virtual void order_warps() = 0;    // shader.h:449
```

Existing implementations: `lrr_scheduler` (:493), `rrr_scheduler` (:512),
`gto_scheduler` (:531), `oldest_scheduler` (:550),
`two_level_active_scheduler` (:569), `swl_scheduler` (:620).

To add one:

1. Declare a class in `shader.h` deriving from `scheduler_unit`, implementing
   `order_warps()`, which sorts `m_next_cycle_prioritized_warps`.
2. Implement it in `shader.cc`.
3. Add a `CONCRETE_SCHEDULER_*` enum value and register the config string in
   the dispatch at `shader.cc:193-223`.
4. Rebuild, then run with `-gpgpu_scheduler yourname`.

Porting this project's `bottleneck_adaptive` policy into that structure would
let it be evaluated on the same detailed model as the built-in schedulers,
rather than only in this project's own simplified one. That is the honest test
of whether the policy has merit, and it has not been done.
