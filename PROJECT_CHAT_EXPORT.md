# Project Chat Export: Quantized GEMV to Warp Scheduling Simulator

## Context

This project started as a CUDA kernel optimization effort for W4A16-style LLM
GEMV inference. The early focus was on comparing custom kernels against FP16
baseline behavior, understanding where speedups came from, and deciding whether
the project had enough research depth for a PhD application portfolio.

The project then shifted toward a more hardware-oriented direction: building a
focused warp-scheduling simulator for quantized LLM GEMV kernels, calibrated
against real CUDA/Nsight behavior from the earlier kernels.

## User Rule

The user wants to learn how to build, diagnose, and improve kernels. Going
forward, CUDA kernel code should not be directly written by the assistant unless
the user explicitly asks for it. Simulator, tooling, notes, benchmarking, and
analysis support are acceptable.

## Kernel Background

The project currently reasons about three main kernel shapes:

- `v2`: one warp per output row, packed W4 weight loads, repeated `x` loads,
  shuffle reduction.
- `v3`: vectorized `int4` weight loads, fewer weight-load instructions, but
  heavier pressure from repeated `x` loads.
- `v4`: stages `x` through shared memory to reduce repeated L1/TEX pressure,
  but pays staging, synchronization, and occupancy costs.

The important lesson so far:

- `v3` can reduce some instruction overhead but increases L1/TEX pressure.
- `v4` can reduce LG throttle, but may lose eligible warps and become limited by
  dependency or occupancy effects.
- The strongest project story is not simply "faster kernel"; it is explaining
  the hardware tradeoff and testing scheduling policies.

## Current Project Direction

The current goal is:

> Build a focused warp-scheduling simulator for quantized LLM GEMV kernels,
> calibrate it against Nsight-style bottlenecks, and use it to test alternative
> scheduling strategies.

This is not intended to be a cycle-accurate NVIDIA GPU simulator. It is a
research scaffold for a specific workload and a specific set of bottlenecks.

## Why Not Accel-Sim or GPGPU-Sim Right Now?

Accel-Sim and GPGPU-Sim are stronger if the goal is high-fidelity GPU simulation
or serious architecture research infrastructure. They are not bad tools.

They are awkward for this 3-week project because:

- setup/debugging cost can be high,
- modern Ada GPU support may be difficult,
- experiments can be slow,
- the project could become mostly about installing and modifying a large
  simulator,
- the user needs a focused, explainable project quickly.

The custom simulator is less realistic, but it is fast, teachable, controllable,
and directly tied to the CUDA kernels already built.

## FPGA Discussion

An FPGA can be programmed to implement hardware, but it is not a magic blank GPU.
To use an FPGA for this project, one would need to design a simplified GPU-like
or SIMT-like core:

- instruction fetch/decode,
- warp state,
- register files,
- memory pipelines,
- scheduler logic,
- execution lanes,
- memory hierarchy or a simplified substitute,
- test programs and verification.

That is possible in principle, and it is actually one of the main points of
FPGAs: they let researchers prototype custom hardware and test architectural
ideas before committing to an ASIC.

But implementing a GPU-like architecture on FPGA is much larger than this
project's current 3-week scope. A reasonable FPGA version would be a future
extension:

> Implement a tiny SIMT/warp-scheduler core on FPGA and compare scheduling
> policies on synthetic traces.

For now, the Python simulator is the right step. It lets the user test scheduler
ideas quickly before deciding whether any idea is worth implementing in HDL or a
heavier simulator.

## Simulator Files

- `warp_sched_sim.py`: core SM-level warp scheduling simulator.
- `warp_sched_calibrate.py`: calibration sweep for v4 overhead assumptions.
- `warp_sched_experiments.py`: repeatable strategy experiment runner.
- `WARP_SCHEDULER_SIM.md`: simulator notes and usage guide.
- `results/warp_sched_experiments.csv`: full experiment output.
- `results/warp_sched_experiments.md`: compact experiment summary.

## Current Simulator Features

The simulator models:

- resident warps,
- simple per-warp instruction streams,
- multiple warp schedulers,
- L1/TEX issue pressure,
- long scoreboard waiting,
- dependency waiting,
- optional in-flight memory queue limits,
- v4 occupancy/staging/barrier overheads,
- multiple scheduling policies.

Current policies:

- `round_robin`
- `oldest_ready`
- `memory_aware`
- `l1_throttle_aware`
- `adaptive_lg`
- `scoreboard_aware`
- `two_queue`

## Important Commands

Run the calibrated simulator table:

```powershell
python warp_sched_sim.py --k 11008 --l1-latency 4 --l1-issue 1 --v4-warps 16 --v4-stage-rounds 192 --barrier-latency 320
```

Run all strategy scenarios:

```powershell
python warp_sched_experiments.py --scenario all
```

Run v4 calibration sweep:

```powershell
python warp_sched_calibrate.py
```

## Recent Representative Results

From `warp_sched_experiments.py --scenario all`:

```text
calibrated v2 best: l1_throttle_aware, 21524 cycles
calibrated v3 best: scoreboard_aware, 16767 cycles
calibrated v4 best: oldest_ready, 33752 cycles
```

Interpretation:

- `v3` is fast in the simulator but has high LG throttle.
- `v4` lowers LG throttle but loses scheduling freedom because resident warps
  and average eligible warps are low.
- scheduling policies help most when there are enough eligible warps for the
  scheduler's choice to matter.

## Honest Claim

A strong final project claim would be:

> I built a trace-inspired warp scheduling simulator for quantized LLM GEMV
> kernels, calibrated it against Nsight-style bottlenecks from real CUDA kernels,
> and used it to evaluate memory-aware scheduling strategies.

A weak or inaccurate claim would be:

> I built an accurate NVIDIA GPU simulator.

## Next Steps

1. Add a few plots from `results/warp_sched_experiments.csv`.
2. Compare simulator trends with real Nsight metrics from v2/v3/v4.
3. Tune calibration assumptions until ranking and stall reasons match better.
4. Propose one new scheduling policy based on the observed bottleneck.
5. Write the final project report around the tradeoff:
   memory pressure versus occupancy/dependency pressure.
