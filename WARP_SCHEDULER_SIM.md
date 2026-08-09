# Warp Scheduler Simulator Notes

## Purpose

This simulator is a teaching and research scaffold. It does not attempt to be a
cycle-accurate GPU model. Its job is to turn the Nsight concepts we saw in the
CUDA kernels into a controllable experiment:

- Long Scoreboard: a warp is waiting for a previous load result.
- LG Throttle: a warp has a load ready, but the L1/TEX load pipe is already
  saturated.
- Eligible warps: warps that can issue their next instruction now.

## Hardware Abstraction

Each simulated SM has:

- `warps`: resident warps on the SM.
- `schedulers`: issue slots per cycle.
- `l1_issue_per_cycle`: how many load instructions the L1/TEX pipe accepts.
- simple instruction latencies for global, L1, shared, compute, shuffle, store.

Each warp has:

- a program counter,
- a next-ready cycle,
- a current wait reason,
- a stream of simplified instructions.

## Kernel Abstractions

`v2`:

- one packed W4 weight load per loop iteration,
- eight `x` loads,
- eight compute steps,
- shuffle reduction and store.

Expected behavior: many warps wait on long memory loads.

`v3`:

- fewer, wider vectorized weight loads,
- more `x` loads close together.

Expected behavior: less weight-load instruction pressure, more L1/TEX pressure
from narrow `x` loads.

`v4`:

- vectorized weight loads,
- `x` treated as staged in shared memory,
- explicit shared-memory staging overhead,
- a barrier after staging,
- optionally fewer resident warps to model shared-memory occupancy pressure.

Expected behavior: less L1/TEX pressure than v3, but extra overhead.

## Policies

`round_robin`:

- choose the next ready warp in ID order.

`oldest_ready`:

- choose the warp that has waited longest since its last issue.

`memory_aware`:

- prefer non-load work when ready, to avoid overfeeding memory.

`l1_throttle_aware`:

- prefer non-L1 instructions first,
- deprioritize narrow `LOAD_X` more than coalesced/vector weight loads.

`adaptive_lg`:

- behaves like `oldest_ready` normally,
- switches into L1-throttle-aware mode for a cooldown window after observing
  simulated LG throttle.

`scoreboard_aware`:

- counts how many warps are already waiting on long-latency memory,
- avoids injecting more global/weight loads when the long-scoreboard population
  is above a configurable high-watermark.

`two_queue`:

- splits ready work into compute-like and memory-like queues,
- issues compute-like work first when available.

`bottleneck_adaptive`:

- falls back to `oldest_ready` when only a few warps are eligible,
- if recent cycles show LG throttle, avoids issuing more narrow `LOAD_X`,
- if many warps are already waiting on long scoreboard, avoids issuing more
  global/vector weight loads,
- otherwise behaves like `oldest_ready`.

Pseudocode:

```text
if eligible_warps <= low_eligible_threshold:
    choose oldest_ready
elif recent_lg_throttle:
    prefer compute/shared work; avoid LOAD_X
elif many_warps_waiting_on_long_scoreboard:
    prefer compute/shared work; avoid new global weight loads
else:
    choose oldest_ready
```

## How To Run

```powershell
python warp_sched_sim.py
python warp_sched_sim.py --kernel v3 --policy l1_throttle_aware --trace 40
python warp_sched_sim.py --csv results\warp_sched_sim.csv
python warp_sched_sim.py --l1-latency 4 --l1-issue 1
python ncu_profile_summary.py
python warp_sched_calibrate.py
python warp_sched_experiments.py --scenario all
```

## V4 Overhead Knobs

The simulator now has explicit knobs for the costs that made v4 less clean on
real hardware:

- `--v4-warps`: resident warps for v4 when shared memory limits occupancy.
- `--v4-stage-rounds`: per-warp staging rounds before the main loop.
- `--barrier-latency`: simplified cost for the block-level sync after staging.
- `--shared-latency`: simplified latency of shared-memory loads.
- `--v3-l1-replay-rounds`: modeled extra L1/TEX replay pressure for v3.
- `--adaptive-lg-cooldown`: how long adaptive policies remember recent LG
  throttle.
- `--scoreboard-high-watermark`: number of long-scoreboard warps that triggers
  scoreboard-aware load deprioritization.
- `--low-eligible-warps`: eligible-warp threshold below which
  `bottleneck_adaptive` falls back to `oldest_ready`.
- `--global-inflight-limit`: optional cap on outstanding global/weight loads.
- `--l1-inflight-limit`: optional cap on outstanding `x` loads.
- `--no-v4-overheads`: disables the v4 occupancy/staging model for comparison.

These are not exact Ada hardware constants. They are calibration knobs. The
research task is to choose values that reproduce the same qualitative trend as
Nsight: v4 reduces L1 pressure compared with v3, but pays extra overhead and may
not beat v2.

## What To Look For

Compare policies using:

- `cycles`: lower is better.
- `resident_warps`: how many warps this kernel can keep active on the SM.
- `scheduler_util`: fraction of issue slots used.
- `avg_eligible_warps`: how much scheduling freedom the SM has.
- `long_scoreboard_frac`: memory-result waiting.
- `lg_throttle_frac`: L1/TEX pipe pressure.
- `mem_queue_frac`: outstanding-load queue pressure when in-flight limits are
  enabled.

The first research target is not to claim the simulator is exact. The target is
to calibrate its trends against Nsight for v2, v3, and v4, then test which
scheduling policy would plausibly help a quantized LLM GEMV workload.

## Calibration Sweep

Use:

```powershell
python warp_sched_calibrate.py
```

Before calibration, extract the saved Nsight Compute report metrics:

```powershell
python ncu_profile_summary.py
```

The calibrator then sweeps a small neighborhood of simulator knobs and ranks
configurations by their match to the saved `profile_full.ncu-rep` trends:

- v3 should show high LG throttle,
- v4 should reduce LG throttle,
- v3/v2 and v4/v2 runtime ratios should be close to Nsight,
- v4 should not require an artificial occupancy collapse.

This is how we move from hand-tuning to a repeatable calibration experiment.

The current calibrated command is approximately:

```powershell
python warp_sched_sim.py --k 4096 --policy oldest_ready --l1-latency 4 --l1-issue 1 --shared-latency 72 --v3-l1-replay-rounds 144 --v4-warps 48 --v4-stage-rounds 32 --barrier-latency 80
```

The generated justification is:

```powershell
results\warp_sched_calibration.md
```

## Current Calibration Limits

The simulator now matches the main Nsight trends: v3 is the slow high-LG case,
and v4 is near v2 while greatly reducing LG pressure. The model is still not
cycle-accurate. In particular, simulator `scheduler_util` and Nsight
`issue_active` should be compared as trends, not as identical units.

The next refinements are:

- source/SASS-derived instruction mix instead of hand-written streams,
- more precise shared-memory and replay costs,
- measured occupancy loss from shared memory/register pressure,
- register-pressure limits,

That mismatch is useful: it identifies which hardware effects the model still
does not explain.

## Strategy Experiments

Use:

```powershell
python warp_sched_experiments.py
python warp_sched_experiments.py --scenario all
```

This writes:

- `results/warp_sched_experiments.csv`: full policy-by-policy data.
- `results/warp_sched_experiments.md`: compact best-policy summary.

Built-in scenarios:

- `calibrated`: default L1-stressed setup for the current project story.
- `relaxed_l1`: wider L1 issue pipe; scheduler improvements should shrink.
- `tight_mem_queue`: adds outstanding-load limits to model queue pressure.
- `v4_low_shared_cost`: removes the calibrated shared-memory cost to show why
  v4 would otherwise look unrealistically strong.

This is the point where the simulator becomes useful for the project: each new
scheduling idea can be compared across the same scenarios and reported as
cycles, stall fractions, and speedup over `oldest_ready`.
