# The GPU model, carried into the sparse-decode study (November 2026)

This directory is the continuation of Part two of the main README: the per-SM model `warp_sched_sim.py`
taken from the W4A16 kernels (RTX 4500 Ada, 60 SMs) to a harder problem, sparse decode kernels on an
RTX 4090 (128 SMs, 957 GB/s measured), one LLaMA-7B MLP layer, 4096 x 11008 fp16. The kernels and their
measurements are in [sparse-decode-kernels](https://github.com/shehrozashoaib/sparse-decode-kernels).

**The original file was not edited.** `warp_sched_sim.py` is the same code as in Part two; everything new is
layered on top of it, in this directory, so that each change can be scored on its own. The model went
through four stages, and it is the fourth that the sparse study was designed with.

## The four stages

| stage | file | what it is | what it adds over the stage before |
|---|---|---|---|
| 0. Part two model | `../warp_sched_sim.py` | the cycle-level warp scheduling simulator, unchanged | - |
| 1. Level 2 | `sparse_model.py` (`LEVEL2` rules) | the same cycle loop, with two rules the sparse kernels need and the GEMV kernels did not | loads that do not block the warp (`cp.async`, register prefetch, `WAIT(depth)`); shared-memory instructions cost L1TEX wavefronts |
| 2. Level 3 | `sparse_model.py` (`LEVEL3` rules) | added after the first comparison with Nsight Compute | execution pipes (an integer warp instruction holds its 16-lane pipe for 2 cycles, an HMMA holds the tensor pipe for 32); predicated-off memory instructions still pass the L1TEX pipe; gather bank conflicts derived from the indexing; shared-memory latency measured (30 cycles) instead of assumed (8) |
| 3. Measured constants + decode budget | `MACHINE_CONSTANTS.md`, `BUDGETS.md`, `budgets.py`, `model_candidates.py` | **the current model.** Four constants that levels 1 to 3 had assumed were measured with SASS-verified microbenchmarks, and a static per-tile budget was written on top of them | shuffles issue at **0.5 per SM-cycle, not 1**; POPC / FLO / BREV cost **8 cycles on the XU pipe, not 2**; `mma.sp` costs the same issue slot as dense `mma` for twice the K; every shared or shuffle instruction costs at least 2 SM-cycles; DRAM latency under load rises 2.2x at 99% of bandwidth; `cp.async` needs 4 to 6 KB per SM in flight |

Stage 3 is not a new simulator. It is the Level 3 cycle loop for latency, barriers and occupancy, plus a
static check that says, per 64 x 64 tile, how many bytes the kernel reads and therefore how many issue
slots, integer-pipe instructions, shuffles, L1 wavefronts and tensor-core instructions it may spend before
it stops being memory-bound. The measured constants set every one of those budgets. The rule that came
out of it, about 1.2 warp instructions per DRAM byte at full bandwidth, is what the sparse paper calls the
decode budget.

## What each stage got right, and what it still gets wrong

Scored on nine kernel / sparsity points profiled with Nsight Compute (`results/model_vs_ncu.md`):

| level | limiter named correctly | mean abs. time error |
|---|---|---|
| 1 (stage 0, with 4090 constants) | 6 / 9 | 31% |
| 2 | 7 / 9 | 18% |
| 3 | 8 / 9 | 26% |

Level 3 names the limiter better and predicts the time worse, because its pipe rules make the bitmap
kernel look more issue-bound than it is. That trade is left visible rather than tuned away.

Scored again on the two kernels that were **built after** the predictions (RESULTS.md section 7 of the
sparse study; Level 3 predictions from `model_candidates.py`, measured on the same synthetic masks):

| kernel | N = 8 | N = 32 | why |
|---|---|---|---|
| K2 (sparse tensor cores) | predicted within +1% to +9% | within +3% to +10% | the `mma.sp` decode behaves exactly as modelled, including the 90% point where the model already predicted the ALU / shared-memory limit |
| K1 (CUDA-core gather) | +21% to +23% under-predicted, a uniform offset | **+87% to +197% under-predicted** | Level 3 charges shuffles no throughput. The measured 0.5 shuffles per SM-cycle (stage 3) make the gather MIO-bound from N = 16; the budget model predicts that cliff, the cycle model does not |

So the honest statement of "the latest model" is: **Level 3 for anything whose cost is latency,
occupancy or the tensor pipe; the measured constants and the budget for anything that goes through the
shared-memory / shuffle pipe.** Folding the stage 3 constants back into the cycle loop as a MIO pipe rule
is the obvious next change and has not been done; the K1 N = 32 miss is the test it would have to pass.

## What the model predicted before the counters were read

`predictions.md` was written on 2026-11-16 before any hardware counter was looked at. The three
predictions that mattered held:

- **cuSPARSELt 2:4 is not bound by metadata decoding.** It launches 32 blocks on 128 SMs, so 96 SMs idle
  and the active ones cannot keep enough bytes in flight. Measured: 59% of DRAM peak, limiter "idle SMs".
  The model's what-if "one block on every SM" predicts 99% of peak; that became kernel K0 in the sparse
  study, 1.3x faster than cuSPARSELt on the same format.
- **Tiled-CSL (Flash-LLM's format) stays DRAM-bound to 70% and moves to the L1 / issue pipe at 90%**, where
  per-tile work that does not shrink with sparsity (zero-filling and scattering into shared memory) takes
  over. Measured: 91% of peak at 70%, 56% at 90% with 83% L1 utilisation.
- **The bitmap format is issue- and shared-load-bound from 70%**, because its expand step costs a fixed
  number of lookups per tile. Measured: 59% of peak at 70%, 29% at 90%, limiter "latency (low occupancy)".

And the stage 3 budget, written on 2026-11-24 before K1 and K2 existed, is what chose them: of thirteen
candidate mechanisms it found only two that stay under every budget at 90% sparsity, a CUDA-core gather
with the activations held in registers for N <= 8 (K1) and a compressed at-most-2-of-4 format decoded
straight into `mma.sp` operands (K2). Both were built, and both measured as predicted at N <= 8.

## Files

| file | what it is |
|---|---|
| `sparse_model.py` | Levels 1 to 3; `python sparse_model.py` prints the prediction tables and rewrites `results/model_vs_ncu.md` (about 3 minutes, no GPU); imports `../warp_sched_sim.py` |
| `MACHINE_CONSTANTS.md` | the measured issue costs, loaded DRAM latency, shared-memory costs and `cp.async` depth (stage 3); microbenchmark sources are in the sparse repository under `microbench/` |
| `BUDGETS.md`, `budgets.py` | the per-tile decode budget and the `python budgets.py` tables; the "Measured update" note at the top of `BUDGETS.md` records which assumed rows the constants replaced |
| `model_candidates.py` | the candidate kernels as tile programs: static budget check for every mechanism plus Level 3 runs; `python model_candidates.py` |
| `predictions.md` | bottleneck predictions written before profiling |
| `results/model_vs_ncu.md` | predicted vs. measured for every profiled kernel at every level, plus predictions for kernels that did not exist yet |
| `results/bottleneck_table.md` / `.csv` | the measured bottleneck map from Nsight Compute (`summarize.py`) |
| `profile_all.sh`, `profile_24.py`, `occupancy_sweep.py` | the profiling and occupancy-sweep runs (need `sudo ncu` and the sparse study's benchmark binary; the paths at the top are the measurement machine's) |
| `results/ncu/`, `results/occupancy_sweep.*` | raw metric CSVs, details dumps and stdout of each profile; the `.ncu-rep` files are not committed |
