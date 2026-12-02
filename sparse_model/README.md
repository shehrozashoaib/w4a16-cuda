# The GPU model, reused on sparse decode kernels (November 2026)

This directory asks `warp_sched_sim.py`, the per-SM model built in Part two, a harder question than the one
it was built for: where does the bottleneck move when a decode GEMV goes from dense to 2:4 structured to
unstructured sparsity? The kernels are the ones from the sparse-decode study
([sparse-decode-kernels](https://github.com/shehrozashoaib/sparse-decode-kernels)), on an RTX 4090
(128 SMs, 957 GB/s measured), one LLaMA-7B MLP layer, 4096 x 11008 fp16, N = 1.

`sparse_model.py` imports `warp_sched_sim.py` from the parent directory **unmodified** and describes each
kernel as the instruction stream of one warp over one 64 x 64 tile, taken from the CUDA source and the
SASS loop body. Nothing is tuned to a measured time; the Nsight numbers are read only to print beside
the predictions.

## Three levels of the same model

| level | what it adds | limiter named correctly (of 9) | mean abs. time error |
|---|---|---|---|
| 1 | `simulate()` exactly as in Part two, with 4090 constants | 6 / 9 | 31% |
| 2 | async loads that do not block issue (`cp.async`, register prefetch, `WAIT(depth)`); shared-memory instructions cost L1TEX wavefronts | 7 / 9 | 18% |
| 3 | execution pipes (an integer warp instruction holds its 16-lane pipe for 2 cycles, an HMMA holds the tensor pipe for 32); predicated-off LSU ops still pass the L1TEX pipe; gather bank conflicts derived from the indexing; measured shared-memory latency | 8 / 9 | 26% |

Level 3 was added after the first comparison with Nsight (the before/after is in
`results/model_vs_ncu.md`). It names the limiter better and predicts the time worse: the pipe rules make
the bitmap kernel look more issue-bound than it is. That trade-off is left visible rather than tuned away.

## What the model got right before the counters were read

`predictions.md` was written on 2026-11-16 before any hardware counter was looked at. The three
predictions that mattered held:

- **cuSPARSELt 2:4 is not bound by metadata decoding.** It launches 32 blocks on 128 SMs, so 96 SMs idle
  and the active ones cannot keep enough bytes in flight. Measured: 59% of DRAM peak, verdict "idle SMs".
  The model's "one block on every SM" what-if predicts 99% of peak; that became kernel K0 in the sparse
  study, which is 1.3x faster than cuSPARSELt on the same format.
- **Tiled-CSL (Flash-LLM's format) stays DRAM-bound to 70% and moves to the L1/issue pipe at 90%**, where
  per-tile work that does not shrink with sparsity (zero-filling and scattering into shared memory) takes
  over. Measured: 91% of peak at 70%, 56% at 90% with 83% L1 utilisation.
- **The bitmap format is issue- and shared-load-bound from 70%**, because its expand step costs a fixed
  number of lookups per tile. Measured: 59% of peak at 70%, 29% at 90%, limiter "latency (low occupancy)".

The occupancy sweep (`occupancy_sweep.py`, `results/occupancy_sweep.png`) is the Little's-law curve the
model has to reproduce: latency falls with resident warps until the DRAM ceiling, then stays flat.

## Files

| file | what it is |
|---|---|
| `sparse_model.py` | the three-level model; `python sparse_model.py` prints the prediction tables and rewrites `results/model_vs_ncu.md` (about 3 minutes, no GPU) |
| `predictions.md` | bottleneck predictions written before profiling |
| `results/model_vs_ncu.md` | predicted vs. measured, every kernel, every level, plus predictions for kernels that did not exist yet |
| `results/bottleneck_table.md` / `.csv` | the measured bottleneck map from Nsight Compute (`summarize.py`) |
| `profile_all.sh`, `profile_24.py` | the profiling runs (need `sudo ncu`; paths at the top of the script are for the measurement machine) |
| `occupancy_sweep.py`, `results/occupancy_sweep.*` | blocks-per-SM sweep of the three harness kernels |
| `results/ncu/` | raw metric CSVs, details dumps and stdout of each profile; the `.ncu-rep` files are not committed |

The profiling scripts drive the sparse study's benchmark binary and are kept here as the record of how the
measured columns were produced; the model itself runs from this directory alone.
