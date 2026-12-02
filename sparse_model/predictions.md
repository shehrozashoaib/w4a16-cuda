# Predictions, written BEFORE reading any hardware counters (2026-11-16)

Question (from the supervisor): for sparse GEMV in LLM decode, where does the bottleneck move as you go
from dense to 2:4 structured to unstructured sparsity (index decoding, irregular access, L1, or DRAM)?

Shape: one LLaMA-7B MLP layer, W 4096 x 11008 fp16, N = 1..32 tokens. RTX 4090: 128 SMs, 72 MB L2,
1008 GB/s DRAM peak (flash_bench's dense kernel reaches ~910 GB/s, so call ~90% the practical ceiling).

What we know without counters (timings only, L2 flushed or defeated with replicas):

| kernel                      | sparsity | us (N=8) | format bits/w | effective GB/s | grid blocks |
|-----------------------------|---------:|---------:|--------------:|---------------:|------------:|
| ours dense                  | -        | 100      | 16            | 904            | ~512        |
| cuBLAS (torch, F.linear)    | -        | 99       | 16            | 908            | 256         |
| cuSPARSELt best alg (alg 2) | 2:4      | 73       | 9             | 698            | **32**      |
| cuSPARSELt default alg      | 2:4      | 113      | 9             | 450            | 32          |
| CUTLASS 2:4                 | 2:4      | 138      | 9             | 367            | 32          |
| Tiled-CSL (Flash-LLM)       | 50%      | 97       | 16            | 934            | ~512        |
| Tiled-CSL                   | 70%      | 59       | 9.6           | ~920           | ~512        |
| Tiled-CSL                   | 90%      | 27       | 3.2           | ~670           | ~512        |
| bitmap                      | 50%      | 59       | 9             | 857            | ~512        |
| bitmap                      | 70%      | 49       | 5.8           | ~670           | ~512        |
| bitmap                      | 90%      | 44       | 2.6           | ~330           | ~512        |

"Effective GB/s" = bytes of the stored format / time. A kernel is DRAM-bound only if this is near 900.

## P1. Dense (ours and cuBLAS): DRAM-bound
dram__throughput 85-92% of peak. Top stall: long_scoreboard (waiting on global loads). Tensor pipe < 10%.

## P2. 2:4 cuSPARSELt: NOT DRAM-bound; bound by parallelism (too few blocks), not by metadata decoding
Mechanism: 32 blocks on 128 SMs. 96 SMs do nothing. Each active SM must stream ~1.6 MB alone, and one SM
can only keep a limited number of bytes in flight (Little's law: bandwidth = bytes in flight / latency).
Predicted counters: sm__cycles_active well under 100% averaged over the GPU (about 25% of SMs busy),
achieved warps per *active* SM small (one 4-warp block), dram__throughput ~60-70%, top stall
long_scoreboard. Index decoding will NOT show up: the sparse tensor core consumes the 2-bit metadata
directly, so issue-slot utilisation and ALU pipe will be low.
Falsifiable corollary: giving cuSPARSELt split-K (torch._cslt_sparse_mm(..., split_k=4)) or running 4
independent layers concurrently should move it toward 900 GB/s. If it does not, P2 is wrong.
The default algorithm (stage2 pipeline) is slower than alg 2 (stage5) for the same reason: fewer bytes in
flight per SM.

## P3. Tiled-CSL (Flash-LLM): DRAM-bound at 50-70%, moves to the shared-memory/L1 pipe by 90%
At 50% and 70% the bytes read (16 and 9.6 bits/w) are what set the time, so dram% stays ~85-90%.
At 90% the per-tile work that does not shrink with sparsity takes over: zero-filling 8 KB of shared
memory per tile and the scatter `tile[location] = value`, whose addresses are random, so the st.shared
instructions have bank conflicts. Predicted at 90%: dram% drops to 60-70%, l1tex__data_bank_conflicts
for shared stores is large (order of the nonzero count / 4), top stalls short_scoreboard or mio_throttle
and barrier (the two __syncthreads per tile). The "+ reorder" variant should show fewer bank conflicts
than plain Tiled-CSL, measurably, even if its time is nearly the same.

## P4. Bitmap: DRAM-bound at 50%, issue/shared-load-bound from ~70%
Our expand step does a fixed 32 lookups per thread per tile (popc + shared load of the value) whatever the
sparsity, plus a block-wide prefix scan with a __syncthreads. So its cost per tile is constant while the
bytes per tile shrink. Predicted: at 50% dram% ~80-85% (still DRAM); at 70% dram% ~60%; at 90% dram% ~30%
with smsp__issue_active high (> 60%) and top stalls short_scoreboard (shared loads of v[...] with bank
conflicts, since 64 threads read 64 arbitrary offsets) and barrier. This is "index decoding" in the
supervisor's list, and it is the bitmap's problem, not Tiled-CSL's.

## P5. Batch N (1 -> 32) changes little for every kernel at this shape
Weight bytes dominate and do not depend on N; the activation tile (N x 64 halves) is tiny. Timings already
show < 5% change from N=1 to N=32. ncu should show tensor% rising with N but still < 20% at N=32.

## Where the bottleneck is, in one line each (to be checked against ncu)
dense: DRAM.  2:4 (cuSPARSELt): parallelism / bytes in flight (a scheduling-shape problem, not decoding).
unstructured 50%: DRAM for both formats.  unstructured 90%: shared-memory scatter (Tiled-CSL) and
index decoding (bitmap). The "irregular access" case in the supervisor's list never reaches DRAM
irregularity in these designs: both formats make DRAM reads contiguous on purpose and pay for it in
shared memory instead.
