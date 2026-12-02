> Copied from the sparse-decode study (`microbench/RESULTS.md` in https://github.com/shehrozashoaib/sparse-decode-kernels, where the microbenchmark sources live). These are the measured constants that supersede the assumptions in `sparse_model.py` ARCH and in the first version of `BUDGETS.md`.

# Microbenchmarks: the four unmeasured RTX 4090 constants (measured 2026-11-25)

microbench agent. Sources in this directory (`issue.cu`, `loaded_latency.cu`, `smem.cu`, `cpasync.cu`,
`sass_loop.py`; the earlier `prev/pipes.cu`, `prev/latency2.cu`, `prev/bandwidth.cu` for reference). Raw
outputs in `logs/`. Rebuild with `nvcc -O3 -arch=sm_89 -o X X.cu`; run with
`./gpu_run.sh microbench/run_with_clock.sh microbench/X microbench/logs/X.txt` (samples nvidia-smi SM
clock at 100 ms into `logs/X.clock.csv`).

**Clock.** nvidia-smi read 2535 MHz throughout the loaded-latency run (the only run long enough to be
sampled; the other three finish in < 0.5 s and the sampler only saw idle 210 MHz). Each kernel also
reports clock64 / elapsed-ns, which gave 2.40-2.53 GHz (short kernels include ~5 us launch overhead in the
elapsed time, biasing the ratio low). All results below are in SM cycles and do not depend on the clock;
GB/s figures are at the clock stated. The GPU appears capped at 2535 MHz (the harness agent saw the same).

## 1. Issue cost per warp-instruction per scheduler (SMSP)

Method: 1 block per SM (128 blocks), 4 / 8 / 16 warps per block (1 / 2 / 4 warps per scheduler), each
warp executes 256 (64 for mma) iterations of a 128-way unrolled inline-PTX body; loop bodies verified with
`cuobjdump -sass` + `sass_loop.py` to hold exactly 128 target instructions + 3 overhead (IADD3, ISETP,
BRA; < 2.5%, not subtracted). clock64 by thread 0 of each block, median over the 128 blocks.
`dep` = one dependent chain per thread (at 1 warp/scheduler this is the latency); `ind` = 16 independent
chains (8 for mma) = throughput. Numbers: cycles per warp-instruction per scheduler.

| SASS instruction (PTX) | dep 4w = latency | dep 8w | dep 16w | ind 4w | ind 8w | ind 16w | **issue cost** | pipe |
|---|---|---|---|---|---|---|---|---|
| POPC (`popc.b32`) | 17.0 | 8.5 | 8.0 | 8.1 | 8.0 | 8.0 | **8** | XU (4 lanes) |
| FLO.U32 (`bfind.u32`) | 17.0 | 8.5 | 8.0 | 8.1 | 8.0 | 8.0 | **8** | XU |
| BREV (`brev.b32`) | 17.0 | 8.5 | 8.0 | 8.1 | 8.0 | 8.0 | **8** | XU |
| PRMT | 4.1 | 2.1 | 2.0 | 2.1 | 2.0 | 2.0 | **2** | INT (16 lanes) |
| LOP3.LUT | 4.1 | 2.1 | 2.0 | 2.1 | 2.0 | 2.0 | **2** | INT |
| IMAD (`mad.lo.u32`) | 4.1 | 2.0 | 2.0 | 2.1 | 2.0 | 2.0 | **2** | INT |
| IADD3 (two `add.u32` fused) | 4.1 | 2.1 | 2.0 | 2.1 | 2.0 | 2.0 | **2** | INT |
| SHF.L.U32 (`shl.b32`) | 4.1 | 2.1 | 2.0 | 2.1 | 2.0 | 2.0 | **2** | INT |
| SHFL.IDX (`shfl.sync.idx`) | 27.0 | 13.5 | 8.0 | 8.0 | 8.0 | 8.0 | **8** per SMSP = **0.5 per SM-cycle** | MIO |
| SHFL.BFLY (`shfl.sync.bfly`) | 27.0 | 13.5 | 8.0 | 8.0 | 8.0 | 8.0 | **8** per SMSP = 0.5 per SM-cycle | MIO |
| HFMA2 (`fma.rn.f16x2`) | 4.1 | 2.0 | 2.0 | 2.1 | 2.0 | 2.0 | **2** (half rate) | FP16 |
| FFMA (`fma.rn.f32`) | 4.1 | 2.0 | 2.0 | 1.1 | 1.0 | 1.0 | **1** (full rate) | FMA |
| FADD | 4.1 | 2.0 | 1.0 | 1.1 | 1.0 | 1.0 | **1** | FMA |
| HADD2.F32 (`cvt.f32.f16`, what `__half22float2` compiles to; 1 fp32 result per lane per instr) | - | - | - | - | - | - | **2** (derived, see below) | FP16 |
| F2FP.F16.F32.PACK_AB (`cvt.rn.f16.f32`, 2 fp32 -> f16x2) | - | - | - | - | - | - | **<= 4**, not XU (derived) | - |
| HMMA.16816.F32 (`mma.sync m16n8k16` f32 acc) | 32.9 | 32.1 | 32.0 | 32.0 | 32.0 | 32.0 | **32** | tensor |
| HMMA.16816.F16 (f16 acc) | 24.0 | 16.0 | 16.0 | 16.1 | 15.9 | 16.0 | **16** | tensor |
| HMMA.SP.16832.F32 (`mma.sp m16n8k32` f16 in, f32 acc) | 32.9 | 32.1 | 32.0 | 32.1 | 32.0 | 32.0 | **32** | tensor |
| HMMA.SP.16832.F16 (f16 acc) | 24.0 | 16.1 | 16.1 | 16.1 | 15.9 | 16.0 | **16** | tensor |

Conversion derivation. `cvt_rt` (per statement: 1 HADD2.F32 + 1 F2FP in `dep`; ptxas packs two F2FP into one
in `ind`: 128 HADD2 + 64 F2FP per 128 statements) measured 2.0 cycles per statement in `ind` at 16 warps.
`h22f2` (`__half22float2` + a LOP3 to chain: 2 HADD2.F32 + 1 LOP3 per statement) measured 4.02 cycles per
statement at 16 warps: the LOP3 costs 2 on the INT pipe, so the two HADD2.F32 cost 4 on their own pipe =
2 cycles each (if they cost 1 the statement would be issue-bound at 3). Hence HADD2.F32 = 2 cycles per
warp-instruction per SMSP, same pipe cost as HFMA2, but it yields only 32 fp32 values per instruction
where HFMA2 does 64 fp16 FMAs: **unpacking a half2 register to two floats costs 4 SMSP-cycles = 2 x HFMA2**.
With HADD2 at 2, cvt_rt_ind leaves <= 2 cycles for 0.5 F2FP, so F2FP <= 4 cycles and is not on the XU
(XU would give 8). The dep chains of the mma kernels contain 127 ptxas-inserted NOPs between consecutive
dependent HMMAs (issue slots wasted when a kernel accumulates into one fragment back-to-back).

Takeaways. (i) **POPC/FLO/BREV are XU instructions at 8 cycles**, not 2-cycle ALU: the pessimistic
branch of BUDGETS section 6 and RANKING K3 holds (0.5 per SM-cycle = 0.149 per DRAM byte). (ii) **SHFL is
0.5 per SM-cycle**, half of the 1 per cycle RANKING K1 assumed (the MIO accepts one warp instruction per
2 cycles per SM; the same 2-cycle floor shows up for LDS.32 below). (iii) **The sparse tensor core runs at the
same issue cost as the dense one for twice the K**: mma.sp m16n8k32 = 32 cycles with f32 accumulate,
16 with f16 accumulate, exactly like m16n8k16. The GeForce half-rate penalty applies only to f32
accumulation and equally to dense and sparse; f16 accumulation doubles both (dense f32 165 TFLOPS,
f16-acc 330, sparse f32 330, sparse f16-acc 660 at 2.52 GHz, 128 SMs). (iv) FFMA is full rate (4 per
SM-cycle), HFMA2 half (2 per SM-cycle), as BUDGETS assumed.

## 2. Loaded DRAM latency

Method: single-thread pointer chase over a 256 MB random cycle (128 B stride, each line visited once,
20000 dependent `__ldcg` loads; a *disjoint* segment of the chain for every row so nothing is L2-resident)
in a high-priority stream, timed in-kernel with %globaltimer (ns) and clock64 (cycles) after a 1M-cycle spin
that lets the background kernel become resident. Background: grid-stride streaming read (`__ldcs`, 1 x 16 B
per thread per iteration, 256 threads per block) over 1 GB in a low-priority stream; its bandwidth is
measured concurrently with its own events. Chase finished inside the background window in every row.
In-flight bytes of the background = blocks x 256 x 16 B.

| background | bg GB/s (% of 957) | bg in flight per SM | chase ns/load | cycles/load (2.53 GHz) | x unloaded |
|---|---|---|---|---|---|
| none | 0 | 0 | 242 | 614 | 1.00 |
| 8 blk | 120 (13%) | 0.25 KB | 248 | 629 | 1.02 |
| 16 blk | 238 (25%) | 0.5 KB | 252 | 639 | 1.04 |
| 32 blk | 460 (48%) | 1 KB | 261 | 662 | 1.08 |
| 48 blk | 657 (69%) | 1.5 KB | 276 | 699 | 1.14 |
| 64 blk | 798 (83%) | 2 KB | 302 | 766 | 1.25 |
| 96 blk | 922 (96%) | 3 KB | 401 | 1018 | 1.66 |
| 128 blk (1/SM) | 951 (99%) | 4 KB | 529 | 1341 | 2.18 |
| 192 blk | 958 (100%) | 6 KB | 787 | 1995 | 3.25 |
| 256 blk (2/SM) | 960 (100%) | 8 KB | 1023 | 2593 | 4.22 |
| 512 blk (4/SM) | 960 (100%) | 16 KB | 2026 | 5135 | 8.4 |
| 1024 blk (8/SM) | 959 (100%) | 32 KB | 2361 | 6298 | 9.8 |

(Unloaded: 242 ns here vs 219 ns in `prev/latency2.cu`; the difference is run-to-run memory-clock state and
method (in-kernel timer vs events); use 220-240 ns = 550-615 cycles at 2.53 GHz.)

Takeaways. Latency is flat (< +15%) up to 70% of bandwidth and +25% at 83%. At the knee (96-99%) it is
1.7-2.2x unloaded, which is where the "2x unloaded" assumption of BUDGETS came from and it is right *at
that point only*. Beyond the knee, latency is pure queueing: latency = in-flight bytes / bandwidth
(4 KB per SM / 7.5 B per ns = 546 ns, measured 529; 8 KB -> 1092 predicted, 1023 measured; 16 KB -> 2185
predicted, 2026 measured). A kernel that keeps 4 blocks x 8 KB in flight per SM, as the dense kernel does,
runs at ~2 us DRAM latency, not 1 us. The consequence for pipeline design: the required depth is set by the
knee, **about 4 KB in flight per SM** (6 KB for the last 1%), and anything beyond that only lengthens
latency without adding bandwidth; see section 4.

## 3. Shared-memory wavefronts

Method: 1 block per SM, 4 / 8 / 16 / 32 warps, each thread issues 16 independent `ld/st.volatile.shared`
per iteration (plain asm volatile ld.shared with identical addresses is merged by ptxas; verified via SASS:
16 LDS/STS per iteration), 512 iterations. Patterns per warp: conflict-free (lane x width; different row
per slot), 2-way (lane x 2 x width: each bank hit by two lanes for .32, twice the natural wavefronts for
.64/.128), random (16 random width-aligned offsets per lane in a 4 KB window). Reported: SM cycles per
warp-level instruction (= wavefront-cycles of the one MIO/L1 pipe per SM) and bytes per SM-cycle. Values
below are at 16 warps; 4 to 32 warps agree within 5% (the pipe, not the warps, is the limit).

| access | conflict-free | 2-way | random (4 KB window) |
|---|---|---|---|
| LDS.32 | **2.00 cyc, 64 B/cyc** | 2.00, 64 B/cyc | 3.47, 37 B/cyc |
| LDS.64 | **2.00 cyc, 128 B/cyc** | 4.00, 64 B/cyc | 6.0, 43 B/cyc |
| LDS.128 | **4.00 cyc, 128 B/cyc** | 8.00, 64 B/cyc | 10.2, 50 B/cyc |
| STS.32 | 2.00, 64 B/cyc | 2.00, 64 B/cyc | 3.47, 37 B/cyc |
| STS.64 | 2.00, 128 B/cyc | 4.00, 64 B/cyc | 6.0, 43 B/cyc |
| STS.128 | 4.58, 112 B/cyc | 8.00, 64 B/cyc | 10.2, 50 B/cyc |

Takeaways. (i) **Peak shared bandwidth is 128 B per SM-cycle** (LDS.64 / LDS.128 conflict-free; STS.128
reaches 112). (ii) **Every shared (and shuffle) warp-instruction costs at least 2 SM-cycles**: a
conflict-free LDS.32 moves 128 B but takes 2 cycles, so 32-bit accesses get only 64 B/cycle; LDS.32 with a
2-way conflict is free (its second wavefront fits in the 2-cycle floor). The MIO issue rate is 0.5
warp-instructions per SM-cycle, the same floor as SHFL (8 per SMSP). (iii) Above the floor, cost = 1
cycle per 128 B wavefront: the random LDS.128 at 10.2 cycles matches BUDGETS' "9.6 wavefronts per random
LDS.128" (derived from 32 random 16 B requests over 32 banks); random LDS.32 costs 3.5 (max bank
occupancy of 32 random 4 B words), random LDS.64 6.0. (iv) Per DRAM byte at full bandwidth (3.353 B per
SM-cycle at 2.23 GHz, or 2.96 at 2.53 GHz): **38 B of shared traffic per DRAM byte with 64/128-bit accesses,
19 B with 32-bit accesses**, vs the 42 B BUDGETS assumed from the ncu 1.11 wavefronts/cycle figure; in
instruction terms 0.15 shared/shuffle warp-instructions per DRAM byte.

## 4. cp.async sustained throughput vs outstanding copies

Method: 1 block per SM, 4 / 8 / 12 warps, each thread keeps D 16 B `cp.async.cg.shared.global` copies in
flight; `pipe` = steady pipeline (commit per copy, `wait_group D-1` before each new issue, so D-1..D
outstanding at all times), `batch` = issue D, commit, `wait_group 0`, repeat (what a multi-stage pipeline
does per stage). Each block streams its own 2.34 MB slice of a 300 MB buffer (rotating, 4 passes = 1.2 GB
per run; L2 defeated). clock64 per block (median) and events. 128 SMs, clock 2.52 GHz.

| D | in flight / SM (4w / 8w / 12w) | pipe B/cyc/SM (GB/s) 4w | 8w | 12w | batch 4w | 8w | 12w |
|---|---|---|---|---|---|---|---|
| 1 | 2 / 4 / 6 KB | 2.57 (804) | 2.95 (940) | 2.96 (952) | 2.56 (801) | 2.95 (942) | 2.96 (951) |
| 2 | 4 / 8 / 12 KB | 2.85 (914) | 2.96 (954) | 2.96 (955) | 2.94 (940) | 2.96 (954) | 2.99 (953) |
| 3 | 6 / 12 / 18 KB | 2.94 (947) | 2.96 (956) | 2.96 (955) | - | - | - |
| 4 | 8 / 16 / 24 KB | 2.95 (952) | 2.96 (956) | 2.97 (956) | 2.93 (943) | 2.97 (956) | 2.98 (955) |
| 6 | 12 / 24 / 36 KB | 2.96 (956) | 2.97 (956) | 2.95 (954) | - | - | - |
| 8 | 16 / 32 / 48 KB | 2.96 (956) | 2.96 (956) | 2.96 (956) | 2.96 (956) | 2.97 (955) | 2.96 (956) |

Takeaways. cp.async alone reaches the full 956 GB/s (= bandwidth.cu's 957 read-only roofline) with a single
block of 4 warps per SM once **>= 6 KB per SM is in flight** (D = 3 at 4 warps); 4 KB gives 91-94%
(D = 2 at 4 warps, or D = 1 at 8 warps), 2 KB gives 84%. Little's law check: at 2 KB and 2.57 B/cycle the
implied latency is 797 cycles = 327 ns, matching the 302 ns the chase saw at 83% load; at the knee the
requirement is 956 GB/s / 128 x ~500 ns = 3.7 KB per SM. So BUDGETS' "1636 B unloaded, 3.3 KB loaded"
is right in order of magnitude but the usable number is **4 KB per SM for 93%, 6 KB for 99%**, and the
batch form (issue a stage, wait for it) loses nothing against the steady pipeline at the same depth:
the load issue duty cycle matters only if the block stops issuing for longer than the latency.

## Implications for ideas/BUDGETS.md (which budgets change)

Three constants move against the design-space estimates and two confirm them. (1) POPC/FLO/BREV are
XU at 8 cycles, so the 128 POPC per 64x64 tile of the bitmap decode cost 256 SM-cycles = 64% of the 90%
bitmap T (398 cycles) by themselves: RANKING K3 (BitFrag) moves to its pessimistic ~25 us branch at 90% and
every popc-based prefix count should be replaced by a table / PRMT / LOP3 formulation (2-cycle INT pipe) or
amortised (one POPC per 32 positions, not per nonzero). (2) SHFL is 0.5 per SM-cycle, not 1: K1
(RowGather, x register-resident via SHFL) at N = 32 becomes shuffle-bound at 70-90% as RANKING feared
(its N <= 8 fraction of budget doubles to 0.26-0.38 but stays under 1). The same 2-cycle MIO floor
applies to LDS.32: 32-bit shared gathers get 64 B/cycle, not 128; use 64/128-bit accesses wherever the
layout allows, and count 0.15 shared+shuffle warp-instructions per DRAM byte as the hard MIO budget.
(3) Loaded latency is not a constant: 1.7-2.2x unloaded at the bandwidth knee and then in-flight/bandwidth
(2.6k cycles at 2 blocks x 8 KB, 5k at 4 blocks); the depth tables in BUDGETS section 4 should be read as
"keep >= 4-6 KB per SM in flight continuously" (1 tile of 50% bitmap, 1.4-2 tiles at 70%, 3-4.5 tiles at
90%, 5-7 tiles of bitmap+int4), which the measured cp.async table satisfies with D = 3 at 4 warps.
Confirmed: HFMA2 2 / FFMA 1 cycles; HMMA f32-acc 32 cycles; mma.sp m16n8k32 f32-acc also 32 (so the
tensor budget per tile doubles in K for mechanisms that use it: the "64 HMMA = 512 SM-cycles > 398 at 90%,
N = 32" dense-expansion limit becomes 256 SM-cycles with mma.sp and 128 with f16 accumulation), and f16
accumulation halves every tensor cost (16 cycles) at the usual accuracy cost; fp16->fp32 unpacking is
2 HADD2.F32 per half2 (4 SMSP-cycles), i.e. converting values for an fp32 CUDA-core SpMM costs as much
as two HFMA2s: K1's "17 of 26 instructions are fp" should be re-costed at 2 cycles for each conversion.
