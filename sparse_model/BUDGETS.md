# The decode budget: what a DRAM-bound sparse decode kernel may spend per tile

design-space agent, 2026-11-24. Reference layer 4096 x 11008 (11008 tiles of 64 x 64), N = 1..32 tokens.
All machine constants are the measured ones in PLAN.md "Machine facts"; none are fitted. Reproduce with
`python ideas/budgets.py`. Assumptions that are NOT measured are marked ASSUMED and listed at the end.

### Measured update (2026-11-25, microbench agent; details and method in `microbench/RESULTS.md`)
The ASSUMED constants below were measured on the RTX 4090 (1 block/SM, SASS-verified unrolled kernels,
clock64; SM clock 2535 MHz). Rows of the table in section 1 that change are marked here; the rest of this
file is left as written on 2026-11-24 and should be read with these corrections:
* **POPC / FLO / BREV: XU, 8 cycles per warp-instr per scheduler** (0.5 per SM-cycle = 0.149 per DRAM
  byte), not the 2-cycle ALU rate assumed. Section 6's pessimistic branch holds: 128 POPC per tile = 256
  SM-cycles = 64% of the 90% bitmap T.
* **SHFL.IDX / SHFL.BFLY: 8 cycles per scheduler = 0.5 warp-shuffles per SM-cycle** (0.149 per DRAM
  byte); RANKING K1 assumed 1 per cycle. PRMT, LOP3, IMAD, IADD3, SHF all 2 cycles (16-lane INT pipe).
* **FFMA 1 cycle (full rate), HFMA2 2 cycles (half rate)**: as assumed. fp16->fp32 conversion is HADD2.F32
  on the fp16 pipe, **2 cycles per 32 converted values** (a half2 -> float2 unpack costs 2 of them); F2FP
  (fp32x2 -> f16x2 pack) <= 4 cycles, not XU.
* **HMMA m16n8k16 f32-acc 32 cycles (as measured before); f16-acc 16. mma.sp m16n8k32: 32 cycles f32-acc,
  16 f16-acc**, i.e. the sparse tensor core gives 2x the K per issue slot at the same cost; the GeForce
  half-rate penalty is on f32 accumulation only, dense and sparse alike. Tensor budget per tile in
  mma.sp terms is therefore 2x the HMMA column; with f16 accumulation 4x.
* **Shared memory: 128 B per SM-cycle peak (LDS/STS.64 and .128 conflict-free), but every shared or
  shuffle warp-instruction costs >= 2 SM-cycles** (MIO issue floor 0.5 per cycle): LDS.32 gets 64 B/cycle,
  a 2-way LDS.32 conflict is free, LDS.64 2-way 4 cycles, LDS.128 2-way 8, random (4 KB window) LDS.32 /
  .64 / .128 = 3.5 / 6.0 / 10.2 cycles (section 5 assumed 9.6 for LDS.128: confirmed). Per DRAM byte:
  38 B of shared traffic with 64/128-bit accesses, 19 B with 32-bit, vs the 42 B assumed from the ncu
  1.11 wavefronts/cycle figure; or 0.15 shared+shuffle warp-instructions per DRAM byte.
* **Loaded DRAM latency** (pointer chase under a concurrent streaming kernel, 2.53 GHz): unloaded 242 ns =
  614 cycles; +4% at 25% of bandwidth, +8% at 50%, +25% at 83%, 1.7x at 96%, **2.2x (529 ns, 1341 cycles)
  at 99%**; beyond the knee latency = in-flight bytes / bandwidth (8 KB per SM in flight -> 1.0 us, 16 KB
  -> 2.0 us). The "2x unloaded" assumption in section 4 is right at the knee only.
* **cp.async**: one block of 4 warps per SM reaches 956 GB/s (the read-only roofline) with >= 6 KB per SM
  in flight (3 x 16 B per thread); 4 KB gives 91-94%, 2 KB 84%; "issue a stage, wait, repeat" loses nothing
  against a steady pipeline at equal depth. Read section 4's depth tables as: keep >= 4-6 KB per SM in
  flight at all times (1 tile of 50% bitmap, 2 tiles at 70%, 3-4.5 tiles at 90%, 5-7 tiles of bitmap+int4).

## 1. Per-SM rates at full DRAM bandwidth (2.23 GHz, 957 GB/s, 128 SMs)

| resource | per SM per cycle | per DRAM byte | source |
|---|---|---|---|
| DRAM bytes | 3.353 B (7.48 GB/s per SM) | 1 | 957 GB/s read-only streaming (measured) |
| warp-instruction issue | 4 (one per scheduler) | 1.19 | PLAN.md |
| integer-ALU warp-instr (IMAD class) | 2 (2 cycles per instr per 16-lane pipe) | 0.60 | pipes.cu (measured) |
| FP32 warp-instr (FFMA) | 4 | 1.19 | ASSUMED full-rate fp32 pipe (Ada: 128 FP32 lanes / SM) |
| HFMA2 (fp16x2 on CUDA cores) | 2 | 0.60 | ASSUMED: Ada spec sheet non-tensor fp16 TFLOPS = fp32 TFLOPS |
| HMMA m16n8k16 f32-acc | 0.125 (32 cycles per instr per scheduler) | 0.0373 | pipes.cu (measured; GeForce half rate) |
| L1TEX wavefronts (global + shared share one pipe) | 1.11 | 0.331 | measured on an Ada SM (sparse_model.py ARCH) |
| XU (I2F/F2F conversions; POPC/FLO if they are XU) | 0.5 (8 cycles / instr / scheduler) | 0.149 | ASSUMED 4 lanes per SMSP |

A format's decode is DRAM-bound only if, per tile, **every** row above stays under budget. The budget
for a tile of B bytes is T = B / 3.353 SM-cycles; the kernel may spend 4T issue slots, 2T int-pipe
instructions, T/8 HMMA, 1.11T wavefronts (= 142T bytes of shared-memory traffic) on that tile, summed over
the block's warps, while other blocks on the SM overlap their own tiles.

Check against the measured kernels: Tiled-CSL spends 4 x 570 = 2280 warp-instructions per tile at every
sparsity. Issue budget: 9778 at 50% (23% used, measured issue% 23), 5869 at 70% (39%, measured 37),
1959 at 90% (116% -> issue-bound; measured issue% 71 with elig 1.38, limiter "L1/issue pipe"). The
budget reproduces where Flash-LLM breaks.

## 2. Bytes per 64 x 64 tile and the resulting budgets

b/w = bits per weight of the stored format; "us @957" is the DRAM roofline for the whole layer, "us @900"
the practical ceiling that dense fp16 kernels actually reach (886-908 GB/s). T, issue, int, HMMA, wf are
the per-tile budgets defined above (summed over all warps of the block).

### 50% sparsity (2048 nnz per tile)
| format | B/tile | b/w | layer MB | us @957 | us @900 | T cyc | issue | int | HMMA | L1 wf |
|---|---|---|---|---|---|---|---|---|---|---|
| dense fp16 (16 b/w) | 8192 | 16.00 | 90.2 | 94.2 | 100.2 | 2443 | 9774 | 4887 | 305 | 2712 |
| dense int4 (4 b/w + row scale, reference) | 2176 | 4.25 | 24.0 | 25.0 | 26.6 | 649 | 2596 | 1298 | 81 | 720 |
| Tiled-CSL (32 b/nnz + 4 B offset) | 8196 | 16.01 | 90.2 | 94.3 | 100.2 | 2445 | 9778 | 4889 | 306 | 2713 |
| tile-CSR 16-bit idx (32 b/nnz + 64 row counts) | 8256 | 16.12 | 90.9 | 95.0 | 101.0 | 2462 | 9850 | 4925 | 308 | 2733 |
| tile-CSR 8-bit idx (24 b/nnz + 64 row counts) | 6208 | 12.12 | 68.3 | 71.4 | 75.9 | 1852 | 7407 | 3703 | 232 | 2055 |
| bitmap (1 b/w + 16 b/nnz + 4 B offset) | 4612 | 9.01 | 50.8 | 53.1 | 56.4 | 1376 | 5502 | 2751 | 172 | 1527 |
| Rice-delta idx k=0 (2.00 b/nnz) + 16 b/nnz | 4672 | 9.12 | 51.4 | 53.7 | 57.1 | 1393 | 5574 | 2787 | 174 | 1547 |
| entropy bound idx (2.00 b/nnz) + 16 b/nnz | 4608 | 9.00 | 50.7 | 53.0 | 56.4 | 1374 | 5498 | 2749 | 172 | 1526 |
| 2:4 padded (8 b/w values + 1 b/w metadata) | 4608 | 9.00 | 50.7 | 53.0 | 56.4 | 1374 | 5498 | 2749 | 172 | 1526 |
| compressed 2:4 (<= 2 of 4; 1 b/w + 16 b/nnz) | 4612 | 9.01 | 50.8 | 53.1 | 56.4 | 1376 | 5502 | 2751 | 172 | 1527 |
| bitmap + int4 values (1 b/w + 4 b/nnz + row scales) | 1668 | 3.26 | 18.4 | 19.2 | 20.4 | 498 | 1990 | 995 | 62 | 552 |
| row-balanced bitmap (no offset stream) | 4608 | 9.00 | 50.7 | 53.0 | 56.4 | 1374 | 5498 | 2749 | 172 | 1526 |

### 70% sparsity (1229 nnz per tile)
| format | B/tile | b/w | layer MB | us @957 | us @900 | T cyc | issue | int | HMMA | L1 wf |
|---|---|---|---|---|---|---|---|---|---|---|
| dense fp16 | 8192 | 16.00 | 90.2 | 94.2 | 100.2 | 2443 | 9774 | 4887 | 305 | 2712 |
| dense int4 (reference) | 2176 | 4.25 | 24.0 | 25.0 | 26.6 | 649 | 2596 | 1298 | 81 | 720 |
| Tiled-CSL | 4919 | 9.61 | 54.2 | 56.6 | 60.2 | 1467 | 5869 | 2934 | 183 | 1629 |
| tile-CSR 16-bit idx | 4979 | 9.73 | 54.8 | 57.3 | 60.9 | 1485 | 5940 | 2970 | 186 | 1648 |
| tile-CSR 8-bit idx | 3750 | 7.33 | 41.3 | 43.1 | 45.9 | 1119 | 4474 | 2237 | 140 | 1242 |
| bitmap | 2974 | 5.81 | 32.7 | 34.2 | 36.4 | 887 | 3548 | 1774 | 111 | 984 |
| Rice-delta idx k=1 (2.96 b/nnz) + 16 b/nnz | 2976 | 5.81 | 32.8 | 34.2 | 36.4 | 888 | 3551 | 1776 | 111 | 985 |
| entropy bound idx (2.94 b/nnz) + 16 b/nnz | 2909 | 5.68 | 32.0 | 33.5 | 35.6 | 868 | 3470 | 1735 | 109 | 963 |
| 2:4 padded | 4608 | 9.00 | 50.7 | 53.0 | 56.4 | 1374 | 5498 | 2749 | 172 | 1526 |
| compressed 2:4 (<= 2 of 4) | 2974 | 5.81 | 32.7 | 34.2 | 36.4 | 887 | 3548 | 1774 | 111 | 984 |
| bitmap + int4 values | 1258 | 2.46 | 13.9 | 14.5 | 15.4 | 375 | 1501 | 751 | 47 | 417 |
| row-balanced bitmap | 2970 | 5.80 | 32.7 | 34.2 | 36.3 | 886 | 3543 | 1771 | 111 | 983 |

### 90% sparsity (410 nnz per tile)
| format | B/tile | b/w | layer MB | us @957 | us @900 | T cyc | issue | int | HMMA | L1 wf |
|---|---|---|---|---|---|---|---|---|---|---|
| dense fp16 | 8192 | 16.00 | 90.2 | 94.2 | 100.2 | 2443 | 9774 | 4887 | 305 | 2712 |
| dense int4 (reference) | 2176 | 4.25 | 24.0 | 25.0 | 26.6 | 649 | 2596 | 1298 | 81 | 720 |
| Tiled-CSL | 1642 | 3.21 | 18.1 | 18.9 | 20.1 | 490 | 1959 | 980 | 61 | 544 |
| tile-CSR 16-bit idx | 1702 | 3.32 | 18.7 | 19.6 | 20.8 | 508 | 2031 | 1016 | 64 | 564 |
| tile-CSR 8-bit idx | 1293 | 2.52 | 14.2 | 14.9 | 15.8 | 386 | 1542 | 771 | 48 | 428 |
| bitmap | 1335 | 2.61 | 14.7 | 15.4 | 16.3 | 398 | 1593 | 796 | 50 | 442 |
| Rice-delta idx k=3 (4.76 b/nnz) + 16 b/nnz | 1127 | 2.20 | 12.4 | 13.0 | 13.8 | 336 | 1344 | 672 | 42 | 373 |
| entropy bound idx (4.69 b/nnz) + 16 b/nnz | 1059 | 2.07 | 11.7 | 12.2 | 13.0 | 316 | 1264 | 632 | 40 | 351 |
| 2:4 padded | 4608 | 9.00 | 50.7 | 53.0 | 56.4 | 1374 | 5498 | 2749 | 172 | 1526 |
| compressed 2:4 (<= 2 of 4) | 1335 | 2.61 | 14.7 | 15.4 | 16.3 | 398 | 1593 | 796 | 50 | 442 |
| bitmap + int4 values | 849 | 1.66 | 9.3 | 9.8 | 10.4 | 253 | 1013 | 506 | 32 | 281 |
| row-balanced bitmap | 1331 | 2.60 | 14.7 | 15.3 | 16.3 | 397 | 1588 | 794 | 50 | 441 |

### 60% and 80% (bitmap family only; full tables from budgets.py)
| sparsity | bitmap b/w | us @957 | T cyc | issue | int | HMMA | wf | Rice-delta b/w | bitmap+int4 b/w | Tiled-CSL b/w |
|---|---|---|---|---|---|---|---|---|---|---|
| 60% | 7.41 | 43.6 | 1131 | 4525 | 2263 | 141 | 1256 | 7.53 | 2.86 | 12.81 |
| 80% | 4.21 | 24.8 | 643 | 2570 | 1285 | 80 | 713 | 4.06 | 2.06 | 6.41 |

### What the byte table says before any kernel is designed
1. **Values dominate; index coding is nearly free already.** The bitmap costs 1/p bits per nnz (2, 3.3, 10
   at 50/70/90%) against an entropy of 2.0, 2.9, 4.7 b/nnz. Rice-coded gaps save 0% at 50-70% and 16% of
   bytes at 90% (13.0 vs 15.4 us). Any index-coding mechanism is worth at most 16% at 90% and nothing below 80%.
2. **The 2:4 padded format (9 b/w) is only competitive at 50%.** At 70% it reads 1.55x the bitmap's bytes,
   at 90% 3.45x. "Compressed 2:4" (<= 2 nnz per group of 4, bitmap + packed values) has the bitmap's byte
   count at every sparsity and keeps the mma.sp operand shape; its cost is a pattern constraint that is
   nearly free at >= 80% sparsity: P[group of 4 has > 2 nnz] = 4p^3(1-p) + p^4 = 0.0037 at 90%, 0.027 at
   80%, 0.084 at 70%, 0.31 at 50%; the fraction of NONZEROS that must be dropped or moved,
   E[max(X-2,0)] / 4p, is 0.95% / 3.6% / 7.6% / 18.75% at 90 / 80 / 70 / 50% (at 50% it is the ordinary
   2:4 constraint). Whether the extra pruning of 1-4% of nonzeros at 80-90% costs accuracy is a model-quality
   question for the weights agent.
3. **Dense int4 (4.25 b/w, 25 us) beats every fp16 sparse format below ~78% sparsity** (bitmap crosses
   4.25 b/w at 1 + 16p = 4.25 -> p = 0.203). An fp16-sparse paper must either run at >= 80% or combine
   sparsity with quantisation (bitmap + int4: 3.3 / 2.5 / 1.7 b/w at 50/70/90 = 19 / 14.5 / 9.8 us).
4. **Headroom vs the measured best at N=1** (baselines at base clock: Tiled-CSL 104/61/33 us, bitmap
   65/57/53 us, dense 105 us, cuSPARSELt 87 us): roofline of the bitmap byte count is 53.1 / 34.2 / 15.4 us
   at 50/70/90 -> 1.22x / 1.66x / 2.16x over the best existing kernel (practical ceiling @900: 56.4 /
   36.4 / 16.3 -> 1.15x / 1.56x / 2.04x). With int4 values: 19.2 / 14.5 / 9.8 us -> 3.4x / 3.9x / 3.4x.

## 3. Per-tile budget consumption of the mechanisms that materialise a dense tile

Every "load sparse, compute dense" scheme has to materialise all 4096 positions of the tile (zeros
included) somewhere the tensor core can read them. Fixed costs that do not shrink with sparsity:

| cost | per tile | against the 90% bitmap budget (T = 398) |
|---|---|---|
| HMMA, N <= 8 | 16 (T/8 = 50 budget) | 32% of the tensor pipe |
| HMMA, N = 16 | 32 | 64% |
| HMMA, N = 32 | 64 = 512 SM-cycles | **129%: tensor-bound.** Dense expansion + mma cannot be DRAM-bound at 90% and N = 32 on this GPU (half-rate GeForce tensor cores). mma.sp halves it to 64%. |
| HMMA.SP (mma.sp), N = 32 | 32 | 64% |
| ldmatrix for A (dense smem tile), 4 warps | 16 x4 = 64 wavefronts | 14% of 442 |
| STS of the materialised tile (8 KB) | 64 wavefronts | 14% |
| zero-fill 8 KB (Tiled-CSL rst_smem) | 64 wavefronts + 16 STS instr | 14% |
| one lookup per position in registers (popc+gather, bitmap kernel style) | 4096 lane-ops = 128 warp-instr per op kind | each op kind that is int-pipe costs 128 x 2 = 256 SMSP-cycles = 64 SM-cycles = 16% of T |
| x tile for N tokens (L2 hit) | 128 N bytes = N wavefronts | N = 32: 32 wf = 7% |

So at 90% the register-decode of a bitmap into fragments may spend at most ~6 int-pipe instructions
per position-lane (796 int budget / 128) and ~12 issue slots per position-lane (1593 / 128) if nothing
else ran. The existing bitmap kernel spends ~5.5 int ops per position plus the scan, STS, barriers and
address arithmetic (442 + 31 x chunks instructions per warp-tile = ~1900 per tile): over the 90% issue
budget (1593) even before its occupancy problem. Any fragment-level expansion is therefore marginal at
90% unless the per-position work drops below ~4 int ops (MECHANISMS.md (a), (c), (h')).

## 4. Little's law: bytes in flight per SM

Per-SM share 3.353 B/cycle x 488 cycles unloaded latency = **1636 B in flight per SM** = 3.2 warp-level
cp.async (512 B each: 32 lanes x 16 B) = 102 lane-level 16 B copies.

| warps per SM | outstanding cp.async warp-instr per warp (unloaded) | (loaded, ASSUMED 2x latency = 976 cycles) |
|---|---|---|
| 4 | 0.80 | 1.60 |
| 8 | 0.40 | 0.80 |
| 12 | 0.27 | 0.53 |
| 16 | 0.20 | 0.40 |

In lane terms: 25.6 / 12.8 / 8.5 / 6.4 outstanding 16 B copies per thread at 4 / 8 / 12 / 16 warps per SM
(unloaded), twice that loaded. These numbers are tiny: the dense kernel has 4 blocks x 8 KB = 32 KB in
flight and still only reaches 886 GB/s, so **the raw Little's-law requirement is never the problem**. The
problem is the duty cycle: a block that issues all its loads for tile t+1 at the top of iteration t and then
spends most of the iteration decoding tile t with nothing further in flight has, averaged over the
iteration, far less in flight than the instantaneous number suggests. The right form is per block:

    depth D (tiles ahead) >= latency / tile_period,  tile_period = B / (3.353 / blocks_per_SM)

| sparsity, format | 1 blk/SM | 2 blk/SM | 4 blk/SM | 8 blk/SM |
|---|---|---|---|---|
| 50% bitmap (4612 B) | period 1376 cyc, D >= 0.35 / 0.71 | 2751, 0.18 / 0.35 | 5502, 0.09 / 0.18 | 11005, 0.04 / 0.09 |
| 70% bitmap (2974 B) | 887, 0.55 / 1.10 | 1774, 0.28 / 0.55 | 3548, 0.14 / 0.28 | 7095, 0.07 / 0.14 |
| 90% bitmap (1335 B) | 398, **1.23 / 2.45** | 796, 0.61 / 1.23 | 1593, 0.31 / 0.61 | 3186, 0.15 / 0.31 |
| 90% bitmap+int4 (849 B) | 253, **1.93 / 3.86** | 506, 0.96 / 1.93 | 1013, 0.48 / 0.96 | 2025, 0.24 / 0.48 |
| any, 2:4 padded (4608 B) | 1374, 0.36 / 0.71 | 2749, 0.18 / 0.36 | 5498, 0.09 / 0.18 | 10995, 0.04 / 0.09 |

(unloaded / loaded.) Double buffering (D = 1) suffices everywhere with >= 2 blocks per SM **provided the
loads for tile t+1 are issued before the decode of tile t starts**, which the three existing kernels do.
A single block per SM needs D = 2-3 at 90% and D = 3-4 with int4 values; a producer/consumer ring of 4
stages (MECHANISMS.md (g)) covers every row of the table. The measured bitmap kernel is "latency-bound" at
2 blocks/SM not because 2 x 2974 B is below 1636 B but because its decode phase (~1500 cycles of popc +
conflicted LDS + 2 barriers per tile) is longer than the tile period at the target bandwidth (887 x 2 =
1774 cycles for 2 blocks): the fix is shortening the decode or adding blocks, not deeper buffering.

## 5. Shared-memory wavefront budget, restated

1.11 wavefronts per cycle = 142 B/cycle of shared-memory bandwidth per SM, i.e. **42 bytes of shared
traffic per DRAM byte** (reads + writes, global and shared combined). A dense-expansion kernel moves each
weight at least twice through shared memory (STS 2 B + ldmatrix 2 B = 4 B per position = 16 KB per tile):
at 90% that is 16384 / 1335 = 12.3 B per DRAM byte, 29% of the budget before any gather; the current bitmap
kernel's conflicted 2-byte gathers (derived 4-5 wavefronts per LDS at 50%) add 128 x 4.5 = 576 wavefronts
per tile, which alone is 130% of the 90% wavefront budget. Register-resident decode (no As tile in smem)
removes the 128 wavefronts of STS + ldmatrix per tile and is the only way to make the gather fit.

## 6. Unmeasured assumptions (to be checked by pipes.cu additions; no GPU work done here)
* POPC / FLO / BREV issue to the 16-lane ALU pipe (2 cycles). If they are XU (8 cycles), every popc-based
  decode budget above shrinks 4x for those instructions: 128 POPC per tile x 8 = 1024 SMSP-cycles = 256
  SM-cycles = 64% of the 90% bitmap T on their own. The measured bitmap kernel (32 POPC per thread-tile)
  shows no math_pipe_throttle, consistent with ALU but not proof.
* HFMA2 at half rate (2 cycles per warp-instr per SMSP); FFMA full rate. F16->F32 conversion done as
  HADD2.F32 (fp16 pipe), not F2F (XU).
* Loaded DRAM latency ~2x unloaded. The dense kernel's 886 GB/s with 32 KB in flight says the bandwidth
  ceiling is set by DRAM efficiency, not by latency, once > ~4 KB per SM is in flight.
* The ncu-measured 1.11 wavefronts/cycle L1TEX rate is from an RTX 4500 Ada SM; same SM design as the 4090.
