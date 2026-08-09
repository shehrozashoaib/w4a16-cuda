# Batch sweep: PREDICTIONS (committed before the kernel was written)

Model: mechanistic wavefront/sector model, validated at batch 1 to
1.8% mean wavefront error over 11/12 kernel-shape pairs, with correct
bottleneck classification in 15/15 cases. Shape K=4096, N=11008.

Parameters are unchanged from the batch-1 calibration. Nothing here is
tuned to batch data, because no batch data exists yet.

## H1/H2: where does each variant become L1-bound?

Weight traffic is constant in B (each weight fetched once, reused B
times). Activation traffic scales with B. So the L1 pipe cost grows
with B while the DRAM cost does not.

| B | v2-style L1 cyc | v2 DRAM cyc | v2 bound | v4-style L1 cyc | v4 DRAM cyc | v4 bound | v4/v2 predicted |
|---:|---:|---:|:--|---:|---:|:--|---:|
| 1 | 505 | 615 | DRAM | 58 | 615 | DRAM | 1.000 |
| 2 | 966 | 615 | L1 | 72 | 615 | DRAM | 0.637 |
| 4 | 1888 | 615 | L1 | 101 | 615 | DRAM | 0.326 |
| 8 | 3733 | 615 | L1 | 159 | 615 | DRAM | 0.165 |
| 16 | 3733 | 615 | L1 | 274 | 615 | DRAM | 0.165 |
| 32 | 3733 | 615 | L1 | 505 | 615 | DRAM | 0.165 |
| 64 | 3733 | 615 | L1 | 966 | 615 | L1 | 0.259 |

**Note the saturation at B>=8, which is a prediction in its own right.**
With x stored [K, batch], the global-x variant's lane stride is 16*B
bytes. At B=8 that reaches 128 bytes, so every lane already touches its
own cache line and the wavefront count caps at 32 (one per lane). Past
that point the access gets no *worse* -- it is already maximally
scattered -- while the useful bytes per line keep rising, so efficiency
improves even though cost does not. If the hardware shows v2-style L1
cost still climbing beyond B=8, the line-granular cost rule is wrong.

This also suggests the naive batch extension of v2 is the wrong kernel
design at moderate B: a real thin GEMM would vary the batch index across
lanes rather than the K index, keeping activation reads coalesced. That
is a design consequence of the prediction, not a fitted excuse.

**H1 — v2-style becomes L1-bound at B = 2.**

**H2 — the shared-x variant overtakes global-x at B = 2** (predicted ratio < 1.0 from there on).

Sanity check on H1: at B=1 the model puts v2's L1 pipe at 82% of the DRAM-bound runtime, and Nsight measured 84.7% L1 throughput. v2 is already close to L1-limited at batch 1, so it takes little batching to tip it over. That is why H1 predicts such an early crossover.

## H3: the compute roofline

Arithmetic intensity is ~4B FLOP/byte of weight traffic (2 FLOP per
MAC, 0.5 bytes per 4-bit weight). The kernel leaves the memory
roofline when that exceeds the ridge point of ~65
FLOP/byte on CUDA cores:

| B | arithmetic intensity | vs ridge |
|---:|---:|:--|
| 1 | 4 | memory-bound |
| 2 | 8 | memory-bound |
| 4 | 16 | memory-bound |
| 8 | 32 | memory-bound |
| 16 | 64 | memory-bound |
| 32 | 128 | COMPUTE-BOUND |
| 64 | 256 | COMPUTE-BOUND |

**H3 — the kernel leaves the memory roofline at B = 32.**

Note these are two DIFFERENT crossovers with different mechanisms:
the L1-pipe crossover at B=2 (activation loads saturate
L1TEX) and the compute-roofline crossover at B=32 (arithmetic
intensity exceeds the ridge point). Separating them is itself a
prediction: a single-crossover story would be wrong.

## H4: when does warp scheduling policy start to matter?

At B=1, policy is irrelevant: measured 0.985-1.005x across four
kernels for bottleneck_adaptive vs oldest_ready. The mechanism is that
a throughput resource (DRAM for v2/v4/v5, L1 for v3) is saturated, so
warp *selection* cannot change the rate.

**H4 — policy differences should emerge near B = 32**, where the
kernel stops being throughput-limited and warps begin competing for
issue slots instead of bandwidth. If policy still does nothing at
B=64, that is a robustness result and equally reportable.

## Occupancy side-predictions

Batching costs one fp32 accumulator per batch element, and the shared
variant's staged tile grows to K*B halfs. Both cut occupancy:

| B | v2 regs/thread | v2 warps/SM | v4 smem/block | v4 warps/SM |
|---:|---:|---:|---:|---:|
| 1 | 31 | 48 | 8,192 | 48 |
| 2 | 32 | 48 | 16,384 | 48 |
| 4 | 34 | 48 | 32,768 | 24 |
| 8 | 38 | 48 | 65,536 | 8 |
| 16 | 46 | 44 | 131,072 | 8 |
| 32 | 62 | 33 | 262,144 | 8 |
| 64 | 94 | 21 | 524,288 | 8 |

The shared-x variant runs out of shared memory well before the global-x
variant runs out of registers. That is a concrete, falsifiable limit on
how far H2's advantage can extend.

