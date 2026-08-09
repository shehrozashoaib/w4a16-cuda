# Warp Scheduling Model - Calibration

Mechanistic model of W4A16 GEMV on RTX 4500 Ada (sm_89), validated
against Nsight Compute at K=4096, N=11008.

## Model parameters

All parameters are architecture properties shared by every kernel.
There are **no per-kernel constants**. Kernel differences come from
access patterns, which are derived:

- L1/TEX cost = 128-byte wavefronts touched, enumerated from
  `(bytes_per_lane, lane_stride)` for each load.
- DRAM cost = 32-byte sectors, for weight traffic only (activations
  are cache-resident).
- Occupancy = registers/thread and shared bytes/block against the SM's
  register file and shared memory capacity.

| parameter | value | source |
|---|---:|---|
| `l1_wavefronts_per_cycle` | 1.0 | documented LSU rate |
| `dram_sectors_per_cycle` | 0.104 | measured 368.9 GB/s / 60 SM / 1.85 GHz |
| `global_latency` | 400 | typical Ada DRAM latency |
| `l1_latency` | 30 | typical L1 hit latency |
| `shared_latency` | 8 | typical shared latency |

## Closed-form ceilings (no simulation)

| kernel | L1 cycles | DRAM cycles | predicted bound |
|---|---:|---:|---|
| v2 | 528 | 615 | DRAM |
| v3 | 2064 | 615 | L1 |
| v4 | 32 | 615 | DRAM |

## Stage A - zero-fit prediction

Physical parameters, nothing tuned.

| kernel | ratio (HW) | ratio (model) | err % | LG share (HW) | LG share (model) | err pp |
|---|---:|---:|---:|---:|---:|---:|
| v2 | 1.000 | 1.000 | +0.0 | 0.132 | 0.003 | -12.9 |
| v3 | 2.763 | 3.348 | +21.2 | 0.860 | 0.937 | +7.7 |
| v4 | 1.088 | 1.008 | -7.4 | 0.021 | 0.003 | -1.8 |

Mean |runtime ratio error| = **9.5%**, mean |LG share error| = **7.5 pp**.

## What this does and does not show

**Does:** the model predicts, from access patterns alone, which unit
limits each kernel (v2 DRAM, v3 L1, v4 DRAM) and reproduces the
measured runtime ordering. Because nothing is fitted per kernel, the
model extends to unseen kernels without new parameters.

**Does not:** prove cycle-accurate agreement with NVIDIA hardware.
It is a mechanistic model in the interval-analysis tradition, not a
cycle-accurate simulator, and should be compared against that class of
model rather than against GPGPU-Sim or Accel-Sim.

