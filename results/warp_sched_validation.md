# Derivation Validation: predicted vs measured memory traffic

The model derives L1TEX wavefront counts from each kernel's indexing
alone. Nsight measures the same quantity. This table tests the memory
derivation in isolation -- no latency, pipe rate, occupancy or
scheduler is involved, so any disagreement is localised.

| shape (KxN) | kernel | predicted wavefronts | measured | err % | pred warps/SM | meas warps/SM |
|---|---|---:|---:|---:|---:|---:|
| 4096x11008 | v1 | 12,681,216 | 12,682,002 | -0.0 | 48 | 8.00 |
| 4096x11008 | v2 | 6,164,480 | 6,250,356 | -1.4 | 48 | 43.59 |
| 4096x11008 | v3 | 23,072,768 | 23,158,559 | -0.4 | 48 | 42.24 |
| 4096x11008 | v4 | 704,512 | 6,605,349 | -89.3 | 48 | 43.74 |
| 4096x11008 | v5 | 6,538,752 | 6,314,147 | +3.6 | 48 | 43.24 |
| 4096x4096 | v1 | 4,718,592 | 4,718,880 | -0.0 | 48 | 8.00 |
| 4096x4096 | v2 | 2,293,760 | 2,323,725 | -1.3 | 48 | 38.91 |
| 4096x4096 | v3 | 8,585,216 | 8,615,451 | -0.4 | 48 | 35.62 |
| 4096x4096 | v4 | 262,144 | 2,456,250 | -89.3 | 48 | 40.43 |
| 4096x4096 | v5 | 2,433,024 | 2,347,504 | +3.6 | 48 | 38.91 |
| 11008x4096 | v1 | 18,317,312 | 8,902,939 | +105.7 | 48 | 7.97 |
| 11008x4096 | v2 | 6,164,480 | 6,194,755 | -0.5 | 48 | 38.51 |
| 11008x4096 | v3 | 21,463,040 | 23,117,738 | -7.2 | 48 | 35.34 |
| 11008x4096 | v4 | 667,648 | 6,574,615 | -89.8 | 32 | 29.80 |
| 11008x4096 | v5 | 6,303,744 | 6,224,940 | +1.3 | 48 | 38.38 |

**Mean |wavefront error| across global-memory kernels (v1, v2, v3, v5): 10.4%** over 12 kernel/shape pairs.

## Known gap: v4

v4 stages activations in shared memory. The model charges shared
accesses zero L1TEX cost, but the hardware routes them through the
same unified L1TEX data path, so they do consume pipe bandwidth --
hence the large v4 error. Note this is a *bandwidth accounting* gap,
not a stall-classification error: v4's measured LG-throttle ratio is
0.21, so the model is right that shared traffic does not throttle the
local/global issue queue.

Resolving it requires a bank-conflict cost rule (shared memory is 32
banks x 4 B, not 128-byte lines) plus SASS inspection to determine
whether the compiler merged the eight consecutive `s_x[k0+j]` reads
into wider LDS instructions. Left open and stated rather than fitted.

