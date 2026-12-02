# Model vs Nsight Compute (N=1 decode, one 4096 x 11008 layer, 2.23 GHz, 957 GB/s)

Columns: us | DRAM GB/s | DRAM % | L1 % | issue % | warps/SM | eligible/scheduler | top stalls | limiter
Level 1 = warp_sched_sim.py unchanged. Level 2 = + async loads, shared-memory wavefronts. Level 3 = + execution pipes, predicated-off LSU ops, derived gather conflicts, measured shared latency (added after seeing the level 1/2 comparison).

## dense  (grid 512, 4 resident blocks/SM, 82 inst/warp-tile)
```
  L1 predicted :   96.7 |  955 |  97 |   3 |   3 | 16.0 | 0.04 | long_scoreboard,barrier            | DRAM
  L2 predicted :   92.2 | 1001 | 102 |   6 |   4 | 16.0 | 0.04 | long_scoreboard,barrier            | DRAM
  L3 predicted :   92.3 |  999 | 102 |   6 |   4 | 16.0 | 0.04 | long_scoreboard,short_scoreboard   | DRAM
  measured     :  105.4 |  886 |  90 |  11 |   3 | 14.8 | 0.04 | long_scoreboard,barrier            | DRAM
  counters L3/ncu: instructions 3.7/3.7M  DRAM sectors 2.88/2.82M  shared wavefronts 1.1/1.2M
```
## Tiled-CSL 50%  (grid 512, 4 resident blocks/SM, 570 inst/warp-tile)
```
  L1 predicted :  107.6 |  857 |  87 |   3 |  21 | 16.0 | 0.44 | long_scoreboard,not_selected       | DRAM
  L2 predicted :   96.9 |  952 |  97 |  17 |  23 | 16.0 | 0.29 | long_scoreboard,short_scoreboard   | DRAM
  L3 predicted :   97.8 |  944 |  96 |  21 |  23 | 16.0 | 0.32 | long_scoreboard,math_pipe_throttle | DRAM
  measured     :  103.7 |  900 |  92 |  25 |  23 | 14.8 | 0.30 | long_scoreboard,short_scoreboard   | DRAM
  counters L3/ncu: instructions 25.7/24.5M  DRAM sectors 2.88/2.83M  shared wavefronts 5.8/4.5M
```
## Tiled-CSL 70%  (grid 512, 4 resident blocks/SM, 570 inst/warp-tile)
```
  L1 predicted :   73.7 |  783 |  80 |   3 |  31 | 16.0 | 0.68 | long_scoreboard,not_selected       | DRAM
  L2 predicted :   59.4 |  946 |  96 |  21 |  38 | 16.0 | 0.55 | long_scoreboard,not_selected       | DRAM
  L3 predicted :   59.8 |  940 |  96 |  31 |  38 | 16.0 | 0.53 | long_scoreboard,math_pipe_throttle | DRAM
  measured     :   60.8 |  894 |  91 |  44 |  37 | 15.4 | 0.48 | long_scoreboard,selected           | DRAM
  counters L3/ncu: instructions 25.7/24.5M  DRAM sectors 1.76/1.70M  shared wavefronts 5.3/4.8M
```
## Tiled-CSL 90%  (grid 512, 4 resident blocks/SM, 570 inst/warp-tile)
```
  L1 predicted :   42.8 |  539 |  55 |   3 |  53 | 16.0 | 1.38 | long_scoreboard,not_selected       | latency
  L2 predicted :   26.5 |  707 |  72 |  31 |  85 | 16.0 | 2.38 | not_selected,long_scoreboard       | L1/issue pipe
  L3 predicted :   44.3 |  424 |  43 |  37 |  51 | 16.0 | 1.52 | math_pipe_throttle,short_scoreboard | L1/issue pipe
  measured     :   33.2 |  551 |  56 |  83 |  71 | 13.8 | 1.38 | selected,not_selected              | L1/issue pipe
  counters L3/ncu: instructions 25.7/24.5M  DRAM sectors 0.59/0.57M  shared wavefronts 4.9/4.8M
```
## Tiled-CSL+reorder 90%  (grid 512, 4 resident blocks/SM, 570 inst/warp-tile)
```
  L1 predicted :   42.8 |  539 |  55 |   3 |  53 | 16.0 | 1.38 | long_scoreboard,not_selected       | latency
  L2 predicted :   25.8 |  728 |  74 |  27 |  87 | 16.0 | 2.44 | not_selected,long_scoreboard       | L1/issue pipe
  L3 predicted :   43.8 |  428 |  44 |  35 |  51 | 16.0 | 1.52 | math_pipe_throttle,short_scoreboard | L1/issue pipe
  measured     :   33.1 |  553 |  56 |  83 |  71 | 13.8 | 1.38 | selected,not_selected              | L1/issue pipe
  counters L3/ncu: instructions 25.7/24.5M  DRAM sectors 0.59/0.57M  shared wavefronts 4.5/4.6M
```
## bitmap 50%  (grid 512, 2 resident blocks/SM, 504 inst/warp-tile)
```
  L1 predicted :   64.7 |  802 |  82 |   3 |  31 |  8.0 | 0.39 | long_scoreboard,short_scoreboard   | DRAM
  L2 predicted :   54.7 |  949 |  97 |  44 |  36 |  8.0 | 0.42 | long_scoreboard,short_scoreboard   | DRAM
  L3 predicted :   75.4 |  689 |  70 |  59 |  26 |  8.0 | 0.40 | short_scoreboard,math_pipe_throttle | latency (low occupancy)
  measured     :   64.9 |  787 |  80 |  35 |  26 |  7.8 | 0.28 | long_scoreboard,wait               | DRAM
  counters L3/ncu: instructions 22.8/17.9M  DRAM sectors 1.62/1.60M  shared wavefronts 13.6/5.8M
```
## bitmap 70%  (grid 512, 2 resident blocks/SM, 481 inst/warp-tile)
```
  L1 predicted :   64.7 |  802 |  82 |   3 |  31 |  8.0 | 0.39 | long_scoreboard,short_scoreboard   | DRAM
  L2 predicted :   42.6 |  812 |  83 |  55 |  45 |  8.0 | 0.65 | long_scoreboard,short_scoreboard   | DRAM
  L3 predicted :   70.5 |  491 |  50 |  24 |  27 |  8.0 | 0.37 | short_scoreboard,math_pipe_throttle | latency (low occupancy)
  measured     :   56.6 |  583 |  59 |  37 |  29 |  7.9 | 0.32 | long_scoreboard,wait               | latency (low occupancy)
  counters L3/ncu: instructions 21.7/17.6M  DRAM sectors 1.08/1.03M  shared wavefronts 4.9/5.0M
```
## bitmap 90%  (grid 512, 2 resident blocks/SM, 458 inst/warp-tile)
```
  L1 predicted :   55.4 |  521 |  53 |   3 |  34 |  8.0 | 0.47 | long_scoreboard,short_scoreboard   | latency (low occupancy)
  L2 predicted :   41.3 |  419 |  43 |  56 |  44 |  8.0 | 0.68 | long_scoreboard,short_scoreboard   | latency (low occupancy)
  L3 predicted :   71.6 |  242 |  25 |  23 |  25 |  8.0 | 0.40 | short_scoreboard,math_pipe_throttle | latency (low occupancy)
  measured     :   53.1 |  282 |  29 |  38 |  30 |  7.8 | 0.34 | long_scoreboard,wait               | latency (low occupancy)
  counters L3/ncu: instructions 20.7/17.0M  DRAM sectors 0.54/0.47M  shared wavefronts 4.9/4.0M
```
## cuSPARSELt 2:4 (best alg)  (grid 32, 1 resident blocks/SM, 137 inst/warp-tile)
```
  L1 predicted :  237.4 |  237 |  24 |   3 |   4 |  4.0 | 0.04 | long_scoreboard,short_scoreboard   | idle SMs
  L2 predicted :   58.6 |  963 |  98 |  56 |  18 |  4.0 | 0.18 | long_scoreboard,short_scoreboard   | DRAM
  L3 predicted :  153.8 |  367 |  37 |  21 |   7 |  4.0 | 0.07 | wait,short_scoreboard              | idle SMs
  measured     :   87.3 |  583 |  59 |  34 |  13 |  4.0 | 0.13 | math_pipe_throttle,wait            | idle SMs
  counters L3/ncu: instructions 3.0/3.0M  DRAM sectors 1.76/1.59M  shared wavefronts 2.1/2.0M
```

## Scorecard

| level | limiter named correctly | mean abs. time error |
|---|---|---|
| L1 | 6/9 | 31% |
| L2 | 7/9 | 18% |
| L3 | 8/9 | 26% |

## Predictions for kernels that do not exist yet (level 3)

```
  bitmap 90%, staging buffer trimmed so 4 blocks fit per SM
        45.8 |  377 |  38 |  36 |  39 | 16.0 | 1.02 | math_pipe_throttle,short_scoreboard | L1/issue pipe
  bitmap 50%, same change
        55.8 |  929 |  95 |  80 |  36 | 16.0 | 0.52 | long_scoreboard,short_scoreboard   | DRAM
  cuSPARSELt tile, but one block on EVERY SM (grid 128)
       231.0 |  976 |  99 |  14 |   5 |  4.0 | 0.05 | long_scoreboard,wait               | DRAM
  our 2:4 kernel: dense pipeline + mma.sp, 9 bits/weight, grid 512
        57.8 |  998 | 102 |   8 |   8 | 16.0 | 0.10 | long_scoreboard,short_scoreboard   | DRAM
```
