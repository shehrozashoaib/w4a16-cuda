# Warp Scheduler Simulator Calibration

The simulator is calibrated to match qualitative Nsight trends, not exact NVIDIA cycle behavior.

## Nsight Target

| version | time_us | lg_throttle | long_scoreboard | issue_active | active_warps |
|---|---:|---:|---:|---:|---:|
| v2 | 69.248 | 1.69 | 11.14 | 0.59 | 43.15 |
| v3 | 191.328 | 40.33 | 6.55 | 0.18 | 42.22 |
| v4 | 75.360 | 0.24 | 11.22 | 0.52 | 43.85 |

## Best Simulator Calibration

| knob | value |
|---|---:|
| `k` | 4096 |
| `l1_latency` | 4 |
| `l1_issue` | 1 |
| `shared_latency` | 72 |
| `v3_l1_replay_rounds` | 144 |
| `v4_warps` | 48 |
| `v4_stage_rounds` | 32 |
| `barrier_latency` | 80 |

## Ratio Match

| ratio | Nsight target | simulator |
|---|---:|---:|
| v3 / v2 runtime | 2.763 | 2.812 |
| v4 / v2 runtime | 1.088 | 1.031 |

## Simulator Bottleneck Table

| version | cycles | lg_throttle_frac | scheduler_util | avg_eligible_warps |
|---|---:|---:|---:|---:|
| v2 | 12601 | 0.404 | 0.265 | 20.62 |
| v3 | 35436 | 0.859 | 0.285 | 42.41 |
| v4 | 12993 | 0.097 | 0.306 | 5.98 |

## Claim We Can Defend

The simulator reproduces the main profiling trends: v3 is the LG-throttle-heavy slow case; v4 removes most of that pressure and lands near v2; v4 does not require an artificial occupancy collapse.

## Claim We Should Not Make

This does not prove cycle-accurate NVIDIA behavior. It is a calibrated, workload-specific scheduling model.
