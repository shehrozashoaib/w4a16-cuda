# Warp Scheduler Experiment Summary

Lower cycles are better. `speedup_vs_oldest` compares each policy against `oldest_ready` for the same scenario and kernel.

| scenario | kernel | best_policy | cycles | speedup_vs_oldest | lg_throttle | mem_queue | avg_eligible |
|---|---:|---|---:|---:|---:|---:|---:|
| calibrated | v2 | l1_throttle_aware | 21524 | 1.569 | 0.063 | 0.000 | 4.65 |
| calibrated | v3 | scoreboard_aware | 16767 | 1.158 | 0.584 | 0.000 | 29.95 |
| calibrated | v4 | oldest_ready | 33752 | 1.000 | 0.136 | 0.000 | 3.66 |
| relaxed_l1 | v2 | l1_throttle_aware | 20564 | 1.242 | 0.002 | 0.000 | 2.76 |
| relaxed_l1 | v3 | l1_throttle_aware | 10372 | 1.134 | 0.007 | 0.000 | 19.12 |
| relaxed_l1 | v4 | oldest_ready | 29164 | 1.000 | 0.000 | 0.000 | 1.72 |
| tight_mem_queue | v2 | l1_throttle_aware | 34636 | 1.058 | 0.169 | 0.234 | 9.82 |
| tight_mem_queue | v3 | l1_throttle_aware | 16244 | 1.001 | 0.567 | 0.012 | 29.30 |
| tight_mem_queue | v4 | oldest_ready | 33752 | 1.000 | 0.136 | 0.000 | 3.66 |
| v4_more_occupancy | v2 | l1_throttle_aware | 21524 | 1.569 | 0.063 | 0.000 | 4.65 |
| v4_more_occupancy | v3 | scoreboard_aware | 16767 | 1.158 | 0.584 | 0.000 | 29.95 |
| v4_more_occupancy | v4 | round_robin | 26771 | 1.001 | 0.200 | 0.000 | 9.71 |

## Interpretation Checklist

- If `lg_throttle` is high, the policy is fighting L1/TEX issue pressure.
- If `mem_queue` is high, the model has too many outstanding loads in flight.
- If `avg_eligible` is low, the scheduler has little freedom; policy changes should have small impact.
- If v4 improves when `v4_warps` increases, occupancy loss is the dominant modeled cost.
