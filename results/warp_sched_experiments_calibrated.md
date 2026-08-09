# Warp Scheduler Experiment Summary

Lower cycles are better. `speedup_vs_oldest` compares each policy against `oldest_ready` for the same scenario and kernel.

| scenario | kernel | best_policy | cycles | speedup_vs_oldest | lg_throttle | mem_queue | avg_eligible |
|---|---:|---|---:|---:|---:|---:|---:|
| calibrated | v2 | l1_throttle_aware | 8980 | 1.403 | 0.150 | 0.000 | 8.67 |
| calibrated | v3 | l1_throttle_aware | 34905 | 1.015 | 0.848 | 0.000 | 41.87 |
| calibrated | v4 | oldest_ready | 12993 | 1.000 | 0.097 | 0.000 | 5.98 |

## Interpretation Checklist

- If `lg_throttle` is high, the policy is fighting L1/TEX issue pressure.
- If `mem_queue` is high, the model has too many outstanding loads in flight.
- If `avg_eligible` is low, the scheduler has little freedom; policy changes should have small impact.
- If v4 improves strongly when shared-memory cost is removed, the calibrated v4 cost is mostly dependency/shared-memory overhead.
