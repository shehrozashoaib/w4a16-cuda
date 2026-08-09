# Warp Scheduler Experiment Summary

Lower cycles are better. `speedup_vs_oldest` compares each policy against `oldest_ready` for the same scenario and kernel.

| scenario | kernel | best_policy | cycles | speedup_vs_oldest | lg_throttle | long_scoreboard | dependency | avg_eligible |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| calibrated | v2 | bottleneck_adaptive | 8966 | 1.405 | 0.146 | 0.755 | 0.045 | 8.52 |
| calibrated | v3 | bottleneck_adaptive | 34903 | 1.015 | 0.848 | 0.106 | 0.011 | 41.88 |
| calibrated | v4 | oldest_ready | 12993 | 1.000 | 0.097 | 0.130 | 0.744 | 5.98 |

## Bottleneck-Adaptive Policy

Pseudocode:

```text
if eligible_warps <= low_eligible_threshold:
    choose oldest_ready
elif recent_lg_throttle:
    prefer compute/shared work, avoid LOAD_X
elif many_warps_waiting_on_long_scoreboard:
    prefer compute/shared work, avoid new global weight loads
else:
    choose oldest_ready
```

## Interpretation Checklist

- If `lg_throttle` is high, the policy is fighting L1/TEX issue pressure.
- If `mem_queue` is high, the model has too many outstanding loads in flight.
- If `avg_eligible` is low, the scheduler has little freedom; policy changes should have small impact.
- If v4 improves strongly when shared-memory cost is removed, the calibrated v4 cost is mostly dependency/shared-memory overhead.
