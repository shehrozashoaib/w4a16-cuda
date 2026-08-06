# Scheduler Policy Contribution Report

Scenario: `calibrated`, using the Nsight-backed simulator configuration.

| kernel | policy | cycles | speedup_vs_oldest | lg_throttle | long_scoreboard | dependency | avg_eligible |
|---|---|---:|---:|---:|---:|---:|---:|
| v2 | oldest_ready | 12601 | 1.000 | 0.404 | 0.537 | 0.032 | 20.62 |
| v2 | l1_throttle_aware | 8980 | 1.403 | 0.150 | 0.754 | 0.044 | 8.67 |
| v2 | scoreboard_aware | 9237 | 1.364 | 0.168 | 0.733 | 0.043 | 9.51 |
| v2 | bottleneck_adaptive | 8966 | 1.405 | 0.146 | 0.755 | 0.045 | 8.52 |
| v3 | oldest_ready | 35436 | 1.000 | 0.859 | 0.105 | 0.011 | 42.41 |
| v3 | l1_throttle_aware | 34905 | 1.015 | 0.848 | 0.106 | 0.011 | 41.87 |
| v3 | scoreboard_aware | 34905 | 1.015 | 0.847 | 0.106 | 0.011 | 41.84 |
| v3 | bottleneck_adaptive | 34903 | 1.015 | 0.848 | 0.106 | 0.011 | 41.88 |
| v4 | oldest_ready | 12993 | 1.000 | 0.097 | 0.130 | 0.744 | 5.98 |
| v4 | l1_throttle_aware | 12993 | 1.000 | 0.097 | 0.130 | 0.744 | 5.98 |
| v4 | scoreboard_aware | 12993 | 1.000 | 0.097 | 0.130 | 0.744 | 5.98 |
| v4 | bottleneck_adaptive | 12993 | 1.000 | 0.097 | 0.130 | 0.744 | 5.98 |

## Bottleneck-Adaptive Pseudocode

```text
if eligible_warps <= low_eligible_threshold:
    choose oldest_ready
else:
    penalty = 0
    if recent_lg_throttle and next_inst is LOAD_X:
        penalty += high
    if many_warps_waiting_on_long_scoreboard and next_inst is LOAD_WEIGHT:
        penalty += high
    choose ready warp with lowest penalty, then oldest_ready tie-break
```

## Interpretation

- On `v2`, the adaptive policy reduces LG throttle and improves over oldest-ready.
- On `v3`, the adaptive policy mostly ties the best L1-aware strategy because v3 is dominated by LG pressure.
- On `v4`, scheduling has little room to help because the calibrated bottleneck is dependency/shared-memory cost, not L1 issue choice.
