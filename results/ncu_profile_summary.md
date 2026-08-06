# Nsight Compute Calibration Summary

These metrics are extracted from saved `.ncu-rep` files. They are used as qualitative calibration targets for the simulator.

| report | version | time_us | regs | dyn_smem_B | occ_limit_warps | active_warps | issue_active | lg_throttle | long_scoreboard | l1tex_active_pct |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| profile_v2_v3.ncu-rep | v2 | 69.536 | 31 | 0 | 6 | 43.04 | 0.59 | 1.62 | 11.38 | 85.1 |
| profile_v2_v3.ncu-rep | v3 | 191.104 | 39 | 0 | 6 | 42.25 | 0.18 | 40.32 | 6.47 | 98.6 |
| profile_full.ncu-rep | v2 | 69.248 | 31 | 0 | 6 | 43.15 | 0.59 | 1.69 | 11.14 | 85.0 |
| profile_full.ncu-rep | v3 | 191.328 | 39 | 0 | 6 | 42.22 | 0.18 | 40.33 | 6.55 | 98.5 |
| profile_full.ncu-rep | v4 | 75.360 | 36 | 8 | 6 | 43.85 | 0.52 | 0.24 | 11.22 | 80.4 |
