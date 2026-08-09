# Batch sweep: MEASURED

K=4096, N=11008. Predictions in `batch_predictions.md`, committed first.

| B | variant | regs | smem KB | rel err | ms | vs cuBLAS | TFLOP/s |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | tiled | 35 | 2.0 | 2.8e-04 | 0.1065 | 2.46x | 0.8 |
| 2 | tiled | 39 | 3.0 | 2.8e-04 | 0.1147 | 2.78x | 1.6 |
| 4 | tiled | 40 | 5.0 | 2.8e-04 | 0.1874 | 1.70x | 1.9 |
| 8 | tiled | 40 | 9.0 | 2.8e-04 | 0.3379 | 0.94x | 2.1 |
| 16 | tiled | 48 | 17.0 | 2.8e-04 | 0.7035 | 0.45x | 2.1 |
| 32 | tiled | 56 | 33.0 | 2.8e-04 | 1.8012 | 0.18x | 1.6 |
| 64 | tiled | 93 | 65.0 | 2.8e-04 | 5.3770 | 0.06x | 1.1 |
