# Batch sweep: MEASURED

K=4096, N=11008. Predictions in `batch_predictions.md`, committed first.

| B | variant | regs | smem KB | rel err | ms | vs cuBLAS | TFLOP/s |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | global_x | 31 | 0.0 | 2.8e-04 | 0.0922 | 2.86x | 1.0 |
| 1 | shared_x | 29 | 8.0 | 2.8e-04 | 0.0983 | 2.68x | 0.9 |
| 2 | global_x | 39 | 0.0 | 2.8e-04 | 0.1577 | 2.02x | 1.1 |
| 2 | shared_x | 31 | 16.0 | 2.8e-04 | 0.1116 | 2.85x | 1.6 |
| 4 | global_x | 40 | 0.0 | 2.8e-04 | 0.5683 | 0.56x | 0.6 |
| 4 | shared_x | 39 | 32.0 | 2.8e-04 | 0.2068 | 1.54x | 1.7 |
| 8 | global_x | 40 | 0.0 | 2.8e-04 | 2.2344 | 0.14x | 0.3 |
| 8 | shared_x | 40 | 64.0 | 2.8e-04 | 0.9411 | 0.34x | 0.8 |
| 16 | global_x | 40 | 0.0 | 2.8e-04 | 4.4585 | 0.07x | 0.3 |

## Not measured

| B | variant | reason |
|---:|---|---|
| 16 | shared_x | skipped_smem |
