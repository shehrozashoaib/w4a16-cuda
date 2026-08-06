# Project Plan: Accuracy-Aware W4A16 LLM Inference on Ada

## One-line goal

Build a polished, reproducible CUDA project showing how 4-bit weight-only
inference trades accuracy for speed, then improve that tradeoff with a custom
outlier-aware W4A16 kernel.

## Final portfolio claim

This project implements a from-scratch W4A16 CUDA GEMV kernel for batch-1 LLM
inference, validates it on real GPT-2 weights, profiles it with Nsight Compute,
and extends the baseline with an outlier-aware quantization path that recovers
accuracy while preserving most of the memory-bandwidth speedup.

## Why this is stronger than the current repo

The current repo proves that reading 4-bit weights can beat cuBLAS FP16 for
single-token GEMV. That is a strong systems-learning result, but the basic idea
is known.

The upgraded project asks a better question:

> Can we keep the speed advantage of W4A16 while reducing the real model output
> error caused by naive 4-bit quantization?

That turns the work from a reproduction into an engineering study with a clear
accuracy/speed Pareto curve.

## Main deliverables

1. Reproducible benchmark suite
   - Random Llama-like shapes.
   - Real GPT-2 layer weights.
   - Same table format for correctness, quantization error, runtime, bandwidth,
     and speedup.

2. Quantization study
   - Group-size sweep: 32, 64, 128, 256.
   - Asymmetric min/max W4 baseline, already implemented.
   - Optional symmetric W4 comparison if time allows.
   - Calibration-set output error, not just weight reconstruction error.

3. Outlier-aware W4A16 path
   - Select important input columns using calibration activations and weight
     magnitude.
   - Store most weights in packed 4-bit.
   - Store a small number of sensitive columns in FP16 sidecar weights.
   - New kernel computes: y = W4_dequant @ x + W_outlier_fp16 @ x_outlier.

4. Nsight-backed performance diagnosis
   - Compare v2 W4A16 baseline against outlier-aware kernel.
   - Explain whether the new kernel remains DRAM-bound or shifts bottleneck.
   - Include at least one `.ncu-rep` and a summarized profiler table.

5. Application-ready packaging
   - Clean README with honest claims.
   - `SETUP.md` and `requirements.txt`.
   - `results/` tables and plots.
   - Short report: motivation, method, results, limitations, future work.

## Three-week schedule

### Week 1: Make the baseline rigorous

Goal: every current claim becomes reproducible from one command.

- Freeze the existing v1-v4 kernel benchmark.
- Add `bench_layers.py` for real GPT-2 layer benchmarking.
- Save results as CSV/Markdown under `results/`.
- Add group-size sweep for W4 quantization error and speed.
- Produce first plot: speedup vs quantization error.

Exit criteria:

- One command regenerates the main random-shape table.
- One command regenerates the GPT-2 layer table.
- README headline is backed by saved result files.

### Week 2: Add the real project contribution

Goal: improve the accuracy/speed tradeoff beyond naive W4.

- Implement calibration activation collection for GPT-2 layers.
- Rank outlier columns by importance.
- Implement sidecar quantization format.
- Implement `v5_outlier.py` kernel.
- Compare W4 baseline vs W4+outlier sidecar across multiple outlier budgets.

Exit criteria:

- A table like:
  - 0% outliers: fastest, highest quant error.
  - 0.5% outliers: slightly slower, lower error.
  - 1% outliers: still fast, much lower error.
  - 2% outliers: accuracy-focused point.

### Week 3: Polish into an application artifact

Goal: make it readable, defensible, and impressive.

- Run Nsight on the final kernels.
- Write `REPORT.md` in paper style.
- Update README around the actual final claim.
- Add diagrams for packed layout and outlier sidecar.
- Add a small CLI demo that prints the final headline table.
- Prepare GitHub repo for review.

Exit criteria:

- The repo tells a complete story without needing this chat.
- Results are reproducible.
- Claims are precise and not overhyped.

## Success metrics

Minimum acceptable:

- v2 W4A16 remains around 2x+ faster than cuBLAS FP16 on batch-1 GEMV.
- Kernel error vs dequantized reference stays near 1e-3 or below.
- Quantization error is measured on real model layers.
- Outlier-aware path shows a clear accuracy improvement at a modest speed cost.

Strong outcome:

- Reduce GPT-2 layer output quantization error substantially versus naive W4
  while preserving more than 2x speedup over cuBLAS FP16 on at least the larger
  linear layers.

Stretch outcome:

- Compare against one production quantized baseline such as bitsandbytes,
  vLLM AWQ/GPTQ, or llama.cpp/GGUF, depending on what runs cleanly on Windows.

## Honest limitations

- This is not a replacement for vLLM, Unsloth, TensorRT-LLM, Marlin, or ExLlama.
- The current kernel is a single-token GEMV path, not a full serving engine.
- End-to-end token/sec will depend on attention, KV cache, sampling, batching,
  and model integration.
- The valuable claim is kernel-level understanding plus an accuracy/speed study.

## Immediate next task

Create the Week 1 benchmark suite:

1. `bench_layers.py` loads GPT-2, runs selected layers, and saves CSV results.
2. `sweep_quant.py` measures group-size accuracy/compression tradeoffs.
3. `results/` stores timestamped outputs for the README and report.
