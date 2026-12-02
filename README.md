# W4A16: Making 4-bit LLM Inference Fast, and Finding Out Why It Stops

A study of one operation — the matrix multiply at the heart of running a large
language model — taken through three levels: **CUDA kernels**, a **validated
model of the GPU**, and a **hardware datapath in Verilog**.

**Headline:** the kernel runs **2.7–2.9× faster than PyTorch's standard path**.
More interestingly, the project then shows *why it cannot go much faster*, and
that the reason is not the one people usually assume.

Hardware: NVIDIA RTX 4500 Ada (sm_89), 60 SMs, 24 GB.

---

## Table of contents

| Part | What it covers |
|---|---|
| [1. The problem](#1-the-problem-in-plain-terms) | Why LLM generation is slow, and where the time goes |
| [2. The kernels](#2-part-one--the-cuda-kernels) | Five versions, what each taught, and one useful failure |
| [3. The model](#3-part-two--a-model-of-the-gpu) | Building an instrument to ask "what if?" |
| [3b. The model on sparse kernels](#3b-the-model-carried-into-the-sparse-decode-study) | Four stages of the same instrument, scored on a harder problem |
| [4. Batching](#4-part-three--the-batch-study) | Predicting behaviour before measuring it |
| [5. Hardware](#5-part-four--the-datapath-in-verilog) | What dedicated silicon would look like |
| [6. Conclusions](#6-what-it-all-means) | What the whole thing adds up to |

---

## 1. The problem, in plain terms

When an LLM writes text, it produces **one word at a time**. To produce each
word it must read **every weight in the model** — billions of numbers — from
memory.

That is the bottleneck. Not the maths. The **reading**.

```
   For each word the model generates:

   ┌──────────────┐   read ALL weights    ┌──────────────┐
   │    memory    │ ────────────────────► │   GPU cores  │
   │  (14 GB for  │                       │  (do one     │
   │   a 7B model)│                       │   multiply   │
   └──────────────┘                       │   per weight)│
                                          └──────────────┘
        SLOW: this is the bottleneck           FAST: mostly idle
```

Each weight is read from memory, used for **one** multiplication, and thrown
away. The GPU's arithmetic units sit around waiting.

**The fix: make the weights smaller.** Store each weight in 4 bits instead of
16. Now you read a quarter as many bytes, so you finish four times sooner. The
extra work to unpack the small numbers is free, because the arithmetic units
were idle anyway.

On this GPU, for a 7-billion-parameter model:

| weights stored as | bytes read per word | speed |
|---|---|---|
| 16-bit (normal) | 14 GB | **26 words/sec** |
| 4-bit (this project) | 3.5 GB | **105 words/sec** |

That difference is what makes running an LLM on your own computer practical.
It is the reason tools like llama.cpp and Ollama exist.

### The one number everything is measured against

Before optimising anything, we measured how fast this GPU can actually move
data:

| | |
|---|---|
| Advertised bandwidth | 432.0 GB/s |
| **Actually achievable** | **368.9 GB/s** (85.4% of advertised) |

Every result below is quoted against the **measured** number, not the sticker.
Using the sticker figure would make our kernels look worse than they are.

> **A trap we hit early.** Our first benchmark reported *466% of peak* — which
> is impossible. The reason: a 32 MB weight matrix fits inside this GPU's 48 MB
> cache, so after the first run it never touched real memory again. We were
> measuring the cache. Every benchmark now clears the cache between runs. Real
> LLMs have gigabytes of weights and never get this benefit.

---

## 2. Part one — the CUDA kernels

We wrote five versions of the same calculation, each one testing a different
idea about how to organise the work.

### Version 1: one thread per output

The obvious approach. The GPU has thousands of threads; give each one a row of
the matrix to work on.

```
   thread 0  ──►  row 0     ┐
   thread 1  ──►  row 1     │  each thread walks its whole row alone
   thread 2  ──►  row 2     │
     ...                    ┘
```

**Result: 0.68× — slower than PyTorch.** Two things went wrong.

**Problem A — most of the GPU was idle.** With 4096 rows and 256 threads per
group, we launched only 16 groups onto a GPU with 60 processors. **44
processors got no work at all.** Occupancy was 4.4%.

**Problem B — wasteful memory reads.** Memory hardware always fetches a
**128-byte block**, even if you only want 4 bytes of it. Neighbouring threads
were working on different rows, which sit far apart in memory, so every thread
triggered its own fetch and 97% of every fetch was thrown away.

```
   thread 0 wants 4 bytes ► [############### 128 bytes fetched ###############]
                             ^^^^ used                    wasted ─────────────►
   thread 1 wants 4 bytes ► [############### another 128 bytes ###############]
                             ^^^^ used                    wasted ─────────────►
```

### Version 2: one *warp* per output — the winner

A **warp** is 32 threads that the GPU always runs together in lockstep. Instead
of one thread per row, put a whole warp on each row and have the 32 threads
split the work.

```
   warp 0 (32 threads) ──►  row 0 : thread 0 takes chunk 0, thread 1 chunk 1, ...
   warp 1 (32 threads) ──►  row 1
     ...
```

This fixes **both** problems at once:

- **32× more threads**, so the whole GPU is busy.
- The 32 threads now read **neighbouring** chunks of memory, so one 128-byte
  fetch serves all of them. Nothing wasted.

The 32 partial answers are then combined using `__shfl_down_sync`, an
instruction that lets threads in a warp pass numbers directly to each other
without going through memory.

**Result: 2.90× faster than PyTorch, at 85% of the memory speed limit.**

### Versions 3 and 4: a useful failure

Version 3 applied a standard optimisation — read 16 bytes per instruction
instead of 4. It **made things worse**: 2.90× dropped to 1.65×.

The profiler explained it:

| | v2 (good) | v3 (worse) |
|---|---|---|
| Memory bandwidth used | **85.5%** | 29.9% |
| L1 cache pipe used | 84.5% | **98.5%** |
| What threads waited on | waiting for data | **waiting for the pipe** |

Version 3 made the *weight* reads so efficient that it exposed a different
bottleneck: the small activation reads were now flooding the L1 cache pipe.
**The bottleneck moved rather than disappearing.**

Version 4 confirmed this by moving the activations into shared memory, a
separate path. The L1 pressure dropped and most of the loss came back — proving
the diagnosis — but it still didn't beat v2, because v2 was already at the
memory speed limit and v4 only added overhead.

### Kernel results

| Version | GB/s | % of max | vs PyTorch |
|---|---|---|---|
| PyTorch (cuBLAS, 16-bit) | 341 | 92.6% | 1.00× |
| v1 — one thread per row | 85 | 23% | 0.94× |
| **v2 — one warp per row** | **263** | **71%** | **2.90×** |
| v3 — wider reads | 150 | 41% | 1.65× |
| v4 — shared-memory activations | 239 | 65% | 2.63× |

![Kernel progression](figures/1_kernel_progression.png)

> **The lesson:** the fastest kernel is the **simplest one that reaches the
> speed limit**. Once v2 hit the limit, extra sophistication could only add
> cost. Reaching the bound is the goal; collecting techniques is not.

### On real model weights

Running v2 on actual GPT-2 layers confirms it works outside a benchmark:

| layer | kernel correctness | quantization error | speedup |
|---|---|---|---|
| attention QKV | 2.6e-04 ✓ | 10.7% | ~2× |
| MLP up-projection | 2.8e-04 ✓ | 11.0% | ~2× |

Two separate things, worth keeping apart:

- **Kernel correctness (2.6e-04)** — our kernel agrees with a reference
  calculation. This is *our* code being right.
- **Quantization error (~10%)** — the cost of squeezing weights into 4 bits at
  all. This is the *format*, not our kernel. Production systems (GPTQ, AWQ) use
  calibration data to reduce it substantially, and that improvement would work
  with our kernel unchanged.

---

## 3. Part two — a model of the GPU

### Why build one

Measurement tells you *what happened*. It cannot tell you *what would happen if
the hardware were different*:

- What if the GPU chose which threads to run in a different order?
- What if it had more thread slots?
- What if the cache pipe were faster?

You cannot answer those, because the chip is fixed. So you build a **model** of
the machine and change the model instead. This is what computer architecture
research is.

### How it works

The model simulates one GPU processor, one clock cycle at a time:

```
   every cycle:
     for each of the 4 schedulers:
        ├─ which of my warps have their data and are ready?
        ├─ is the memory pipe free for them to use?
        └─ pick one and run it
     record why each waiting warp was stuck
```

A warp can be in one of three states, and these map exactly onto what the
real profiler reports:

| state | meaning |
|---|---|
| running | executing an instruction |
| **waiting for data** | asked memory for something, it hasn't arrived |
| **blocked** | ready to go, but the memory pipe is busy with someone else |

### The core idea: counting shelves

The model needs to know how long each memory read ties up the hardware. Picture
memory as a library where **each shelf holds 128 bytes**, and the librarian
fetches **one shelf per trip**.

```
   All 32 threads want data from the SAME shelf:

     shelf 0: [ t0 t1 t2 ... t31 ]        →  1 trip   →  fast


   The 32 threads want data from DIFFERENT shelves:

     shelf 0:   [ t0 ....... ]
     shelf 4:   [ t1 ....... ]
     shelf 8:   [ t2 ....... ]      ...   →  32 trips →  32× slower
     shelf 124: [ t31 ...... ]
```

**Same amount of data. 32× the time.** The cost is not how many *bytes* you
want — it is how many *shelves* you must visit.

Applying this to our kernels, using only the array indexing from the source
code:

| kernel | threads are... apart | shelves per read |
|---|---|---|
| v2 | 16 bytes | **4** |
| v3 | 64 bytes | **16** |

**That is why v3 was slower** — computed from the code, not measured, not
guessed.

### The critical fix: computed, not tuned

The first version of this model had **eight adjustable knobs**, three of which
existed only to make specific kernels come out right:

```
   v3_l1_replay_rounds = 144    ← exists only to make v3 slow
   v4_stage_rounds     = 32     ← exists only to make v4 correct
   v4_warps            = 48     ← exists only to set v4's occupancy
```

This is not a model. With one knob per kernel and one target per kernel, it
**cannot be wrong** — which means it cannot be right either. It is a lookup
table in disguise.

We replaced all three with calculations:

| was a tuned number | is now computed from |
|---|---|
| `v3_l1_replay_rounds = 144` | the shelf-counting above |
| `v4_stage_rounds = 32` | `K ÷ threads per block` — arithmetic |
| `v4_warps = 48` | registers and memory used vs. hardware capacity |

What remains describes only the **machine**, and is shared by every kernel:

| parameter | value | where it came from |
|---|---|---|
| cache pipe rate | 1.11 shelves/cycle | measured from a saturated kernel |
| memory rate | 0.104 blocks/cycle | 368.9 GB/s ÷ 60 processors ÷ clock |
| memory delay | 400 cycles | typical for this GPU |

Change the kernel, change nothing else.

### Proving the model isn't lying

Comparing predicted *runtime* to measured *runtime* tells you nothing about
**where** you are wrong. So instead we compared something in the middle:
**how many shelf-trips does the model predict, versus how many the hardware
counted?** No timing involved — just the memory logic, alone.

It immediately caught a real bug:

| kernel | predicted | measured | error |
|---|---|---|---|
| v1 | 7,045,120 | 12,682,002 | **−44.4%** ← wrong |
| v2 | 5,812,224 | 6,250,356 | −7.0% |
| v3 | 22,720,512 | 23,158,559 | −1.9% |

v1 was off by **exactly 1.8×**, identically at every size. A consistent ratio
means a *missing piece*, not random noise.

The missing piece: we had never modelled the **scale and zero-point reads**.
Every kernel reads two extra numbers per group of weights, and in v1 those have
an expensive access pattern. Adding them:

| kernel | before | after |
|---|---|---|
| v1 | −44.4% | **−0.006%** |
| v2 | −7.0% | −1.4% |
| v3 | −1.9% | **−0.4%** |

**Average error 1.8% across 11 of 12 kernel/size combinations.**

![Model validation](figures/2_model_validation.png)

### A result we had to retract

The same check was applied to **eligible warps** — how many warps can run on a
given cycle, which is the number a scheduling policy operates on:

| | model said | hardware said |
|---|---|---|
| v2 | 0.744 | 1.637 |
| v3 | **3.490** | **0.451** |

Not just wrong — **backwards**. The model ranked v3 highest; the hardware
ranked it lowest.

Three countable causes:

1. The model gave each weight **1 arithmetic instruction**; the real code does
   **7** (shift, mask, convert, subtract, multiply, convert, multiply-add). So
   simulated warps had seven times too little work and looked permanently stuck.
2. Arithmetic latency was modelled as 4 cycles in sequence; the real loop is
   unrolled so these overlap. Should be 1.
3. All 4 schedulers could pick from all 48 warps. In reality each scheduler
   owns only 12.

After fixing, v3 correctly ranks lowest (0.304 vs 0.451 measured). But there
was a consequence:

| scheduling policy result | before fix | after fix |
|---|---|---|
| our policy vs. the standard one | **1.405× faster** | **0.985× — no effect** |

**The improvement was an artifact.** It came from warps being artificially
starved of work — a situation that does not exist on real hardware.

And it *should* be zero. v2 is limited by memory bandwidth. A scheduling policy
decides *which* warp goes next; it cannot create bandwidth. When a pipe is
already full, the order you pick things in does not matter.

> Finding this ourselves is worth more than the 1.4× ever was. It would not
> have survived review.

---

## 3b. The model, carried into the sparse-decode study

*(added November 2026; everything in this section is in [`sparse_model/`](sparse_model/), which has its own README)*

The test of an instrument is whether it works on a problem it was not built for.
The follow-up study on **sparse** decode kernels (weights pruned to 50–90% zeros,
on an RTX 4090 with 128 processors) took `warp_sched_sim.py` along. The file
itself was **not edited**; the model was extended on top of it, in stages, so
that each change could be scored on its own:

| stage | what it adds | how it was checked |
|---|---|---|
| Part two model, unchanged | — | names the limiter on 6 of 9 profiled kernels, 31% time error |
| Level 2 | loads that do not block the warp (`cp.async`), shared-memory cost | 7 of 9, 18% |
| Level 3 | execution pipes, bank conflicts derived from the indexing, measured shared latency | 8 of 9, 26% |
| **Measured constants + decode budget (current)** | four constants the levels above had assumed were measured with microbenchmarks: shuffles issue at **half** the assumed rate, popcount costs **four times** the assumed cycles, the sparse tensor-core instruction costs the same slot as the dense one for twice the work, and memory latency rises 2.2× under full load. A static per-tile budget built on them says how many instructions of each kind a kernel may spend per byte and still be memory-bound | chose the two kernels of the sparse study before they existed; both measured as predicted at small batch |

What makes the current stage better is not the cycle loop but the numbers in
it. The clearest proof is a miss: Level 3 predicts the tensor-core kernel K2
within 1–10% at every batch size, and the CUDA-core kernel K1 within 21–23% at
batch 8, but **under-predicts K1 at batch 32 by 87–197%**, because it charges
shuffles no throughput. The measured half-rate shuffle, fed into the budget,
predicts exactly that cliff at batch 16. Folding that constant back into the
cycle loop is the next change, and the K1 miss is the test it has to pass.

Three things the model got right before any counter was read: the vendor 2:4
library is slow because it launches 32 blocks on 128 processors, not because of
its metadata (the "one block per processor" what-if became kernel K0, 1.3×
faster on the same format); Flash-LLM's format stays memory-bound to 70% zeros
and then moves to the cache pipe; the bitmap format is issue-bound from 70%.

---

## 4. Part three — the batch study

### The idea

So far: one word at a time, every weight read for a single multiplication.
**Batching** processes several words at once, so each weight is read once and
used many times.

```
   No batching:  read weight ──► 1 multiply  ──► throw away
   Batch of 8:   read weight ──► 8 multiplies ──► throw away
```

Weight reading stays the same; arithmetic increases 8×. The hope: keep raising
the batch size and eventually there is enough arithmetic that the GPU becomes
limited by *computing* rather than *reading* — a fundamentally better place to
be.

### We predicted before we measured

We ran the validated model at larger batch sizes and **committed the
predictions to version control before writing the kernel** (commit `845a2ed`).
You cannot retrofit an explanation onto a timestamped prediction.

| prediction | outcome |
|---|---|
| Design A becomes pipe-limited at batch 2, 1.57× slower | ✅ measured **1.71×** |
| Design B overtakes Design A at **batch 2** | ✅ **exactly batch 2** |
| Design A's cost stops growing past batch 8 | ❌ **wrong** — grew forever |
| Kernel becomes compute-limited at batch 32 | ⚠️ **half right** |

The wrong one was diagnosable: the model assumed one instruction could fetch
all the batch values together. The real kernel issues them **separately**, and
the compiler does not merge them.

### Three designs

| design | approach | limit |
|---|---|---|
| **global** | read activations from main memory every time | collapses fast — 18 ms at batch 64 |
| **shared** | copy all activations into fast local memory | runs out of local memory at batch 16 |
| **tiled** | copy activations in **chunks** | works to batch 64 — **6.6× faster than global** |

Tiling is the classic technique: instead of copying everything, copy a chunk,
use it, then move to the next chunk.

```
   for each chunk of activations:
       ├─ all threads cooperate to copy the chunk into fast local memory
       ├─ wait for everyone to finish copying
       ├─ every warp uses the chunk for its own row
       └─ wait for everyone to finish using it, before overwriting
```

Because the chunk size is fixed, local memory use **no longer grows with the
problem size**. That is what unlocked batch 64.

![Batch crossover](figures/3_batch_crossover.png)

### What we found: the bottleneck keeps moving

| batch | memory used | cache pipe used | compute used | **what limits it** |
|---|---|---|---|---|
| 1 | **85%** | 85% | — | **main memory** |
| 2 | falling | **high** | — | **cache pipe** |
| 8 | 13.5% | **92%** | 56% | **shared memory** |
| 32 | 4.1% | 71% | 41% | **not enough threads** |

The kernel **does** escape the memory limit — memory use falls from 85% to 4%.

**But it never becomes compute-limited.** Compute peaks at 56% and then falls.
Something else always takes over first.

```
   batch 1        batch 2        batch 8         batch 32
   ┌────────┐    ┌────────┐    ┌────────┐     ┌──────────┐
   │  main  │───►│ cache  │───►│ shared │────►│  thread  │
   │ memory │    │  pipe  │    │ memory │     │  slots   │
   └────────┘    └────────┘    └────────┘     └──────────┘

        the limit moves through four different resources,
                 and never lands on arithmetic
```

![Bottleneck migration](figures/4_bottleneck_migration.png)

This is the project's central finding, and it is a **map**, not a single number.

---

## 5. Part four — the datapath in Verilog

### Why

If arithmetic was never the limit, what would hardware built specifically for
this job look like? We wrote the kernel's inner loop as an actual circuit.

### The design idea

The CUDA kernel does this for every weight:

```
   result += (weight − zero) × scale × activation
```

That `× scale` is a floating-point multiply, **once per weight**. But the scale
is the same for a whole group of 128 weights, so it can be pulled outside:

```
   Σ (w − z) × s × x      =      s × Σ (w − z) × x
   ─────────────────             ─────────────────
   128 scale multiplies          ONE scale multiply
```

Hardware can do this. What remains inside the loop is small whole-number
multiplication — far cheaper than floating point. And splitting a 32-bit word
into eight 4-bit weights, which costs two instructions per weight on the GPU,
is **just wiring** in hardware: free.

### The circuit

```
   32-bit packed word (8 weights)
            │
            ▼
   ┌─────────────────┐  stage 1: split into 8 pieces, subtract zero-point
   │  unpack + zero  │            (splitting is free — pure wiring)
   └─────────────────┘
            ▼
   ┌─────────────────┐  stage 2: 8 small multiplications, all at once
   │  8 multipliers  │
   └─────────────────┘
            ▼
   ┌─────────────────┐  stage 3: add the 8 results together
   │   adder tree    │
   └─────────────────┘
            ▼
   ┌─────────────────┐  stage 4: add to the running total
   │   accumulator   │
   └─────────────────┘
            ▼
       running total   (multiplied by the scale once, at the very end)
```

Eight weights per clock cycle, continuously.

### Results

| check | result |
|---|---|
| Correctness | **PASS — 64/64 cycles match the software exactly** |
| Structural check | **0 problems** |
| Size (iCE40 FPGA) | 2104 logic cells + 399 registers |
| Throughput | **8 weights/cycle** |

The test compares against **this project's own quantizer**, not hand-written
numbers — so if the hardware and the CUDA code disagreed about the data format,
the test would catch it.

> **A bug the simulation could not catch.** The design simulated perfectly but
> failed synthesis with a "combinational loop" warning. The cause was real: a
> loop variable shared between two parts of the design created a circular
> dependency. A simulator runs the code in order and never notices; synthesis
> builds actual wires and does. This is a genuine difference between the two
> tools, and only appears once you try to build the thing.

### The conclusion — which points the other way

| | weights per cycle |
|---|---|
| our CUDA kernel | **5.91** (per GPU processor) |
| this circuit | **8.00** |

A tiny circuit beats an entire GPU processor. That sounds like a win for custom
hardware. **It isn't**, and the reason matters:

The GPU's 5.91 is a **memory limit, not an arithmetic limit**. The kernel runs
at 85% of memory bandwidth with the arithmetic units idle. Beating it on
arithmetic is easy and beside the point. Feeding this circuit needs only 4
bytes per cycle — trivial.

> **The arithmetic for 4-bit inference is nearly free in dedicated hardware —
> about 2100 logic cells. The problem is entirely *feeding* it. Any real
> speedup must come from the memory system — keeping weights on-chip, faster
> memory, better compression — not from a better multiplier.**

---

## 5b. Cross-check against an established simulator

The scheduling conclusion above — that policy does not matter — came from a
model written by the same person making the claim. So it was tested again on
**Accel-Sim**, the trace-driven GPU simulator from the research groups that
built GPGPU-Sim.

Same workload, only the simulated scheduler changed:

| scheduler | cycles | IPC |
|---|---:|---:|
| `lrr` (loose round-robin) | 9,479 | 420.6 |
| `gto` (greedy-then-oldest) | 9,496 | 419.9 |
| `rrr` | 10,019 | 397.9 |
| **`badapt`** — this project's own policy, ported into GPGPU-Sim | **9,496** | **419.85** |

**The two mainstream policies differ by 0.18%.** Our own model said 1.5%. Two
independently written simulators agree that warp scheduling policy does not
matter for this workload — and ours, if anything, over-estimated the effect.

The proposed policy was then **implemented inside GPGPU-Sim itself** and comes
out identical to `gto`, digit for digit — its adaptive path never fires,
because the memory pipe is never congested at a moment when spare warps are
also available. That is exactly what the model predicted, recorded before the
port was written.

| instrument | measured policy effect |
|---|---|
| our mechanistic model | 1.5% |
| Accel-Sim built-ins | 0.18% |
| our policy inside Accel-Sim | **0.00%** |

![Scheduler sweep](figures/5_scheduler_sweep.png)

So the honest claim is not "my scheduler is faster" but the stronger one:
*"I implemented my proposed policy in the reference simulator and confirmed it
does not help, for the reason my model predicted."*

One finding worth stating plainly: **Accel-Sim cannot decode Ada instructions
at all.** Feeding it traces from this machine's real hardware gives
`unsupported binary version: 89`; its newest supported architecture is Ampere.
The workaround is to compile for Ampere instead, which means these particular
simulations are of a *modelled* Ampere GPU, not this Ada card. That limitation
is also the empirical reason a separate model calibrated on real Ada hardware
was worth building.

Full detail, scripts, caveats and setup notes: [`accel-sim/`](accel-sim/).

## 6. What it all means

**1. A fast kernel, honestly measured.** 2.7–2.9× faster than PyTorch's
standard path, at 85% of the GPU's real memory speed, verified on actual model
weights.

**2. The fastest kernel is the simplest one that reaches the limit.** Two
"better" versions were slower. Once you are at the bound, extra sophistication
only adds cost.

**3. Bottlenecks move; they do not disappear.** Every time one was removed,
another appeared — through four different hardware resources. That map is a
richer result than any single speedup number.

**4. Scheduling order does not matter here, and we know why.** Some resource is
always saturated, and choosing which thread goes next cannot change the rate of
a full pipe. We retracted our own 1.4× claim after finding the artifact that
produced it.

**5. Custom arithmetic hardware is not the answer.** The circuit is nearly
free. The problem is feeding it. That conclusion is only credible *because* it
is supported at both the software and hardware level.

**6. The method is the transferable part.** Predict → commit → measure → when
it disagrees, check something in the *middle* to find out where you are wrong →
fix the mechanism, never the fit. That approach found the missing scale reads,
the backwards warp counts, and the retracted speedup.

---

## 7. Repository guide

| file | what it is |
|---|---|
| `v1.py` … `v5.py` | the five kernel versions |
| `batched.py` | batched kernel, three designs |
| `quant.py` | 4-bit compression and decompression |
| `compare.py` | runs all versions against PyTorch |
| `bench_batch.py` | the batch-size sweep |
| `cudakit.py` | compiler wrapper and honest benchmark harness |
| `warp_sched_sim.py` | the GPU model |
| `warp_sched_validate.py` | predicted vs. measured — the credibility check |
| `predict_batch.py` | predictions, committed before the kernel existed |
| `layout_lab.py` | printable toy of the 4-bit data layout |
| `demo.py` | runs on real GPT-2 weights |
| `rtl/` | the Verilog datapath, testbench and synthesis |
| `sparse_model/` | the model carried into the sparse-decode study (Nov 2026): Levels 2–3, measured machine constants, the decode budget, predictions before profiling, model vs. Nsight |
| `results/` | every measurement, saved |

### Running it

```bash
python compare.py            # correctness + speed, all kernel versions
python bench_batch.py        # batch-size sweep
python warp_sched_validate.py    # model vs. hardware
python demo.py               # real GPT-2 weights
```

Profiling (needs the CUDA Toolkit and one-time permission — see `SETUP.md`):

```bash
ncu -k regex:my_gemv -c 5 --set full -o prof python prof.py
```

Hardware (needs OSS CAD Suite — portable, no admin rights):

```bash
python rtl/gen_vectors.py
iverilog -g2012 -o tb.vvp rtl/tb_w4a16_pe.v rtl/w4a16_pe.v && vvp tb.vvp
yosys rtl/synth.ys
```

### Honest limitations

- Activations in the Verilog are **fixed-point, not floating-point** — standard
  for inference hardware, but not identical to the CUDA maths.
- Synthesis gives **relative** size numbers only. No chip library, no layout, so
  **no real area or clock speed**. Claiming otherwise would be dishonest.
- The circuit models the **arithmetic only** — no memory system. Given that the
  conclusion is "the problem is memory," that omission is exactly the part a
  full design would have to solve.
- Quantization uses simple rounding. Production methods (GPTQ, AWQ) are more
  accurate, and would work with this kernel unchanged.
- The model has two known gaps, both documented in the code rather than tuned
  away: shared-memory traffic accounting, and one kernel/size combination where
  it is 2× off.
