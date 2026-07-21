"""
03 - The baseline you have to beat.

Week 1 deliverable. Measures PyTorch's FP16 linear layer (which dispatches to
cuBLAS) at real Llama-style shapes, in BOTH cache regimes.

--------------------------------------------------------------------------
WHY THIS SCRIPT IS MORE COMPLICATED THAN IT LOOKS
--------------------------------------------------------------------------
The first version of this benchmark reported 1721 GB/s on a card whose DRAM
tops out at 369 GB/s -- i.e. 466% of peak, which is physically impossible.

Cause: this GPU has a 48 MiB L2 cache. A 4096x4096 FP16 weight matrix is
32 MiB, so it fits ENTIRELY IN L2. The first timed call pulled it from DRAM;
every subsequent call read it from cache. The benchmark was measuring L2
bandwidth while claiming to measure DRAM bandwidth.

This is not an academic concern. In real LLM inference there are dozens of
layers and gigabytes of weights, so no layer's weights survive in L2 between
uses. Every layer streams from DRAM. If you optimise against the cached
number, you are optimising against a baseline that is ~4x too fast, and you
will wrongly conclude your kernel is worthless.

Fix: evict L2 before each timed iteration by writing a buffer larger than the
cache. The table below reports both regimes so the gap stays visible.

RULE: quote the FLUSHED numbers. They are the ones that describe reality.
--------------------------------------------------------------------------
"""
import torch
import torch.nn.functional as F

# Measured on this machine by 02_bandwidth.py (85.4% of the 432 GB/s spec sheet).
PEAK_GBPS = 368.9

assert torch.cuda.is_available(), "CUDA not available to PyTorch"
dev = torch.device("cuda")
props = torch.cuda.get_device_properties(0)
L2_BYTES = props.L2_cache_size

print(f"Device : {props.name}")
print(f"torch  : {torch.__version__} (CUDA {torch.version.cuda})")
print(f"L2     : {L2_BYTES / 1024**2:.0f} MiB")
print(f"Peak   : {PEAK_GBPS} GB/s (measured)\n")

# Buffer comfortably larger than L2; writing it evicts everything else.
_flush = torch.empty(int(L2_BYTES * 1.5) // 4, dtype=torch.float32, device=dev)

SHAPES = [
    (4096, 4096),    # attention q/k/v/o projections   -- 32 MiB, FITS in L2
    (4096, 11008),   # MLP gate/up projection          -- 86 MiB, does not fit
    (11008, 4096),   # MLP down projection             -- 86 MiB, does not fit
]
BATCHES = [1, 4, 16, 64]


def bench(fn, flush_l2, iters=50, warmup=15):
    """Median per-iteration time in ms.

    Each iteration is timed with its own event pair so that an L2 flush can be
    placed between iterations without polluting the measurement. Median rather
    than mean, because occasional scheduler hiccups skew the mean upward.
    """
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    for i in range(iters):
        if flush_l2:
            _flush.zero_()   # evict L2; not inside the timed region
        starts[i].record()
        fn()
        ends[i].record()

    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return times[len(times) // 2]


hdr = (f"{'K':>6} {'N':>6} {'MiB':>5} {'B':>4} | "
       f"{'cached ms':>9} {'GB/s':>7} | {'FLUSHED ms':>10} {'GB/s':>7} {'%peak':>6} {'TFLOP/s':>8}")
print(hdr)
print("-" * len(hdr))

for K, N in SHAPES:
    W = torch.randn(N, K, device=dev, dtype=torch.float16)
    wmib = K * N * 2 / 1024**2
    fits = "*" if K * N * 2 < L2_BYTES else " "

    for B in BATCHES:
        x = torch.randn(B, K, device=dev, dtype=torch.float16)
        call = lambda: F.linear(x, W)

        ms_hot = bench(call, flush_l2=False)
        ms_dram = bench(call, flush_l2=True)

        moved = K * N * 2 + B * K * 2 + B * N * 2
        gb_hot = moved / (ms_hot * 1e-3) / 1e9
        gb_dram = moved / (ms_dram * 1e-3) / 1e9
        tflops = 2 * B * K * N / (ms_dram * 1e-3) / 1e12

        print(f"{K:>6} {N:>6} {wmib:>5.0f}{fits}{B:>3} | "
              f"{ms_hot:>9.4f} {gb_hot:>7.1f} | "
              f"{ms_dram:>10.4f} {gb_dram:>7.1f} {gb_dram/PEAK_GBPS*100:>5.1f}% {tflops:>8.1f}")
    print()

print("""'*' marks weight matrices small enough to fit in L2.

WHAT TO LOOK FOR
----------------
1. For starred rows, 'cached' is dramatically faster than 'FLUSHED'. That gap
   is pure cache effect and is an artifact of benchmarking a single layer in
   isolation. Real inference never gets it.

2. In the FLUSHED columns, %peak at batch=1 should be high (memory-bound) and
   TFLOP/s should be tiny. That is the thesis: the GPU is idle, waiting on
   memory, because it reads a 16-bit weight to perform one multiply.

   That idle compute is what you will spend on dequantisation -- for free.

3. As batch grows, each weight is reused across more rows. FLUSHED time stays
   roughly FLAT while TFLOP/s climbs -- you are getting extra arithmetic at no
   extra cost, because you were never compute-limited to begin with. When the
   time finally starts rising, you have become compute-bound, and 4-bit weights
   stop helping. Locating that crossover is a genuinely interesting result.
""")
