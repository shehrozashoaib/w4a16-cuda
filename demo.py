"""
demo.py - the W4A16 kernel on a REAL model's weights (GPT-2).

Everything so far used random matrices. This runs the v2 kernel on the actual
linear layers of GPT-2, and answers the two questions that matter for a real
deployment:

  1. SPEED  -- does the 4-bit kernel still beat cuBLAS FP16 on real shapes?
  2. ACCURACY -- what does 4-bit quantization actually cost on REAL weights?
     (On random Gaussian data we measured ~10% error. Real weights are not
     Gaussian -- this tells us the honest number.)

First run downloads GPT-2 (~500 MB) into the HuggingFace cache.

    C:\\Users\\shoaibsa\\AppData\\Local\\anaconda3\\envs\\cudadev\\python.exe demo.py
"""
import cudakit          # first: pins torch's cuBLAS ahead of CuPy's
import cupy as cp
import torch
import torch.nn.functional as F
from transformers import GPT2Model

import v2
from quant import quantize_w4, dequantize_w4, GROUP_SIZE

dev = torch.device("cuda")
torch.manual_seed(0)

print("loading GPT-2 (downloads ~500 MB on first run)...")
model = GPT2Model.from_pretrained("gpt2").to(dev).half().eval()
print("  loaded\n")

kernel = cudakit.compile_kernel(v2.SRC, "my_gemv")
ROWS_PER_BLOCK = v2.ROWS_PER_BLOCK

# Warm up the GPU clocks. The card idles at ~3W (P8 power state); the FIRST
# thing measured otherwise runs at idle clocks and looks artificially slow --
# which makes the first layer report an impossible speedup. ~300 ms of sustained
# matmul ramps the clocks to their boost state before any measurement.
print("warming up GPU clocks...")
_warm = torch.randn(4096, 4096, device=dev, dtype=torch.float16)
for _ in range(50):
    _ = _warm @ _warm
torch.cuda.synchronize()
print("  warm\n")


def run_kernel(W, x):
    """Quantize W, run the v2 kernel, return (y, qweight_bytes)."""
    N, K = W.shape
    qw, sc, zp = quantize_w4(W, GROUP_SIZE)
    d = [cp.from_dlpack(t.detach()) for t in (qw, sc, zp, x)]
    d_y = cp.zeros(N, dtype=cp.float16)
    blocks = (N + ROWS_PER_BLOCK - 1) // ROWS_PER_BLOCK
    launch = lambda: kernel((blocks,), (256,), (*d, d_y, N, K, GROUP_SIZE))
    launch(); cp.cuda.runtime.deviceSynchronize()
    return torch.from_dlpack(d_y), launch, (qw, sc, zp)


# GPT-2 stores linear layers as Conv1D with weight shaped [in, out]. Our kernel
# wants [out, in] (the nn.Linear convention), so we transpose.
def linear_weight(layer):
    return layer.weight.t().contiguous().half()   # [in,out] -> [out,in]


block = model.h[0]
LAYERS = [
    ("attn.c_attn (qkv)", block.attn.c_attn),
    ("attn.c_proj",       block.attn.c_proj),
    ("mlp.c_fc",          block.mlp.c_fc),
    ("mlp.c_proj",        block.mlp.c_proj),
]

print(f"{'layer':<20} {'N':>6} {'K':>6} | {'kernel err':>10} {'quant err':>10} | "
      f"{'cuBLAS':>8} {'v2':>8} {'speedup':>8}")
print("-" * 92)

for name, layer in LAYERS:
    W = linear_weight(layer)              # real weights, [N, K]
    N, K = W.shape
    if K % GROUP_SIZE != 0:
        print(f"{name:<20} skipped (K={K} not divisible by {GROUP_SIZE})")
        continue

    x = torch.randn(K, device=dev, dtype=torch.float16)

    # --- accuracy ---
    y_kernel, launch, (qw, sc, zp) = run_kernel(W, x)
    y_dequant = dequantize_w4(qw, sc, zp, K, GROUP_SIZE).float() @ x.float()  # kernel target
    y_fp16    = (W.float() @ x.float())                                       # true answer

    kernel_err = ((y_kernel.float() - y_dequant).norm() / y_dequant.norm()).item()  # kernel bug?
    quant_err  = ((y_dequant - y_fp16).norm() / y_fp16.norm()).item()               # 4-bit cost

    # --- speed ---
    Wl = W.contiguous()
    base_ms = cudakit.bench(lambda: F.linear(x.unsqueeze(0), Wl))
    v2_ms   = cudakit.bench(launch)

    print(f"{name:<20} {N:>6} {K:>6} | {kernel_err:>10.2e} {quant_err:>10.4f} | "
          f"{base_ms:>7.4f}m {v2_ms:>7.4f}m {base_ms/v2_ms:>7.2f}x")

print()
print("""kernel err  = v2 kernel vs the dequantized matmul. Must be ~1e-3 (correctness).
quant err   = 4-bit-dequantized vs original FP16 output. This is the REAL cost of
              quantization on genuine weights -- compare it to the ~0.10 we saw
              on random Gaussian data.
speedup     = cuBLAS FP16 / v2 kernel, batch 1.""")
