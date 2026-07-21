"""
Group-wise 4-bit weight quantization.

The scheme is the standard one used by GPTQ/AWQ, so the kernel you build here
is directly comparable to real inference work rather than a toy.

For each contiguous group of `group_size` weights along the input dimension:

    scale = (max - min) / 15
    zero  = round(-min / scale)
    q     = clamp(round(w / scale) + zero, 0, 15)      # 4 bits, unsigned
    w~    = (q - zero) * scale                         # dequantised

Grouping matters. One scale for a whole 4096-long row would be badly inaccurate
because a few outlier weights stretch the range and crush the resolution of
everything else. A scale per 128 weights costs 2 bytes per 128 weights -- about
3% overhead -- and recovers almost all the accuracy.

Storage layout: eight 4-bit values packed little-endian into one uint32, so
qweight has shape [N, K/8]. With group_size=128 that is exactly 16 uint32 per
group, meaning a packed word never straddles a group boundary. The kernel
depends on that; if you change group_size, keep it a multiple of 8.
"""
from __future__ import annotations

import torch

GROUP_SIZE = 128


def quantize_w4(W: torch.Tensor, group_size: int = GROUP_SIZE):
    """Quantize an FP16 weight matrix [N, K] to packed 4-bit.

    Returns (qweight [N, K/8] int32, scales [N, K/G] fp16, zeros [N, K/G] fp16).
    """
    assert W.dim() == 2, "expected a 2-D weight matrix"
    N, K = W.shape
    assert K % group_size == 0, f"K={K} must be divisible by group_size={group_size}"
    assert group_size % 8 == 0, "group_size must be a multiple of 8 (packing width)"

    # Work in fp32: fp16 has too little precision for the min/max/scale math,
    # and getting this wrong shows up as accuracy loss you'd wrongly blame on
    # the 4-bit format itself.
    Wg = W.float().reshape(N, K // group_size, group_size)

    wmin = Wg.min(dim=-1, keepdim=True).values
    wmax = Wg.max(dim=-1, keepdim=True).values

    scale = (wmax - wmin).clamp(min=1e-8) / 15.0
    zero = torch.round(-wmin / scale).clamp(0, 15)

    q = torch.round(Wg / scale + zero).clamp(0, 15).to(torch.int32)
    q = q.reshape(N, K)

    # Pack 8 nibbles per uint32, least-significant nibble first.
    q = q.reshape(N, K // 8, 8)
    shifts = (4 * torch.arange(8, device=W.device, dtype=torch.int32)).view(1, 1, 8)
    packed = (q.to(torch.int64) << shifts.to(torch.int64)).sum(dim=-1) & 0xFFFFFFFF
    # Stored as int32, not uint32: torch's uint32 support is thin and DLPack
    # interop with CuPy is unreliable. The bit pattern is identical, and the
    # kernel declares the parameter `const unsigned int*`, so it reads them as
    # unsigned. Wrap values >= 2^31 into negative int32 by hand.
    packed = torch.where(packed >= 2**31, packed - 2**32, packed)
    qweight = packed.to(torch.int32).contiguous()

    scales = scale.squeeze(-1).to(torch.float16).contiguous()
    zeros = zero.squeeze(-1).to(torch.float16).contiguous()
    return qweight, scales, zeros


def dequantize_w4(qweight: torch.Tensor, scales: torch.Tensor,
                  zeros: torch.Tensor, K: int, group_size: int = GROUP_SIZE):
    """Reference dequantization in PyTorch. Slow; used only to check the kernel."""
    N = qweight.shape[0]
    # & 0xFFFFFFFF undoes the signed-int32 storage wrap from quantize_w4.
    packed = (qweight.to(torch.int64) & 0xFFFFFFFF).reshape(N, K // 8, 1)
    shifts = (4 * torch.arange(8, device=qweight.device, dtype=torch.int64)).view(1, 1, 8)
    q = ((packed >> shifts) & 0xF).reshape(N, K).float()

    s = scales.float().repeat_interleave(group_size, dim=1)
    z = zeros.float().repeat_interleave(group_size, dim=1)
    return ((q - z) * s).to(torch.float16)


def quantization_error(W: torch.Tensor, group_size: int = GROUP_SIZE) -> dict:
    """How much accuracy does 4-bit actually cost? Report before claiming speed."""
    qw, s, z = quantize_w4(W, group_size)
    Wq = dequantize_w4(qw, s, z, W.shape[1], group_size)
    err = (Wq.float() - W.float())
    return {
        "rel_frobenius": (err.norm() / W.float().norm()).item(),
        "max_abs": err.abs().max().item(),
        "compression": W.numel() * 2 / (qw.numel() * 4 + s.numel() * 2 + z.numel() * 2),
    }
