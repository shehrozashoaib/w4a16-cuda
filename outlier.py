"""
Utilities for outlier-aware W4A16 experiments.

The mixed-precision idea used here is residual sidecar quantization:

    W ~= W4_dequant + R_outlier

where W4_dequant is the normal group-wise 4-bit reconstruction, and R_outlier
stores the exact FP16 residual for a small number of sensitive input columns.
This lets the kernel keep the same fast W4 path and add a small correction term.
"""
from __future__ import annotations

import torch

from quant import dequantize_w4, quantize_w4


def quantized_and_residual(W: torch.Tensor, group_size: int):
    """Return the W4 representation, dense dequantized W4, and residual."""
    qweight, scales, zeros = quantize_w4(W, group_size)
    Wq = dequantize_w4(qweight, scales, zeros, W.shape[1], group_size)
    residual = W.float() - Wq.float()
    return qweight, scales, zeros, Wq, residual


def column_scores(residual: torch.Tensor, activations: torch.Tensor | None = None) -> torch.Tensor:
    """Rank columns by expected output error contribution.

    residual has shape [N, K]. activations, if provided, has shape [S, K].
    The first-order score is:

        ||residual[:, k]||_2 * rms(x[:, k])

    With random unit activations this reduces to residual column norm.
    """
    scores = residual.norm(dim=0)
    if activations is not None:
        rms = activations.float().pow(2).mean(dim=0).sqrt()
        scores = scores * rms
    return scores


def choose_outlier_columns(
    residual: torch.Tensor,
    count: int,
    activations: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return sorted int32 column indices for the top outlier columns."""
    if count <= 0:
        return torch.empty(0, device=residual.device, dtype=torch.int32)
    count = min(count, residual.shape[1])
    idx = torch.topk(column_scores(residual, activations), k=count).indices
    return torch.sort(idx.to(torch.int32)).values


def mixed_output(
    Wq: torch.Tensor,
    residual: torch.Tensor,
    outlier_idx: torch.Tensor,
    X: torch.Tensor,
) -> torch.Tensor:
    """Compute output for W4 plus exact residual sidecar.

    Wq: [N, K], residual: [N, K], X: [S, K].
    Returns [S, N].
    """
    y = X.float() @ Wq.float().t()
    if outlier_idx.numel():
        idx = outlier_idx.long()
        y = y + X[:, idx].float() @ residual[:, idx].float().t()
    return y


def relative_output_error(y_hat: torch.Tensor, y_ref: torch.Tensor) -> float:
    """Mean per-sample relative L2 error."""
    errs = (y_hat - y_ref).norm(dim=1) / y_ref.norm(dim=1).clamp_min(1e-12)
    return errs.mean().item()


def representation_bytes(qweight, scales, zeros, n: int, outlier_count: int) -> int:
    """Bytes for qweight/scales/zeros plus FP16 residual sidecar and int32 indices."""
    base = qweight.numel() * 4 + scales.numel() * 2 + zeros.numel() * 2
    sidecar = n * outlier_count * 2 + outlier_count * 4
    return base + sidecar


def choose_rowwise_residuals(residual: torch.Tensor, per_row: int):
    """Choose the largest residual entries independently for each output row.

    Returns (idx, val), both shaped [N, per_row]. idx is int32 column indices,
    and val is fp16 residual values. This layout maps naturally to one warp per
    row: after the W4 dot product, the same warp adds that row's sparse residual
    correction.
    """
    n, _ = residual.shape
    if per_row <= 0:
        empty_idx = torch.empty(n, 0, device=residual.device, dtype=torch.int32)
        empty_val = torch.empty(n, 0, device=residual.device, dtype=torch.float16)
        return empty_idx, empty_val
    per_row = min(per_row, residual.shape[1])
    idx = torch.topk(residual.abs(), k=per_row, dim=1).indices
    idx = torch.sort(idx.to(torch.int32), dim=1).values
    val = residual.gather(1, idx.long()).to(torch.float16)
    return idx.contiguous(), val.contiguous()


def rowwise_sparse_output(
    Wq: torch.Tensor,
    sparse_idx: torch.Tensor,
    sparse_val: torch.Tensor,
    X: torch.Tensor,
) -> torch.Tensor:
    """Compute output for W4 plus row-wise sparse residual sidecar."""
    y = X.float() @ Wq.float().t()
    if sparse_idx.numel() == 0:
        return y
    n, per_row = sparse_idx.shape
    # Gather X for every row's sidecar columns: [S, N, per_row].
    gathered_x = X[:, sparse_idx.long()].float()
    corr = (gathered_x * sparse_val.float().unsqueeze(0)).sum(dim=2)
    assert corr.shape == (X.shape[0], n)
    return y + corr


def rowwise_representation_bytes(qweight, scales, zeros, n: int, per_row: int) -> int:
    """Bytes for qweight/scales/zeros plus row-wise sparse residual sidecar.

    Column indices are counted as uint16 because transformer K values here are
    far below 65535; residual values are FP16. A production implementation would
    pack this into 4 bytes per sparse residual.
    """
    base = qweight.numel() * 4 + scales.numel() * 2 + zeros.numel() * 2
    sidecar = n * per_row * 4
    return base + sidecar
