"""2:4 structured-sparsity baselines for decode, via torch: cuSPARSELt and CUTLASS, plus dense cuBLAS.

Computes Y[K x N] = W[M x K] @ X[K x N], the same product as flash_bench (one LLaMA-7B MLP layer by
default). W is pruned 2:4 by magnitude (keep the 2 largest of every 4 along K).

    python profile_24.py                      # time each backend at N = 8, 16, 32 (L2 flushed between calls)
    ncu --nvtx --nvtx-include p_cusparselt_N8/ ... python profile_24.py --profile
                                              # --profile: warm up, then ONE call per backend/N inside an NVTX
                                              # range named p_<backend>_N<N>, so ncu can profile exactly that launch
"""
import argparse
import statistics

import torch
from torch.sparse import SparseSemiStructuredTensor, to_sparse_semi_structured

ap = argparse.ArgumentParser()
ap.add_argument("--M", type=int, default=4096)
ap.add_argument("--K", type=int, default=11008)
ap.add_argument("--N", default="8,16,32")
ap.add_argument("--iters", type=int, default=100)
ap.add_argument("--profile", action="store_true")
args = ap.parse_args()
Ns = [int(n) for n in args.N.split(",")]
dev = "cuda"

torch.manual_seed(0)
W = torch.randn(args.M, args.K, device=dev, dtype=torch.float16)
# magnitude 2:4 along K: in every group of 4, zero the 2 smallest |w|
g = W.view(args.M, args.K // 4, 4)
keep = g.abs().argsort(dim=-1, descending=True)[..., :2]
mask = torch.zeros_like(g, dtype=torch.bool).scatter_(-1, keep, True)
W = (g * mask).view(args.M, args.K).contiguous()
assert (W != 0).sum().item() <= W.numel() // 2

SparseSemiStructuredTensor._FORCE_CUTLASS = False
Ws_lt = to_sparse_semi_structured(W)
SparseSemiStructuredTensor._FORCE_CUTLASS = True
Ws_ct = to_sparse_semi_structured(W)
SparseSemiStructuredTensor._FORCE_CUTLASS = False

dense_bytes = W.numel() * 2
lt_bytes = Ws_lt.packed.numel() * Ws_lt.packed.element_size()
ct_bytes = sum(t.numel() * t.element_size() for t in (Ws_ct.packed, Ws_ct.meta) if t is not None)
print(f"W {args.M}x{args.K} fp16: dense {dense_bytes/1e6:.1f} MB (16 bits/w), "
      f"cuSPARSELt packed {lt_bytes/1e6:.1f} MB ({8*lt_bytes/W.numel():.2f} bits/w), "
      f"CUTLASS packed+meta {ct_bytes/1e6:.1f} MB ({8*ct_bytes/W.numel():.2f} bits/w)")

# cuSPARSELt algorithm search (torch's default alg_id is 0, which need not be the best for skinny N)
def lt_search(xt):
    try:
        r = torch._cslt_sparse_mm_search(Ws_lt.packed, xt)
        return r if isinstance(r, int) else tuple(int(v) for v in r)
    except Exception as e:  # API differs across torch versions
        return f"search unavailable: {type(e).__name__}"

flush = torch.ones(256 << 20, dtype=torch.uint8, device=dev)  # > 3x the 72 MB L2


def timed(fn, iters):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(iters):
        flush.sum()  # READ 256 MB: evicts W from L2 (as in a real decode step) without leaving dirty lines behind
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        ts.append(start.elapsed_time(end) * 1e3)
    return statistics.median(ts)


print(f"\n{'N':>3} {'backend':<22} {'us':>8} {'vs cuBLAS':>10} {'GB/s (format bytes / time)':>28}")
for N in Ns:
    xt = torch.randn(args.K, N, device=dev, dtype=torch.float16)
    x = xt.t().contiguous()  # [N, K], the activation layout a decode step actually has
    y_ref = W @ xt
    alg = lt_search(xt)
    print(f"N={N}: cuSPARSELt search picked alg {alg}")

    def lt_best():
        if isinstance(alg, int):
            return torch._cslt_sparse_mm(Ws_lt.packed, xt, alg_id=alg)
        if isinstance(alg, tuple):
            return torch._cslt_sparse_mm(Ws_lt.packed, xt, alg_id=alg[0], split_k=alg[1], split_k_mode=alg[2])
        return Ws_lt @ xt

    backends = [("cublas", lambda: W @ xt, dense_bytes),
                ("cublas_linear", lambda: (x @ W.t()).t(), dense_bytes),  # F.linear(x, W) orientation
                ("cusparselt", lambda: Ws_lt @ xt, lt_bytes),
                ("cusparselt_best", lt_best, lt_bytes),
                ("cutlass", lambda: Ws_ct @ xt, ct_bytes)]
    for name, fn, nbytes in backends:
        err = (fn().float() - y_ref.float()).abs().max().item() / y_ref.float().abs().max().item()
        assert err < 1e-2, (name, err)
    if args.profile:
        for name, fn, _ in backends:
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_push(f"p_{name}_N{N}")
            fn()
            torch.cuda.nvtx.range_pop()
            torch.cuda.synchronize()
        print(f"N={N}: profiled one launch of each of {[b[0] for b in backends]}")
        continue
    t0 = None
    for name, fn, nbytes in backends:
        for _ in range(5):
            fn()
        t = timed(fn, args.iters)
        t0 = t0 or t
        print(f"{N:>3} {name:<22} {t:8.1f} {t0 / t:9.2f}x {nbytes / t / 1e3:27.0f}")
