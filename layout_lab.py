"""
layout_lab.py - a tiny, printable version of the W4A16 data layout.

The real thing is 11008 x 4096 and impossible to eyeball. This builds the same
structures at N=4, K=32, G=16 so every word, nibble and scale fits on screen.

It uses the SAME quantize_w4() as the real kernel, so what you see here is
exactly what your kernel will read -- just smaller.

Run it:
    python layout_lab.py

Or poke at it interactively:
    python -i layout_lab.py
    >>> locate(row=2, k=13)
    >>> show_word(row=0, kk=1)
    >>> show_row(1)
"""
import torch

from quant import quantize_w4, dequantize_w4

# Small enough to print in full. G=16 keeps two groups per row, so you can see
# the scale change halfway across.
N, K, G = 4, 32, 16
K8 = K // 8          # words per row   = 4
NG = K // G          # groups per row  = 2

torch.manual_seed(0)

# CPU tensors: this is about layout, not speed.
W = (torch.randn(N, K, dtype=torch.float32) * 0.5).half()
qweight, scales, zeros = quantize_w4(W, G)
Wdq = dequantize_w4(qweight, scales, zeros, K, G)

# Recover the individual 4-bit values, purely for display.
_shifts = 4 * torch.arange(8, dtype=torch.int64).view(1, 1, 8)
Q = (((qweight.to(torch.int64) & 0xFFFFFFFF).reshape(N, K8, 1) >> _shifts) & 0xF)
Q = Q.reshape(N, K).to(torch.int32)          # [N, K], values 0..15


def _u32(row, kk) -> int:
    """The raw 32-bit pattern of word kk in this row, as an unsigned int."""
    return int(qweight[row, kk].item()) & 0xFFFFFFFF


# ---------------------------------------------------------------------------

def locate(row: int, k: int) -> None:
    """Where does weight k of this row physically live?"""
    kk = k // 8          # which word
    j = k % 8            # which nibble inside that word
    g = k // G           # which quantization group
    lo, hi = 4 * j, 4 * j + 3

    word = _u32(row, kk)
    q = (word >> (4 * j)) & 0xF
    s = float(scales[row, g])
    z = float(zeros[row, g])

    print(f"weight k={k} of row {row}")
    print(f"  word index      kk = k // 8  = {k} // 8  = {kk}")
    print(f"  nibble index    j  = k %  8  = {k} %  8  = {j}")
    print(f"  group index     g  = k // {G} = {k} // {G} = {g}")
    print()
    print(f"  qweight[{row}][{kk}]  = 0x{word:08X}")
    print(f"  bits [{hi}:{lo}]      -> (0x{word:08X} >> {4*j}) & 0xF = {q}  (0x{q:X})")
    print()
    print(f"  scales[{row}][{g}] = {s:+.6f}")
    print(f"  zeros [{row}][{g}] = {z:+.1f}")
    print(f"  dequantized     = (q - z) * s = ({q} - {z:.0f}) * {s:.6f} = {(q - z) * s:+.6f}")
    print(f"  original weight = {float(W[row, k]):+.6f}")
    print(f"  error           = {(q - z) * s - float(W[row, k]):+.6f}")


def show_word(row: int, kk: int) -> None:
    """Full bit-level breakdown of one packed uint32."""
    word = _u32(row, kk)
    k0 = kk * 8

    print(f"qweight[{row}][{kk}] = 0x{word:08X}   (holds weights k={k0}..{k0+7})")
    print()
    print("  " + "".join(f"{f'{4*j+3}:{4*j}':>10}" for j in range(7, -1, -1)))
    print("  " + "".join(f"{f'j={j}':>10}" for j in range(7, -1, -1)))
    print("  " + "-" * 80)

    rows = {
        "k":     [f"{k0 + j}" for j in range(7, -1, -1)],
        "hex":   [f"{(word >> (4*j)) & 0xF:X}" for j in range(7, -1, -1)],
        "bits":  [f"{(word >> (4*j)) & 0xF:04b}" for j in range(7, -1, -1)],
        "q":     [f"{(word >> (4*j)) & 0xF}" for j in range(7, -1, -1)],
        "w~":    [f"{float(Wdq[row, k0+j]):+.3f}" for j in range(7, -1, -1)],
        "w":     [f"{float(W[row, k0+j]):+.3f}" for j in range(7, -1, -1)],
    }
    for label, vals in rows.items():
        print(f"  {label:<4}" + "".join(f"{v:>10}" for v in vals))
    print()
    print("  (low nibble = lowest k, so the table reads right-to-left in k)")


def show_row(row: int) -> None:
    """One whole row: its groups, scales, and all its packed words."""
    print(f"=== row {row} : {K} weights -> {K8} words, {NG} groups ===\n")

    for g in range(NG):
        k_lo, k_hi = g * G, (g + 1) * G - 1
        print(f"  group {g}  (k={k_lo}..{k_hi})   "
              f"scale={float(scales[row,g]):+.6f}  zero={float(zeros[row,g]):.0f}   "
              f"min={float(W[row,k_lo:k_hi+1].min()):+.4f} "
              f"max={float(W[row,k_lo:k_hi+1].max()):+.4f}")
    print()

    for kk in range(K8):
        word = _u32(row, kk)
        k0 = kk * 8
        qs = " ".join(f"{int(Q[row, k0+j]):2d}" for j in range(8))
        print(f"  word {kk}  0x{word:08X}   k={k0:2d}..{k0+7:2d}   "
              f"group {k0//G}   q = [{qs}]")
    print()


def show_memory_math() -> None:
    """Why the packing is a 4x saving, in bytes you can count."""
    fp16 = N * K * 2
    packed = qweight.numel() * 4
    meta = scales.numel() * 2 + zeros.numel() * 2
    print("=== memory ===\n")
    print(f"  FP16 weights      {N} x {K} x 2 B                = {fp16:6d} B")
    print(f"  packed 4-bit      {N} x {K8} x 4 B                = {packed:6d} B")
    print(f"  scales + zeros    2 x {N} x {NG} x 2 B            = {meta:6d} B")
    print(f"  {'':<52}{'-'*8}")
    print(f"  total 4-bit                                   = {packed+meta:6d} B")
    print(f"\n  compression = {fp16} / {packed+meta} = {fp16/(packed+meta):.2f}x")
    print(f"\n  Note the metadata overhead is large here because G={G} on a tiny K.")
    print(f"  At the real G=128 it is ~3%, and compression approaches 3.8x.")


def reference_gemv(row_range=None, x=None):
    """Serial CPU GEMV over the packed format -- the shape your kernel must match.

    This is deliberately written the way the KERNEL thinks, walking words and
    unpacking nibbles, rather than the way numpy would. Use it to check your
    kernel's output before you trust any timing.
    """
    if x is None:
        x = torch.randn(K, dtype=torch.float16)
    rows = range(N) if row_range is None else row_range

    y = torch.zeros(len(list(rows)), dtype=torch.float32)
    for idx, n in enumerate(rows):
        acc = 0.0                                   # accumulate in fp32
        for kk in range(K8):                        # walk the words
            word = _u32(n, kk)
            k0 = kk * 8
            g = k0 // G
            s = float(scales[n, g])
            z = float(zeros[n, g])
            for j in range(8):                      # unpack 8 nibbles
                q = (word >> (4 * j)) & 0xF
                acc += (q - z) * s * float(x[k0 + j])
        y[idx] = acc
    return y, x


if __name__ == "__main__":
    print(f"N={N}  K={K}  G={G}   ->   K8={K8} words/row, NG={NG} groups/row")
    print(f"qweight {tuple(qweight.shape)} {qweight.dtype}   "
          f"scales {tuple(scales.shape)}   zeros {tuple(zeros.shape)}\n")

    show_row(0)
    print("-" * 84 + "\n")
    show_word(row=0, kk=1)
    print("\n" + "-" * 84 + "\n")
    locate(row=2, k=13)
    print("\n" + "-" * 84 + "\n")
    show_memory_math()

    print("\n" + "-" * 84)
    print("\nround-trip check (serial reference vs torch matmul on dequantized W):")
    y, x = reference_gemv()
    expected = (Wdq.float() @ x.float())
    print(f"  max abs difference = {(y - expected).abs().max():.3e}")

    print("""
Try interactively:   python -i layout_lab.py

    locate(row=2, k=13)      where does one weight live?
    show_word(row=0, kk=1)   bit-level view of one packed word
    show_row(1)              a whole row: groups, scales, words
    reference_gemv()         serial GEMV -- what your kernel must reproduce
""")
