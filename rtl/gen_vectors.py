"""
gen_vectors.py - build RTL test vectors from the project's real quantizer.

The point of validating against `quant.py` rather than hand-written numbers is
that the hardware is then checked against the SAME bit-level packing the CUDA
kernels consume. If the RTL and the kernel disagree, one of them is wrong about
the format, and this catches it.

Writes rtl/vectors.hex, one line per cycle:

    <packed:8hex> <zero:1hex> <act0:4hex> ... <act7:4hex> <clear:1> <expected:8hex>

Activations are 16-bit fixed point, Q1.15 (value = int / 32768). Expected is the
INTEGER accumulator -- i.e. sum (q - z) * act_fixed -- because the scale is
applied outside the datapath, once per group.

    python rtl/gen_vectors.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from quant import quantize_w4, GROUP_SIZE   # noqa: E402

WORDS = 64          # cycles of stimulus
GROUP = GROUP_SIZE  # 128 weights per scale/zero
Q15 = 32768


def main() -> None:
    torch.manual_seed(0)
    K = WORDS * 8
    W = (torch.randn(1, K) * 0.02).half()
    qw, sc, zp = quantize_w4(W, GROUP)

    # Recover the 0..15 codes exactly as the kernel's shift/mask would.
    packed_words = [int(qw[0, i].item()) & 0xFFFFFFFF for i in range(K // 8)]

    # Activations as Q1.15 fixed point, matching what the RTL multiplies.
    acts = (torch.randn(K) * 0.25).clamp(-0.999, 0.999)
    acts_i = [int(round(float(a) * Q15)) for a in acts]

    lines, acc, expected = [], 0, []
    for w in range(WORDS):
        word = packed_words[w]
        k0 = w * 8
        g = k0 // GROUP
        zero = int(zp[0, g].item())
        # A new accumulation starts at each group boundary, because that is
        # where the scale changes and the host applies it.
        clear = 1 if (k0 % GROUP) == 0 else 0
        if clear:
            acc = 0
        for j in range(8):
            q = (word >> (4 * j)) & 0xF
            acc += (q - zero) * acts_i[k0 + j]
        expected.append(acc)

        act_hex = " ".join(f"{acts_i[k0+j] & 0xFFFF:04x}" for j in range(8))
        lines.append(f"{word:08x} {zero:01x} {act_hex} {clear} "
                     f"{acc & 0xFFFFFFFF:08x}")

    out = Path(__file__).resolve().parent / "vectors.hex"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}  ({WORDS} cycles, {K} weights, group={GROUP})")
    print(f"final accumulator: {expected[-1]}")
    print(f"scales are applied OUTSIDE the datapath: "
          f"group 0 scale = {float(sc[0,0]):.6f}")


if __name__ == "__main__":
    main()
