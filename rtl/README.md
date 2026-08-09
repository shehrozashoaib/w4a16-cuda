# W4A16 datapath in RTL

A Verilog processing element implementing the inner loop of the CUDA kernels:
unpack eight 4-bit weights, subtract the zero-point, multiply by activations,
accumulate.

## Why this exists

The GPU study's result was that a GPU **cannot escape the memory roofline** on
W4A16 decode. As batch size rises the binding constraint migrates through four
different resources -- DRAM bandwidth, the L1/TEX pipe, shared memory, then
occupancy -- and never becomes arithmetic. Compute utilisation peaked at 56%.

That raises the obvious question: if arithmetic was never the limit, what does
hardware built for this workload actually need to look like? This module is the
attempt to answer it by holding the workload constant and changing the
substrate.

## The architectural point

The CUDA kernel computes, per weight:

```
acc += (float(q) - z) * s * x
```

That is a floating-point multiply by the scale `s` on **every weight**. But `s`
is constant within a quantisation group of 128 weights, so:

```
SUM (q - z) * s * x   ==   s * SUM (q - z) * x
```

Hardware hoists `s` out of the inner loop. What remains is 5-bit signed times
16-bit multiply-accumulate -- far smaller than an fp16 multiplier array -- and
one scale multiply per **group** instead of per **weight**. A 128x reduction.

Nibble unpacking, which costs a shift and a mask per weight on the GPU, is
**pure wiring** in hardware: free.

## Throughput comparison

| | weights/cycle |
|---|---|
| measured v2 CUDA kernel | **5.91 per SM** |
| this PE | **8.00** |

The kernel figure is derived from measurement: 45,088,768 weights in 68.736 us
across 60 SMs at 1.85 GHz.

## The honest conclusion, which is the useful one

One small datapath matches an entire SM on this workload -- but that comparison
flatters the hardware, and the reason matters more than the number.

The GPU's 5.91 weights/cycle is **not a compute limit**. It is DRAM bandwidth.
The measured kernel sits at 85% of peak memory bandwidth with the arithmetic
units mostly idle. So beating it on arithmetic throughput is easy and beside the
point.

Feeding this PE at 8 weights/cycle requires only 8 x 0.5 = 4 bytes/cycle, which
is trivial to supply. The design is therefore **not** evidence that a dedicated
accelerator would be faster. It is evidence for the opposite conclusion, and a
sharper version of the GPU finding:

> The arithmetic for W4A16 decode is cheap enough to be nearly free in
> dedicated hardware. The problem is entirely one of feeding it. Any real
> speedup must come from the memory system -- keeping weights resident in
> on-chip SRAM, higher-bandwidth memory, or more aggressive compression -- not
> from a better multiply-accumulate datapath.

That is the design-space statement the RTL is here to support, and it is
consistent with everything the GPU profiling showed.

## Results

**Functional verification.** `PASS 64/64 cycles match the software quantiser
exactly` -- the RTL reproduces `quant.py`'s output bit-for-bit over 512 weights
spanning four quantisation groups, including the zero-point and group
boundaries. Hardware and the CUDA kernels agree on the packed format.

**Structural check.** `check -assert` reports 0 problems before, during and
after synthesis, so there are no combinational loops. (Yosys's `ltp` pass does
print "Detected loop" -- that is the accumulator's register feedback, inherent
to any accumulator, not a combinational cycle.)

**Area, generic cells:**

| cell | count |
|---|---:|
| `$_AND_` | 806 |
| `$_ANDNOT_` | 171 |
| `$_MUX_` | 28 |
| `$_NOT_` | 3 |
| flip-flops (`$_DFF_PN0_`, `$_DFFE_PN0P_`) | 399 |

**Area, mapped to iCE40** as a concrete reference target:

| cell | count |
|---|---:|
| `SB_LUT4` | 2104 |
| `SB_DFFR` | 367 |
| `SB_DFFER` | 32 |

~2100 LUTs for a datapath that consumes 8 weights per cycle. For scale, that is
a small fraction of even an entry-level FPGA -- which is the point: the
arithmetic is cheap, and cheap arithmetic is not what this workload is short of.

## Files

| file | purpose |
|---|---|
| `w4a16_pe.v` | the processing element, 4-stage pipeline |
| `tb_w4a16_pe.v` | testbench, checks against the software quantiser |
| `gen_vectors.py` | generates vectors using the project's own `quant.py` |
| `synth.ys` | Yosys script for cell counts and longest-path estimate |

## Build and run

Needs a Verilog toolchain. OSS CAD Suite is a portable archive requiring no
administrator rights:

```
python rtl/gen_vectors.py
iverilog -g2012 -o tb.vvp rtl/tb_w4a16_pe.v rtl/w4a16_pe.v
vvp tb.vvp
yosys rtl/synth.ys
```

## Scope and limitations, stated plainly

* Activations are 16-bit **fixed point**, not IEEE fp16. Standard practice for
  inference accelerators, and it avoids carrying an fp16 multiplier array, but
  it is a deviation from the CUDA kernel's exact arithmetic.
* Synthesis numbers are technology-independent cell counts plus an iCE40
  mapping used only as a well-defined reference target. **There is no
  standard-cell library and no place-and-route here, so there is no real area
  in um^2 and no real Fmax.** Relative scaling claims are supported; absolute
  PPA claims are not.
* The PE models the datapath only. No memory system, no weight fetch, no
  dataflow across a PE array. Given the conclusion above -- that the problem is
  feeding the datapath, not the datapath -- that omission is precisely the part
  that would matter most in a full design.
