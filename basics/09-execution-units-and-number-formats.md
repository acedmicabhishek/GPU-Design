# Chapter 9: Execution Units and Number Formats

> **Part III: Inside the Compute Core** · [← Previous: Instruction Set Architecture](08-instruction-set-architecture.md) · [Index](README.md) · [Next: Register File Design →](10-register-file-design.md)

Every FLOP a GPU advertises comes from an execution unit: an integer ALU, a floating-point unit, a special function unit or a matrix unit. What these units can do, how fast, and at what cost in area and energy is set largely by one choice: the number format. Halving the width of a floating-point number roughly quarters the size of its multiplier, which is why machine-learning GPUs have raced from FP32 to FP16, BF16, FP8 and below. This chapter opens up the arithmetic units, explains the IEEE-754 rules they follow (and where GPUs bend them), surveys the formats in use today, and shows how special functions and matrix units are built. Ember's integer ALU and FP32 unit, specified at the end, are the units we will build in [Chapter 28](28-compute-core-rtl.md).

**What you'll learn**
- What is inside an integer ALU, a floating-point adder and a floating-point multiplier, and what each costs
- Why fused multiply-add (FMA) is the workhorse instruction, and why its single rounding matters
- How IEEE-754 binary32 encodes a number, how rounding, subnormals, infinities and NaN work, and where GPUs deviate
- The formats GPUs use (FP64, FP32, TF32, FP16, BF16, FP8, INT8, INT4) and their range and precision
- How special function units approximate functions like sine, exp2 and reciprocal square root
- What a matrix (tensor) unit computes, and why it delivers many times the throughput of vector lanes

---

## 9.1 The Integer ALU

Each vector lane contains an integer arithmetic-logic unit (ALU). It handles more of a GPU program than you might expect: array indices, addresses, loop counters, bit manipulation and comparisons are all integer work, even in a kernel whose "real" work is floating point.

A typical GPU integer ALU supports:

| Group | Operations | Hardware |
|---|---|---|
| Add and subtract | add, subtract, add with carry, compare (subtract and look at the sign) | a 32-bit adder |
| Logic | AND, OR, XOR, NOT | one gate per bit |
| Shifts | shift left, logical and arithmetic shift right, rotate | a barrel shifter (5 levels of multiplexers for 32 bits) |
| Min, max, select | signed and unsigned min and max, conditional select | adder plus multiplexer |
| Bit operations | population count, count leading zeros, bit reverse, bit-field extract and insert | small dedicated circuits |
| Multiply | low or high 32 bits of a 32 × 32 product, multiply-add | a multiplier array |

Most of these are small and finish in one cycle. The exception is the **multiplier**. Multiplying two $n$-bit numbers means adding $n$ shifted partial products; hardware generates them all at once and sums them with a tree of adders. Its area grows roughly with $n^2$: a 32 × 32 multiplier is around four times the size of a 16 × 16 one and many times the size of a 32-bit adder. Graphics shaders rarely need full 32-bit integer multiplies, so GPU designers have often economized here, for example with narrower multipliers that need several instructions for a full 32-bit product.

Two operations are usually **not** in hardware at all:

- **Integer division and remainder.** A divider is large and slow, and division is rare. GPU compilers expand `a / b` into a sequence: compute an approximate reciprocal of `b` in floating point, multiply, then correct the result with a few integer instructions. This is why integer division on a GPU costs tens of instructions, and why dividing by a constant (which the compiler turns into a multiply and shift) is much cheaper.
- **64-bit arithmetic.** Lanes are 32 bits wide. A 64-bit add (for a pointer, say) is two 32-bit adds joined by a carry; a 64-bit multiply is several 32-bit multiplies.

## 9.2 IEEE-754 Binary32 in One Page

Floating-point numbers are binary scientific notation. Just as $-625 = -6.25 \times 10^2$, a binary floating-point number is

$$(-1)^{s} \times 1.f \times 2^{e}$$

where $s$ is a sign bit, $1.f$ is the **significand** (a 1, a binary point, and fraction bits $f$), and $e$ is the exponent. The IEEE-754 standard's binary32 format, called FP32 or single precision, packs this into 32 bits:

- 1 sign bit
- 8 exponent bits, stored with a **bias** of 127 (the field holds $e + 127$, so that it is never negative)
- 23 fraction bits. The leading 1 of a normal number is not stored; it is **implicit**, which gives 24 bits of precision for the price of 23.

Figure 9.1 encodes −6.25 step by step.

![Figure 9.1: Encoding -6.25 in FP32](images/ch09-fp32-encoding.svg)

*Figure 9.1: IEEE-754 binary32. −6.25 is 1.1001₂ × 2², so the sign is 1, the exponent field is 2 + 127 = 129, and the fraction holds 1001 followed by zeros: 0xC0C80000. The table lists the encodings reserved for zero, subnormals, infinity and NaN.*

Not every decimal number has an exact binary form. 0.1 is 0.000110011001100...₂, repeating forever, so FP32 stores the nearest representable value. You can check encodings with a few lines of Python:

```python
import struct

def f32_bits(x):
    return struct.unpack('>I', struct.pack('>f', x))[0]

print(hex(f32_bits(-6.25)))                              # 0xc0c80000
print(hex(f32_bits(0.1)))                                # 0x3dcccccd
print(struct.unpack('>f', struct.pack('>I', 0x3dcccccd))[0])  # 0.10000000149011612
```

Four kinds of special value complete the format:

- **Zero** has exponent field 0 and fraction 0. There are two zeros, +0 and −0, which compare equal.
- **Subnormal** (or denormal) numbers have exponent field 0 and a non-zero fraction. They mean $0.f \times 2^{-126}$, with no implicit 1, and fill the gap between zero and the smallest normal number, $2^{-126} \approx 1.18 \times 10^{-38}$.
- **Infinity** has exponent field 255 and fraction 0. It is what $1/0$ or an overflow produces.
- **NaN** (not a number) has exponent field 255 and a non-zero fraction. It is what $0/0$ or $\infty - \infty$ produces, and it propagates through later arithmetic. Any comparison with NaN is false.

## 9.3 Floating-Point Datapaths

### 9.3.1 The multiplier

Multiplying two floating-point numbers is the easier operation:

1. **Sign:** XOR the two sign bits.
2. **Exponent:** add the two exponents (and subtract one bias).
3. **Significand:** multiply the two 24-bit significands with an integer multiplier. The 48-bit product is in the range [1, 4).
4. **Normalize:** if the product is 2 or more, shift it right by one and add 1 to the exponent.
5. **Round** to 24 bits (Section 9.3.3), and handle overflow, underflow and special inputs.

Almost all the area is the 24 × 24 integer multiplier in step 3.

### 9.3.2 The adder

Adding is harder, because the two numbers must first be lined up:

1. **Compare exponents** and swap the operands so the larger one comes first.
2. **Align:** shift the smaller significand right by the exponent difference. Bits shifted out are not simply discarded; they are summarized in extra **guard**, **round** and **sticky** bits so that rounding is still exact.
3. **Add or subtract** the significands (subtract if the signs differ).
4. **Normalize:** after a subtraction of two nearly equal numbers, the result may have many leading zeros (cancellation). A **leading-zero counter** finds how many, and a shifter moves the result back to the form 1.xxx.
5. **Round** and handle special cases.

The adder therefore needs two wide shifters and a leading-zero counter. It is smaller than the multiplier, but it has a longer chain of dependent steps.

### 9.3.3 Rounding

The exact result of an operation usually has more bits than the format holds, so it must be **rounded**. IEEE-754 defines several rounding directions:

| Mode | Rule | Typical use |
|---|---|---|
| Round to nearest, ties to even (RNE) | nearest representable value; on an exact tie, the one whose last bit is 0 | the default for all arithmetic |
| Round toward zero (RZ) | drop the extra bits | float-to-integer conversion in C-like languages |
| Round toward +∞ (RU) | next value up | interval arithmetic |
| Round toward −∞ (RD) | next value down | interval arithmetic |

"Ties to even" avoids a systematic upward bias when many ties occur. Many GPU ISAs let each instruction choose its rounding mode; PTX, for example, has `add.rn.f32`, `add.rz.f32`, `add.rm.f32` and `add.rp.f32`. CPUs, by contrast, usually keep one global mode in a control register, which would be awkward to share among thousands of threads.

### 9.3.4 Fused multiply-add

The single most important floating-point instruction on a GPU is the **fused multiply-add**:

$$d = a \times b + c$$

computed as if exactly, then **rounded once**. It matters for three reasons:

1. **It is everywhere.** Dot products, matrix multiplication, convolution, polynomial evaluation (Horner's rule) and linear interpolation are all chains of multiply-adds.
2. **It is two operations in one instruction.** This is why peak FLOP figures count 2 FLOP per lane per cycle: one FMA is one multiply plus one add.
3. **It is more accurate.** Separate multiply and add instructions round twice; FMA rounds once.

Figure 9.2 shows an FMA datapath and an example where the single rounding changes the answer.

![Figure 9.2: FMA datapath and the effect of a single rounding](images/ch09-fma-datapath.svg)

*Figure 9.2: Left: an FP32 FMA keeps the full 48-bit product, aligns c to it, adds in a wide adder, normalizes and rounds once. Right: with a = b = 1 + 2⁻¹², computing a × b − p with two instructions loses the small term 2⁻²⁴ entirely; FMA recovers it exactly.*

The example on the right is not a curiosity. Recovering the exact rounding error of a product is the basis of accurate summation algorithms, of correctly rounded division and square root in software, and of extended-precision arithmetic built from pairs of FP32 numbers.

An FMA unit also does plain addition ($a \times 1 + c$) and multiplication ($a \times b + (-0)$), so a GPU lane usually has one FMA pipeline rather than a separate adder and multiplier. Its cost is a multiplier plus an adder about three significands wide; its latency on modern GPUs is typically about four cycles.

IEEE-754 added FMA in its 2008 revision. GPUs adopted it quickly; NVIDIA's Fermi generation (2010), for example, introduced IEEE-754-2008 FMA in both single and double precision, replacing an older multiply-add that rounded the product. A practical consequence: GPU compilers usually **contract** `a * b + c` into an FMA by default (CUDA's `nvcc` does; a flag turns it off), so a GPU can give a slightly different, and usually more accurate, answer than a CPU running the same source code without FMA.

## 9.4 Where GPUs Bend IEEE-754

GPUs follow IEEE-754's formats exactly, but have historically relaxed some of its behaviour to save area and energy. Modern compute GPUs are close to full compliance in FP32 and FP64, while graphics APIs still allow shortcuts. The usual differences:

- **Subnormals flushed to zero (FTZ).** Handling a subnormal input or output needs extra shifting and normalization. Many GPUs, and most graphics modes, treat subnormal inputs as zero and replace subnormal results with zero. Modern compute GPUs typically support FP32 subnormals at full speed, but the option remains: CUDA has a `-ftz=true` compiler flag, and Vulkan's shader float-controls feature lets an application ask for flushing or preservation.
- **No exception flags or traps.** IEEE-754 defines sticky flags for overflow, underflow, division by zero, invalid operation and inexact results. Keeping five flags per lane and reporting them would be costly, so GPUs generally do not.
- **NaN payloads.** IEEE allows a NaN to carry information in its fraction bits. GPUs typically return one canonical NaN instead.
- **Division and square root.** These are often computed from a hardware reciprocal or reciprocal square root estimate plus refinement, not by a dedicated correctly rounded unit. Graphics and OpenCL specifications permit a small error; OpenCL and Vulkan allow single-precision division to be off by up to 2.5 units in the last place (ulp), for example. CUDA's default float division is correctly rounded, and its fast-math options trade that away.
- **Transcendental functions.** IEEE-754 recommends but does not require correctly rounded `sin`, `exp` and so on. GPUs offer fast approximate versions (Section 9.6) next to slower accurate library versions.

One more difference is not about the hardware at all. A parallel sum adds numbers in a different order from a sequential loop, and floating-point addition is not associative: $(a + b) + c$ can differ from $a + (b + c)$ in the last bits. So the same reduction can give slightly different results on a CPU and a GPU, or on two GPUs, even when every operation is correctly rounded.

## 9.5 The Formats GPUs Use

Every floating-point format makes the same trade: **exponent bits buy range** (how large and how small a number can be) and **fraction bits buy precision** (how many significant digits). Figure 9.3 draws today's formats to scale.

![Figure 9.3: Number formats drawn to scale](images/ch09-number-formats.svg)

*Figure 9.3: Bit layouts of the common GPU formats. Purple: sign; orange: exponent; blue: fraction (mantissa); green: integer. TF32 uses 19 bits of a 32-bit register.*

*Table 9.1: Range and precision of common formats. "Precision" is the gap between 1.0 and the next larger representable number ($2^{-\text{fraction bits}}$).*

| Format | Sign / exp / fraction | Bias | Largest finite | Smallest normal | Precision | ≈ Decimal digits | π stored as |
|---|---|---|---|---|---|---|---|
| FP64 | 1 / 11 / 52 | 1023 | 1.8 × 10³⁰⁸ | 2.2 × 10⁻³⁰⁸ | 2.2 × 10⁻¹⁶ | 15.9 | 3.141592653589793 |
| FP32 | 1 / 8 / 23 | 127 | 3.4 × 10³⁸ | 1.2 × 10⁻³⁸ | 1.2 × 10⁻⁷ | 7.2 | 3.1415927 |
| TF32 | 1 / 8 / 10 | 127 | 3.4 × 10³⁸ | 1.2 × 10⁻³⁸ | 9.8 × 10⁻⁴ | 3.3 | 3.140625 |
| FP16 | 1 / 5 / 10 | 15 | 65,504 | 6.1 × 10⁻⁵ | 9.8 × 10⁻⁴ | 3.3 | 3.140625 |
| BF16 | 1 / 8 / 7 | 127 | 3.4 × 10³⁸ | 1.2 × 10⁻³⁸ | 7.8 × 10⁻³ | 2.4 | 3.140625 |
| FP8 E4M3 | 1 / 4 / 3 | 7 | 448 | 1.6 × 10⁻² | 0.125 | 1.2 | 3.25 |
| FP8 E5M2 | 1 / 5 / 2 | 15 | 57,344 | 6.1 × 10⁻⁵ | 0.25 | 0.9 | 3.0 |
| INT8 | two's complement | — | 127 | — | 1 | — | 3 |
| INT4 | two's complement | — | 7 | — | 1 | — | 3 |

Notes on each:

- **FP64** (double precision) is for scientific simulation, where errors accumulate over millions of steps. Data-center GPUs run it at half the FP32 rate or better; consumer GPUs often at 1/32 or less, because games do not need it.
- **FP32** is the default for graphics and general compute.
- **FP16** (IEEE binary16, half precision) halves storage and bandwidth and is plenty for colours and many shader values. Its narrow range (largest value 65,504) is a problem for training neural networks, where gradients can be tiny; the usual fix, **loss scaling**, multiplies values up before they are stored in FP16.
- **BF16** (bfloat16, from Google Brain) keeps FP32's 8-bit exponent and so FP32's full range, but only 7 fraction bits. Converting FP32 to BF16 is just rounding off the low 16 bits. It became the standard format for training neural networks because it needs no loss scaling.
- **TF32** is NVIDIA's format for matrix units, introduced with the A100 (2020). The matrix unit reads ordinary FP32 inputs, uses only the top 10 fraction bits of each, and accumulates in FP32. Programs keep using FP32 arrays and get matrix-unit speed with slightly lower precision.
- **FP8** comes in two variants, proposed jointly by NVIDIA, Arm and Intel in 2022 and since adopted widely. **E4M3** has more precision; it gives up infinities and keeps a single NaN pattern per sign in order to reach 448 instead of 240. **E5M2** has more range and follows the IEEE conventions for infinity and NaN. Training typically uses E4M3 for weights and activations and E5M2 for gradients. NVIDIA's H100 and AMD's MI300, among others, support both.
- **INT8 and INT4** are used for inference with **quantization**: real values are mapped to small integers times a scale factor stored per tensor or per channel. Products are accumulated in 32-bit integers.

The trend continues below 8 bits: 6-bit and 4-bit floating-point formats (FP4 E2M1 can represent only 0, 0.5, 1, 1.5, 2, 3, 4 and 6 and their negatives) combined with **block scaling**, where a small block of values shares one scale factor. In the Open Compute Project's Microscaling (MX) specification, for example, each block of 32 elements shares one 8-bit power-of-two scale.

### 9.5.1 Why narrow formats are so much faster

The multiplier dominates a floating-point unit's area, and its area grows with the square of the significand width (fraction bits plus the implicit 1):

| Format | Significand bits | Relative multiplier area ($\propto n^2$) |
|---|---|---|
| FP32 | 24 | 576 (1×) |
| FP16 | 11 | 121 (about 1/5) |
| BF16 | 8 | 64 (about 1/9) |
| FP8 E4M3 | 4 | 16 (about 1/36) |

This is only the multiplier; exponent logic, alignment and accumulation shrink more slowly. Still, it explains why each halving of format width roughly doubles (or better) the throughput a matrix unit can deliver in the same area and power. Narrow formats also halve memory traffic and register usage, which often matters even more ([Chapter 11](11-memory-hierarchy-overview.md)).

### 9.5.2 Accumulate in higher precision

Narrow formats are fine for the *inputs* of a multiply, but dangerous for *sums*. Add 1.0 to an FP16 running total 5,000 times and the total stops at 2,048: at that size the gap between FP16 numbers is 2, so 2,048 + 1 is a tie that rounds back to the even value 2,048. Every later addition is lost.

This is why matrix units multiply FP16, BF16 or FP8 values but accumulate the products in FP32, and why INT8 dot products accumulate in INT32. When you see a format pair such as "FP16 in, FP32 accumulate", the second number is what protects the result.

## 9.6 Special Function Units

Shaders and kernels need functions such as $1/x$, $1/\sqrt{x}$, $\sin x$, $\cos x$, $2^x$ and $\log_2 x$. Computing them to full accuracy in software takes dozens of instructions. A **special function unit** (SFU) computes good approximations in one instruction, at the cost of having fewer SFU lanes than main lanes ([Chapter 7](07-anatomy-of-a-compute-unit.md)).

Other functions are built from these: $e^x = 2^{x \log_2 e}$, $x^y = 2^{y \log_2 x}$, $\sqrt{x} = x \times (1/\sqrt{x})$.

### 9.6.1 Range reduction, table lookup and a polynomial

Each function is computed in three steps. Take $2^x$:

```mermaid
flowchart LR
    A["x = 5.3"] --> B["Range reduction<br/>integer part i = 5<br/>fraction r = 0.3"]
    B --> C["Table lookup<br/>top bits of r select<br/>coefficients C0, C1, C2"]
    C --> D["Polynomial<br/>2^r ≈ C0 + C1·rl + C2·rl²"]
    D --> E["Reconstruct<br/>add i = 5 to the<br/>exponent field"]
    E --> F["2^5.3 ≈ 39.4"]
```

*Figure 9.4: How an SFU computes 2^x. rl is the low part of r, left after the table index bits are removed.*

1. **Range reduction** maps the input into a small interval where the function is smooth. For $2^x$, the integer part of $x$ goes straight into the result's exponent field and only the fraction $r \in [0, 1)$ needs work. For $\log_2 x$ the exponent field gives the integer part for free. For $\sin x$ the input is reduced modulo $2\pi$.
2. **Table lookup.** The top several bits of the reduced input select an entry in a small ROM of polynomial coefficients for that sub-interval.
3. **Polynomial evaluation.** The remaining low bits $r_l$ go into a short polynomial, often quadratic: $C_0 + C_1 r_l + C_2 r_l^2$. A small multiplier and adder do this, and many SFU designs share one such datapath among all the functions (only the tables differ).

The result is typically accurate to within an ulp or two of FP32 over the reduced range. The weak point is range reduction for large arguments: reducing $\sin(10^6)$ modulo $2\pi$ needs many more bits of $\pi$ than FP32 holds, so fast hardware sine loses accuracy far from zero.

### 9.6.2 Fast versus accurate in the APIs

Every API exposes both a fast hardware version and an accurate library version:

| API | Fast (hardware approximation) | Accurate (library) |
|---|---|---|
| CUDA / HIP | `__sinf(x)`, `__expf(x)` | `sinf(x)`, `expf(x)` |
| OpenCL C | `native_sin(x)`, `native_exp(x)` | `sin(x)`, `exp(x)` |
| Metal | `fast::sin(x)` | `precise::sin(x)` |

The accurate versions do careful range reduction and polynomial evaluation in ordinary FMA instructions, sometimes starting from the SFU's estimate.

### 9.6.3 Refining an estimate with Newton–Raphson

A rough hardware estimate can be sharpened with FMAs. For a reciprocal $y \approx 1/x$, one **Newton–Raphson** step is

$$y_{\text{new}} = y\,(2 - x y)$$

and each step roughly doubles the number of correct digits. Starting from $y = 0.333$ for $x = 3$: the error goes from $3.3 \times 10^{-4}$ to $3.3 \times 10^{-7}$ after one step and to $3.3 \times 10^{-13}$ after two. This is how GPUs build accurate division and square root from fast SFU estimates.

## 9.7 Matrix and Tensor Units

Machine learning and much of scientific computing reduce to multiplying matrices. A vector lane can do one FMA per cycle, and every FMA needs three operands read from the register file. A **matrix unit** (NVIDIA Tensor Core, AMD Matrix Core, Intel XMX) does far more multiply-adds per cycle by reusing each operand many times inside the unit.

### 9.7.1 What an MMA instruction does

A matrix multiply-accumulate (MMA) instruction computes

$$D = A \times B + C$$

where $A$ is $M \times K$, $B$ is $K \times N$, and $C$ and $D$ are $M \times N$. The whole warp (wavefront, subgroup or SIMD-group) cooperates: the tile elements are spread across the registers of all its lanes, each lane holding a small "fragment", and the instruction takes several cycles. Figure 9.5 shows a 4 × 4 × 4 example.

![Figure 9.5: A matrix multiply-accumulate on 4 x 4 tiles](images/ch09-matrix-unit.svg)

*Figure 9.5: Left: one MMA computes all 16 elements of D; each output is a 4-term dot product plus an element of C. Right: the dot-product engine for one output, a row of multipliers feeding an adder tree, with C added at the end. A full unit has one engine per output element.*

Count the reuse. An $M \times N \times K$ MMA does $M N K$ multiply-adds and reads $MK + KN + MN$ values. For a 16 × 16 × 16 tile, that is 4,096 multiply-adds from 768 values, about 5.3 multiply-adds per value read. A vector FMA does one multiply-add per three values read. The matrix unit gets about 16 times more arithmetic out of each operand it reads, and operand delivery, not arithmetic, is what limits a GPU's throughput ([Chapter 10](10-register-file-design.md)).

The first widely known example, the tensor core in NVIDIA's V100 (2017), multiplies 4 × 4 FP16 matrices and accumulates in FP16 or FP32, performing 64 FMAs per clock; each SM has eight of them. Later generations widened the tiles and added formats (TF32, BF16, INT8, FP8 and lower), and some support structured sparsity, skipping zeros in a fixed 2-out-of-4 pattern.

How the units are built inside is mostly unpublished. They are often described as arrays of dot-product engines like the one in Figure 9.5. Intel's matrix instruction is called DPAS, "dot product accumulate systolic", naming the other classic structure: a **systolic array**, a grid of multiply-accumulate cells that pass operands to their neighbours each cycle, as in Google's TPU.

### 9.7.2 Matrix units in the APIs

Here is one 16 × 16 × 16 MMA tile in CUDA's WMMA API. All 32 threads of the warp must execute these calls together:

```cpp
#include <mma.h>
using namespace nvcuda;

__global__ void tile_mma(const half* a, const half* b, float* d) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    wmma::fill_fragment(fc, 0.0f);
    wmma::load_matrix_sync(fa, a, 16);           // 16 = leading dimension
    wmma::load_matrix_sync(fb, b, 16);
    wmma::mma_sync(fc, fa, fb, fc);              // fc = fa * fb + fc
    wmma::store_matrix_sync(d, fc, 16, wmma::mem_row_major);
}
```

And an 8 × 8 tile in Metal, where a SIMD-group (warp) cooperates on a `simdgroup_matrix`:

```cpp
#include <metal_stdlib>
using namespace metal;

kernel void tile_mma(device const float* a [[buffer(0)]],
                     device const float* b [[buffer(1)]],
                     device float*       d [[buffer(2)]]) {
    simdgroup_float8x8 ma, mb;
    simdgroup_float8x8 md = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_load(ma, a, 8);                    // 8 elements per row
    simdgroup_load(mb, b, 8);
    simdgroup_multiply_accumulate(md, ma, mb, md);   // md = ma * mb + md
    simdgroup_store(md, d, 8);
}
```

The same idea appears as `VK_KHR_cooperative_matrix` in Vulkan, `joint_matrix` in SYCL, and as MFMA (CDNA) and WMMA (RDNA 3) instructions in AMD's ISAs.

### 9.7.3 Dot-product instructions

Between a plain FMA and a full matrix unit sit **dot-product instructions**. A typical one treats each 32-bit register as four packed INT8 values and computes, per lane, $d = a_0 b_0 + a_1 b_1 + a_2 b_2 + a_3 b_3 + c$ with a 32-bit accumulator. CUDA exposes this as `__dp4a`. It gives four times the INT8 throughput of scalar code using ordinary lanes, with very little extra hardware.

## 9.8 Design Notes for Ember

Ember v1 has two arithmetic units per lane, both 32 bits wide.

**The integer ALU** (1 cycle) does add, subtract, logic, shifts, signed and unsigned compares, min, max, and `MUL`/`MAD` returning the low 32 bits of the product. On the Artix-7 FPGA, the multiplier maps onto the chip's DSP blocks rather than general logic. There is no integer divide; software uses the reciprocal-and-correct method of Section 9.1 (Chapter 31).

**The FPU** is a 4-stage pipeline for `FADD`, `FSUB`, `FMUL`, `FFMA`, `FMIN`, `FMAX`, `FSLT`, `FSEQ`, `I2F` and `F2I`. One reasonable split, used in [Chapter 28](28-compute-core-rtl.md): (1) unpack and start the significand multiply, (2) finish the multiply and align the addend, (3) add and count leading zeros, (4) normalize, round and pack. `FADD` and `FMUL` can reuse the FMA path as $a \times 1 + c$ and $a \times b + (-0)$; the addend must be −0, not +0, or a product of −0 would come out as +0.

Ember's FP32 rules are a deliberately small subset of IEEE-754, in the GPU tradition of Section 9.4:

- binary32 format; round to nearest even only (no per-instruction modes)
- subnormal inputs and outputs flushed to zero
- no exception flags; every NaN result is the canonical 0x7FC00000
- `FFMA` rounds once; `FSLT` is false if either input is NaN
- `F2I` truncates toward zero and saturates (3.9 × 10⁹ becomes 0x7FFFFFFF, −2.7 becomes −2, NaN becomes 0); `I2F` rounds to nearest even

Peak throughput is 4 cores × 8 lanes × 2 FLOP × 100 MHz = 6.4 GFLOP/s. Everything else in this chapter (FP64, FP16 and BF16, special function units, matrix units, dot-product instructions) is a v2+ extension discussed in [Chapter 33](33-toward-silicon.md); in v1, `sin` or `exp` must be written as polynomial code using `FFMA`.

## Key Takeaways

- Integer ALUs are cheap except for the multiplier, whose area grows with the square of its width; integer division and 64-bit operations are built from sequences of simpler instructions.
- FP32 is sign, 8-bit biased exponent and 23-bit fraction with an implicit leading 1; zero, subnormals, infinity and NaN use reserved exponent values.
- The FMA, $a \times b + c$ rounded once, is the core GPU instruction: 2 FLOP per lane per cycle, and more accurate than separate multiply and add.
- GPUs keep IEEE formats but often relax behaviour: flush-to-zero, no exception flags, canonical NaN, approximate division and transcendentals in fast modes.
- Exponent bits buy range and fraction bits buy precision. BF16 keeps FP32's range; FP16 keeps more precision; FP8 E4M3 and E5M2 split the difference two ways. Accumulate narrow products in wider formats.
- SFUs approximate functions by range reduction, a coefficient table and a short polynomial; Newton–Raphson steps with FMA refine estimates when accuracy is needed.
- Matrix units execute $D = A \times B + C$ on tiles across a whole warp and reuse each operand many times, which is how they deliver many times the throughput of vector lanes.

## Check Your Understanding

1. Encode 0.75 as an FP32 bit pattern in hex.
   <details><summary>Answer</summary>

   0.75 = 0.11₂ = 1.1₂ × 2⁻¹. Sign 0; exponent field −1 + 127 = 126 = 0111 1110; fraction 1 followed by 22 zeros. Bits: 0 01111110 10000000000000000000000 = 0011 1111 0100 0000 ... = **0x3F400000**.

   </details>

2. Why does adding 1.0 to an FP16 running sum stop changing the sum at 2,048? What do matrix units do to avoid this problem?
   <details><summary>Answer</summary>

   FP16 has 10 fraction bits, so between 2,048 (2¹¹) and 4,096 the gap between representable numbers is 2¹¹⁻¹⁰ = 2. The exact sum 2,049 lies exactly halfway between 2,048 and 2,050, and round-to-nearest-even picks 2,048 (the one with an even last bit). Every further addition of 1.0 rounds back to 2,048. Matrix units multiply narrow inputs but accumulate in FP32 (or INT32 for integer formats), whose much finer spacing keeps small additions from being lost.

   </details>

3. Using the $n^2$ rule for multiplier area, how many BF16 multipliers fit in the area of one FP32 multiplier? How many FP8 E4M3 multipliers?
   <details><summary>Answer</summary>

   FP32 significands are 24 bits, BF16 8 bits, E4M3 4 bits. (24/8)² = 9 BF16 multipliers, and (24/4)² = 36 E4M3 multipliers, per FP32 multiplier. Real ratios are smaller because exponent handling, alignment and accumulators do not shrink as fast, but the trend explains why matrix-unit throughput rises steeply as formats narrow.

   </details>

4. A matrix unit executes 16 × 8 × 16 MMAs ($M$ = 16, $N$ = 8, $K$ = 16). How many multiply-adds does one instruction perform, how many values does it read (A, B and C), and how does that ratio compare to a vector FMA?
   <details><summary>Answer</summary>

   Multiply-adds: 16 × 8 × 16 = 2,048. Values read: A is 16 × 16 = 256, B is 16 × 8 = 128, C is 16 × 8 = 128, total 512. That is 4 multiply-adds per value read, versus 1/3 for a vector FMA (three operands per multiply-add): 12 times more arithmetic per operand.

   </details>

5. Give the results of Ember's `F2I` for inputs 7.99, −7.99, 5 × 10⁹ and NaN.
   <details><summary>Answer</summary>

   `F2I` truncates toward zero and saturates: 7.99 → 7, −7.99 → −7, 5 × 10⁹ is above 2³¹ − 1, so it saturates to 2,147,483,647 (0x7FFFFFFF), and NaN → 0.

   </details>

6. Why do many GPUs flush subnormals to zero, and when could that change a program's result?
   <details><summary>Answer</summary>

   Supporting subnormals at full speed requires extra normalization shifts on inputs and outputs, which costs area and pipeline depth in every lane. Flushing them to zero avoids that hardware. It changes results only for values below about 1.18 × 10⁻³⁸ in FP32: for example, `x - y` can become 0 even though `x != y` when both are tiny, which can break code that divides by such a difference, and iterative algorithms that decay toward zero lose their last few steps of gradual underflow.

   </details>

## Further Reading

- IEEE, *IEEE Standard for Floating-Point Arithmetic* (IEEE Std 754-2019).
- David Goldberg, "What Every Computer Scientist Should Know About Floating-Point Arithmetic", *ACM Computing Surveys*, 1991.
- Jean-Michel Muller et al., *Handbook of Floating-Point Arithmetic*, 2nd edition, Birkhäuser, 2018. Covers adder, multiplier and FMA design, and function approximation.
- Stuart F. Oberman and Michael Y. Siu, "A High-Performance Area-Efficient Multifunction Interpolator", *17th IEEE Symposium on Computer Arithmetic* (ARITH-17), 2005. The table-plus-quadratic SFU design.
- Paulius Micikevicius et al., "FP8 Formats for Deep Learning", arXiv:2209.05433, 2022. Defines E4M3 and E5M2.
- Norman P. Jouppi et al., "In-Datacenter Performance Analysis of a Tensor Processing Unit", *ISCA*, 2017. A systolic-array matrix engine.

---

[← Previous: Instruction Set Architecture](08-instruction-set-architecture.md) · [Index](README.md) · [Next: Register File Design →](10-register-file-design.md)
