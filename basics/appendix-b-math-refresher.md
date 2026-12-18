# Appendix B: Math Refresher

> **Appendices** · [← Previous: Glossary and Vendor Terminology Map](appendix-a-glossary.md) · [Index](README.md) · [Next: Reading List →](appendix-c-reading-list.md)

This appendix collects the mathematics the book relies on: powers of two and logarithms, binary integers, floating point, fixed point, vectors and matrices, the $4 \times 4$ transforms of graphics, and the statistics needed to measure performance honestly. Each section is short and worked through with numbers. If a chapter's math feels rusty, read the matching section here first.

**What's here**
- B.1 Powers of two and logarithms
- B.2 Binary, hexadecimal and two's complement integers
- B.3 IEEE-754 floating point, with a worked encoding and rounding
- B.4 Fixed point
- B.5 Vectors, matrices and matrix multiply (with FLOP counts)
- B.6 Homogeneous coordinates and $4 \times 4$ transforms
- B.7 Statistics for performance measurement
- B.8 Units and quick conversions

---

## B.1 Powers of two and logarithms

Hardware sizes are powers of two because an $n$-bit index selects one of $2^n$ things.

| Power | Value | Binary prefix | Close decimal prefix |
|---|---|---|---|
| $2^{10}$ | 1,024 | Ki (kibi) | k = 1,000 |
| $2^{20}$ | 1,048,576 | Mi (mebi) | M = 1,000,000 |
| $2^{30}$ | 1,073,741,824 | Gi (gibi) | G = $10^9$ |
| $2^{32}$ | 4,294,967,296 | 4 Gi | the size of a 32-bit address space |

Memory capacities are usually binary (Ember's shared memory is 16 KiB = 16,384 bytes), while bandwidths and clock rates are usually decimal (1.3 GB/s = $1.3 \times 10^9$ bytes per second). When it matters, say which one you mean.

**Logarithms answer "how many bits?"** To index $N$ things you need $\lceil \log_2 N \rceil$ bits. Worked example, Ember's L1 data cache (4 KiB, direct-mapped, 64-byte lines, 32-bit addresses):

- Offset within a line: $\log_2 64 = 6$ bits (address bits 5–0).
- Number of lines: $4096 / 64 = 64$, so the index is $\log_2 64 = 6$ bits (bits 11–6).
- Tag: the remaining $32 - 6 - 6 = 20$ bits (bits 31–12).

Ember's shared-memory bank, $(\text{addr} \gg 2)\ \&\ 7$, is the same idea: skip 2 bits of byte offset inside a 4-byte word, then take $\log_2 8 = 3$ bits to choose one of 8 banks.

**Shifts and masks are powers-of-two arithmetic.** For unsigned $x$: $x \cdot 2^k = x \ll k$, $\lfloor x / 2^k \rfloor = x \gg k$, and $x \bmod 2^k = x\ \&\ (2^k - 1)$. Hardware uses these constantly because they cost wires, not multipliers.

**Useful identities.** $\log(ab) = \log a + \log b$; $\log_2 x = \ln x / \ln 2$; $2^{a} \cdot 2^{b} = 2^{a+b}$. On a log–log plot (such as a roofline, [Chapter 25](25-performance-analysis.md)), a relationship $y = c\,x$ becomes a straight line with slope 1, shifted up by $\log c$.

## B.2 Binary, hexadecimal and two's complement

**Hexadecimal** writes 4 bits per digit: `0x3DCCCCCD` is `0011 1101 1100 1100 1100 1100 1100 1101`. **Little-endian** machines, Ember included, store the lowest-addressed byte as the least significant, so that word sits in memory as the bytes `CD CC CC 3D`.

**Two's complement** is how every modern processor stores signed integers. In an $n$-bit number the top bit has weight $-2^{n-1}$ and every other bit its usual positive weight. So 4-bit `1010` is $-8 + 2 = -6$, and the range of an $n$-bit number is $-2^{n-1}$ to $2^{n-1} - 1$ (−2,147,483,648 to 2,147,483,647 for 32 bits).

![Figure B.1: Four-bit two's complement number wheel with signed and unsigned interpretations](images/appB-twos-complement.svg)

*Figure B.1: The 16 four-bit patterns arranged on a wheel. Outside each pattern is its unsigned value, inside its signed (two's complement) value. Adding 1 moves one step clockwise; signed overflow happens between 0111 and 1000.*

The properties a hardware designer relies on:

- **One adder serves both.** Addition and subtraction produce the same bit pattern whether you read the operands as signed or unsigned. Only comparisons, widening, right shifts and overflow detection differ. That is why Ember has one `ADD` but two compares, `SLT` (signed) and `SLTU` (unsigned): `0xFFFFFFFF` is −1 to `SLT` and 4,294,967,295 to `SLTU`.
- **Negation** is "invert every bit, then add 1": `0110` (6) → `1001` + 1 = `1010` (−6).
- **Sign extension** widens a number by copying its top bit: 16-bit `0xFFFF` (−1) becomes 32-bit `0xFFFFFFFF` (−1), while `0x7FFF` (32,767) becomes `0x00007FFF`. Zero extension fills with 0s instead and is right for unsigned values.
- **Right shifts.** A logical shift (`SHR`) fills with 0s; an arithmetic shift (`SRA`) copies the sign bit, so it divides signed numbers by 2 rounding toward −∞: −3 `SRA` 1 = −2, whereas C's integer division `-3 / 2` truncates toward zero and gives −1.

**Worked example: Ember immediates.** Ember's `ADDI` sign-extends its 16-bit immediate, but `ORI` zero-extends it ([Chapter 27](27-specifying-our-gpu.md)). That is why the `LI rd, imm32` pseudo-instruction expands to `LUI` + `ORI`:

```asm
; LI r1, 0x12345678
        LUI   r1, 0x1234          ; r1 = 0x12340000
        ORI   r1, r1, 0x5678      ; r1 = 0x12345678 (zero-extended, so no surprises)
```

Had it used `ADDI` with a low half of `0x8765`, sign extension would have added `0xFFFF8765` (−30,875) and produced `0x12338765`, not `0x12348765`.

## B.3 IEEE-754 floating point

A floating-point number is binary scientific notation: a sign, a significand with one non-zero digit before the binary point, and a power of two. IEEE 754 binary32 (FP32, "single precision") packs it into 32 bits:

$$\text{value} = (-1)^{s} \times 1.f \times 2^{\,e - 127}$$

- $s$: 1 sign bit.
- $e$: 8-bit **biased exponent**. Storing $e = \text{exponent} + 127$ means exponents compare like unsigned integers.
- $f$: 23-bit **fraction**. The leading `1.` is not stored (the "hidden bit"), so normal numbers have 24 bits of precision.

![Figure B.2: IEEE-754 binary32 layout and the encoding of 0.1](images/appB-binary32.svg)

*Figure B.2: How 0.1 is stored in FP32. Its binary expansion repeats forever, so it must be rounded; the stored value is 0.100000001490116..., and its bit pattern is `0x3DCCCCCD`.*

### A worked encoding: −6.25

1. Sign: negative, so $s = 1$.
2. Binary: $6.25 = 110.01_2$.
3. Normalize: $110.01_2 = 1.1001_2 \times 2^{2}$.
4. Exponent: $2 + 127 = 129 = $ `10000001`.
5. Fraction: the bits after the point, padded to 23 bits: `1001 0000 0000 0000 0000 000`.
6. Assemble: `1 10000001 10010000000000000000000` = `0xC0C80000`.

Decoding reverses the steps: $e = 129 \Rightarrow 2^{2}$, significand $1.1001_2 = 1.5625$, value $-1.5625 \times 4 = -6.25$.

### Special values

| Exponent field | Fraction field | Meaning |
|---|---|---|
| 0 | 0 | ±0 (two zeros, equal in comparisons) |
| 0 | ≠ 0 | Subnormal (denormal): $0.f \times 2^{-126}$, gradual underflow toward zero |
| 1–254 | any | Normal number |
| 255 | 0 | ±∞ |
| 255 | ≠ 0 | NaN ("not a number"), e.g. $0/0$ or $\infty - \infty$ |

Ember flushes subnormal inputs and outputs to zero, and every NaN it produces is the canonical quiet NaN `0x7FC00000` ([Chapter 9](09-execution-units-and-number-formats.md) explains why GPUs make such simplifications).

### Range, precision and rounding

- Largest finite FP32: `0x7F7FFFFF` ≈ $3.40 \times 10^{38}$. Smallest normal: $2^{-126} \approx 1.18 \times 10^{-38}$.
- **Machine epsilon**, the gap between 1.0 and the next number, is $2^{-23} \approx 1.19 \times 10^{-7}$: about 7 significant decimal digits.
- The gap between neighbouring numbers is called an **ULP** (unit in the last place). It scales with the number: near $2^{k}$ it is $2^{k-23}$.
- Every integer up to $2^{24} = 16{,}777{,}216$ is exact. Beyond that, odd integers are not representable, so Ember's `I2F` cannot convert 16,777,217 exactly.

When a result falls between two representable numbers, it is **rounded**. The default IEEE mode, and Ember's only mode, is **round to nearest, ties to even**: pick the closer neighbour; if exactly halfway, pick the one whose last fraction bit is 0. Example: $16{,}777{,}216 + 1 = 16{,}777{,}217$ lies exactly halfway between 16,777,216 and 16,777,218 (the ULP there is 2). The tie goes to the even pattern, 16,777,216, so in FP32 adding 1 does nothing. Other IEEE modes round toward zero, toward +∞ or toward −∞.

**Floating-point addition is not associative.** In FP32, $(10^8 + (-10^8)) + 1 = 1$, but $10^8 + ((-10^8) + 1) = 0$, because $-10^8 + 1$ rounds back to $-10^8$ (the ULP at $10^8$ is 8). A parallel reduction adds numbers in a different order from a serial loop, so GPU and CPU sums of the same data can differ in the last bits. Neither is "wrong"; they are rounded differently.

**Fused multiply-add** computes $a \times b + c$ with one rounding at the end instead of two. It is faster and usually more accurate, but it can give a slightly different result from a separate multiply and add. Ember's `FFMA` is fused.

### Other formats

| Format | Sign / exponent / fraction bits | Largest finite value | Epsilon | Typical use |
|---|---|---|---|---|
| FP64 (binary64) | 1 / 11 / 52 | ≈ $1.8 \times 10^{308}$ | $2^{-52} \approx 2.2 \times 10^{-16}$ | Scientific computing |
| FP32 (binary32) | 1 / 8 / 23 | ≈ $3.4 \times 10^{38}$ | $2^{-23} \approx 1.2 \times 10^{-7}$ | Graphics, general compute |
| TF32 | 1 / 8 / 10 | ≈ $3.4 \times 10^{38}$ | $2^{-10}$ | NVIDIA matrix units (FP32 range, FP16-like precision) |
| FP16 (binary16) | 1 / 5 / 10 | 65,504 | $2^{-10} \approx 9.8 \times 10^{-4}$ | Graphics, ML inference |
| BF16 | 1 / 8 / 7 | ≈ $3.4 \times 10^{38}$ | $2^{-7} \approx 7.8 \times 10^{-3}$ | ML training |
| FP8 E4M3 | 1 / 4 / 3 | 448 | $2^{-3}$ | ML (weights, activations) |
| FP8 E5M2 | 1 / 5 / 2 | 57,344 | $2^{-2}$ | ML (gradients) |

More exponent bits buy range; more fraction bits buy precision. [Chapter 9](09-execution-units-and-number-formats.md) discusses the hardware cost of each.

## B.4 Fixed point

A **fixed-point** number is an integer with an implied binary point. In **Q$m$.$n$** notation there are $m$ integer bits and $n$ fraction bits, and the stored integer $q$ represents $q / 2^{n}$.

- Q16.16: 1.5 is stored as $1.5 \times 2^{16} = 98{,}304 =$ `0x00018000`.
- Addition and subtraction are ordinary integer operations (both operands must have the same $n$).
- Multiplication doubles the fraction bits: Q$m$.$n$ × Q$m$.$n$ gives Q$2m$.$2n$, so shift right by $n$ afterwards (arithmetic shift for signed values).

**Worked example on Ember.** Ember's `MUL` keeps only the low 32 bits of a product, so a Q16.16 multiply would overflow. Use Q8.8 instead: 1.5 = `0x0180` (384) and 2.25 = `0x0240` (576). The product is $384 \times 576 = 221{,}184 =$ `0x36000` in Q16.16, which fits in 32 bits. `SRAI` by 8 gives `0x360` = 864, and $864 / 256 = 3.375 = 1.5 \times 2.25$.

Fixed point gives uniform precision across its range and needs only integer hardware, which makes it cheap. GPUs use it where the range is known in advance: rasterizers snap vertex positions to a fixed-point grid with a few sub-pixel bits so edge tests are exact ([Chapter 18](18-fixed-function-graphics-hardware.md)), and texture units compute filtering weights in fixed point.

## B.5 Vectors, matrices and matrix multiply

A **vector** is a list of numbers, $\mathbf{a} = (a_0, a_1, \dots, a_{n-1})$. The **dot product** of two vectors is

$$\mathbf{a} \cdot \mathbf{b} = \sum_{i=0}^{n-1} a_i b_i$$

which is $n$ multiplies and $n-1$ adds, or $n$ FMAs: about $2n$ FLOPs. Its length is $|\mathbf{a}| = \sqrt{\mathbf{a} \cdot \mathbf{a}}$, and normalizing a vector multiplies it by $1/|\mathbf{a}|$, which is why GPUs have a fast reciprocal-square-root instruction. In 3D graphics, the **cross product** $\mathbf{a} \times \mathbf{b} = (a_y b_z - a_z b_y,\; a_z b_x - a_x b_z,\; a_x b_y - a_y b_x)$ gives a vector perpendicular to both, used for surface normals.

A **matrix** is a 2D array; $A$ is $M \times K$ if it has $M$ rows and $K$ columns. Stored **row-major** (C convention), element $A[i][j]$ lives at byte address $\text{base} + 4(iK + j)$ for FP32. Walking along a row touches consecutive addresses; walking down a column jumps by $4K$ bytes, which matters for coalescing ([Chapter 13](13-load-store-path.md)).

**Matrix multiply.** For $C = A \times B$ with $A$ of size $M \times K$ and $B$ of size $K \times N$, each output is a dot product of a row of $A$ and a column of $B$:

$$C[i][j] = \sum_{k=0}^{K-1} A[i][k]\, B[k][j]$$

![Figure B.3: Matrix multiply: each output element is the dot product of a row of A and a column of B](images/appB-matmul.svg)

*Figure B.3: $C = A \times B$. Each element of $C$ needs one row of $A$ and one column of $B$: $K$ multiply-adds. With $M \times N$ outputs, the total is $2MNK$ FLOPs.*

**FLOP count:** $M \cdot N$ outputs, each $K$ multiply-adds, so

$$\text{FLOPs} = 2\,M\,N\,K$$

(The convention counts $K$ multiply-adds per output even though the first one only needs a multiply.) Small worked example:

$$\begin{pmatrix}1 & 2\\ 3 & 4\end{pmatrix}\begin{pmatrix}5 & 6\\ 7 & 8\end{pmatrix} = \begin{pmatrix}1\cdot5+2\cdot7 & 1\cdot6+2\cdot8\\ 3\cdot5+4\cdot7 & 3\cdot6+4\cdot8\end{pmatrix} = \begin{pmatrix}19 & 22\\ 43 & 50\end{pmatrix}$$

counted as $2 \cdot 2 \cdot 2 \cdot 2 = 16$ FLOPs.

**Why matrix multiply suits GPUs.** For square $N \times N$ FP32 matrices the work is $2N^3$ FLOPs, but the data is only $3N^2$ values ($12N^2$ bytes). The best possible arithmetic intensity is therefore $2N^3 / 12N^2 = N/6$ FLOP per byte: about 171 for $N = 1024$. Work grows faster than data, so with enough on-chip reuse (tiling, [Chapter 12](12-shared-memory-and-caches.md)) matrix multiply becomes compute-bound. Compare a matrix–vector product ($2MN$ FLOPs on about $MN$ values), which can never exceed about 0.5 FLOP per byte in FP32 and is always memory-bound.

## B.6 Homogeneous coordinates and 4×4 transforms

Graphics moves points around with matrices: rotate a model, place it in the world, view it from a camera, project it onto the screen. Rotation and scaling are linear and fit in a $3 \times 3$ matrix, but translation (adding an offset) does not. The trick is to add a fourth coordinate $w$:

- A point $(x, y, z)$ becomes $(x, y, z, 1)$.
- A direction (such as a normal or a light direction) becomes $(x, y, z, 0)$, so translations do not move it.

Then every transform is a $4 \times 4$ matrix acting on a column vector. Translation by $(t_x, t_y, t_z)$, scaling, and rotation by angle $\theta$ about the $z$ axis:

$$T = \begin{pmatrix}1&0&0&t_x\\0&1&0&t_y\\0&0&1&t_z\\0&0&0&1\end{pmatrix},\quad S = \begin{pmatrix}s_x&0&0&0\\0&s_y&0&0\\0&0&s_z&0\\0&0&0&1\end{pmatrix},\quad R_z = \begin{pmatrix}\cos\theta&-\sin\theta&0&0\\ \sin\theta&\cos\theta&0&0\\0&0&1&0\\0&0&0&1\end{pmatrix}$$

**Worked example.** Translating the point $(1, 2, 3)$ by $(10, 0, 0)$: $T \cdot (1, 2, 3, 1)^{T} = (1 + 10,\ 2,\ 3,\ 1) = (11, 2, 3, 1)$.

**Order matters.** Transforms compose by matrix multiplication, which is not commutative, and with column vectors the rightmost matrix applies first. Take the point $(1, 0, 0)$, a 90° rotation $R$ about $z$ and a translation $T$ by $(10, 0, 0)$. $T R$ rotates first, giving $(0, 1, 0)$, then translates, giving $(10, 1, 0)$. $R T$ translates first, giving $(11, 0, 0)$, then rotates, giving $(0, 11, 0)$. A vertex shader typically computes $P \cdot V \cdot M \cdot \mathbf{p}$: model matrix $M$ (object to world), view matrix $V$ (world to camera), projection $P$ (camera to clip space), usually pre-multiplied into one matrix on the host. One $4 \times 4$ matrix times a 4-vector is 16 multiplies and 12 adds, 28 FLOPs (or 16 FMAs), per vertex.

**Perspective.** A perspective projection puts the depth into $w$; the hardware then divides $x$, $y$ and $z$ by $w$ (the **perspective divide**), so distant objects shrink. The classic OpenGL projection matrix (vertical field of view $\phi$, aspect ratio $a$, near and far planes $n$ and $f$, camera looking down $-z$) is

$$P = \begin{pmatrix}\frac{c}{a}&0&0&0\\0&c&0&0\\0&0&\frac{f+n}{n-f}&\frac{2fn}{n-f}\\0&0&-1&0\end{pmatrix},\quad c = \cot\frac{\phi}{2}$$

Its bottom row sets $w_{\text{clip}} = -z$. A point on the near plane ($z = -n$) ends up with depth $-1$ after the divide and a point on the far plane with $+1$. Conventions differ between APIs: Direct3D and Vulkan map depth to $[0, 1]$ instead of $[-1, 1]$, and Vulkan's normalized $y$ axis points down. Always check the API's convention ([Chapter 17](17-graphics-pipeline.md)).

Two more facts used in the graphics chapters:

- **Normals** must be transformed by the inverse transpose of the upper-left $3 \times 3$ of the model matrix, not by the matrix itself, or non-uniform scaling will tilt them.
- **Edge functions and barycentric coordinates.** For a triangle with screen-space vertices $v_0, v_1, v_2$, the edge function $E_{01}(p) = (p_x - v_{0x})(v_{1y} - v_{0y}) - (p_y - v_{0y})(v_{1x} - v_{0x})$ has one sign on one side of the edge $v_0 v_1$ and the opposite sign on the other. A pixel is inside the triangle when all three edge functions have the same sign (for a consistent winding order). The three values always add up to twice the triangle's signed area, and dividing each by that sum gives the pixel's **barycentric coordinates**, the weights used to interpolate vertex attributes ([Chapter 18](18-fixed-function-graphics-hardware.md)).

## B.7 Statistics for performance measurement

Timings vary from run to run: clocks change, caches start warm or cold, other work interferes. A single number is rarely trustworthy.

**Mean, median, spread.** For measurements $x_1, \dots, x_n$:

$$\bar{x} = \frac{1}{n}\sum_i x_i, \qquad s^2 = \frac{1}{n-1}\sum_i (x_i - \bar{x})^2, \qquad s = \sqrt{s^2}$$

$s$ is the sample standard deviation (dividing by $n-1$ corrects for estimating the mean from the same data). The **coefficient of variation** $s / \bar{x}$ expresses spread as a fraction of the mean. The **median** is the middle value after sorting.

**Worked example.** Five runs of a kernel take 1.02, 0.98, 1.05, 1.00 and 1.35 ms. The mean is 1.08 ms and $s = 0.153$ ms, but the median is 1.02 ms. One slow run (perhaps the GPU was still raising its clock) pulled the mean up by 6%. Replace it with 1.01 ms and the mean becomes 1.012 ms with $s = 0.026$ ms, a coefficient of variation of 2.6%. Look at the raw data, find out why outliers happen, and prefer the median when they cannot be removed.

**Confidence interval.** A rough 95% interval for the true mean is $\bar{x} \pm t \cdot s / \sqrt{n}$, where $t$ comes from Student's t-distribution (about 2.78 for $n = 5$, approaching 1.96 for large $n$). For the cleaned data: $1.012 \pm 2.78 \times 0.026 / \sqrt{5} \approx 1.012 \pm 0.032$ ms. If two designs' intervals overlap heavily, you have not shown a difference.

**Average speedups with the geometric mean.** Speedups are ratios, and the arithmetic mean of ratios misleads. Suppose kernel A gets 4× faster and kernel B 4× slower (speedup 0.25). The arithmetic mean, 2.125, claims a big win; the **geometric mean**, $\sqrt[n]{x_1 x_2 \cdots x_n} = \sqrt{4 \times 0.25} = 1.0$, correctly says "no change overall". The geometric mean is also consistent when you swap the baseline: the geometric mean of the inverted ratios is the inverse of the original one, which is not true of the arithmetic mean. For speedups of 1.8, 1.2 and 3.0, the geometric mean is 1.86 (the arithmetic mean would say 2.0).

**Average rates with the harmonic mean.** If two equal-sized jobs run at 100 GB/s and 300 GB/s, the overall rate is not 200 GB/s. The total time is $S/100 + S/300$ for $2S$ bytes, so the rate is $2 / (1/100 + 1/300) = 150$ GB/s: the **harmonic mean**. Rates over equal amounts of work average harmonically.

**Say speedups as ratios.** "2× faster" means half the time. "50% faster" is ambiguous (1.5× the rate, or a third less time?), so give the times or the ratio.

## B.8 Units and quick conversions

| Quantity | Conversion | Example |
|---|---|---|
| Cycle time | $1 / f$ | 100 MHz → 10 ns; 2 GHz → 0.5 ns |
| Cycles ↔ time | time = cycles / $f$ | Ember: 721,000 cycles at 100 MHz = 7.21 ms |
| Peak FLOP/s | units × lanes × FLOP per lane per cycle × $f$ | Ember: $4 \times 8 \times 2 \times 10^8 = 6.4$ GFLOP/s |
| Bandwidth | bytes per cycle × $f$ | Ember shared memory: $8 \text{ banks} \times 4\ \text{B} \times 100$ MHz = 3.2 GB/s per core |
| Power and energy | 1 W = 1 J/s; energy = power × time | 2 W for 5 ms = 10 mJ |
| Efficiency | GFLOP/s per W = FLOP per nJ | 50 GFLOP/s per W = 20 pJ per FLOP |
| Little's law | in flight = throughput × latency | 1 TB/s × 500 ns = 500 KB in flight |
| Energy prefixes | 1 nJ = 1,000 pJ; 1 µJ = 1,000 nJ | |

## Quick Self-Check

1. How many index and tag bits does a 16 KiB direct-mapped cache with 128-byte lines need for 32-bit addresses?
   <details><summary>Answer</summary>

   Offset: $\log_2 128 = 7$ bits. Lines: $16384 / 128 = 128$, so 7 index bits. Tag: $32 - 7 - 7 = 18$ bits.

   </details>

2. What FP32 bit pattern encodes 0.15625?
   <details><summary>Answer</summary>

   $0.15625 = 0.00101_2 = 1.01_2 \times 2^{-3}$. Sign 0, exponent $-3 + 127 = 124 =$ `01111100`, fraction `0100...0`. Pattern: `0 01111100 01000000000000000000000` = `0x3E200000`.

   </details>

3. How many FLOPs does multiplying a $512 \times 256$ matrix by a $256 \times 1024$ matrix take?
   <details><summary>Answer</summary>

   $M = 512$, $K = 256$, $N = 1024$: $2 \times 512 \times 1024 \times 256 = 268{,}435{,}456$ FLOPs, about 0.27 GFLOP.

   </details>

4. Three optimizations give speedups of 2.0, 1.5 and 0.8 on three kernels. What single summary speedup should you report?
   <details><summary>Answer</summary>

   The geometric mean: $\sqrt[3]{2.0 \times 1.5 \times 0.8} = \sqrt[3]{2.4} \approx 1.34$. (The arithmetic mean, 1.43, overstates it.)

   </details>

---

[← Previous: Glossary and Vendor Terminology Map](appendix-a-glossary.md) · [Index](README.md) · [Next: Reading List →](appendix-c-reading-list.md)
