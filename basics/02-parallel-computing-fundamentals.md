# Chapter 2: Parallel Computing Fundamentals

> **Part I: Foundations** · [← Previous: Why GPUs Exist](01-why-gpus-exist.md) · [Index](README.md) · [Next: Hardware Foundations Refresher →](03-hardware-foundations.md)

[Chapter 1](01-why-gpus-exist.md) argued that GPUs win when there is a lot of parallel work. This chapter makes "parallel work" precise. It shows what lets two operations run at the same time, names the kinds of parallelism and the ways machines exploit them, and gives the two laws that limit how much faster a parallel machine can be. It ends with arithmetic intensity, a single number that tells you whether a computation will be limited by arithmetic or by memory bandwidth. A GPU designer uses these tools before writing any hardware: they decide how many lanes are worth building, how much memory bandwidth those lanes need, and how many threads must be kept in flight.

**What you'll learn**
- How dependencies decide what can run in parallel, measured by work and span
- Data, task and pipeline parallelism, and which one GPUs are built around
- Flynn's taxonomy (SISD, SIMD, MISD, MIMD) and where SIMT fits
- Amdahl's and Gustafson's laws, worked through with numbers
- Arithmetic intensity and machine balance: how to tell compute-bound work from bandwidth-bound work
- What these numbers mean for Ember

---

## 2.1 Dependencies decide what can run in parallel

Two operations can run at the same time only if neither needs the other's result. Compare two loops:

```c
/* Loop 1: every iteration is independent */
for (int i = 0; i < n; i++)
    c[i] = a[i] + b[i];

/* Loop 2: every iteration needs the previous one */
float sum = 0.0f;
for (int i = 0; i < n; i++)
    sum = sum + a[i];
```

In loop 1, iteration 500 does not care whether iteration 499 has happened. All n additions could run at once if there were n adders. In loop 2, each addition needs the `sum` produced by the previous one, a **loop-carried dependency**, so as written the additions must happen one after another no matter how many adders exist.

### Work and span

Draw a computation as a graph: one node per operation, an arrow from each operation to every operation that uses its result. Two numbers describe the graph:

- **Work** W: the total number of operations. This is the time on one processor.
- **Span** D (also called depth or critical-path length): the number of operations on the longest chain of arrows. This is the time on infinitely many processors, because the operations on that chain must happen in order.

The ratio W / D is the **parallelism** of the computation: the most processors it can usefully keep busy on average.

Loop 2 adding 8 numbers has W = 7 and D = 7, so its parallelism is 1. But addition is associative, so the same sum can be computed as a tree, as in Figure 2.1. The tree still does 7 additions (W = 7), but the longest chain is only 3 (D = 3).

```mermaid
flowchart BT
    x0["x0"] --> a["+"]
    x1["x1"] --> a
    x2["x2"] --> b["+"]
    x3["x3"] --> b
    x4["x4"] --> c["+"]
    x5["x5"] --> c
    x6["x6"] --> d["+"]
    x7["x7"] --> d
    a --> e["+"]
    b --> e
    c --> f["+"]
    d --> f
    e --> g["+ (total)"]
    f --> g
```

*Figure 2.1: A tree reduction of 8 values. Work is 7 additions; span is 3 levels, so up to 4 adders can be busy at once.*

For n values, a tree has W = n − 1 and D = log₂ n. With n = 1,048,576 (2²⁰), W ≈ 1 million and D = 20, so the parallelism is about 52,000. This is a GPU-sized amount of parallelism, and it came from rewriting the algorithm, not from changing the hardware. Many sequential-looking computations, including running sums (prefix sums), sorting and recurrences, have parallel versions like this.

How long does a computation take on P processors? It can never beat W / P (the work has to be shared out) or D (the chain cannot be shortened). A scheduler that keeps processors busy whenever work is ready achieves

$$\max\left(\frac{W}{P},\ D\right) \le T_P \le \frac{W}{P} + D$$

The upper bound is known as Brent's bound. For the million-element sum on P = 1,024 lanes: W / P ≈ 1,024 steps and D = 20, so the time is between 1,024 and 1,044 steps. When W / P is much larger than D, as here, the machine is used almost perfectly.

## 2.2 Three kinds of parallelism

Independent operations show up in three typical patterns, shown in Figure 2.2.

![Figure 2.2: Data, task and pipeline parallelism](images/ch02-parallelism-kinds.svg)

*Figure 2.2: Three kinds of parallelism. Data parallelism applies one operation to many elements; task parallelism runs different operations at once; pipeline parallelism overlaps the stages of a sequence.*

**Data parallelism** applies the same operation to many data elements: every pixel of an image, every element of a vector, every output of a matrix multiply, every neuron in a layer. Its great property is that the amount of parallel work grows with the data. A 4K image has four times the pixels of a 1080p image, and so four times the parallel work. This is the pattern GPUs are built for.

**Task parallelism** runs different operations at the same time: decoding audio on one core while decoding video on another. The parallelism is limited by how many independent tasks the program has, which is usually a handful and does not grow with the data. Multicore CPUs exploit task parallelism well. GPUs use it at a coarser level, for example by running several independent kernels at the same time from different command queues (called streams in CUDA and HIP), or by overlapping a compute job with graphics work ([Chapter 22](22-host-interface-and-software-stack.md)).

**Pipeline parallelism** splits a job into stages and lets each stage work on a different item at the same time, like an assembly line. If three stages take 2 ns, 3 ns and 1 ns, a new item can enter only every 3 ns, so throughput is one item per 3 ns, set by the slowest stage. Each item's latency is at least 2 + 3 + 1 = 6 ns (9 ns in a clocked pipeline where every stage gets the slowest stage's 3 ns). The graphics pipeline (vertex, rasterize, pixel) is a pipeline of this kind ([Chapter 17](17-graphics-pipeline.md)), and so is the instruction pipeline inside every processor core ([Chapter 3](03-hardware-foundations.md)).

Real systems combine all three. A GPU running a game uses data parallelism across pixels, pipeline parallelism between graphics stages and inside each core, and task parallelism between graphics and compute queues.

### How much parallelism is enough?

Little's law from [Chapter 1](01-why-gpus-exist.md) answers this: the independent operations in flight must equal the machine's rate times the latency of each operation.

- **To cover arithmetic latency.** Suppose a compute unit can start 4 warp-instructions per cycle, each on 32 lanes, and a fused multiply-add takes 4 cycles to produce its result (illustrative numbers). To keep it busy it needs 4 × 32 × 4 = 512 independent multiply-adds in flight: 16 warps that each have one independent instruction ready.
- **To cover memory latency.** Suppose each warp computes for 20 cycles and then waits 400 cycles for a load. A warp is ready only 20 out of every 420 cycles, so each issue slot needs about 1 + 400 / 20 = 21 warps taking turns to stay busy. With 4 issue slots per compute unit and 100 compute units, that is 4 × 100 × 21 × 32 ≈ 269,000 threads.

These are the reasons GPU programs launch hundreds of thousands of threads, and why the number of warps a compute unit can hold (its **occupancy** limit) is a central design parameter. [Chapter 6](06-latency-hiding-and-scheduling.md) develops this in detail.

## 2.3 Flynn's taxonomy and where SIMT fits

In 1966 Michael Flynn classified computers by two questions: how many instruction streams are there, and how many data streams? The four combinations are shown in Figure 2.3.

![Figure 2.3: Flynn's taxonomy](images/ch02-flynn-taxonomy.svg)

*Figure 2.3: Flynn's taxonomy. A GPU chip as a whole is MIMD (many cores, each with its own instruction streams), and each core is SIMD inside.*

| Class | Meaning | Examples |
|---|---|---|
| SISD | Single instruction stream, single data stream | A simple single-core processor without vector units |
| SIMD | Single instruction stream, multiple data streams | Array processors such as ILLIAC IV; vector machines such as the Cray-1; CPU vector extensions (SSE, AVX, AVX-512 on x86; NEON and SVE on Arm); the lanes of a GPU core |
| MISD | Multiple instruction streams, single data stream | Rare; redundant fault-tolerant systems are sometimes cited |
| MIMD | Multiple instruction streams, multiple data streams | Multicore CPUs, clusters of computers, a whole GPU chip |

SIMD is attractive for hardware because one instruction fetch, one decode and one set of control signals drive many arithmetic units. The control cost is paid once per instruction instead of once per data element. Its weakness is that all lanes do the same thing. If different elements need different operations, SIMD needs some way to switch lanes off.

### Explicit SIMD: the CPU approach

A CPU's SIMD unit is used through wide registers. With x86 AVX, one 256-bit register holds 8 single-precision floats and one instruction adds two such registers. The programmer (or the compiler's auto-vectorizer) writes code in terms of these 8-wide vectors:

```c
#include <immintrin.h>

void vadd_avx(const float *a, const float *b, float *c, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {                 /* 8 floats per instruction */
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        _mm256_storeu_ps(c + i, _mm256_add_ps(va, vb));
    }
    for (; i < n; i++)                           /* leftover elements */
        c[i] = a[i] + b[i];
}
```

The vector width is baked into the code. Moving to 16-wide AVX-512 means rewriting it, the leftover elements need their own loop, and an `if` inside the loop body has to be turned into explicit mask operations by hand.

### SIMT: the GPU approach

A GPU kernel is written for one thread. The programmer says what a single element's work is, and launches as many threads as there are elements:

```c
/* OpenCL C */
__kernel void vadd(__global const float *a, __global const float *b,
                   __global float *c, int n) {
    int i = get_global_id(0);
    if (i < n)
        c[i] = a[i] + b[i];
}
```

```cuda
// CUDA (HIP is the same apart from the launch API)
__global__ void vadd(const float *a, const float *b, float *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        c[i] = a[i] + b[i];
}
```

This style, where every processor runs the same program on its own piece of the data, is called **SPMD** (single program, multiple data). The hardware then groups consecutive threads into warps (warp in NVIDIA terms, wavefront at AMD, subgroup in Vulkan and OpenCL, SIMD-group in Metal) and runs each warp on the SIMD lanes, one instruction for all of its threads at a time. When threads of a warp disagree at a branch, such as the `i < n` test above for the last warp, the hardware keeps an **active mask** that switches off the lanes that should not execute. NVIDIA named this combination SIMT: single instruction, multiple threads. Figure 2.4 puts the two views side by side.

![Figure 2.4: Explicit SIMD versus SIMT](images/ch02-simd-vs-simt.svg)

*Figure 2.4: The same eight lanes seen two ways. With explicit SIMD, one thread manipulates 8-wide registers. With SIMT, eight scalar threads form a warp, one fetch and decode drives all lanes, and an active mask turns off lanes whose threads should not run.*

SIMT has three practical advantages. The warp size is not written into the program, so the same kernel runs on hardware with 8-wide warps (Ember), 32-wide warps (NVIDIA, Apple), 32- or 64-wide wavefronts (AMD) or 8- to 32-wide sub-groups (Intel). Branches are written as ordinary `if` statements. And each thread has its own registers, so compilers can treat it like scalar code.

The cost is that the hardware has to manage the masks, and that divergent branches waste lanes: when half the threads of a warp take the `if` path and half the `else` path, the warp executes both paths one after the other, with half the lanes switched off each time. [Chapter 5](05-simt-execution.md) covers masks, divergence and reconvergence in detail.

Put together, a GPU is MIMD at the top (many compute units, each running different warps at different program counters), SIMD inside each compute unit, and programmed as SPMD through the SIMT model.

## 2.4 Amdahl's law: the serial part limits speedup

Suppose a program takes time T₁ on one processor, and a fraction p of that time is in work that can be spread perfectly over N processors. The remaining fraction 1 − p is serial and does not speed up. On N processors the time is

$$T_N = T_1\left((1 - p) + \frac{p}{N}\right)$$

and the speedup is

$$S(N) = \frac{T_1}{T_N} = \frac{1}{(1 - p) + p/N}$$

This is **Amdahl's law**, from Gene Amdahl's 1967 paper. As N grows, p/N goes to zero and the speedup approaches 1 / (1 − p). The serial part sets a hard ceiling.

### Worked example

A program runs for 100 s. 90 s is a parallel loop (p = 0.9) and 10 s is serial setup and output.

| Processors N | Serial time | Parallel time | Total | Speedup |
|---|---|---|---|---|
| 1 | 10 s | 90 s | 100 s | 1.0× |
| 10 | 10 s | 9 s | 19 s | 5.26× |
| 100 | 10 s | 0.9 s | 10.9 s | 9.17× |
| 1,000 | 10 s | 0.09 s | 10.09 s | 9.91× |
| ∞ | 10 s | 0 s | 10 s | 10× |

Going from 100 to 1,000 processors, ten times the hardware, improves the speedup by only 8%. The table below shows the same effect for other parallel fractions.

| p | N = 8 | N = 64 | N = 1,024 | Limit 1 / (1 − p) |
|---|---|---|---|---|
| 0.5 | 1.78× | 1.97× | 2.00× | 2× |
| 0.9 | 4.71× | 8.77× | 9.91× | 10× |
| 0.99 | 7.48× | 39.3× | 91.2× | 100× |
| 0.999 | 7.94× | 60.2× | 506× | 1,000× |

A GPU with thousands of lanes is deep in the right-hand columns. Even a program that is 99% parallel cannot get more than 100× from it.

### What counts as "serial" on a GPU

In a GPU application the serial part includes more than the obvious sequential code:

- CPU work between kernel launches, and the launch overhead itself (microseconds per launch);
- copying data between CPU memory and GPU memory;
- phases with little parallelism, such as the last few levels of a tree reduction, where fewer elements remain than there are lanes.

Example: an application spends 95% of its time in a loop that you port to a GPU, which runs that loop 100 times faster. The overall speedup is 1 / (0.05 + 0.95 / 100) = 1 / 0.0595 ≈ 16.8×, not 100×. The remaining 5% now takes most of the time. This is why GPU programmers try to keep entire pipelines of work on the GPU instead of porting one hot loop.

## 2.5 Gustafson's law: bigger machines solve bigger problems

Amdahl's law assumes the problem stays the same size as processors are added. In 1988 John Gustafson pointed out that this is often not how parallel machines are used. Given a bigger machine, people solve a bigger problem in about the same time: a finer simulation grid, a larger neural network, a higher screen resolution. The serial part (setup, input parsing, a per-frame overhead) usually does not grow with the problem.

Measure the run on the N-processor machine. Let the serial part take a fraction 1 − p of that run and the parallel part p. Doing the same, larger job on one processor would take (1 − p) + N·p, because the parallel part would be N times longer. The **scaled speedup** is

$$S(N) = (1 - p) + p \cdot N$$

This is **Gustafson's law**. It grows linearly in N, with slope p.

### Worked example

A simulation on a 1,000-processor machine takes 100 s: 1 s of serial setup and 99 s of parallel computation (p = 0.99). On one processor, the same problem would take 1 + 99 × 1,000 = 99,001 s. The scaled speedup is 99,001 / 100 = 990×, matching the formula 0.01 + 0.99 × 1,000 = 990.01. Under Amdahl's law, the same p = 0.99 would cap a fixed-size problem at 100×.

Graphics is the textbook Gustafson workload. Going from 1920 × 1080 to 3840 × 2160 quadruples the pixel work, while the per-frame setup on the CPU stays about the same. A GPU four times larger keeps the frame time about the same.

### Strong and weak scaling

The two laws are not in conflict; they answer different questions.

- **Strong scaling** (Amdahl): keep the total problem fixed and add processors. How much faster does it get?
- **Weak scaling** (Gustafson): keep the problem per processor fixed and add processors. Does the time stay the same as the problem grows?

![Figure 2.5: Amdahl's law versus Gustafson's law](images/ch02-amdahl-gustafson.svg)

*Figure 2.5: Speedup on up to 64 processors for parallel fractions 0.5, 0.9 and 0.99. With a fixed problem (left), speedup flattens toward 1 / (1 − p). When the problem grows with the machine (right), speedup stays close to the ideal line.*

GPUs depend on weak scaling. A big GPU has tens of thousands of lanes and needs hundreds of thousands of threads; it pays off on problems that are large enough to supply them. On a small, fixed problem it behaves like Amdahl predicts, and the extra hardware sits idle.

## 2.6 Arithmetic intensity: compute-bound or bandwidth-bound?

Parallelism tells you whether lanes *could* be busy. It does not tell you whether memory can feed them. A program is limited by whichever is slower: doing its arithmetic, or moving its data.

### Definitions

- A **FLOP** is one floating-point operation. A fused multiply-add (a × b + c with one rounding, FMA) counts as two FLOPs. **FLOP/s** is the rate.
- The **arithmetic intensity** (AI) of a kernel is the number of FLOPs it performs per byte it moves to or from DRAM:

$$\text{AI} = \frac{\text{FLOPs}}{\text{bytes of DRAM traffic}}\quad[\text{FLOP/byte}]$$

- The **machine balance** of a processor is its peak arithmetic rate divided by its peak memory bandwidth:

$$B = \frac{\text{peak FLOP/s}}{\text{peak bytes/s}}\quad[\text{FLOP/byte}]$$

If a kernel's AI is below the machine balance, memory cannot deliver data fast enough to keep the arithmetic units busy: the kernel is **bandwidth-bound** (or memory-bound), and its time is about bytes / bandwidth. If AI is above B, the kernel is **compute-bound** and its time is about FLOPs / peak. Equivalently, the best performance a kernel can reach is

$$\text{attainable FLOP/s} = \min(\text{peak FLOP/s},\ \text{AI} \times \text{bandwidth})$$

Plotted against AI, this is the **roofline model**, which [Chapter 25](25-performance-analysis.md) develops into a full performance-analysis tool.

For round numbers, this section uses an illustrative large GPU with 20 TFLOP/s of FP32 arithmetic and 1 TB/s of memory bandwidth: B = 20 FLOP/byte. Real GPUs are in the same range; the NVIDIA A100 (40 GB version), for example, peaks at 19.5 TFLOP/s of FP32 and 1,555 GB/s, a balance of about 12.5.

### Example 1: vector add

`c[i] = a[i] + b[i]` on FP32 values does 1 FLOP per element and moves 12 bytes (read 4 + 4, write 4).

- AI = 1 / 12 ≈ 0.083 FLOP/byte, far below 20.
- Attainable: 0.083 × 1 TB/s ≈ 83 GFLOP/s, or 0.4% of the GPU's peak.
- For 10 million elements: 120 MB / 1 TB/s = 0.12 ms. The arithmetic alone would take 10⁷ / (2 × 10¹³) = 0.5 µs.

Vector add is hopelessly bandwidth-bound on every GPU ever built. Making the ALUs faster would not change its run time at all; only more memory bandwidth, or fewer bytes, would.

### Example 2: matrix multiply

Multiply two N × N FP32 matrices: C = A × B. Each of the N² outputs is a dot product of length N, which is N multiply-adds or 2N FLOPs. So:

- FLOPs = 2N³.
- **Ideal reuse**, where every element of A and B is read from DRAM once and C is written once: bytes = 4N² + 4N² + 4N² = 12N².
- AI = 2N³ / 12N² = N / 6. For N = 1,024: AI ≈ 171 FLOP/byte. That is well above the machine balance, so matrix multiply can be compute-bound.
- Time on the illustrative GPU: compute 2 × 1024³ / (2 × 10¹³) ≈ 107 µs; memory 12 × 1024² B / 10¹² B/s ≈ 12.6 µs. Compute dominates.

The catch is the word "ideal". A **naive** kernel in which each thread computes one output by reading its row of A and column of B straight from DRAM moves 2N values (8N bytes) for 2N FLOPs: an AI of 0.25 FLOP/byte, the same as a dot product, and about 680 times lower than the ideal. On the illustrative GPU that kernel would take about 8.6 ms instead of 0.1 ms, if no cache helped it.

The gap is closed by **tiling**. Threads cooperate to load a T × T tile of A and a T × T tile of B into fast on-chip memory (the shared memory of [Chapter 12](12-shared-memory-and-caches.md)), and every loaded value is then used T times from there. Each T × T block of C needs a T × N strip of A and an N × T strip of B, 8TN bytes, for 2T²N FLOPs, so

$$\text{AI}_{\text{tiled}} = \frac{2T^2N}{8TN} = \frac{T}{4}$$

T = 1 gives back the naive 0.25. T = 16 gives 4, T = 32 gives 8, T = 64 gives 16. The tile size is limited by how much on-chip memory and how many registers a workgroup can use, which is one of the strongest arguments for giving a compute unit plenty of fast local storage.

### A table of common kernels

| Kernel (FP32) | FLOPs | DRAM bytes | AI (FLOP/byte) |
|---|---|---|---|
| Vector add `c = a + b` | 1 per element | 12 per element | 0.083 |
| SAXPY `y = a·x + y` | 2 per element | 12 per element | 0.17 |
| Dot product `Σ x·y` | 2 per element | 8 per element | 0.25 |
| Matrix multiply (N × N), naive | 2N³ | 8N³ | 0.25 |
| Matrix multiply, T × T tiles | 2N³ | 8N³ / T | T / 4 |
| Matrix multiply, ideal reuse | 2N³ | 12N² | N / 6 |

![Figure 2.6: Arithmetic intensity of common kernels](images/ch02-arithmetic-intensity.svg)

*Figure 2.6: Kernels on a log scale of arithmetic intensity, with the balance points of Ember (about 4.9) and the illustrative large GPU (20). The same kernel can be compute-bound on one machine and bandwidth-bound on another: 16 × 16 tiled matrix multiply is bandwidth-bound on both, 32 × 32 tiles are compute-bound on Ember but not on the large GPU.*

### Estimating run time in a few lines

The whole model fits in one function. It gives a lower bound: real kernels also lose time to latency, launch overhead and imperfect access patterns.

```python
def kernel_time(flops, bytes_moved, peak_flops, bandwidth):
    """Lower bound on run time: whichever of arithmetic and memory traffic is slower."""
    t_compute = flops / peak_flops
    t_memory = bytes_moved / bandwidth
    limit = "compute-bound" if t_compute > t_memory else "bandwidth-bound"
    return f"{max(t_compute, t_memory) * 1e3:8.3f} ms  {limit}"

BIG_GPU = dict(peak_flops=20e12, bandwidth=1e12)    # illustrative large GPU
EMBER   = dict(peak_flops=6.4e9, bandwidth=1.3e9)   # Ember v1 peak numbers

n = 10_000_000                                      # vector add, FP32
print("vadd, big GPU      ", kernel_time(n, 12 * n, **BIG_GPU))

N = 1024                                            # N x N FP32 matrix multiply
print("matmul ideal, GPU  ", kernel_time(2 * N**3, 12 * N**2, **BIG_GPU))
print("matmul naive, GPU  ", kernel_time(2 * N**3, 8 * N**3, **BIG_GPU))
print("matmul T=32, Ember ", kernel_time(2 * N**3, 8 * N**3 / 32, **EMBER))
```

Output:

```text
vadd, big GPU          0.120 ms  bandwidth-bound
matmul ideal, GPU      0.107 ms  compute-bound
matmul naive, GPU      8.590 ms  bandwidth-bound
matmul T=32, Ember   335.544 ms  compute-bound
```

### Counting rules

Two details trip people up. First, "bytes" means traffic to and from DRAM, not the number of load instructions. Caches and shared memory change the real traffic, which is exactly how tiling works, so the same source code can have different intensities on different hardware. Second, intensity is usually quoted for FP32 FLOPs, but the idea applies to any operation: integer operations per byte, or matrix-unit operations per byte. Lower-precision data raises intensity, because each value takes fewer bytes; that is one reason AI workloads moved to 16-bit and 8-bit formats.

## 2.7 Design Notes for Ember

Ember is built to exploit data parallelism through SIMT. Each warp runs 8 threads in lockstep on 8 lanes, so each core is SIMD inside; the 8 warps of a core and the 4 cores run independently, so the chip is MIMD at the top. Kernels are SPMD programs. Ember's vector-add kernel, built in Part VII, starts exactly like the OpenCL and CUDA kernels above, by computing its element index from special registers:

```asm
        S2R   r1, %wgid
        S2R   r2, %ntid
        S2R   r3, %tid
        MAD   r4, r1, r2, r3        ; i = wgid * ntid + tid
```

Ember's machine balance is its peak 6.4 GFLOP/s divided by the board's roughly 1.3 GB/s of DRAM bandwidth: about **4.9 FLOP/byte**. Two consequences follow.

- **Streaming kernels are bandwidth-bound.** Vector add (AI = 1/12) can reach at most 1.3 GB/s ÷ 12 B ≈ 108 million elements per second, about 1.7% of Ember's peak arithmetic. More lanes would not help; only memory bandwidth would ([Chapter 29](29-memory-subsystem-rtl.md)).
- **Matrix multiply needs real tiles.** With 16 × 16 tiles, AI = 4 is still just below 4.9. With 32 × 32 tiles, AI = 8 is above it. Two 32 × 32 FP32 tiles take 2 × 32 × 32 × 4 B = 8 KiB, which fits in Ember's 16 KiB of shared memory per core. At best, a 1,024 × 1,024 multiply takes 2 × 1024³ / 6.4 GFLOP/s ≈ 0.34 s on Ember.

Amdahl's law also applies to the host. If the host is a PC talking to the board through a UART-to-AXI bridge at 115,200 baud, the link moves about 11.5 KB/s. Uploading the two 4 MB input arrays of a one-million-element vector add then takes about 700 s, while the kernel itself takes about 9 ms. Faster baud rates or a soft CPU on the FPGA shrink the gap, but the lesson is the one from Section 2.4: keep data resident in Ember's DRAM and launch many kernels on it, rather than shipping data back and forth.

Finally, Ember's 8 warps per core are its budget of parallelism for covering latency: the 4-stage FPU, the variable-latency load/store unit and DRAM. [Chapter 6](06-latency-hiding-and-scheduling.md) works out how far 8 warps go.

## Key Takeaways

- Operations can run in parallel only if they are independent. Work W and span D measure a computation; W / D is its parallelism, and rewriting an algorithm (for example, a sum as a tree) can raise it enormously.
- Data parallelism grows with the data and is what GPUs are built for; task and pipeline parallelism are used around it.
- Flynn's taxonomy: a GPU is MIMD across compute units and SIMD within each. SIMT runs SPMD programs, written per thread, on SIMD lanes, using active masks for branches.
- Amdahl's law: with a fixed problem, the serial fraction caps speedup at 1 / (1 − p). On a GPU, transfers, launches and low-parallelism phases count as serial.
- Gustafson's law: when the problem grows with the machine, speedup grows almost linearly. GPUs depend on large problems (weak scaling).
- Arithmetic intensity (FLOPs per DRAM byte) compared with machine balance (peak FLOP/s per byte/s) tells you whether a kernel is compute-bound or bandwidth-bound. Vector add has AI = 1/12; matrix multiply has AI = T/4 with T × T tiles, up to N/6.
- Ember's balance is about 4.9 FLOP/byte, so streaming kernels are bandwidth-bound and tiled matrix multiply needs tiles of at least about 20 × 20.

## Check Your Understanding

1. You need the sum of 1,048,576 numbers on a machine with 1,024 lanes. What are the work and span of a tree reduction, and what range of times does Brent's bound give?
   <details><summary>Answer</summary>

   Work W = 1,048,575 additions; span D = log₂ 1,048,576 = 20 levels. The time is at least max(W/P, D) = max(1,024, 20) ≈ 1,024 steps and at most W/P + D ≈ 1,044 steps. The span adds only about 2% to the ideal time.

   </details>

2. A kernel is 98% parallel. What speedup does Amdahl's law predict on 256 processors, and what is the limit as the number of processors grows?
   <details><summary>Answer</summary>

   S = 1 / (0.02 + 0.98 / 256) = 1 / (0.02 + 0.00383) ≈ 42.0×. The limit is 1 / 0.02 = 50×. With 256 processors you already have 84% of the maximum possible speedup.

   </details>

3. Now treat the same program with Gustafson's view: on a 256-processor run, 2% of the time is serial. What is the scaled speedup? Why is it so different from question 2?
   <details><summary>Answer</summary>

   S = 0.02 + 0.98 × 256 ≈ 250.9×. The two answers differ because they describe different experiments. Amdahl keeps the problem fixed, so the serial part becomes a larger share as the parallel part shrinks. Gustafson grows the problem with the machine, so the serial part stays a small share of each run.

   </details>

4. What is the arithmetic intensity of SAXPY (`y[i] = a * x[i] + y[i]`, FP32), and what fraction of Ember's peak can it reach?
   <details><summary>Answer</summary>

   Each element does one multiply and one add (2 FLOPs) and moves 12 bytes (read x, read y, write y). AI = 2/12 ≈ 0.167 FLOP/byte. Attainable performance is 0.167 × 1.3 GB/s ≈ 0.22 GFLOP/s, about 3.4% of Ember's 6.4 GFLOP/s peak. SAXPY is bandwidth-bound.

   </details>

5. Why does tiling raise the arithmetic intensity of matrix multiply, and what limits how large the tiles can be?
   <details><summary>Answer</summary>

   Each value loaded into on-chip memory is reused by T multiply-adds instead of one, so FLOPs per DRAM byte rise in proportion to T (AI = T/4 for FP32). The tile size is limited by on-chip storage: two T × T tiles of FP32 need 8T² bytes of shared memory, and the per-thread partial results need registers. On Ember, 16 KiB of shared memory allows T = 32 (8 KiB) with room to spare, but not T = 64 (32 KiB).

   </details>

6. A GPU vendor doubles a chip's arithmetic units but keeps the same memory system. Which kernels get faster: vector add, 16 × 16 tiled matrix multiply, or ideal-reuse matrix multiply with N = 1,024? Use the illustrative 20 TFLOP/s, 1 TB/s GPU.
   <details><summary>Answer</summary>

   The balance rises from 20 to 40 FLOP/byte. Vector add (0.083) and 16 × 16 tiled matmul (4) were already bandwidth-bound and gain nothing. Ideal-reuse matmul (171) was compute-bound and still is, so it gets about 2× faster. Doubling compute without bandwidth helps only kernels whose intensity is above the new balance point.

   </details>

## Further Reading

- Gene M. Amdahl, "Validity of the Single Processor Approach to Achieving Large Scale Computing Capabilities," AFIPS Spring Joint Computer Conference, 1967.
- John L. Gustafson, "Reevaluating Amdahl's Law," *Communications of the ACM* 31(5), 1988.
- Michael J. Flynn, "Some Computer Organizations and Their Effectiveness," *IEEE Transactions on Computers* C-21(9), 1972.
- Guy E. Blelloch, "Programming Parallel Algorithms," *Communications of the ACM* 39(3), 1996. Work and depth as the way to reason about parallel algorithms.
- Samuel Williams, Andrew Waterman and David Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures," *Communications of the ACM* 52(4), 2009.
- Michael McCool, Arch D. Robison and James Reinders, *Structured Parallel Programming*, Morgan Kaufmann, 2012.

---

[← Previous: Why GPUs Exist](01-why-gpus-exist.md) · [Index](README.md) · [Next: Hardware Foundations Refresher →](03-hardware-foundations.md)
