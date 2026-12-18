# Chapter 1: Why GPUs Exist

> **Part I: Foundations** · [← Previous: Index](README.md) · [Index](README.md) · [Next: Parallel Computing Fundamentals →](02-parallel-computing-fundamentals.md)

A 4K display has 3840 × 2160 = 8,294,400 pixels. Redrawing it 60 times a second means producing about 500 million pixel colors every second, and each color can take hundreds of arithmetic operations. A conventional processor core is built to run one stream of instructions as quickly as possible, and that is the wrong tool for this job. The graphics processing unit (GPU) exists because a different kind of processor, one that gives up speed on any single task in exchange for finishing huge numbers of tasks at once, does this work far better. The same trade later turned out to fit scientific computing and machine learning. This chapter explains that trade, where it came from and when it pays off. Every later chapter, including the design of our own GPU in Part VII, builds on it.

**What you'll learn**
- The difference between latency and throughput, and why a chip built for one is poor at the other
- How a CPU spends its transistors, and how a GPU spends them instead
- The three ideas inside every GPU: many simple lanes, shared instruction control, and many threads to hide waiting
- How GPUs evolved from fixed-function graphics to programmable, general-purpose and AI processors
- Which workloads suit a GPU and which do not
- How these ideas set the first design goal for Ember, the GPU we build in Part VII

---

## 1.1 Two ways to be fast

When people call a computer "fast" they can mean two different things.

- **Latency** is the time from the start of one task to its end. A web server that answers your request in 2 ms has low latency.
- **Throughput** is how many tasks are completed per unit of time. A server that answers 100,000 requests per second has high throughput.

The two are related but not the same, and they can pull a design in opposite directions. Figure 1.1 shows the simplest version of the trade. One fast worker finishes each task in 1 time unit. Eight slower workers take 4 units per task, four times the latency. Yet by time 16, the slow team has finished 32 tasks and the fast worker only 16.

![Figure 1.1: One fast worker versus eight slow workers](images/ch01-latency-vs-throughput.svg)

*Figure 1.1: One fast worker (low latency) versus eight slow workers (high throughput). The slow team takes longer per task but finishes twice as many tasks in the same time.*

Which team is better depends on the job. If you need one answer as soon as possible, you want the fast worker. If you have a mountain of independent tasks and care only about when the whole mountain is done, you want the team, and you want it as large as you can afford.

### A worked example with numbers

Take a frame of 1,000,000 pixels where each pixel needs 100 arithmetic operations. Compare two imaginary chips of similar size (the numbers are illustrative, chosen to be easy to follow):

| | Latency-optimized core | Throughput-optimized chip |
|---|---|---|
| Clock | 4 GHz | 1 GHz |
| Operations per cycle | 4 (one thread, several units) | 4,096 (one per simple lane) |
| Time for one pixel | 100 / 4 = 25 cycles = 6.25 ns | 100 cycles = 100 ns |
| Pixels per second | 1 / 6.25 ns = 160 million | 4,096 / 100 ns = 41 billion |
| Time for the frame | 1,000,000 × 6.25 ns = 6.25 ms | 1,000,000 / 41 billion ≈ 24 µs |

The throughput chip is 16 times *slower* at any single pixel and 256 times *faster* at the frame. Graphics is the second kind of problem: nobody looks at one pixel, they look at the whole frame.

### Little's law: why throughput needs many tasks in flight

There is a simple rule behind every throughput machine. In any system where work flows through at a steady rate,

$$\text{items in flight} = \text{throughput} \times \text{latency}$$

This is **Little's law**, from queueing theory. It says that if each task takes a long time (high latency) and you still want many tasks to complete per second (high throughput), then many tasks must be in progress at once.

Apply it to memory. Suppose a GPU wants to read from its memory at 1 TB/s and each read takes 400 ns to come back (an illustrative but realistic order of magnitude for GPU memory). Then

$$10^{12}\ \text{B/s} \times 400 \times 10^{-9}\ \text{s} = 400{,}000\ \text{bytes in flight}$$

If each read fetches one 4-byte value, that is 100,000 reads outstanding at every moment. A CPU core can typically track a few tens of outstanding cache misses. A GPU has to track tens of thousands, and that is possible only if there are tens of thousands of independent threads that each want something from memory. Little's law is the reason GPUs run so many threads, and we will meet it again in [Chapter 6](06-latency-hiding-and-scheduling.md) and [Chapter 13](13-load-store-path.md).

## 1.2 How a CPU spends its transistors

A central processing unit (CPU) is designed for the general case: a program that the processor knows nothing about, written as one sequence of instructions. Such code is full of features that make it hard to speed up:

- **Dependencies.** Most instructions use the result of a recent earlier instruction.
- **Branches.** Roughly every fifth to tenth instruction in typical integer code is a branch, and the processor does not know which way it goes until it computes the condition.
- **Pointer chasing.** Linked lists, trees and objects scattered across memory mean the next address is not known until the current load returns.

The biggest problem is memory. Main memory (DRAM) takes on the order of 100 ns to answer a request. At 4 GHz that is about 400 clock cycles, time in which the core could have executed well over a thousand instructions. If the core simply waited on every memory access, it would be idle almost all the time.

CPU designers attack this with machinery whose job is to make one thread's latency small:

| Technique | What it does |
|---|---|
| Large caches (L1, L2, L3) | Keep recently used data close, so most loads take a few cycles instead of hundreds |
| Branch prediction | Guess the direction of each branch so fetching can continue before the condition is known |
| Speculative execution | Run instructions on the predicted path and throw the results away if the guess was wrong |
| Out-of-order execution | Find later instructions that do not depend on a stalled one and run them first |
| Superscalar issue | Start several independent instructions in the same cycle |
| Prefetching | Detect access patterns and fetch data before it is asked for |

Each of these works, and together they let one thread run at several instructions per cycle on code that looks hopelessly sequential. But they cost a great deal of chip area and energy, and none of them computes anything. The arithmetic units that actually add and multiply occupy a small fraction of a modern CPU core.

![Figure 1.2: CPU versus GPU: how each spends its chip area](images/ch01-cpu-vs-gpu.svg)

*Figure 1.2: A CPU spends most of its area on control logic and caches that make a few threads fast. A GPU spends most of its area on many simple arithmetic lanes, with small control and cache blocks shared among them. The proportions are schematic, not measured.*

## 1.3 How a GPU spends its transistors

A GPU starts from a different assumption: there are many thousands of independent pieces of work, all running the same small program on different data. Under that assumption, almost all of the CPU's latency machinery becomes unnecessary, and the area can go to arithmetic instead. Three ideas do most of the work, plus a fourth outside the cores.

### Idea 1: many simple cores

Remove branch predictors, speculation, out-of-order logic and most of the cache from a core, and what is left is small: an instruction fetcher, a decoder, some registers and an arithmetic unit. A small core can be replicated many times on the same chip. Each one runs a single thread more slowly than a CPU core would, but there are far more of them.

### Idea 2: share one instruction stream across many lanes

If thousands of threads run the same program, many of them are executing the same instruction at the same moment. So fetch and decode that instruction once and send it to many arithmetic units, each working on a different thread's data. One arithmetic slot is called a **lane**. This is SIMD (single instruction, multiple data), and it means the cost of control logic is spread over 8, 16, 32 or 64 lanes.

Throughout this book, a group of threads that execute in lockstep on the lanes is called a **warp**, the term used in the research literature. Vendors use other names: NVIDIA says *warp*, AMD says *wavefront*, Vulkan and OpenCL say *subgroup*, Apple's Metal says *SIMD-group*, and Intel's hardware groups work-items into *sub-groups*. The hardware block that holds the lanes, the warps and their shared resources is a **compute unit**: a Streaming Multiprocessor (SM) at NVIDIA, a Compute Unit (CU) at AMD, an Xe-core at Intel, a GPU core at Apple. [Chapter 4](04-gpu-programming-models.md) introduces the full vocabulary and [Appendix A](appendix-a-glossary.md) maps every term.

### Idea 3: many threads in flight to hide waiting

A GPU core still has to wait for memory, and its memory latency is often higher than a CPU's. Instead of trying to make the wait shorter, the GPU makes the wait irrelevant: it keeps many warps resident in each core, with all their registers stored on chip, and when one warp stalls on a memory access the core simply issues an instruction from another warp that is ready. Switching costs nothing because no state has to be saved or restored; every resident warp already has its own registers.

Figure 1.3 shows the effect. One thread that computes for 2 cycles and then waits 6 for memory keeps its arithmetic unit busy only 25% of the time. Four warps taking turns keep it busy 100% of the time, even though each individual warp is just as slow as before.

![Figure 1.3: Hiding memory latency by switching between warps](images/ch01-latency-hiding.svg)

*Figure 1.3: With one thread, the ALU sits idle while the thread waits for memory. With four warps interleaved, some warp always has work ready, so the ALU never idles. Each warp still waits 6 cycles per access; the waiting is hidden, not removed.*

This is why GPUs have enormous register files. Holding the registers of thousands of threads takes hundreds of kilobytes per compute unit, more on-chip storage than a CPU core's first-level data cache. [Chapter 6](06-latency-hiding-and-scheduling.md) and [Chapter 10](10-register-file-design.md) cover how this works.

### Idea 4: feed the lanes with bandwidth

Thousands of lanes consume data quickly, so GPUs pair their cores with memory built for **bandwidth** (bytes per second) rather than latency: very wide interfaces to GDDR graphics memory or stacked HBM, many memory channels, and caches used mainly to reduce traffic rather than to shorten individual accesses. [Chapter 14](14-off-chip-memory.md) covers these memories.

### The scale this reaches

A real example shows how far these ideas go. The NVIDIA A100 data-center GPU (2020) has 108 SMs with a total of 6,912 FP32 lanes, and each SM can keep up to 2,048 threads resident, so the chip can hold 221,184 threads at once. A desktop CPU core keeps one or two hardware threads.

The table below summarizes the two philosophies.

| Design question | CPU answer (latency first) | GPU answer (throughput first) |
|---|---|---|
| What is scarce? | Time for one thread | Total work per second, and energy |
| Threads per core | 1–2 | Dozens of warps, often thousands of threads |
| Hiding memory latency | Big caches, prefetching, out-of-order | Switch to another warp |
| Branches | Predict and speculate | Mask off lanes that disagree; switch warps while waiting |
| Control logic | Per thread, complex | Shared by a whole warp, simple |
| Caches | Large, for latency | Smaller per lane, for bandwidth |
| Register file | Small, per thread | Huge, holds all resident warps |
| Memory | Low latency DRAM | High bandwidth GDDR or HBM |

## 1.4 A short history

GPUs did not start as general-purpose throughput machines. They became one by accident and then on purpose. Figure 1.4 shows selected milestones.

![Figure 1.4: Selected milestones in GPU history](images/ch01-gpu-timeline.svg)

*Figure 1.4: From fixed-function graphics to AI accelerators. Each era added to the previous one rather than replacing it: modern GPUs still contain fixed-function rasterizers and texture units.*

### Fixed-function graphics (1980s to about 2000)

Drawing 3D images follows a fixed recipe: transform each triangle's corners into screen positions, light them, find which pixels each triangle covers (rasterization), look up texture colors, and blend the result into the image. Because the recipe was the same for every game, it could be built directly into hardware. Graphics workstations from companies such as Silicon Graphics did this in the 1980s and 1990s. In the late 1990s it reached PCs: cards such as the 3dfx Voodoo Graphics (1996) rasterized and textured triangles while the CPU still did the geometry, and NVIDIA's GeForce 256 (1999), which NVIDIA marketed as the first "GPU", moved transform and lighting onto the chip as well.

These chips were **fixed-function**: each stage did one job, configurable with switches and modes, but not programmable. They were already throughput machines, built from many parallel pipelines working on many pixels at once.

### Programmable shaders (2001 to 2006)

Game developers wanted effects the fixed recipe could not express. The answer was to replace some fixed stages with small programmable processors that run a short program, a **shader**, for every vertex or every pixel. NVIDIA's GeForce 3 (2001, DirectX 8) introduced programmable vertex shaders and limited pixel shaders. ATI's Radeon 9700 (2002), the first DirectX 9 GPU, brought floating-point pixel shaders, and with them the ability to compute with real numbers instead of 8-bit color values.

At this point the chip had two kinds of processors: vertex processors and pixel processors, in fixed numbers. That caused a balancing problem. A scene made of a few huge triangles keeps the pixel processors busy while the vertex processors idle; a scene with millions of tiny triangles does the opposite.

Researchers also noticed that a pixel shader is a program that runs on millions of data elements in parallel, with floating-point math, at a speed CPUs could not match. If you store an array in a texture and draw a rectangle that covers it, the pixel shader becomes a parallel loop over the array. This trick was the start of **GPGPU** (general-purpose computing on GPUs). Projects such as BrookGPU (Stanford, 2004) wrapped it in a programming language.

### Unified shaders (2005 to 2006)

The balancing problem was solved by **unified shaders**: one pool of identical programmable processors that run vertex, pixel and other shaders, assigned dynamically to whatever work is waiting. ATI's Xenos GPU in the Xbox 360 (2005) used a unified design, and NVIDIA's GeForce 8800 (G80, 2006) brought it to the PC.

The G80 also fixed the programming model that most GPUs still use. Its processors executed SIMD instructions in hardware, but each lane appeared to the programmer as an independent scalar thread with its own registers and its own control flow. NVIDIA called this **SIMT** (single instruction, multiple threads). [Chapter 2](02-parallel-computing-fundamentals.md) introduces SIMT and [Chapter 5](05-simt-execution.md) explains how it works.

### GPGPU becomes official (2007 onward)

With unified, programmable, floating-point processors in every PC, vendors opened them to general programs without the graphics disguise. NVIDIA released CUDA in 2007, a C-like language and runtime for writing **kernels** (compute programs) and launching them on the GPU. The Khronos Group published OpenCL 1.0 in 2008 as a cross-vendor standard. Others followed: compute shaders in Direct3D 11 (DirectCompute), Apple's Metal, Vulkan compute, AMD's HIP, SYCL and WebGPU. [Chapter 4](04-gpu-programming-models.md) compares them. Scientific computing adopted GPUs quickly, because simulations of fluids, molecules, weather and electromagnetics are full of the same kind of regular, parallel arithmetic as graphics.

### AI acceleration (2012 onward)

In 2012 a deep neural network called AlexNet, trained on two consumer NVIDIA GPUs, won the ImageNet image recognition challenge by a wide margin. Training a neural network is mostly matrix multiplication on large arrays of numbers, about as GPU-friendly as a workload can be. Within a few years, machine learning had become a major market for GPUs, and their design began to change around it:

- **Matrix units.** Dedicated hardware that multiplies small matrix tiles in one operation, far more efficiently than ordinary lanes: NVIDIA's tensor cores (Volta V100, 2017), AMD's matrix cores (CDNA, 2020), Intel's XMX engines.
- **Low-precision formats.** Neural networks tolerate reduced precision, so GPUs added fast 16-bit (FP16, BF16), 8-bit (INT8, FP8) and smaller formats. [Chapter 9](09-execution-units-and-number-formats.md) covers them.
- **Compute-only GPUs.** Some data-center GPUs drop most of the graphics hardware entirely; AMD's CDNA line is one example.

Dedicated AI chips also appeared, such as Google's Tensor Processing Unit (TPU), which uses a large systolic array for matrix multiplication instead of SIMT cores. Graphics kept evolving too: ray-tracing hardware, mesh shaders and tile-based mobile GPUs are covered in Part V.

The lesson of the history is that the throughput design came first and the applications followed. Any problem that can be phrased as "the same operations on a lot of data" can borrow hardware that was built for pixels.

## 1.5 Where GPUs win and where they lose

A GPU is not a faster CPU. It is a different machine that is much faster on some problems and much slower on others.

### Where GPUs win

GPUs do well when a workload has all or most of these properties:

1. **Massive parallelism.** At least tens of thousands of independent work items, enough to fill every lane and still have spare warps to switch to.
2. **Uniform control flow.** Neighboring work items take the same branches, so lanes in a warp stay together.
3. **Regular memory access.** Neighboring work items read neighboring addresses, so one wide memory access serves a whole warp.
4. **Plenty of arithmetic per byte, or a clean stream of bytes.** Either the data is reused many times on chip (matrix multiply), or it streams through once at full memory bandwidth (image filters).
5. **Throughput matters more than latency.** The answer is needed in milliseconds, not nanoseconds.

Examples: rendering, dense linear algebra, neural-network training and inference, image and signal processing, physical simulations on grids or particles, Monte Carlo methods, and hashing many independent inputs.

### Where GPUs lose

GPUs do poorly when the work has the opposite properties:

- **Little parallelism.** A long chain where every step depends on the previous one (decompressing a single compressed stream, most parsing, many dynamic-programming recurrences) runs at the speed of one slow GPU thread.
- **Divergent control flow.** If threads in a warp take different branches, the warp runs each path one after another with some lanes switched off. Heavily data-dependent branching wastes most of the lanes.
- **Irregular, dependent memory access.** Following pointers through a large linked structure gives the memory system scattered, small requests, the pattern it handles worst.
- **Small problems.** Launching a kernel costs microseconds, and data often has to cross a bus to reach the GPU. If the work itself takes microseconds, overhead dominates.
- **Latency-critical, interactive tasks.** Operating system kernels, databases answering single queries and compilers are branchy, irregular and need answers in microseconds.

Clever algorithms can move some workloads from the second list to the first (sparse matrices and graph analytics both have good GPU algorithms), but the effort is real.

### Worked example: when the bus costs more than the work

Suppose a program on the CPU needs `c[i] = a[i] + b[i]` for 10 million single-precision floats, and the data starts in CPU memory. The illustrative numbers below are typical orders of magnitude.

- **Data sizes:** `a` and `b` are 40 MB each; `c` is 40 MB. Total traffic: 120 MB.
- **On the CPU:** this loop is limited by memory bandwidth, not arithmetic. At 50 GB/s it takes 120 MB / 50 GB/s = 2.4 ms.
- **On a discrete GPU:** the arrays must first cross PCIe. A PCIe 4.0 x16 link peaks at about 32 GB/s per direction; assume 25 GB/s in practice. Sending `a` and `b` takes 80 MB / 25 GB/s = 3.2 ms, and returning `c` takes 1.6 ms. The kernel itself, at 1 TB/s of GPU memory bandwidth, takes 120 MB / 1 TB/s = 0.12 ms. Total: about 4.9 ms.

The GPU is 20 times faster at the arithmetic and still loses overall, because vector add does only one addition per 12 bytes moved. If instead `a` and `b` were produced by an earlier GPU kernel and `c` is consumed by a later one, the data never crosses the bus and the GPU finishes in 0.12 ms. The practical rule: move data to the GPU once, do a lot of work on it there, and bring back only the results. [Chapter 2](02-parallel-computing-fundamentals.md) turns "work per byte" into a precise measure called arithmetic intensity.

```mermaid
flowchart TD
    A["Thousands of independent<br/>work items?"] -->|No| CPU["Run it on the CPU"]
    A -->|Yes| B["Do neighbors mostly take<br/>the same branches?"]
    B -->|No| C["Can the work be sorted or<br/>restructured so they do?"]
    C -->|No| CPU
    C -->|Yes| D
    B -->|Yes| D["Is the data already on the GPU,<br/>or reused enough to pay for the transfer?"]
    D -->|No| E["Batch more work per transfer,<br/>or keep data resident"]
    E --> D
    D -->|Yes| GPU["Good GPU candidate"]
```

*Figure 1.5: A rough first test for whether a workload belongs on a GPU.*

## 1.6 Design Notes for Ember

Ember, the GPU we design and build in Part VII, is a throughput machine in miniature, and this chapter's ideas fix its first design choices.

- **Many simple threads instead of one fast one.** Ember v1 has 4 compute units (cores), each with 8 warps of 8 threads: 64 resident threads per core and 256 per chip. Its pipeline is in-order with no branch predictor, no speculation and no out-of-order logic. A single Ember thread is slow; the chip is designed around keeping all 32 lanes busy.
- **Shared control.** Each core fetches and decodes one instruction per cycle for a whole warp and sends it to 8 lanes. All four cores together give 4 × 8 × 2 FLOP (a fused multiply-add counts as two) × 100 MHz = 6.4 GFLOP/s peak. A one-lane soft CPU at the same clock would peak at 0.2 GFLOP/s, 32 times less.
- **Latency hiding by switching.** When a warp waits on memory or on the 4-stage floating-point unit, the scheduler issues from another of the core's 8 warps. That is why every warp's 32 registers live in on-chip block RAM at all times (8 KiB of register state per core).
- **Little's law at Ember's scale.** The Arty A7-100T board's DDR3L memory peaks at roughly 1.3 GB/s. If a DRAM round trip takes about 200 ns (an illustrative figure; the real one depends on the memory controller), Little's law says about 1.3 GB/s × 200 ns ≈ 260 bytes must be in flight to reach peak. Ember v1's L1 data cache is blocking, one 64-byte miss outstanding per core, so four cores keep about 256 bytes in flight: just enough for this board. A larger Ember with faster memory would need non-blocking caches, the subject of [Chapter 13](13-load-store-path.md).
- **Compute first.** Like compute-only data-center GPUs, Ember v1 has no graphics hardware. Graphics, matrix units and more cores are v2 extensions discussed in [Chapter 33](33-toward-silicon.md).

## Key Takeaways

- Latency is time per task; throughput is tasks per second. A chip optimized for one is usually poor at the other.
- CPUs spend most of their area on caches, prediction, speculation and out-of-order logic to make one thread fast. Very little of the core is arithmetic.
- GPUs assume abundant parallel work. They use many simple cores, share each instruction across a warp of lanes, and keep many warps resident so that a stalled warp is simply skipped.
- Little's law (items in flight = throughput × latency) explains why GPUs need tens of thousands of threads and huge register files.
- GPUs grew from fixed-function graphics through programmable and unified shaders into general-purpose (GPGPU) and AI processors; the throughput design came first and the applications followed.
- GPUs win on massive, uniform, regular parallel work; they lose on sequential, branchy, pointer-chasing or small tasks, and when data transfer outweighs computation.
- Ember applies the same ideas at small scale: 256 resident threads, 32 lanes, an in-order pipeline and warp switching instead of speculation.

## Check Your Understanding

1. A chip has 2,048 lanes at 1.5 GHz, each finishing one simple operation per cycle. A task needs 300 operations. What is the latency of one task, and what is the chip's throughput in tasks per second?
   <details><summary>Answer</summary>

   One lane needs 300 cycles per task, so latency is 300 / 1.5 GHz = 200 ns. All lanes together complete 2,048 tasks every 200 ns, which is 2,048 / (200 × 10⁻⁹ s) ≈ 10.2 billion tasks per second.

   </details>

2. A GPU's memory delivers 2 TB/s with an average latency of 600 ns. How many bytes must be in flight to sustain full bandwidth? If each thread has one 4-byte load outstanding at a time, how many threads does that take?
   <details><summary>Answer</summary>

   By Little's law, 2 × 10¹² B/s × 600 × 10⁻⁹ s = 1.2 × 10⁶ bytes, about 1.2 MB in flight. At 4 bytes per thread that is 300,000 threads. Real GPUs reduce this by having each thread issue several independent loads and by using wider accesses, but the number shows why GPUs keep so many threads resident.

   </details>

3. Why can a GPU get away without a branch predictor while a CPU cannot?
   <details><summary>Answer</summary>

   A CPU runs one or two threads per core; if it waited for every branch condition, the pipeline would sit empty and that thread would slow down badly. A GPU core has many other warps ready to issue. While one warp waits for its branch to resolve, the scheduler issues instructions from other warps, so the pipeline stays busy without guessing.

   </details>

4. Keep the PCIe example of Section 1.5 (10 million elements, 4.8 ms of transfers), but let each element need k arithmetic operations instead of one. Assume the CPU sustains 200 GFLOP/s using all its cores and SIMD units, and the GPU 20 TFLOP/s (illustrative). Roughly how large must k be for the GPU to win?
   <details><summary>Answer</summary>

   CPU time is about max(2.4 ms, k × 10⁷ / (2 × 10¹¹) s) = max(2.4 ms, k × 0.05 ms). GPU time is about 4.8 ms of transfers plus max(0.12 ms, k × 10⁷ / (2 × 10¹³) s), and the second term stays under 0.5 ms for k up to 1,000. The two are equal when k × 0.05 ms ≈ 4.9 ms, so k ≈ 100 operations per element, or about 8 operations per byte that crosses the bus. At k = 1,000 the CPU needs about 50 ms and the GPU about 5.3 ms.

   </details>

5. Why did unified shaders replace separate vertex and pixel processors?
   <details><summary>Answer</summary>

   With fixed numbers of each kind, the chip was balanced for only one ratio of vertex work to pixel work. Scenes with few large triangles left vertex units idle; scenes with many small triangles left pixel units idle. A unified pool of identical processors can be assigned to whichever work is waiting, so the hardware stays busy for any mix.

   </details>

6. Ember has 4 cores × 8 warps × 8 lanes. If one core had only 1 warp instead of 8, what would happen to its ALU utilization while running a loop that loads from memory every few instructions?
   <details><summary>Answer</summary>

   With one warp, every memory access would stall the whole core until the data returned, exactly like panel A of Figure 1.3, and the ALU would be idle most of the time. With 8 warps, the scheduler can issue from other warps while one waits, so utilization rises toward 100% as long as enough warps have ready instructions.

   </details>

## Further Reading

- Kayvon Fatahalian and Mike Houston, "A Closer Look at GPUs," *Communications of the ACM* 51(10), 2008. A clear explanation of the many-cores, SIMD and multithreading ideas.
- Erik Lindholm, John Nickolls, Stuart Oberman and John Montrym, "NVIDIA Tesla: A Unified Graphics and Computing Architecture," *IEEE Micro* 28(2), 2008. The unified-shader, SIMT design of the G80 generation.
- John D. Owens et al., "A Survey of General-Purpose Computation on Graphics Hardware," *Computer Graphics Forum* 26(1), 2007. The GPGPU era before and around CUDA.
- John L. Hennessy and David A. Patterson, *Computer Architecture: A Quantitative Approach*, 6th ed., Morgan Kaufmann, 2017. Chapter 4 covers vector, SIMD and GPU architectures.
- Alex Krizhevsky, Ilya Sutskever and Geoffrey E. Hinton, "ImageNet Classification with Deep Convolutional Neural Networks," NIPS 2012. The AlexNet paper.

---

[← Previous: Index](README.md) · [Index](README.md) · [Next: Parallel Computing Fundamentals →](02-parallel-computing-fundamentals.md)
