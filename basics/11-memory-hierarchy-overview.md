# Chapter 11: Memory Hierarchy Overview

> **Part IV: The Memory System** · [← Previous: Register File Design](10-register-file-design.md) · [Index](README.md) · [Next: Shared Memory and Caches →](12-shared-memory-and-caches.md)

A GPU can start thousands of arithmetic operations every clock cycle, and every one of them needs operands. The arithmetic units are the easy part of the chip. The hard part is getting data to them fast enough. This chapter maps the places data can live on a GPU, from the registers next to the lanes to the DRAM chips beside the package, with rough numbers for how big, how slow and how fast each level is. It then explains why memory bandwidth, not arithmetic, limits most real programs, and introduces the main software answer: use data many times once it is close to the lanes. The rest of Part IV opens up each level in turn.

**What you'll learn**
- The levels of a GPU memory hierarchy, where each one sits on the chip, and who manages it
- Order-of-magnitude capacity, latency and bandwidth per level, and how to reason with them
- Why bandwidth is scarcer than arithmetic, measured in bytes per FLOP
- Arithmetic intensity, and how to estimate whether a kernel is limited by memory
- How tiling turns data reuse into less off-chip traffic, with a worked matrix-multiply example

---

## 11.1 The feeding problem

Start with one instruction. A fused multiply-add (FMA) computes `d = a * b + c`. It reads three 4-byte operands and writes one: 12 bytes in, 4 bytes out, for 2 floating-point operations (FLOPs).

Now scale that up. Take an illustrative large GPU with 100 compute units, 64 FP32 lanes each, running at 1.5 GHz. (A *compute unit* is one GPU core: NVIDIA calls it a Streaming Multiprocessor, AMD a Compute Unit, Intel an Xe-core, Apple a GPU core; see [Chapter 7](07-anatomy-of-a-compute-unit.md).) Every cycle this chip can start

$$100 \times 64 = 6{,}400 \text{ FMAs} = 12{,}800 \text{ FLOPs},$$

which is 19.2 TFLOP/s. If each FMA fetched its three inputs from DRAM, the chip would need

$$6{,}400 \times 12 \text{ B} \times 1.5 \text{ GHz} \approx 115 \text{ TB/s}.$$

A good DRAM system on a big GPU delivers about 1.5 TB/s. That is roughly **77 times less** than the lanes want. No memory technology closes a gap like that, and none is on the horizon. The only way out is to keep data close to the lanes and use each byte many times once it has made the trip.

Three words describe every level of storage, so here they are defined once:

- **Capacity**: how many bytes the level holds.
- **Latency**: the time from asking for a piece of data to being able to use it, counted in clock cycles of the compute unit.
- **Bandwidth**: how many bytes per second (or per cycle) the level can deliver when many requests are in flight.

On a GPU these behave very differently. Latency can be *hidden*: while one warp waits for a load, the scheduler runs other warps ([Chapter 6](06-latency-hiding-and-scheduling.md)). Bandwidth cannot be hidden. If the lanes need more bytes per second than a level can deliver, no amount of thread switching helps. **Latency is a problem you can tolerate with parallelism; bandwidth is a hard ceiling.** Most of Part IV is about living under that ceiling.

## 11.2 The levels

A *memory hierarchy* is a stack of storage levels, each larger, slower and shared by more threads than the one above it. Figure 11.1 shows the levels on a typical GPU, and Figure 11.2 shows where each one physically lives.

![Figure 11.1: The GPU memory hierarchy with illustrative capacity, latency and bandwidth per level](images/ch11-memory-pyramid.svg)

*Figure 11.1: The GPU memory hierarchy. Each step down holds more data but delivers it more slowly and to more threads. All numbers are illustrative orders of magnitude, not one product's figures.*

![Figure 11.2: Where each memory level lives on a GPU chip](images/ch11-where-levels-live.svg)

*Figure 11.2: Registers, shared memory and L1 sit inside each compute unit. The L2 is split into slices next to the memory controllers, and DRAM sits off the die.*

### Registers

Each thread has its own registers, held in the compute unit's register file ([Chapter 10](10-register-file-design.md)). The compiler decides which values live in registers. Reading registers is part of the pipeline, so it adds no visible latency, and the register file is built to supply all three operands of every lane every cycle. That makes it the highest-bandwidth storage on the chip.

GPU register files are large. On NVIDIA's A100 and H100, each Streaming Multiprocessor has 65,536 32-bit registers, which is 256 KB per compute unit; across the A100's 108 units that is about 27 MB of registers. When a kernel needs more registers than it is given, the compiler *spills* values to memory. NVIDIA calls that per-thread spill area "local memory". Despite the name it lives in global memory (cached by L1 and L2), so spills are slow. Do not confuse it with OpenCL's "local memory", which means shared memory.

### Shared memory and L1

Each compute unit has a few tens to a few hundred kilobytes of fast SRAM next to its lanes. Part of it is usually **shared memory**: a small, software-managed scratchpad that all threads of one workgroup can read and write. Vendors call it shared memory (CUDA), LDS or Local Data Share (AMD), SLM or shared local memory (Intel), threadgroup memory (Metal), local memory (OpenCL) and workgroup storage (Vulkan, WebGPU). The other part is the **L1 data cache**, which keeps recently used lines of global memory automatically. In several designs the two share one SRAM array and the split is configurable.

Access latency is roughly 20 to 40 cycles, much of it spent in the load pipeline and the routing network between lanes and SRAM banks. Bandwidth is typically around 128 bytes per cycle per compute unit: one 4-byte word for each of 32 lanes. [Chapter 12](12-shared-memory-and-caches.md) covers both structures in detail.

### L2 cache

The L2 is shared by every compute unit on the chip. It is split into *slices*, each placed next to a memory controller and responsible for a fixed part of the address space. Because every address has exactly one home slice, the L2 is the place where all compute units see the same copy of a piece of data; GPUs usually execute global atomic operations there ([Chapter 16](16-synchronization-and-consistency.md)).

L2 sizes range from a few megabytes to tens of megabytes; NVIDIA's A100, for example, has a 40 MB L2. A load that hits in L2 takes on the order of 150 to 300 cycles, partly because it crosses the on-chip interconnect twice. Some GPUs add another large cache in front of DRAM; AMD's Radeon RX 6900 XT, for example, has a 128 MB "Infinity Cache".

### DRAM (global memory)

Global memory, the address space every thread can reach, is backed by DRAM chips outside the GPU die: GDDR on most graphics cards, HBM stacked beside the die on data-center parts, LPDDR on phones and laptops ([Chapter 14](14-off-chip-memory.md)). Capacities run from a few gigabytes to nearly 200 GB. A DRAM access takes several hundred nanoseconds, which is roughly 400 to 800 cycles of a 1.5 GHz compute unit.

### Beyond DRAM, and specialised paths

Further out still is the host's memory, reached over PCIe or a similar link. A PCIe 4.0 x16 link moves about 32 GB/s in each direction, about fifty times less than local DRAM, which is why programs copy data to the GPU once and keep it there ([Chapter 22](22-host-interface-and-software-stack.md)).

GPUs also have small specialised caches beside the main path: an instruction cache per compute unit, a *constant cache* tuned for the case where every lane reads the same address, and texture caches tuned for 2D locality ([Chapter 18](18-fixed-function-graphics-hardware.md)). They follow the same principles as the data caches.

### The levels side by side

| Level | Who can see it | Managed by | Capacity (illustrative) | Load-to-use latency | Bandwidth, whole chip |
|---|---|---|---|---|---|
| Registers | one thread | compiler | ~256 KiB per unit | ~0 extra (in pipeline) | ~100 TB/s |
| Shared memory | one workgroup | programmer | up to ~100-200 KiB per unit | ~20-30 cycles | ~10-30 TB/s |
| L1 data cache | all warps on one unit | hardware | ~16-256 KiB per unit | ~30-40 cycles | ~10-30 TB/s |
| L2 cache | whole chip | hardware | ~4-100 MiB | ~150-300 cycles | ~3-10 TB/s |
| DRAM | whole chip (and host, if mapped) | driver / runtime allocates | ~8-192 GB | ~400-800 cycles | ~0.5-5 TB/s |
| Host memory | CPU and GPU | operating system | up to TBs | microseconds | ~32 GB/s (PCIe 4.0 x16) |

*Table 11.1: Typical ranges for a large GPU around 2024. Treat every number as an order of magnitude, not a specification.*

Notice that "global memory" is an *address space*, not a place. A load from a global address might be answered by the L1, the L2 or DRAM, depending on where a copy of the data happens to be. "Shared memory", by contrast, is both an address space and a physical SRAM.

## 11.3 Reading the numbers

Raw numbers in gigabytes per second are hard to feel. Two conversions make them useful.

### Bytes per cycle per compute unit

Divide chip bandwidth by clock rate and by the number of compute units. For the illustrative GPU:

$$\frac{1.5 \text{ TB/s}}{1.5 \text{ GHz}} = 1{,}000 \text{ B per cycle for the chip} = 10 \text{ B per cycle per compute unit.}$$

Ten bytes is two and a half 4-byte floats per cycle. Meanwhile that compute unit's 64 lanes can consume 192 operands per cycle. From DRAM's point of view, each compute unit is a firehose attached to a drinking straw.

Do the same for every level and you get Figure 11.3. The right-hand column shows the **reuse factor** each level needs: how many times, on average, each byte it delivers must be used by the lanes before they can run at full speed.

![Figure 11.3: Bandwidth per level compared with lane demand, on a log scale](images/ch11-bandwidth-per-level.svg)

*Figure 11.3: Bandwidth falls by roughly an order of magnitude at each level. To keep the lanes busy, every byte fetched from DRAM must be used about 77 times somewhere above it.*

### Little's law: how much must be in flight

[Chapter 6](06-latency-hiding-and-scheduling.md) introduced Little's law: the amount of work in flight equals throughput times latency. For memory it reads

$$\text{bytes in flight} = \text{bandwidth} \times \text{latency}.$$

To keep DRAM busy on the illustrative GPU, $1{,}000 \text{ B/cycle} \times 600 \text{ cycles} = 600 \text{ KB}$ of requests must be outstanding at every moment, about 6 KB per compute unit, or roughly 47 lines of 128 bytes each. That is why GPUs keep thousands of loads in flight, why they need many resident warps, and why their caches must handle many misses at once ([Chapter 13](13-load-store-path.md)). A design that allows too few outstanding requests cannot reach its own peak bandwidth, however wide its DRAM bus.

## 11.4 Why bandwidth is the scarcest resource

### Bytes per FLOP

A simple way to compare machines is the ratio of peak memory bandwidth to peak arithmetic throughput, in **bytes per FLOP**. Its inverse, FLOPs per byte, is called the **machine balance**: the number of operations a kernel must perform per byte of DRAM traffic before the arithmetic, rather than the memory, becomes the limit.

| Product (published peak figures, rounded) | Peak compute | DRAM bandwidth | Bytes per FLOP | Machine balance (FLOP/B) |
|---|---|---|---|---|
| NVIDIA A100 (SXM, 40 GB), FP32 | 19.5 TFLOP/s | 1.555 TB/s | 0.080 | 12.5 |
| NVIDIA H100 (SXM), FP32 | 67 TFLOP/s | 3.35 TB/s | 0.050 | 20 |
| NVIDIA GeForce RTX 4090, FP32 | 82.6 TFLOP/s | 1.008 TB/s | 0.012 | 82 |
| NVIDIA H100 (SXM), dense FP16 on tensor cores | ~990 TFLOP/s | 3.35 TB/s | 0.0034 | ~295 |
| Ember v1 (this book's GPU), FP32 | 6.4 GFLOP/s | ~1.3 GB/s | 0.2 | ~4.9 |

*Table 11.2: Bytes per FLOP for a few GPUs. A kernel needs more FLOPs per byte than the last column to be limited by arithmetic instead of memory.*

Modern GPUs deliver somewhere between a hundredth and a tenth of a byte per FLOP, and the matrix units of [Chapter 9](09-execution-units-and-number-formats.md) push the ratio far lower. Every generation adds arithmetic faster than it adds bandwidth.

### Why the ratio keeps falling

Three physical facts drive this.

1. **Arithmetic scales with area; bandwidth scales with the edge.** A new process node packs more transistors into the same area, so you get more lanes almost for free. But off-chip bandwidth travels through package pins and wires at the edge of the die, and the number of pins, and the speed of each, grows much more slowly.
2. **Moving data costs far more energy than computing on it.** Figures for a 45 nm process published by Mark Horowitz (ISSCC 2014) give the flavour: an FP32 multiply costs about 4 pJ, reading 64 bits from a small 8 KB SRAM about 10 pJ, from a 1 MB SRAM about 100 pJ, and from off-chip DRAM roughly 1,300 to 2,600 pJ. Newer processes lower all of these, but the ratios stay similar: a DRAM access costs hundreds of arithmetic operations' worth of energy. On a power-limited chip ([Chapter 24](24-power-clocks-thermals.md)), bandwidth is paid for in watts.
3. **Fast memory is expensive.** HBM stacks, wide GDDR buses and the packaging they need are a large share of a high-end GPU's cost.

This gap between processor speed and memory speed is often called the *memory wall*, after a 1995 paper by Wulf and McKee. GPUs hit it harder than CPUs because they have so much more arithmetic per chip.

### Arithmetic intensity

The property of a *kernel* that matches machine balance is its **arithmetic intensity**: FLOPs performed per byte moved to or from DRAM. Compare the two:

- If a kernel's intensity is below the machine balance, it is **memory-bound**: its speed is set by bandwidth, and its best possible throughput is intensity × bandwidth.
- If it is above, it is **compute-bound**: the lanes are the limit.

In one formula, the attainable throughput is

$$\text{attainable FLOP/s} = \min(\text{peak FLOP/s},\ \text{intensity} \times \text{bandwidth}).$$

This is the *roofline model*, which [Chapter 25](25-performance-analysis.md) develops into a full analysis tool; [Chapter 2](02-parallel-computing-fundamentals.md) introduced the idea.

### Worked example: SAXPY

SAXPY computes `y[i] = a * x[i] + y[i]` for every `i`. Per element it reads `x[i]` and `y[i]` (8 bytes), writes `y[i]` (4 bytes), and performs one multiply and one add (2 FLOPs). Its intensity is

$$\frac{2 \text{ FLOP}}{12 \text{ B}} \approx 0.167 \text{ FLOP/B}.$$

On an A100 (machine balance 12.5), the best possible speed is $1.555 \text{ TB/s} \times 0.167 \approx 0.26$ TFLOP/s, which is **1.3% of peak**. For $n = 10^8$ elements, the kernel moves 1.2 GB and takes at least 0.77 ms, while the arithmetic alone would take about 10 µs. The lanes are idle about 99% of the time, and doubling their number would not change the run time at all. The only ways to speed up SAXPY are more bandwidth, fewer bytes (for example 16-bit data), or fusing it with neighbouring kernels so the data is used more than once per trip.

Some common kernels, with intensities computed from compulsory DRAM traffic:

| Kernel | FLOPs | DRAM bytes | Intensity (FLOP/B) |
|---|---|---|---|
| Vector add `c[i] = a[i] + b[i]` | 1 per element | 12 per element | 0.083 |
| SAXPY | 2 per element | 12 per element | 0.167 |
| Dot product | 2 per element | 8 per element | 0.25 |
| Matrix multiply, no reuse at all | 2 per FMA | 8 per FMA | 0.25 |
| Matrix multiply, tiled with T = 32 (Section 11.5) | | | 8 |
| Matrix multiply N = 4096, perfect reuse | $2N^3$ | $12N^2$ (read A, B; write C) | $N/6 \approx 683$ |

*Table 11.3: Arithmetic intensity of common kernels. Only matrix multiply has enough potential reuse to be compute-bound, and only if the code exploits it.*

## 11.5 Reuse: the main software answer

If bandwidth is fixed, the only lever left is to make each byte do more work. Two kinds of reuse are available:

- **Temporal reuse**: the same data is used again soon (an element of a matrix used by many dot products).
- **Spatial reuse**: data next to recently used data is used soon (neighbouring array elements, which arrive in the same cache line).

Caches catch some reuse automatically. But a GPU's caches are small for the number of threads sharing them (Chapter 12 works out that it can be under 100 bytes of L1 per resident thread), so high-performance kernels usually arrange reuse explicitly. The standard technique is **tiling**, also called blocking.

### Matrix multiply without tiling

Take $C = A \times B$ for $N \times N$ matrices of 32-bit floats, with one thread per element of $C$:

```text
kernel matmul_naive(A, B, C, N):
    row, col = global thread index (2D)
    acc = 0.0
    for k in 0 .. N-1:
        acc += A[row][k] * B[k][col]     // two 4-byte loads per FMA
    C[row][col] = acc
```

Each FMA loads 8 bytes. If those loads all went to DRAM, the intensity would be $2/8 = 0.25$ FLOP/B, and an A100 would manage at most $1.555 \times 0.25 \approx 0.39$ TFLOP/s, 2% of peak. Yet every element of $A$ is needed by $N$ different threads (all the threads in its row of $C$), so the reuse exists. The code just does nothing to capture it.

### Matrix multiply with tiling

Tiling makes a workgroup of $T \times T$ threads compute one $T \times T$ tile of $C$ together. It walks along the $k$ dimension one tile at a time. At each step, the threads cooperatively copy one $T \times T$ tile of $A$ and one of $B$ into shared memory, wait at a barrier, and then compute from shared memory only. Figure 11.4 shows one step.

![Figure 11.4: Tiled matrix multiply copying tiles of A and B into shared memory](images/ch11-tiling.svg)

*Figure 11.4: One step of a tiled matrix multiply. Each element is copied from DRAM once per step and then read T times from shared memory.*

```text
kernel matmul_tiled(A, B, C, N):            // N divisible by T; T x T threads per workgroup
    shared As[T][T], Bs[T][T]                // shared memory, one copy per workgroup
    tx, ty = thread index inside the workgroup (column, row)
    row = workgroup_y * T + ty
    col = workgroup_x * T + tx
    acc = 0.0
    for kt in 0 .. N/T - 1:
        As[ty][tx] = A[row][kt*T + tx]       // each thread copies one element of each tile
        Bs[ty][tx] = B[kt*T + ty][col]
        barrier()                            // wait until both tiles are complete
        for k in 0 .. T-1:
            acc += As[ty][k] * Bs[k][tx]     // only shared-memory reads here
        barrier()                            // wait before the next step overwrites the tiles
    C[row][col] = acc
```

The same structure written in a real API uses `__shared__` and `__syncthreads()` in CUDA or HIP, `__local` and `barrier(CLK_LOCAL_MEM_FENCE)` in OpenCL C, `threadgroup` and `threadgroup_barrier(mem_flags::mem_threadgroup)` in Metal, and `var<workgroup>` with `workgroupBarrier()` in WGSL. [Chapter 12](12-shared-memory-and-caches.md) lists the declarations side by side.

```mermaid
flowchart TD
    A["acc = 0"] --> B["Copy one tile of A and one tile of B<br/>from global memory into shared memory"]
    B --> C["Barrier: tiles complete"]
    C --> D["T FMAs per thread,<br/>reading only shared memory"]
    D --> E["Barrier: everyone done with these tiles"]
    E --> F{"More tiles along k?"}
    F -- yes --> B
    F -- no --> G["Write acc to C in global memory"]
```

*Figure 11.5: The loop structure of a tiled kernel. The two barriers make the shared tiles safe to read and then safe to overwrite.*

Now count. Per step, the workgroup copies $2T^2$ floats ($8T^2$ bytes) from global memory and performs $T^3$ FMAs ($2T^3$ FLOPs). The intensity is

$$\frac{2T^3}{8T^2} = \frac{T}{4} \text{ FLOP/B}.$$

| Tile size T | Intensity (FLOP/B) | Bound on an A100 from DRAM bandwidth | Fraction of 19.5 TFLOP/s |
|---|---|---|---|
| 1 (no tiling) | 0.25 | 0.39 TFLOP/s | 2% |
| 16 | 4 | 6.2 TFLOP/s | 32% |
| 32 | 8 | 12.4 TFLOP/s | 64% |
| 64 | 16 | compute-bound | up to 100% |

*Table 11.4: With square tiles of side T, arithmetic intensity grows to T/4 FLOP/B.*

Real libraries go further: they use rectangular tiles of 128 or more on a side, and they rely on the L2 to catch reuse between neighbouring workgroups. But the principle never changes: **load once, use many times**.

### Every level needs reuse, not just DRAM

Tiling fixes the DRAM side, then exposes the next level down. In the tiled loop, each FMA reads two floats from shared memory, 8 bytes. A compute unit with 64 lanes therefore wants $64 \times 8 = 512$ bytes per cycle from shared memory, but shared memory supplies about 128. The lanes would run at a quarter of peak.

The fix is the same idea one level up: **register tiling**. Each thread computes a small $r \times r$ block of $C$ instead of one element. Per value of $k$ it loads $r$ values of $A$ and $r$ values of $B$ into registers ($8r$ bytes) and performs $r^2$ FMAs with them, so it needs $8r / r^2 = 8/r$ bytes of shared memory per FMA. With $r = 4$ that is 2 bytes per FMA, and $64 \times 2 = 128$ bytes per cycle: exactly what shared memory can supply.

This is the pattern of the whole hierarchy. Each level supplies bandwidth roughly an order of magnitude below the level above, so the program must reuse data roughly an order of magnitude more at each step down. A well-tuned matrix multiply uses each value in its registers several times, each value it reads from shared memory several times, and each byte it fetches from DRAM dozens of times.

### Other ways to cut traffic

- **Kernel fusion**: combine consecutive kernels (for example a matrix multiply followed by an activation function) so intermediate results stay on chip instead of making a round trip through DRAM.
- **Smaller data types**: FP16 or BF16 halves the bytes per value, and FP8 or INT8 quarters them ([Chapter 9](09-execution-units-and-number-formats.md)).
- **Compression**: some GPUs compress data on its way to DRAM to save bandwidth ([Chapter 14](14-off-chip-memory.md)).
- **Recomputation**: sometimes it is cheaper to recompute a value than to store it and load it again.

## 11.6 Who manages each level

Each level has a different owner, and that shapes how you program it.

| Level | Who decides what is in it | What the programmer controls |
|---|---|---|
| Registers | the compiler (register allocation, Chapter 8) | indirectly: code structure, register limits per thread |
| Shared memory | the programmer, explicitly | declares arrays, copies data in and out, places barriers |
| L1, L2 | hardware, on misses | access patterns; sometimes cache hints on loads and stores |
| DRAM | the driver and runtime allocate buffers | buffer layout and size; host-device copies |

The levels also compete for the same chip resources. Shared memory and registers are both allocated per workgroup or per thread out of a fixed pool in each compute unit, so a kernel that uses more of either fits fewer warps on the unit, which reduces latency hiding ([Chapter 6](06-latency-hiding-and-scheduling.md)). Choosing a tile size is therefore a balance: bigger tiles raise arithmetic intensity but consume shared memory and registers that could otherwise hold more warps.

## 11.7 Design Notes for Ember

Ember's hierarchy is short, because it is small enough to fit an FPGA:

| Level | Ember v1 | Bandwidth per core |
|---|---|---|
| Registers | 32 × 32-bit per thread; 8 KiB per core, 32 KiB in total | 96 B/cycle (8 lanes × 3 operands × 4 B) |
| Shared memory | 16 KiB per core, 8 banks of 32-bit words | 32 B/cycle (8 banks × 4 B) |
| L1 data cache | 4 KiB per core, direct-mapped, write-through, blocking | one 64 B line per request |
| Instruction cache | 4 KiB per core | one instruction per cycle |
| L2 | none in v1 | |
| DRAM | 256 MiB DDR3L on the Arty A7-100T board | about 13 B/cycle for the whole chip (1.3 GB/s at 100 MHz) |

Ember's machine balance is $6.4 \text{ GFLOP/s} / 1.3 \text{ GB/s} \approx 4.9$ FLOP/B, about 0.2 bytes per FLOP. That is more bandwidth per FLOP than any GPU in Table 11.2, because an FPGA clocks its lanes slowly. The same rules still apply. The reference vector-add kernel performs 1 FLOP per 12 bytes, so it can reach at most $1.3 / 12 \approx 0.108$ GFLOP/s, about 1.7% of peak. Matrix multiply is the kernel that can approach peak: with the 64-thread maximum workgroup as an $8 \times 8$ tile, intensity is $T/4 = 2$ FLOP/B (a bound of about 2.6 GFLOP/s); letting each thread compute a $2 \times 2$ block gives a $16 \times 16$ tile, 4 FLOP/B, and a bound of about 5.2 GFLOP/s. Those tiles use only 2 KiB of the 16 KiB of shared memory. Register tiling matters on Ember for a second reason too: a core issues one instruction per cycle, so every `LDS` takes an issue slot an `FFMA` could have used.

In cycles, DRAM latency looks much shorter on Ember than on a big GPU: a few hundred nanoseconds is only some tens of cycles at 100 MHz. That, plus eight warps per core, is why v1 can get away with a simple blocking L1 ([Chapter 13](13-load-store-path.md)). Ember v1 has no L2 because it has a single DRAM channel and four cores, and because block RAM is needed elsewhere: register files (stored three times over for three read ports), shared memory and the instruction and data caches of four cores already take roughly a third of the FPGA's block RAM. A shared L2 is one of the v2 extensions in [Chapter 33](33-toward-silicon.md).

## Key Takeaways

- A GPU's lanes can consume operands roughly two orders of magnitude faster than DRAM can supply them; the memory hierarchy exists to close that gap.
- The levels are registers (per thread), shared memory and L1 (per compute unit), L2 (per chip) and DRAM (off-chip). Each step down is larger, slower and lower in bandwidth.
- Latency can be hidden with parallelism; bandwidth cannot. Bandwidth is the scarcest resource on a GPU.
- Machine balance (peak FLOP/s divided by bandwidth) is 10 to 300 FLOPs per byte on modern GPUs. Kernels with lower arithmetic intensity are memory-bound.
- Little's law sets how much data must be in flight to use the bandwidth: bandwidth × latency, hundreds of kilobytes on a big GPU.
- Tiling raises arithmetic intensity by loading each value once into fast storage and using it many times; for square tiles of side T it gives T/4 FLOP/B.
- Reuse is needed at every level, not just DRAM: register tiling relieves shared memory the same way shared-memory tiling relieves DRAM.

## Check Your Understanding

1. A GPU has 80 compute units with 128 FP32 lanes each at 2.0 GHz, and 2 TB/s of DRAM bandwidth. What is its machine balance in FLOP/B?
   <details><summary>Answer</summary>

   Peak is $80 \times 128 \times 2 \text{ FLOP} \times 2.0 \text{ GHz} = 40.96$ TFLOP/s. Machine balance is $40.96 / 2 \approx 20.5$ FLOP/B, or about 0.05 bytes per FLOP. Any kernel with intensity below about 20 FLOP/B is memory-bound on this GPU.

   </details>

2. Why can a GPU hide DRAM latency with more warps but not DRAM bandwidth?
   <details><summary>Answer</summary>

   Latency is a delay for one request. While one warp waits, others can compute, so the delay overlaps with useful work. Bandwidth is a rate: the DRAM system can deliver only so many bytes per second, however many warps are waiting. Once requests arrive faster than that rate, extra warps only lengthen the queue.

   </details>

3. A kernel computes `out[i] = sqrt(x[i]*x[i] + y[i]*y[i])` on 32-bit floats. Count FLOPs as 2 multiplies, 1 add and 1 square root. What is its intensity, and what fraction of an A100's FP32 peak can it reach?
   <details><summary>Answer</summary>

   Per element it reads 8 bytes and writes 4, so 12 bytes, for 4 FLOPs: intensity $4/12 \approx 0.33$ FLOP/B. The bound is $1.555 \text{ TB/s} \times 0.33 \approx 0.52$ TFLOP/s, about 2.7% of 19.5 TFLOP/s. It is firmly memory-bound.

   </details>

4. Using Little's law, how many bytes must be in flight to saturate a 3 TB/s memory system whose average latency is 500 ns? If each request fetches 64 bytes, how many requests is that?
   <details><summary>Answer</summary>

   $3 \times 10^{12} \text{ B/s} \times 500 \times 10^{-9} \text{ s} = 1.5 \times 10^6$ bytes, about 1.5 MB. At 64 bytes per request, that is about 23,400 requests outstanding at all times across the chip.

   </details>

5. In the tiled matrix multiply, why are there two barriers per step and not one?
   <details><summary>Answer</summary>

   The first barrier makes sure every thread has finished writing its element of the tiles before anyone reads them. The second makes sure every thread has finished reading the current tiles before anyone overwrites them with the next step's data. Without the second barrier, a fast warp could start copying the next tile while a slow warp is still computing with the old one.

   </details>

6. A thread computes an $r \times r$ block of $C$ using values from shared memory. Show why its shared-memory traffic is $8/r$ bytes per FMA, and find the smallest $r$ for which 64 lanes need no more than 128 bytes per cycle.
   <details><summary>Answer</summary>

   For each $k$ the thread loads $r$ values of $A$ and $r$ values of $B$: $2r$ floats, or $8r$ bytes. It then performs $r^2$ FMAs, so the traffic per FMA is $8r/r^2 = 8/r$ bytes. Sixty-four lanes need $64 \times 8/r = 512/r$ bytes per cycle; $512/r \le 128$ gives $r \ge 4$.

   </details>

## Further Reading

- John L. Hennessy and David A. Patterson, *Computer Architecture: A Quantitative Approach*, 6th edition, Morgan Kaufmann, 2017. Chapter 2 covers memory hierarchy design; Chapter 4 covers GPUs.
- Samuel Williams, Andrew Waterman and David Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures", *Communications of the ACM*, 2009.
- Mark Horowitz, "Computing's Energy Problem (and what we can do about it)", IEEE International Solid-State Circuits Conference (ISSCC), 2014.
- Wm. A. Wulf and Sally A. McKee, "Hitting the Memory Wall: Implications of the Obvious", *ACM SIGARCH Computer Architecture News*, 1995.
- Zhe Jia, Marco Maggioni, Benjamin Staiger and Daniele P. Scarpazza, "Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking", arXiv, 2018. Measured latencies and bandwidths for every level of one real GPU.

---

[← Previous: Register File Design](10-register-file-design.md) · [Index](README.md) · [Next: Shared Memory and Caches →](12-shared-memory-and-caches.md)
