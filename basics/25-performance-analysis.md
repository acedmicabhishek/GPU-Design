# Chapter 25: Performance Analysis

> **Part VI: The Whole Chip and System** · [← Previous: Power, Clocks and Thermals](24-power-clocks-thermals.md) · [Index](README.md) · [Next: Hardware Design Methodology →](26-hardware-design-methodology.md)

A GPU kernel that runs at 3% of the chip's peak is not unusual, and the reason is rarely obvious from the source code. Performance analysis is the discipline of finding out which resource actually limits a program: arithmetic units, memory bandwidth, latency, or the number of threads available to hide that latency. The same tools serve two audiences. Programmers use them to make kernels faster on existing GPUs. Architects use them, along with simulators and simple models, to decide what a new GPU should look like before it exists. This chapter gives you both views and applies them to Ember.

**What you'll learn**
- How to measure GPU time correctly and report results honestly
- The roofline model: arithmetic intensity, ridge points, ceilings, and a worked example
- Ember's own roofline, where vector add and matrix multiply land on it, and why its real ceilings are lower
- The four main bottleneck types (compute, memory, latency, occupancy), their symptoms and their fixes
- What hardware performance counters are, what common profiler metrics mean, and which profilers each vendor provides
- How architecture simulators (GPGPU-Sim, Accel-Sim, gem5) and analytical models fit into GPU design

---

## 25.1 Measure first, and measure correctly

Before analysing anything, get a trustworthy number. GPU timing has traps that CPU timing does not:

- **Launches are asynchronous.** A kernel launch returns to the host immediately ([Chapter 22](22-host-interface-and-software-stack.md)). Timing the launch call on the CPU measures almost nothing. Use GPU-side timestamps.
- **The first run is different.** It may include just-in-time compilation of the kernel, cold caches, page mapping and a GPU that is still raising its clocks.
- **Clocks move.** Boost clocks depend on power and temperature ([Chapter 24](24-power-clocks-thermals.md)), so the same kernel can run at different speeds a minute apart. Some profilers (NVIDIA Nsight Compute, for example) lock clocks to a fixed value by default for repeatable numbers, which also means profiled times can differ from unprofiled ones.
- **Results vary.** Report a median or mean over many runs with the spread, and use the geometric mean when summarizing speedups over several kernels ([Appendix B](appendix-b-math-refresher.md)).

Each API has a way to read GPU timestamps:

| API | GPU-side timing mechanism |
|---|---|
| CUDA / HIP | Events: `cudaEventRecord` and `cudaEventElapsedTime` (`hipEventRecord`, `hipEventElapsedTime`) |
| OpenCL | `clGetEventProfilingInfo` with `CL_PROFILING_COMMAND_START` / `_END` (queue created with `CL_QUEUE_PROFILING_ENABLE`) |
| Vulkan | Timestamp queries: `vkCmdWriteTimestamp` into a query pool, scaled by `timestampPeriod` |
| Direct3D 12 | `D3D12_QUERY_TYPE_TIMESTAMP` queries, scaled by the queue's timestamp frequency |
| Metal | `gpuStartTime` / `gpuEndTime` of a command buffer, or GPU counter sample buffers |
| Ember | The CYCLES control register (cycles of the last kernel) and the `%clock` special register inside a kernel |

A measurement loop in neutral pseudo-code:

```text
upload inputs once
run the kernel 3 times                      # warm-up: JIT, caches, clocks
for r in 1..R:
    write GPU timestamp t0
    launch kernel
    write GPU timestamp t1
    times[r] = t1 - t0
check the results; report median(times) and the spread
```

Then convert time into rates the hardware understands: FLOP/s (floating-point operations per second; an FMA counts as 2), bytes per second moved to and from DRAM, and both as a percentage of the chip's peak. "1.8 ms" says little. "1.8 ms = 410 GB/s = 82% of peak DRAM bandwidth" says the kernel is nearly done being optimized.

## 25.2 The roofline model

The **roofline model** (Williams, Waterman and Patterson, 2009) is the most useful single picture in performance analysis. It needs only two facts about the machine and one about the kernel.

The machine: peak compute rate $P_{\text{peak}}$ (FLOP/s) and peak memory bandwidth $B$ (bytes/s).

The kernel: its **arithmetic intensity** (AI), the number of floating-point operations it performs per byte it moves to or from DRAM:

$$\text{AI} = \frac{\text{FLOPs}}{\text{DRAM bytes}}$$

A kernel cannot compute faster than the arithmetic units allow, and it cannot compute faster than its data arrives. So the attainable rate is:

$$P_{\text{attainable}} = \min\left(P_{\text{peak}},\; B \times \text{AI}\right)$$

Plotted on log–log axes this is a slanted line (the memory roof, slope = bandwidth) that meets a flat line (the compute roof). They meet at the **ridge point**, $\text{AI}_{\text{ridge}} = P_{\text{peak}} / B$. Kernels to the left of the ridge are **memory-bound**: more bandwidth would help, more ALUs would not. Kernels to the right are **compute-bound**.

### Worked example

Take an illustrative GPU with $P_{\text{peak}} = 20$ TFLOP/s FP32 (counting an FMA as two operations) and $B = 1$ TB/s. The ridge point is $20 / 1 = 20$ FLOP/byte. Four kernels:

| Kernel | FLOPs and bytes per element | AI (FLOP/B) | Roof (TFLOP/s) | Measured | Verdict |
|---|---|---|---|---|---|
| A: SAXPY, `y[i] = a*x[i] + y[i]` | 2 FLOP; read x, read y, write y = 12 B | 0.17 | 0.17 | 0.15 | Memory-bound, at 90% of its roof |
| B: 2D stencil | (illustrative) | 0.5 | 0.5 | 0.3 | Memory-bound, 60% of roof |
| C: kernel X | (illustrative) | 4 | 4 | 0.9 | Far below both roofs |
| D: tiled SGEMM | see below | 32 | 20 | 14 | Compute-bound, 70% of peak |

![Figure 25.1: Roofline model of an illustrative GPU with four kernels](images/ch25-roofline.svg)

*Figure 25.1: The roofline of an illustrative 20 TFLOP/s, 1 TB/s GPU. Each kernel's red point is its measured rate; the gray point above it is its roof. The vertical gap is the headroom.*

What the plot tells you:

- **A** is done. At 90% of the memory roof, the only way to speed it up is to move fewer bytes: fuse it with the kernel that produced `x` so `x` never goes to DRAM, or store data in a narrower format.
- **B** has headroom on the memory roof: improve coalescing ([Chapter 13](13-load-store-path.md)) or reuse neighbours through shared memory.
- **C** is the interesting one. Neither roof explains its speed, so something the roofline does not model is limiting it: latency, occupancy, divergence or instruction overhead (25.4).
- **D** is compute-bound. The dashed "no FMA" ceiling shows that if the compiler had used separate multiply and add instructions, the kernel could never exceed 10 TFLOP/s.

**Where D's intensity comes from.** A matrix multiply $C = A \times B$ of $N \times N$ matrices does $2N^3$ FLOPs ([Appendix B](appendix-b-math-refresher.md)). Done naively, each multiply-add loads one element of A and one of B: 2 FLOPs per 8 bytes, an AI of 0.25. With **tiling** ([Chapter 12](12-shared-memory-and-caches.md)), a workgroup loads a $T \times T$ tile of A and of B into shared memory and uses each loaded element $T$ times. Per tile step it moves $2T^2 \times 4$ bytes and does $2T^3$ FLOPs, so

$$\text{AI}_{\text{tiled}} \approx \frac{2T^3}{8T^2} = \frac{T}{4}\ \text{FLOP/byte (FP32)}$$

With $T = 128$ (tiles held in shared memory and registers), AI ≈ 32: comfortably right of the ridge.

### Ceilings and refinements

The roofs are upper bounds. Real machines have lower **ceilings** under them, each removed by a specific optimization:

- Compute ceilings: no FMA (half the peak), no use of the matrix units, a poor instruction mix (25.3 shows this on Ember), or divergence leaving lanes idle.
- Bandwidth ceilings: uncoalesced access, too few requests in flight to cover latency (25.4), or DRAM bank and row conflicts ([Chapter 14](14-off-chip-memory.md)).

A **hierarchical roofline** draws a roof per memory level (L1, L2, DRAM), with intensity computed against the bytes moved at that level. A kernel can be compute-bound with respect to DRAM but limited by L2 bandwidth.

**Limits of the model.** The roofline assumes computation and data transfer overlap perfectly, which requires enough parallelism. It ignores latency, launch overhead and synchronization. And intensity must be measured with real byte counts from counters, not just from the algorithm, because caches change how many bytes really reach DRAM. Despite this, the roofline tells you within minutes which way to push.

## 25.3 Ember's roofline

Ember's two machine numbers come straight from its specification ([Chapter 27](27-specifying-our-gpu.md)):

- Peak FP32: 4 cores × 8 lanes × 2 FLOP (FMA) × 100 MHz = **6.4 GFLOP/s**.
- DRAM: a 16-bit DDR3L interface with roughly **1.3 GB/s** peak.
- Ridge point: $6.4 / 1.3 \approx$ **4.9 FLOP/byte**.

![Figure 25.2: Ember's roofline with vector add and matrix multiply kernels](images/ch25-ember-roofline.svg)

*Figure 25.2: Ember v1's roofline. The solid lines are the specification's peaks; the dashed lines are lower ceilings that come from Ember's blocking L1 cache and single-issue pipeline.*

### Vector add

The reference `vadd` kernel ([Chapter 31](31-software-for-our-gpu.md)) does one `FADD` (1 FLOP) per element and moves 12 bytes: it loads `A[i]` and `B[i]` and stores `C[i]`. Its AI is $1/12 \approx 0.083$ FLOP/byte, so its roof is $1.3 \times 0.083 \approx 0.11$ GFLOP/s: 1.7% of peak, at best. No change to Ember's arithmetic could help.

It is also worth counting instructions. A warp whose 8 lanes are all in range executes 22 warp-instructions (3 `S2R`, `MAD`, `S2R`, `LDW`, `SLT`, `SSY`, `BZ`, 3 `LDW`, `SHLI`, `ADD`, `LDW`, `ADD`, `LDW`, `FADD`, `ADD`, `STW`, `SYNC`, `EXIT`). For $n = 2^{20}$ elements that is $2^{17}$ warps × 22 = 2.9 million warp-instructions. At one issue per cycle per core across 4 cores, issuing alone takes at least 721,000 cycles = 7.2 ms. Moving 12 MiB at 1.3 GB/s takes 9.7 ms. The two are close: on a GPU this small, instruction overhead (address arithmetic, argument loads) is nearly as limiting as bandwidth.

### Matrix multiply

| Version | AI (FLOP/B) | Roofline bound |
|---|---|---|
| Naive (no on-chip reuse) | 0.25 | 0.33 GFLOP/s |
| Tiled, $16 \times 16$ tiles in shared memory | 4 | 5.2 GFLOP/s (memory roof) |
| Tiled, $32 \times 32$ tiles (two tiles = 8 KiB of the 16 KiB) | 8 | 6.4 GFLOP/s (compute roof) |

The roofline says a $32 \times 32$ tiled multiply could reach Ember's full peak. It cannot, and the reason is a ceiling specific to Ember: **one warp-instruction issues per cycle per core**, and only an `FFMA` delivers 16 FLOPs (8 lanes × 2). Every `LDS`, address update or loop branch takes an issue slot that an `FFMA` could have used.

- With $16 \times 16$ tiles and 64 threads, each thread computes a $2 \times 2$ block of outputs. Each step along $k$ needs 2 `LDS` for A, 2 `LDS` for B and 4 `FFMA`: half the issue slots are `FFMA`, so the ceiling is 3.2 GFLOP/s.
- With $32 \times 32$ tiles, each thread computes a $4 \times 4$ block: 8 `LDS` and 16 `FFMA` per step, so two-thirds are `FFMA` and the ceiling is about 4.3 GFLOP/s, before counting loop overhead and tile loads. (It also needs 16 accumulator registers plus 8 operands per thread, close to Ember's 31 usable registers.)

This is the general lesson: **the published peak assumes a perfect instruction mix.** Real kernels live under ceilings set by the instruction mix, and a design that can issue a memory instruction and an FMA in the same cycle (dual issue) raises them. That is a possible Ember v2 change ([Chapter 33](33-toward-silicon.md)).

### Measuring DRAM latency on Ember

The lower dashed bandwidth line in Figure 25.2 assumes a 300 ns round trip from an L1 miss to data returning. That number is an assumption; you should measure it. A **pointer-chasing** microbenchmark does this: each load's address is the value returned by the previous load, so the loads cannot overlap and the time per iteration equals the latency.

```asm
; latency probe. args = [start, iterations, out]
; launch with NUM_WG = 1, WG_SIZE = 8; all lanes follow the same chain.
; The host builds the chain with nodes exactly 4 KiB apart, so every node maps
; to the same line of the 4 KiB direct-mapped L1 and every load misses.
        S2R   r1, %args
        LDW   r2, 0(r1)          ; p = first node
        LDW   r3, 4(r1)          ; iterations (> 0)
        LDW   r4, 8(r1)          ; out
        S2R   r5, %clock         ; t0
loop:   LDW   r2, 0(r2)          ; p = *p  (depends on the previous load)
        ADDI  r3, r3, -1
        BNZ   r3, loop           ; uniform: every lane has the same r3
        S2R   r6, %clock         ; t1
        SUB   r7, r6, r5
        STW   r7, 0(r4)          ; cycles for all iterations
        EXIT
```

Use a large iteration count (say 1,000) so start-up effects are negligible, then divide the stored cycle count by the number of iterations to get the latency in cycles (each iteration also issues an `ADDI` and a `BNZ`, but those overlap with the wait). The branch is uniform because all lanes hold the same counter, so no `SSY`/`SYNC` pair is needed.

## 25.4 Bottleneck types

Every kernel is limited by something. The four main categories:

| Bottleneck | What limits it | Symptoms in a profiler | Typical fixes |
|---|---|---|---|
| **Compute-bound** | Arithmetic pipelines or issue rate | High utilization of one pipe (FMA, matrix unit, special-function); high issue-slot utilization; DRAM throughput well below peak | Use FMA and matrix units; lower precision where acceptable; remove redundant instructions; cheaper math (multiply by reciprocal); better algorithm |
| **Memory-bound** | Bandwidth of DRAM (or of a cache level) | DRAM or L2 throughput near peak; stalls on memory dependency | Move fewer bytes: tiling and reuse, coalescing, narrower types, compression, fusing kernels; better cache locality |
| **Latency-bound** | Waiting on results, with too little independent work to overlap | Neither DRAM nor pipes busy; few eligible warps per cycle; empty issue slots; stalls on memory or on previous results | More independent work in flight: more warps, more independent loads per thread (instruction-level parallelism), prefetching, breaking dependency chains |
| **Occupancy-bound** | Too few resident warps because each uses too many registers, too much shared memory, or the workgroup shape wastes warp slots | Low achieved occupancy with a resource named as the limiter; latency-bound symptoms | Use fewer registers or less shared memory per thread; change workgroup size; or give each thread more independent work instead |

Occupancy-bound is really a cause of latency-bound: latency is hidden by having other warps ready ([Chapter 6](06-latency-hiding-and-scheduling.md)), and occupancy is how many warps there are. But high occupancy is a means, not a goal. A kernel with few warps can still hide latency if each warp has several independent loads or FMAs in flight; Volkov's "Better Performance at Lower Occupancy" (2010) is the classic demonstration.

### Little's law: how much must be in flight

How much parallelism is "enough"? **Little's law** answers it: the amount of work in flight equals throughput times latency. For memory:

$$\text{bytes in flight} = \text{bandwidth} \times \text{latency}$$

**Example.** To sustain 1 TB/s with a 500 ns average memory latency, the GPU must keep $10^{12} \times 500 \times 10^{-9} = 500$ KB of requests outstanding at all times. Spread over 80 compute units, that is about 6.25 KB per compute unit, for example about 49 warps each waiting on a 128-byte load. This is why GPUs keep dozens of warps resident per compute unit and why miss-handling hardware ([Chapter 13](13-load-store-path.md)) has to track many misses at once.

**Ember example.** Ember's L1 allows only one outstanding miss per core. With 4 cores, at most $4 \times 64 = 256$ bytes are in flight. If latency is 300 ns, bandwidth is at most $256 / 300\ \text{ns} \approx 0.85$ GB/s, below the 1.3 GB/s DRAM peak no matter how good the kernel is. That is the dashed bandwidth ceiling in Figure 25.2, and it makes Ember latency-bound for streaming kernels such as `vadd`. A non-blocking cache with at least two outstanding misses per core would lift it.

### Other common limiters

| Limiter | Symptom | Fix |
|---|---|---|
| Divergence | Low SIMD efficiency (average active lanes per instruction well below the warp size) | Reorganize data so neighbouring threads take the same path ([Chapter 5](05-simt-execution.md)) |
| Shared-memory bank conflicts | Extra passes per shared-memory instruction | Pad arrays, change the indexing ([Chapter 12](12-shared-memory-and-caches.md)) |
| Atomic contention | Many lanes updating the same address | Reduce within the workgroup first, then one atomic per workgroup ([Chapter 16](16-synchronization-and-consistency.md)) |
| Barriers | Many warps stalled at a barrier | Balance work between warps; fewer barriers |
| Too few workgroups ("tail effect") | Compute units idle in the last wave | Launch more, smaller workgroups; e.g. 100 workgroups on 80 compute units run in two waves, and the second wave uses only 20 of 80 units |
| Launch and host overhead | Gaps between kernels in a timeline | Batch work, fuse kernels, overlap transfers with compute ([Chapter 22](22-host-interface-and-software-stack.md)) |

A simple decision procedure:

```mermaid
flowchart TD
    A["Measure time, FLOP/s<br/>and DRAM bytes/s"] --> B{"DRAM throughput<br/>near peak?"}
    B -- yes --> M["Memory-bound:<br/>move fewer bytes"]
    B -- no --> C{"A pipe or issue rate<br/>near peak?"}
    C -- yes --> K["Compute-bound:<br/>fewer or cheaper instructions"]
    C -- no --> D{"Few eligible warps,<br/>empty issue slots?"}
    D -- yes --> E{"Occupancy limited<br/>by a resource?"}
    E -- yes --> O["Occupancy-bound:<br/>free registers or shared memory,<br/>or add per-thread parallelism"]
    E -- no --> L["Latency-bound:<br/>more independent work in flight"]
    D -- no --> X["Look elsewhere: divergence,<br/>bank conflicts, barriers,<br/>launch size, host overhead"]
```

*Figure 25.3: A decision procedure for classifying a kernel's bottleneck. Change one thing at a time and measure again after each change.*

## 25.5 Hardware performance counters

Rates like DRAM throughput and occupancy cannot be computed from the outside. They come from **hardware performance counters**: counters built into the chip that increment on specific events.

### How counters work

1. **Events.** Units produce one-bit (or small) event signals: an instruction issued, an L1 miss, 32 bytes read from DRAM, a cycle in which a warp was stalled for a given reason.
2. **Counter blocks.** Each unit (each compute unit, each L2 slice, each memory controller) has a small number of physical counters. A multiplexer selects which events they count. Because there are far more possible events than counters, a profiler that wants 100 metrics may need to **replay** the kernel many times, collecting a different subset each time (NVIDIA Nsight Compute, for example, does this automatically).
3. **Aggregation.** Software sums per-unit counts over the chip and divides by elapsed cycles or by other counts to produce **metrics**.
4. **Sampling.** Some tools also sample: every N cycles they record a warp's program counter and state. This attributes stalls to individual instructions in the source, which counting alone cannot do.

Counters cost little area but must be designed in from the start: once silicon exists, you cannot add a counter for an event no one thought to expose.

### What common metrics mean

Each vendor names things differently, but most metrics fall into a few families:

| Metric (generic) | Definition | What it tells you |
|---|---|---|
| Duration, cycles | Elapsed time or clock cycles of the kernel | The thing you are trying to reduce |
| Achieved occupancy | Average resident warps per cycle ÷ maximum warps per compute unit | Whether enough warps are present to hide latency; compare with **theoretical occupancy** (the maximum allowed by registers, shared memory and workgroup size) |
| Issue-slot utilization | Fraction of cycles in which a scheduler issued an instruction | Low means the scheduler often had nothing ready |
| Eligible warps per cycle | Average number of warps ready to issue | Below about 1 means frequent empty issue slots |
| Pipe utilization | Fraction of peak throughput used by each execution pipeline (FMA, integer, load/store, special-function, matrix) | Which unit, if any, is saturated |
| SIMD efficiency | Average active lanes per issued instruction ÷ warp size | Cost of divergence and partial warps |
| Memory throughput | Bytes per second at DRAM, L2 and L1, as % of each level's peak | Whether the kernel is bandwidth-bound and at which level |
| Cache hit rate | Hits ÷ accesses for L1 and L2 | Reuse; but check whether the tool counts per request or per line or sector, as definitions differ |
| Coalescing efficiency | Bytes requested by lanes ÷ bytes actually transferred | Wasted bandwidth from scattered access |
| Bank conflicts | Extra shared-memory passes per request | Serialization in shared memory |
| Stall reasons | For warps that could not issue, why: waiting on memory, waiting on a previous arithmetic result, at a barrier, instruction fetch miss, pipe busy, or "not selected" (ready, but another warp won) | Where the time goes |

![Figure 25.4: Cycle-by-cycle warp states for one warp scheduler, and the metrics a profiler derives from them](images/ch25-issue-slots.svg)

*Figure 25.4: Four warps on one scheduler for 16 cycles. In cycles 7–9 and 11 no warp is ready, so the issue slot is empty. Over all 64 warp-cycles, 52% are spent waiting on memory: a latency-bound pattern that more resident warps or more independent loads per warp would improve.*

"Not selected" is a healthy stall: the warp was ready but the scheduler issued another one, so the issue slot was used. Unhealthy kernels show empty issue slots together with a dominant stall reason. Vendor tools use their own names. NVIDIA's Nsight Compute, for example, calls a wait on a global-memory result a "long scoreboard" stall and a wait on a fixed-latency arithmetic result a "wait" stall.

### Profilers

| Vendor | Kernel-level analysis | System timeline | Graphics frames |
|---|---|---|---|
| NVIDIA | Nsight Compute | Nsight Systems | Nsight Graphics |
| AMD | rocprof; ROCm Compute Profiler (formerly Omniperf) | ROCm Systems Profiler (formerly Omnitrace) | Radeon GPU Profiler (RGP) |
| Intel | VTune Profiler (GPU analyses) | VTune Profiler | Graphics Performance Analyzers (GPA) |
| Apple | Xcode Metal debugger with GPU counters | Instruments (Metal System Trace) | Xcode Metal frame capture |
| Cross-vendor | — | — | RenderDoc (frame capture and debugging); PIX for Direct3D 12 on Windows |

For mobile GPUs, Arm's Streamline (for Mali) and Qualcomm's Snapdragon Profiler (for Adreno) play the same roles.

Work from the outside in. First use a **timeline** (system-level) tool to see whether the GPU is even busy: gaps between kernels, host-to-device copies and CPU-side stalls are often bigger than any kernel inefficiency. Then take the few kernels that dominate the time into a **kernel-level** tool, place them on a roofline, and use the stall reasons and memory metrics to classify the bottleneck.

## 25.6 Simulators and analytical models

Counters only exist for chips that already exist. To decide how many warps per core, how big a cache or how many memory channels a *new* GPU should have, architects use models and simulators.

![Figure 25.5: The spectrum of performance models from envelope math to silicon](images/ch25-modeling-spectrum.svg)

*Figure 25.5: From back-of-the-envelope math to real hardware. Methods on the left are fast and available early but approximate; methods on the right are faithful but slow or available only late.*

### Analytical models

An **analytical model** predicts performance from equations. The roofline is one. Little's law gives another: required warps = latency × issue rate ÷ independent instructions per warp. Hong and Kim (2009) built a fuller GPU model around two quantities: how many warps' memory requests can overlap (memory warp parallelism) and how much computation is available to cover them. Occupancy calculators, which compute theoretical occupancy from register, shared-memory and workgroup-size limits, are simple analytical models too. These models run instantly and explain *why*, which makes them ideal for early design-space exploration, but they miss second-order effects such as cache conflicts and DRAM row-buffer behaviour.

### Simulators

A **functional simulator** executes the instruction set and produces correct results but has no notion of time. Ember's `ember_sim.py` ([Chapter 31](31-software-for-our-gpu.md)) is one: it tells you whether a kernel is right and how many instructions each warp executes.

A **cycle-level (timing) simulator** models pipelines, schedulers, caches, interconnect and DRAM cycle by cycle, and reports cycles and stall breakdowns for hardware that does not exist yet. The main open-source GPU simulators:

| Simulator | What it models | Notes |
|---|---|---|
| GPGPU-Sim (Bakhoda et al., 2009) | NVIDIA-like compute units running CUDA (PTX) programs | The classic academic GPU simulator; paired with power models (GPUWattch, later AccelWattch) |
| Accel-Sim (Khairy et al., 2020) | A modernized GPGPU-Sim timing model | Can be driven by instruction traces captured on real NVIDIA GPUs, and comes with tools to correlate results against hardware counters |
| gem5 GPU model | AMD GCN3 / Vega-style compute units inside the gem5 system simulator | Simulates CPU and GPU together, useful for shared-memory and system-level questions |
| MGPUSim (Sun et al., 2019) | AMD GCN3-style GPUs, including multi-GPU systems | Written in Go, designed for parallel simulation |
| Multi2Sim (Ubal et al., 2012) | Heterogeneous CPU–GPU systems with older AMD GPU ISAs | Earlier framework; still useful for learning |

Two cautions. First, simulators are slow: they run many orders of magnitude slower than real hardware, so studies use reduced inputs or simulate representative slices of a workload. Second, a simulator is only as good as its validation. Errors of tens of percent on individual kernels are common even in well-calibrated simulators, so trust trends (design A beats design B by about this much) more than absolute numbers.

Below the cycle-level simulator sits **RTL simulation** (Verilator or Icarus Verilog running the actual hardware description, [Chapter 26](26-hardware-design-methodology.md)), which is exact but slower still, and then FPGA prototypes and silicon. A design flow uses all of them: envelope math to rule out bad ideas, a model or simulator to choose parameters, RTL to build, and the FPGA to measure.

## 25.7 Design Notes for Ember

Ember v1 exposes two timing facilities: the CYCLES control register (offset 0x18), which holds the cycle count of the last kernel, and the `%clock` special register (number 8), which returns the low 32 bits of a core's cycle counter inside a kernel. At 100 MHz a 32-bit cycle count wraps after $2^{32} / 10^8 \approx 43$ s, which is plenty for a kernel. With these, you can compute GFLOP/s from a known FLOP count, measure latencies with microbenchmarks like the one in 25.3, and compare RTL cycle counts against a model.

What v1 cannot tell you is *why* a kernel is slow. A **performance counter block** is a natural v2 extension ([Chapter 33](33-toward-silicon.md)). The proposal below is not part of the v1 specification; it uses offsets after v1's last register (CONFIG at 0x20).

| Offset | Counter (per core, selected by PERF_CTRL[11:8]) | Lets you compute |
|---|---|---|
| 0x40 | PERF_CTRL: bit0 enable, bit1 clear, [11:8] core select | — |
| 0x44 | INSTR_ISSUED (warp-instructions) | Issue-slot utilization = INSTR_ISSUED / CYCLES |
| 0x48 | ACTIVE_LANES (sum over issued instructions) | SIMD efficiency = ACTIVE_LANES / (8 × INSTR_ISSUED) |
| 0x4C | FP_OPS (lane FP operations, FFMA counted twice) | Achieved FLOP/s |
| 0x50 | NO_ISSUE_SCOREBOARD | Cycles lost to dependencies |
| 0x54 | NO_ISSUE_UNIT_BUSY | Cycles lost to a busy LSU or FPU |
| 0x58 | NO_ISSUE_BARRIER | Cycles lost at barriers |
| 0x5C | NO_ISSUE_FETCH (instruction buffers empty, e.g. I-cache miss) | Front-end stalls |
| 0x60 | NO_ISSUE_EMPTY (no resident warp) | Load imbalance, tail effects |
| 0x64 | DCACHE_HITS / 0x68 DCACHE_MISSES | L1 hit rate |
| 0x6C | SHMEM_EXTRA_PASSES | Bank-conflict cost |
| 0x70 | DRAM_BYTES (chip-wide, read + write) | Achieved bandwidth and measured AI |

Attribute each cycle without an issue to exactly one reason, using a fixed priority, so that INSTR_ISSUED plus the five NO_ISSUE counters equals the core's cycle count. Register each event signal for one cycle before it reaches its counter, so the counters never lengthen a critical timing path. About a dozen 32-bit counters per core cost a few hundred flip-flops: tiny next to the register file.

## Key Takeaways

- Time GPU work with GPU-side timestamps, after warm-up, at known clocks, over repeated runs; then convert times into FLOP/s and bytes/s as a percentage of peak.
- The roofline bounds a kernel's rate by $\min(P_{\text{peak}}, B \times \text{AI})$; the ridge point $P_{\text{peak}}/B$ separates memory-bound from compute-bound kernels.
- Real machines have lower ceilings under the roofs: missing FMA, instruction mix, too few requests in flight. On Ember, single issue per cycle caps a tiled matrix multiply well below 6.4 GFLOP/s.
- The four main bottlenecks are compute, memory bandwidth, latency and occupancy; Little's law (bytes in flight = bandwidth × latency) tells you how much parallelism is needed to avoid being latency-bound.
- Performance counters count hardware events; profilers turn them into metrics such as achieved occupancy, issue-slot utilization, memory throughput, hit rates and stall reasons. Start with a timeline, then analyse the top kernels.
- Analytical models and simulators (GPGPU-Sim, Accel-Sim, gem5, MGPUSim) let architects evaluate designs before hardware exists; trust their trends more than their absolute numbers.
- Plan performance counters into a design from the start; Ember's v1 has a cycle counter, and a counter block is a cheap v2 addition.

## Check Your Understanding

1. A GPU has 30 TFLOP/s peak FP32 and 1.5 TB/s of DRAM bandwidth. A kernel performs 10 FLOPs for every 4 bytes of DRAM traffic. What is its roofline bound, and is it memory- or compute-bound?
   <details><summary>Answer</summary>

   The ridge point is $30 / 1.5 = 20$ FLOP/B. The kernel's AI is $10 / 4 = 2.5$ FLOP/B, left of the ridge, so it is memory-bound. Its bound is $1.5\ \text{TB/s} \times 2.5 = 3.75$ TFLOP/s, 12.5% of peak.

   </details>

2. On Ember, SAXPY (`y[i] = a*x[i] + y[i]`, one `FFMA` per element) replaces vadd's `FADD`. What is its arithmetic intensity and roofline bound?
   <details><summary>Answer</summary>

   It loads x[i] and y[i] and stores y[i]: 12 bytes. An FFMA counts as 2 FLOPs, so AI = 2/12 ≈ 0.167 FLOP/B. Bound: $1.3 \times 0.167 \approx 0.22$ GFLOP/s, about 3.4% of Ember's peak. It is still deeply memory-bound.

   </details>

3. Your pointer-chasing probe measures a 40-cycle (400 ns) DRAM latency on Ember. What bandwidth can Ember's four blocking L1 caches sustain, and how many misses per core would need to be in flight to reach the 1.3 GB/s peak?
   <details><summary>Answer</summary>

   With one 64-byte miss per core: $4 \times 64\ \text{B} / 400\ \text{ns} = 0.64$ GB/s. By Little's law, 1.3 GB/s needs $1.3 \times 10^9 \times 400 \times 10^{-9} = 520$ bytes in flight, about 8.1 lines, so a bit more than 2 outstanding misses per core (2 per core gives 512 bytes, 1.28 GB/s, about 98% of peak).

   </details>

4. A profiler reports: DRAM throughput 20% of peak, issue-slot utilization 15%, top stall reason "waiting on memory", achieved occupancy 25%, with registers named as the occupancy limiter. Classify the bottleneck and suggest two fixes.
   <details><summary>Answer</summary>

   Neither bandwidth nor compute is saturated, the scheduler is mostly idle and warps wait on memory: the kernel is latency-bound, and the cause is low occupancy due to register usage (occupancy-bound). Fixes: reduce registers per thread (simplify code, limit unrolling, ask the compiler for a register cap) so more warps fit; or increase independent work per warp (issue several loads before using any of them) so fewer warps suffice.

   </details>

5. A kernel launches 100 workgroups on a GPU with 80 compute units, each running one workgroup at a time, and all workgroups take equal time. What fraction of the compute units' capacity is used?
   <details><summary>Answer</summary>

   It runs in two waves: 80 workgroups, then 20. Capacity over the two waves is $2 \times 80 = 160$ workgroup slots, of which 100 are used: 62.5%. Launching smaller workgroups (more of them) or sizing the grid to a multiple of the number of units reduces this tail effect.

   </details>

6. Why do kernel profilers often run your kernel many times, and what does that imply about the kernels you profile?
   <details><summary>Answer</summary>

   Each unit has only a few physical counters, and a full set of metrics needs far more events than can be counted at once. The profiler replays the kernel, counting a different subset each time. This means the kernel must produce the same work on every replay (profilers save and restore memory between passes for this), and that profiling takes much longer than a normal run.

   </details>

## Further Reading

- Samuel Williams, Andrew Waterman and David Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures", Communications of the ACM, 2009.
- Sunpyo Hong and Hyesoon Kim, "An Analytical Model for a GPU Architecture with Memory-level and Thread-level Parallelism Awareness", ISCA 2009.
- Vasily Volkov, "Better Performance at Lower Occupancy", GPU Technology Conference (GTC), 2010.
- Ali Bakhoda, George L. Yuan, Wilson W. L. Fung, Henry Wong and Tor M. Aamodt, "Analyzing CUDA Workloads Using a Detailed GPU Simulator", ISPASS 2009.
- Mahmoud Khairy, Zhesheng Shen, Tor M. Aamodt and Timothy G. Rogers, "Accel-Sim: An Extensible Simulation Framework for Validated GPU Modeling", ISCA 2020.

---

[← Previous: Power, Clocks and Thermals](24-power-clocks-thermals.md) · [Index](README.md) · [Next: Hardware Design Methodology →](26-hardware-design-methodology.md)
