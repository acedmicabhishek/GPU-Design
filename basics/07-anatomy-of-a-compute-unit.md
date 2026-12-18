# Chapter 7: Anatomy of a Compute Unit

> **Part III: Inside the Compute Core** · [← Previous: Latency Hiding and Scheduling](06-latency-hiding-and-scheduling.md) · [Index](README.md) · [Next: Instruction Set Architecture →](08-instruction-set-architecture.md)

A GPU chip is mostly copies of one block. NVIDIA calls it a streaming multiprocessor, AMD a compute unit, Intel an Xe-core, Apple a GPU core. Every warp (AMD: wavefront; Vulkan and OpenCL: subgroup; Metal: SIMD-group), every scheduling decision and every arithmetic instruction from Part II happens inside one of these blocks. This chapter opens one up, names the parts, and follows a single instruction through them. It is the map for the rest of Part III. Chapters 8 to 10 zoom in on the instruction set, the arithmetic units and the register file, and Part VII builds this block for real as Ember's core.

**What you'll learn**
- What a compute unit is and why a GPU is built from many identical ones
- The front end: instruction cache, fetch, decode and per-warp instruction buffers
- The back end: scheduler, dispatch, register file, vector lanes, special function units, matrix units, load/store and texture units
- How the NVIDIA SM, AMD CU and WGP, Intel Xe-core and Apple GPU core map onto one generic diagram
- What happens to one instruction, cycle by cycle, from fetch to writeback
- How Ember's six-stage core is organized

---

## 7.1 One Idea, Many Names

In [Chapter 1](01-why-gpus-exist.md) we saw that a GPU spends its transistors on many simple lanes rather than a few clever cores. Those lanes are not scattered across the chip one by one. They are grouped into **compute units**: self-contained blocks that each hold the state of many warps, schedule them, and execute their instructions. A chip is then built by placing many compute units side by side and connecting them to a shared L2 cache and memory controllers ([Chapter 21](21-chip-level-organization.md)).

Vendors use different names for this block:

| Generic term | NVIDIA | AMD | Intel | Apple | Arm (Mali) |
|---|---|---|---|---|---|
| compute unit | Streaming Multiprocessor (SM) | Compute Unit (CU); in RDNA, two CUs pair into a Workgroup Processor (WGP) | Xe-core (older generations: a subslice of Execution Units) | GPU core | shader core |

The rest of this book uses **compute unit** for all of them.

Why build a GPU this way? Three reasons:

1. **Design once, copy many times.** Designing and verifying one compute unit is a large job; repeating it 8, 40 or 132 times is cheap, and the same design serves small and large chips.
2. **Locality.** A workgroup (CUDA: thread block; Metal: threadgroup) runs entirely inside one compute unit ([Chapter 4](04-gpu-programming-models.md)), so its shared-memory traffic and barriers stay on short, fast wires.
3. **Yield.** A defect in one compute unit can be handled by switching that unit off. NVIDIA's A100, for example, enables 108 of the 128 SMs on its GA100 die.

A compute unit has the parts any processor needs (fetch, decode, registers, ALUs, a path to memory), but it keeps dozens of warps resident at once, and almost all of its area goes to registers, lanes and on-chip memory rather than to prediction and speculation.

## 7.2 The Generic Block Diagram

Figure 7.1 shows a compute unit with no vendor's name on it. Every real design has these parts, arranged differently and in different numbers.

![Figure 7.1: Block diagram of a generic GPU compute unit](images/ch07-generic-compute-unit.svg)

*Figure 7.1: A generic compute unit. Instructions flow top to bottom: the front end supplies decoded instructions, the scheduler picks a ready warp, the register file supplies operands, an execution unit computes, and results return to the register file. Memory instructions continue to shared memory and the L1 cache.*

Read the figure as five bands:

| Band | Blocks | Job |
|---|---|---|
| Front end | instruction cache, fetch, decode, instruction buffer | turn program counters into decoded instructions, a few per warp |
| Issue | warp scheduler, scoreboard, dispatch | choose one ready warp-instruction per cycle and send it to a unit |
| Operands | register file | read the source registers for all lanes of the warp |
| Execute | vector lanes, SFU, matrix unit, load/store unit, texture unit | do the work |
| Memory | shared memory, L1 data/texture cache, path to L2 | hold data close to the lanes |

The arrows matter as much as the boxes. A compute unit is a pipeline: in a steady state, every band works on a different instruction (often from a different warp) in the same cycle.

## 7.3 The Front End

The front end's job is to keep a decoded instruction waiting for every warp that might be able to issue. If the scheduler looks at its warps and finds none with an instruction ready, an issue slot is wasted no matter how many lanes the unit has.

### 7.3.1 Instruction cache

Instructions live in global memory like any other data. A compute unit reads them through an **instruction cache** (I-cache). GPU kernels are usually small, a few kilobytes to a few tens of kilobytes, and every warp of a kernel runs the same code. So one copy of the hot loop in the I-cache serves all warps and the hit rate is very high.

Real designs often use two levels: a tiny cache (sometimes called L0) next to each scheduler, backed by a larger L1 instruction cache for the whole unit. AMD's GCN went the other way and shared one instruction cache among several neighbouring compute units, because they run the same kernels.

### 7.3.2 Fetch

Each warp has its own program counter (PC). The **fetch** stage picks a warp, reads the instruction (or a small aligned group of instructions) at that warp's PC from the I-cache, and advances the PC.

A simple rule works well: fetch for a warp whose instruction buffer has room, taking turns round-robin. Fetch only has to stay a little ahead of the scheduler.

Notice what is missing: a branch predictor. A GPU simply stops fetching for a warp until its branch is resolved and fetches for other warps meanwhile. Thread-level parallelism replaces speculation, as [Chapter 6](06-latency-hiding-and-scheduling.md) described for memory latency.

### 7.3.3 Decode

**Decode** turns the instruction bits into control signals:

- which unit executes it (integer, floating point, special function, memory, branch)
- which registers it reads and writes, and whether it has an immediate value
- its latency class, so the scheduler knows when the result will appear
- flags such as "this instruction ends the kernel" or "this is a barrier"

GPU decoders are simpler than x86 decoders. Most GPU instruction sets use one or two fixed instruction lengths, and the compiler has already done the hard work of choosing and ordering instructions ([Chapter 8](08-instruction-set-architecture.md)).

### 7.3.4 Instruction buffer

Decoded instructions wait in a small **instruction buffer**, one to a few entries per warp, so fetch and decode can run ahead of the scheduler. The scheduler looks only at the oldest buffered instruction of each warp, because a warp's instructions issue in program order. The entries are per warp so that a stalled warp (waiting on a load) never blocks the others, as it would in one shared queue.

## 7.4 Issue: Scheduler and Dispatch

The **warp scheduler** was the subject of [Chapter 6](06-latency-hiding-and-scheduling.md). Each cycle it looks at the head instruction of every warp it owns and picks one that is ready:

- the **scoreboard** says none of its source or destination registers has a write still in flight
- the execution unit it needs can accept a new instruction this cycle
- the warp is not waiting at a barrier

The **dispatch** logic then sends the chosen instruction to its unit. Two details here shape the hardware.

**Execution width can be smaller than the warp.** If a warp has 32 threads and the unit has 16 lanes, one warp-instruction occupies that unit for 2 cycles. AMD's GCN took this to its logical end: a 64-thread wave runs on a 16-lane SIMD unit over 4 cycles. The scheduler then only needs to issue to each SIMD unit once every 4 cycles, and it round-robins among four SIMD units, so the whole compute unit still starts one vector instruction per cycle. Slower units such as special function units often have only a quarter as many lanes as the main ALUs, so each of their instructions takes several cycles.

**Results must not collide.** If the integer ALU takes 1 cycle and the floating-point unit takes 4, an FP instruction issued at cycle 10 and an integer instruction issued at cycle 13 would both write back at cycle 14. A design either gives the register file enough write ports for this, or has dispatch reserve a writeback slot and delay any instruction whose slot is taken. Ember uses the second approach (Section 7.11).

Most compute units have several schedulers, each with its own warps, register file and lanes. Section 7.8 shows why.

## 7.5 Operands: The Register File

Once an instruction is issued, its source operands are read from the **register file**. Every thread has its own registers, so for a warp of 32 threads a register like `r2` is really 32 values, one per lane.

The bandwidth this needs is startling. A fused multiply-add on a 32-thread warp reads three source registers and writes one:

$$3 \times 32 \text{ lanes} \times 4 \text{ bytes} = 384 \text{ bytes read per instruction}$$

A compute unit with four schedulers, each issuing one such instruction per cycle at an illustrative 1.5 GHz, reads

$$4 \times 384 \text{ B} \times 1.5 \times 10^{9}/\text{s} \approx 2.3 \text{ TB/s}$$

from its register file. That is comparable to the DRAM bandwidth of an entire high-end GPU, and it is needed in every compute unit. The register file is also large, because it holds the registers of every resident warp at once: 256 KB per compute unit is common. Making a structure that is both that large and that fast is the subject of [Chapter 10](10-register-file-design.md). The short version: it is split into banks, and small buffers called **operand collectors** gather each instruction's operands over a few cycles.

## 7.6 The Execution Units

The execution band holds several kinds of units with different widths, latencies and costs. Table 7.1 summarizes them; the numbers are illustrative, chosen to show typical ratios.

*Table 7.1: Typical execution units in a compute unit (illustrative numbers)*

| Unit | Executes | Lanes relative to main ALU | Typical latency |
|---|---|---|---|
| Vector ALU lanes | integer add, logic, shifts, compares; FP32 add, multiply, FMA | 1× (the reference) | about 4–6 cycles for FP32, less for simple integer ops |
| FP64 lanes | double-precision arithmetic | from 1/2× on data-center parts to 1/32× or less on gaming parts | similar to FP32 or longer |
| Special function unit (SFU) | reciprocal, reciprocal square root, sine, cosine, exp2, log2 | often 1/4× or less | longer than FP32 |
| Matrix unit | small matrix multiply-accumulate on FP16, BF16, INT8 and similar | measured in multiply-adds per cycle, not lanes | several to tens of cycles |
| Load/store unit | loads, stores, atomics to shared and global memory | address generation for all lanes | tens of cycles (shared memory) to hundreds (DRAM) |
| Texture unit | filtered image reads | fixed-function | hundreds of cycles (it reaches memory) |
| Branch unit | branches, mask and PC updates | one per warp-instruction | a few cycles |

### 7.6.1 Vector ALU lanes

These are the lanes the marketing slides count. Each lane has an integer ALU and a floating-point unit that can do a fused multiply-add (FMA) every cycle, so a lane delivers 2 floating-point operations (FLOP) per cycle. Some designs split integer and floating-point lanes into separate pipelines so that an integer address calculation and an FP multiply from different warps can run at the same time. [Chapter 9](09-execution-units-and-number-formats.md) opens up these datapaths.

### 7.6.2 Special function units

Functions such as $\sin x$, $2^x$ and $1/\sqrt{x}$ are needed often in graphics and machine learning, but not every instruction. Building them into every lane would waste area, so they live in a smaller **special function unit** (SFU) with fewer lanes. A warp-instruction on an 8-lane SFU takes 4 cycles for 32 threads, but since SFU instructions are a small fraction of the mix, the main lanes keep busy with other warps meanwhile.

### 7.6.3 Matrix units

Since NVIDIA's Volta (2017), most GPUs aimed at machine learning include **matrix units** (NVIDIA Tensor Cores, AMD Matrix Cores, Intel XMX engines). One matrix instruction has the whole warp cooperate on a small matrix product such as $D = A \times B + C$ for 16×16 tiles. A matrix unit does many more multiply-adds per cycle than the vector lanes because it reuses each loaded operand many times inside the unit. [Chapter 9](09-execution-units-and-number-formats.md) explains how.

### 7.6.4 Load/store unit

The **load/store unit** (LSU) handles every instruction that touches memory. For a warp-instruction it:

1. computes one address per active lane (base register plus offset)
2. decides which memory space it targets: shared memory, global memory, or others
3. merges lane addresses that fall in the same cache line or the same shared-memory word, a step called **coalescing** ([Chapter 13](13-load-store-path.md))
4. sends the resulting requests to shared memory or the L1 cache, and later writes the returned data into the destination register of each lane

Step 4 can take hundreds of cycles. The LSU does not hold up the pipeline in the meantime. The scoreboard marks the destination register as pending, the warp's later independent instructions can still issue, and other warps keep the lanes busy.

### 7.6.5 Texture unit

Graphics shaders read images through **texture units**, which compute texel addresses from floating-point coordinates, fetch neighbouring texels, decompress them and blend them (filtering) in fixed-function hardware. Compute kernels use them too, for image reads with hardware interpolation. Texture units have their own cache path, usually shared with or next to the L1 data cache. [Chapter 18](18-fixed-function-graphics-hardware.md) covers them in detail.

### 7.6.6 Branch unit

Branches, jumps, barriers and the "end of kernel" instruction go to a small control unit that updates the warp's PC and active mask, and manages divergence state such as a SIMT stack ([Chapter 5](05-simt-execution.md)). Its results go back to the front end, not to the register file.

## 7.7 Memory Inside the Compute Unit

The last band holds on-chip memory shared by all warps in the unit:

- **Shared memory** (CUDA shared memory, AMD LDS, Intel SLM, Metal threadgroup memory; OpenCL calls it "local memory") is a software-managed scratchpad. Each workgroup gets a slice, and its threads exchange data through it.
- The **L1 data cache** caches global memory. It is often combined with the texture cache.
- Some designs add a **constant cache** or **scalar data cache** for values that are the same in every lane, such as kernel arguments.

Some designs build shared memory and the L1 data cache from one SRAM array and let the driver choose the split per kernel. NVIDIA has done this since Volta: its V100, A100 and H100 SMs have 128 KB, 192 KB and 256 KB of combined L1 data cache and shared memory. AMD's GCN kept them separate: 64 KB of LDS and a 16 KB L1 cache per compute unit. Part IV ([Chapter 11](11-memory-hierarchy-overview.md) onward) covers these memories in depth.

## 7.8 How Real Designs Map onto the Generic Diagram

All the vendors build the same blocks. The main difference is how they **partition** the unit: how many schedulers there are, how many lanes each feeds, and which parts are shared. Figure 7.2 shows four layouts.

![Figure 7.2: NVIDIA SM, AMD GCN CU, AMD RDNA WGP and Intel Xe-core](images/ch07-vendor-compute-units.svg)

*Figure 7.2: Four real compute units drawn in the style of Figure 7.1, simplified and not to scale. Each is split into partitions that have their own scheduler, registers and lanes, around shared memory and caches.*

### 7.8.1 NVIDIA SM (Volta, Ampere, Hopper)

Since Volta, the SM is split into four **processing blocks** (also called partitions or sub-cores). Each has its own small L0 instruction cache, one warp scheduler that issues one warp-instruction per cycle, a 64 KB register file (16,384 32-bit registers), integer and FP32 lanes, tensor core(s), load/store and SFU lanes. The four blocks share an L1 instruction cache, the combined L1 data cache and shared memory, and four texture units. The register files add up to 256 KB per SM, and an SM holds up to 64 warps (2,048 threads) in these generations.

Lane counts changed between generations: a V100 or A100 SM has 64 FP32 lanes, while the H100 SM has 128.

### 7.8.2 AMD GCN compute unit

The GCN CU (2012 onward, still the basis of AMD's CDNA data-center designs) has four **SIMD16** vector units, each with its own 64 KB vector register file (VGPRs), plus one **scalar unit** with its own scalar registers (SGPRs). A wave of 64 threads executes one instruction on a SIMD16 over 4 cycles. Each SIMD holds up to 10 waves.

The scalar unit is AMD's distinctive feature. Values that are the same for every thread in a wave (a loop counter, a base pointer, a kernel argument) are computed once on the scalar unit instead of 64 times on the vector lanes. [Chapter 8](08-instruction-set-architecture.md) shows how the instruction set exposes this.

### 7.8.3 AMD RDNA workgroup processor

RDNA (2019 onward, AMD's gaming GPUs) narrowed the SIMDs to 32 lanes and made the 32-thread wave native, so one wave32 instruction executes in a single pass rather than four. Each **SIMD32** has its own scheduler and register file. Two SIMD32s form a CU, and two CUs pair into a **workgroup processor** (WGP) that shares 128 KB of LDS and an instruction cache. A workgroup can then be spread over all four SIMDs of a WGP. RDNA still supports wave64 for code that benefits from it.

The change from GCN to RDNA is a good example of a trade-off this book returns to often. Wide warps over many cycles (GCN) give simple, efficient issue but suffer more from divergence and need more threads to fill the machine. Narrow warps in a single pass (RDNA) respond faster and diverge less, at the cost of more scheduler hardware per lane.

### 7.8.4 Intel Xe-core

An Intel Xe-core in the Xe-HPG generation (Arc A-series) contains 16 **vector engines** (XVEs), each 8 FP32 lanes wide, and 16 **XMX** matrix engines, around 192 KB of combined L1 cache and shared local memory. Each vector engine holds several hardware threads, and each thread has its own register file. The Intel compiler chooses a SIMD width (8, 16 or 32) per kernel; a hardware thread then runs instructions of that width, so a SIMD16 instruction takes two passes through an 8-lane engine. In the terms of this book, an Intel hardware thread executing SIMD16 code is one 16-thread warp. Intel's newer Xe2 generation uses fewer, wider (16-lane) vector engines per Xe-core.

### 7.8.5 Apple GPU core

Apple publishes much less detail. What is public: Apple's M1 GPU has 8 cores and 1,024 ALUs, so 128 FP32 ALUs per core, and Metal reports a SIMD-group (warp) width of 32. Public reverse-engineering work describes each core as several 32-wide SIMD pipelines, each with its own scheduler, sharing threadgroup and tile memory. Apple's M3 generation added what Apple calls Dynamic Caching, which allocates on-chip memory for registers, threadgroup memory and caches as a kernel runs instead of reserving a fixed worst-case amount at launch.

### 7.8.6 The pattern

| Design | Partitions (schedulers) | FP32 lanes per partition | FP32 lanes per unit | Warp width |
|---|---|---|---|---|
| NVIDIA V100 / A100 SM | 4 | 16 | 64 | 32 |
| NVIDIA H100 SM | 4 | 32 | 128 | 32 |
| AMD GCN CU | 4 SIMD16 (shared issue logic) | 16 | 64 | 64 |
| AMD RDNA WGP | 4 SIMD32 | 32 | 128 | 32 (or 64) |
| Intel Xe-HPG Xe-core | 16 vector engines | 8 | 128 | 8, 16 or 32 (compiler's choice) |
| Apple M1 GPU core | not published | not published | 128 | 32 |

Why does everyone partition? Because the cost of a scheduler and a register file grows faster than linearly with the number of lanes they serve. A register file that feeds 128 lanes with three operands each needs wide, many-ported SRAM and long wires. Four register files that each feed 32 lanes are smaller in total, faster and use less energy per access. Partitioning keeps each scheduler simple and each wire short. The price is that the warps of one partition can only use that partition's lanes, so the workload must be spread evenly across partitions.

Shared memory, the L1 cache and the texture units stay shared at the compute-unit level because a workgroup's threads, which may be spread over all partitions, must see the same shared memory.

## 7.9 Following One Instruction

Now follow one instruction through a generic compute unit. Suppose a kernel contains the line `y = a * x + y`, written in OpenCL C as `y = fma(a, x, y);` or in CUDA as `y = fmaf(a, x, y);`. The compiler turns it into one fused multiply-add instruction. In a generic register-based notation:

```text
FFMA r5, r1, r2, r3      ; r5 = r1 * r2 + r3, per thread
```

Here `r2` holds `x`, which an earlier load instruction is still fetching from memory. Figure 7.3 shows the timeline with illustrative cycle counts.

![Figure 7.3: Timeline of one FFMA instruction](images/ch07-instruction-journey.svg)

*Figure 7.3: One FFMA from warp 3. It is fetched and decoded early, then waits in the instruction buffer until the load that produces r2 completes. Meanwhile the scheduler issues instructions from other warps every cycle. After issue it reads registers, spends four cycles in the FP pipeline, and writes back.*

1. **Fetch (cycle 1).** The fetch stage sees that warp 3's instruction buffer is empty, reads the instruction at warp 3's PC from the I-cache, and advances the PC by one instruction.
2. **Decode (cycle 2).** The decoder finds: FP unit, sources `r1`, `r2`, `r3`, destination `r5`, latency 4. It places the decoded instruction in warp 3's buffer.
3. **Wait (cycles 3–7).** The scheduler checks warp 3 every cycle. The scoreboard shows `r2` pending, because the earlier load has not returned. Warp 3 is not ready, so the scheduler picks other warps: the issue slot is never idle. This is latency hiding at work.
4. **Load returns (end of cycle 7).** The load data is written into `r2` for every lane, and the scoreboard clears `r2`'s pending bit.
5. **Issue (cycle 8).** Warp 3 is now ready: no pending sources or destination, the FP unit is free, no barrier. The scheduler picks it, sets `r5` pending in the scoreboard, and dispatch reserves the FP unit's writeback slot four cycles later.
6. **Register read (cycle 9).** `r1`, `r2` and `r3` are read for all 32 lanes, 384 bytes in total.
7. **Execute (cycles 10–13).** Each lane computes `r1 * r2 + r3` with a single rounding. The four pipeline stages are roughly: multiply mantissas, align and add, normalize, round ([Chapter 9](09-execution-units-and-number-formats.md)). Lanes that are masked off by divergence do the work but will not write.
8. **Writeback (cycle 14).** The result is written into `r5` for every active lane and `r5`'s pending bit is cleared. Any later instruction of warp 3 that reads `r5` can now issue.

The instruction spent more cycles waiting than working, and that was fine: other warps used the issue slot every cycle. And all the unit had to track for warp 3 was a PC, a buffered instruction and a few scoreboard bits. That small per-warp state is what lets one compute unit hold dozens of warps.

## 7.10 Design Trade-offs

A compute unit designer makes a handful of big decisions. Table 7.2 lists them with the trade-off each one involves.

*Table 7.2: Major design choices for a compute unit*

| Choice | Bigger or more | Smaller or fewer |
|---|---|---|
| Lanes per compute unit | more peak throughput per unit, better sharing of shared memory and texture units | shorter wires, easier timing, finer-grained yield harvesting |
| Partitions (schedulers) per unit | smaller, cheaper register files and simpler schedulers | more warps per scheduler to choose from, less risk of imbalance |
| Warp width | less control and fetch work per operation | less waste on divergence, fewer threads needed to fill the machine |
| Resident warps per scheduler | better latency hiding | smaller register file, less scheduler state |
| Unit mix (FP64, SFU, matrix) | faster on workloads that use them | more area for general FP32/INT32 lanes |
| Combined vs. separate shared memory and L1 | flexible split per kernel | simpler, separately tuned arrays |

None of these has a right answer in general. They depend on the workloads the chip targets, the process technology, and the power budget. Data-center GPUs spend area on FP64 and big matrix units; gaming GPUs spend it on FP32 lanes, texture units and ray tracing; mobile GPUs optimize for energy per operation above all. The rest of Part III gives you the cost model behind each row.

## 7.11 Design Notes for Ember

Ember's compute core (Figure 7.4) is the generic diagram with everything optional removed: one partition, one scheduler, and a warp size (8) equal to its lane count, so every warp-instruction occupies a unit for exactly one cycle.

![Figure 7.4: Ember core pipeline](images/ch07-ember-core-pipeline.svg)

*Figure 7.4: Ember's core. F picks a warp with an empty instruction buffer and reads the I-cache; D decodes into that warp's one-entry buffer; I picks a ready warp using the scoreboard; R reads up to three registers for all 8 lanes; X runs the ALU, FPU, LSU or branch unit; W writes the result. The branch unit's outcome feeds back to the per-warp PC, mask and SIMT stack.*

The six stages map onto Sections 7.3 to 7.6:

- **F**: round-robin over warps whose 1-entry instruction buffer is empty; 4 KiB direct-mapped I-cache.
- **D**: decodes into that warp's buffer (8 entries in total).
- **I**: loose round-robin among ready warps: no pending write to any source or destination register (8 warps × 32 scoreboard bits), unit free, not at a barrier.
- **R**: 8 lane slices with three replicated block-RAM copies each, so `rs1`, `rs2` and `rs3` are read in one cycle ([Chapter 10](10-register-file-design.md)).
- **X**: 1-cycle integer ALU, 4-stage FP32 pipeline, LSU (shared memory and L1, variable latency), branch unit.
- **W**: one write port per lane slice; the issue stage reserves the writeback cycle so units never collide.

Our FFMA travels through Ember exactly as in Section 7.9, with 8 lanes instead of 32. With no forwarding paths, a dependent instruction waits for writeback while the other warps fill the cycles.

Ember v1 has no SFU, matrix unit, texture unit, FP64 or integer divide, and runs one workgroup per core at a time; these are v2+ extensions ([Chapter 33](33-toward-silicon.md)). Peak is 8 lanes × 2 FLOP × 100 MHz = 1.6 GFLOP/s per core, 6.4 GFLOP/s for four. [Chapter 28](28-compute-core-rtl.md) builds this core.

## Key Takeaways

- A GPU is built from many identical compute units (SM, CU/WGP, Xe-core, GPU core). Each holds many warps and contains everything needed to run them.
- The front end (I-cache, fetch, decode, per-warp instruction buffers) only needs to keep one ready instruction per warp; it has no branch predictor because other warps hide branch delays.
- The scheduler picks a ready warp each cycle using the scoreboard; dispatch sends it to a unit and avoids writeback collisions. A unit narrower than the warp takes several cycles per instruction.
- Execution units differ widely in width and latency: vector lanes for INT/FP32, fewer SFU and FP64 lanes, matrix units for dense linear algebra, and the load/store and texture units for memory.
- The register file must deliver hundreds of bytes per instruction, terabytes per second per compute unit, which drives the banked designs of Chapter 10.
- Every vendor partitions the compute unit into several scheduler-plus-register-file slices around shared memory and caches, because small register files and schedulers are cheaper and faster than one big one.
- Ember's core is the minimal version: one scheduler, 8 lanes equal to the warp size, six stages F/D/I/R/X/W, and four execution units.

## Check Your Understanding

1. Why does a GPU compute unit not need a branch predictor, when every modern CPU core has one?
   <details><summary>Answer</summary>

   A CPU core runs one or two threads, so if it waits for a branch to resolve, it has nothing else to do and loses many cycles. A GPU compute unit holds dozens of warps. When a warp reaches a branch, the front end stops fetching for that warp until the branch resolves and fetches for other warps instead. The scheduler keeps issuing from those other warps, so no issue slot is lost and no prediction hardware is needed.

   </details>

2. A compute unit has a 16-lane FP32 pipeline and a 4-lane SFU. How many cycles does each unit stay busy with one 32-thread warp-instruction? If 1 in 10 instructions uses the SFU, which unit limits throughput?
   <details><summary>Answer</summary>

   The FP32 pipeline takes 32 / 16 = 2 cycles per warp-instruction; the SFU takes 32 / 4 = 8 cycles. Per 10 instructions, the FP32 pipeline needs 9 × 2 = 18 cycles and the SFU needs 1 × 8 = 8 cycles. They run in parallel, so the FP32 pipeline is the limit (18 cycles per 10 instructions). If the SFU share rose above about 1 in 5, the SFU would become the bottleneck.

   </details>

3. Compute the register read bandwidth of one NVIDIA-style partition that issues one FFMA per cycle for 32-thread warps at 1.8 GHz. Why does this figure push designers toward banking and operand collectors?
   <details><summary>Answer</summary>

   Each FFMA reads 3 × 32 × 4 = 384 bytes. At 1.8 × 10⁹ instructions per second this is about 691 GB/s for one partition, and about 2.8 TB/s for an SM with four partitions. Building a single SRAM with enough ports to deliver three operands every cycle is very expensive in area and power, so designers split the register file into banks that each deliver one operand per cycle and use operand collectors to gather operands from several banks.

   </details>

4. In the GCN-to-RDNA change, AMD went from 64-thread waves on 16-lane SIMDs (4 cycles per instruction) to 32-thread waves on 32-lane SIMDs (1 cycle). Give one advantage of each design.
   <details><summary>Answer</summary>

   GCN: the scheduler only needs to issue to a given SIMD once every 4 cycles, which makes issue logic cheap and gives plenty of time to read operands; fetch and decode work is spread over 64 threads. RDNA: a wave finishes an instruction in one pass, so a single wave makes progress four times faster (lower latency), and 32-thread waves lose less to divergence and need fewer threads in total to keep the machine busy.

   </details>

5. Why are shared memory and texture units shared across the whole compute unit, while the register file is split per partition?
   <details><summary>Answer</summary>

   A workgroup's warps may run on any of the partitions, and they all must see the same shared memory, so it has to be a single structure at the compute-unit level. Texture units are large fixed-function blocks used occasionally, so sharing them improves utilization. Registers, by contrast, belong to one thread and are only read by the partition running that thread's warp, so they can be split, which makes each piece smaller, faster and cheaper to multi-port.

   </details>

6. In Ember, an FFMA issues in cycle t. In which cycle does it reach W, assuming one cycle each for I, R and W and four for X? Why must the issue stage know this in advance?
   <details><summary>Answer</summary>

   I in cycle t, R in t+1, X in t+2 to t+5, W in t+6. Now suppose another warp's integer ADD issues in cycle t+3: it reads in t+4, executes in t+5 and also wants to write in t+6. Each lane slice has only one write port, so both cannot write. The issue stage therefore records which future writeback cycles are already taken (here t+6) and holds back any instruction whose writeback would land on a taken cycle; the ADD issues one cycle later instead, or another warp's instruction goes first.

   </details>

## Further Reading

- Erik Lindholm, John Nickolls, Stuart Oberman and John Montrym, "NVIDIA Tesla: A Unified Graphics and Computing Architecture", *IEEE Micro*, 2008. The first SM-based design, described by its architects.
- NVIDIA, *NVIDIA Tesla V100 GPU Architecture* whitepaper, 2017. Introduces the four-partition SM and Tensor Cores.
- AMD, *AMD Graphics Cores Next (GCN) Architecture* whitepaper, 2012, and *Introducing RDNA Architecture* whitepaper, 2019. The two AMD compute-unit designs side by side.
- John L. Hennessy and David A. Patterson, *Computer Architecture: A Quantitative Approach*, 6th edition, Morgan Kaufmann, 2017. Chapter 4 covers GPUs from a computer architect's point of view.

---

[← Previous: Latency Hiding and Scheduling](06-latency-hiding-and-scheduling.md) · [Index](README.md) · [Next: Instruction Set Architecture →](08-instruction-set-architecture.md)
