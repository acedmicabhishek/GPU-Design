# Chapter 27: Specifying Our GPU

> **Part VII: Designing Our Own GPU** · [← Previous: Hardware Design Methodology](26-hardware-design-methodology.md) · [Index](README.md) · [Next: Building the Compute Core in RTL →](28-compute-core-rtl.md)

This chapter is the specification of **Ember**, the GPU we build in the rest of the book. Everything later in Part VII is written from it: the RTL of the core, the memory system and the chip, the assembler and the reference simulator, the host runtime and the tests. A specification has to do two jobs at once. It must be exact, so that the RTL, the simulator and the compiler agree to the last bit. And it should explain its choices, because a design you understand is a design you can change. So every section below states the rule first and then the reason for it. Ember v1 is deliberately small: four compute cores of eight lanes each, running at 100 MHz on an inexpensive FPGA board. Small as it is, it contains the mechanisms that make real GPUs work.

**What you'll learn**
- Ember's goals and non-goals, and every v1 parameter with the reasoning behind it
- The chip and core organization, including the six-stage F-D-I-R-X-W pipeline
- The programmer's model: threads, warps, workgroups, special registers, memory spaces and coherence rules
- The complete instruction set: formats, opcodes, immediates, assembly syntax and pseudo-instructions
- The exact divergence rules, worked through for an if/else and a loop
- The host control registers, the error codes, the reference kernel, and an FPGA resource and performance estimate

---

## 27.1 Goals and non-goals

**Goals.**

1. **Compute first.** Ember v1 runs compute kernels written for a SIMT machine ([Chapter 5](05-simt-execution.md)). Graphics comes later, built on top of compute.
2. **Real mechanisms.** Every core has warps executed in lockstep, a hardware SIMT stack for divergence, fine-grained multithreading with a scoreboard ([Chapter 6](06-latency-hiding-and-scheduling.md)), a coalescing load/store unit ([Chapter 13](13-load-store-path.md)), banked shared memory and caches ([Chapter 12](12-shared-memory-and-caches.md)), barriers and atomics ([Chapter 16](16-synchronization-and-consistency.md)).
3. **Teachable.** Every module is small enough to explain in a few pages. With 8 lanes, an active mask is two hex digits, so you can trace a warp by hand.
4. **Fits a mid-range FPGA.** The reference board is the Digilent Arty A7-100T. Nothing in the design needs an expensive board or a commercial license beyond the free FPGA tools.
5. **Parameterized.** Core count, warp count and sizes live in one SystemVerilog package (`ember_pkg`) so the design can grow.
6. **A complete software path.** An assembler, a reference simulator, a host runtime and a tiny compiler ([Chapter 31](31-software-for-our-gpu.md)), so real programs run end to end.

**Non-goals for v1.** These are left out on purpose, to keep v1 buildable. [Chapter 33](33-toward-silicon.md) discusses each as a v2+ extension.

- graphics (rasterizer, texture units, render output units)
- virtual memory: Ember uses physical addresses only
- an L2 cache
- tensor/matrix units and special-function units (sine, reciprocal and so on)
- integer divide
- more than one workgroup per core at a time
- byte and halfword loads and stores
- function calls
- data types other than INT32 and FP32, and full IEEE-754 behavior (denormals, rounding modes, exception flags)
- high clock speed, and binary compatibility with any commercial GPU

A word on language: "must" marks a rule the hardware or software has to follow. "Undefined" means v1 does not say what happens, so programs must not depend on it.

## 27.2 Parameters, and why we chose them

| Parameter | v1 default |
|---|---|
| Cores (compute units) | 4 |
| Warp size = lanes per core | 8 |
| Warps per core | 8 (64 resident threads per core, 256 per chip) |
| Registers | 32 × 32-bit per thread; r0 always reads 0, writes to it are ignored |
| Register file per core | 8 warps × 8 lanes × 32 regs × 4 B = 8 KiB (stored 3× for 3 read ports, see Section 27.4) |
| Shared memory per core | 16 KiB, 8 banks of 32-bit words, bank = (addr >> 2) & 7 |
| Instruction cache per core | 4 KiB, direct-mapped, 64 B lines |
| L1 data cache per core | 4 KiB, direct-mapped, 64 B lines, write-through, no-write-allocate, blocking (one miss outstanding) |
| L2 cache | none in v1 |
| Global memory | board DRAM; 32-bit physical byte addresses; little-endian; no virtual memory |
| Data types | INT32 and FP32 |
| FP32 rules | IEEE-754 binary32 format; round-to-nearest-even only; denormal inputs/outputs flushed to zero; no exception flags; NaN results are 0x7FC00000 |
| SIMT stack | 16 entries per warp |
| Workgroups | 8–64 threads, multiple of 8; v1 runs one workgroup per core at a time |
| Clock target | 100 MHz on the FPGA |
| Peak FP32 | 4 cores × 8 lanes × 2 FLOP (FMA) × 100 MHz = 6.4 GFLOP/s |
| Reference board | Digilent Arty A7-100T (AMD/Xilinx Artix-7 XC7A100T, 256 MiB DDR3L on a 16-bit bus, roughly 1.3 GB/s peak) |
| HDL | SystemVerilog (synthesizable subset); tests with cocotb + Verilator or Icarus Verilog |

In the terms of [Chapter 4](04-gpu-programming-models.md): an Ember *thread* is a CUDA thread or an OpenCL/Vulkan work-item or invocation; a *warp* is an NVIDIA warp, an AMD wavefront, a Vulkan/OpenCL subgroup or a Metal SIMD-group; a *workgroup* is a CUDA thread block or a Metal threadgroup; a *core* is a compute unit (NVIDIA SM, AMD CU, Intel Xe-core); and *shared memory* is CUDA shared memory, AMD LDS, OpenCL local memory or Metal threadgroup memory.

### Why four cores

Four is the smallest number that makes the chip-level problems real: the dispatcher must balance work, the memory arbiter must share one DRAM channel, and coherence between cores becomes a question that needs a rule. More cores would not help on the reference board. Section 27.11 shows that Ember is limited by its 1.3 GB/s of DRAM bandwidth long before it runs out of compute, and the FPGA's block RAM is mostly spent by four cores' register files. `NUM_CORES` is a parameter; a larger FPGA can raise it.

### Why a warp size of 8

Real GPUs use 32 lanes (NVIDIA) or 32 and 64 (AMD). We choose 8 for three reasons:

- **FPGA budget.** Every lane needs its own FP32 unit, and FP32 multipliers consume the FPGA's DSP slices. 4 cores × 8 lanes = 32 FPUs is a comfortable fit (Section 27.11); 32-lane warps would need four times as many.
- **Less waste on divergence.** When a warp diverges, inactive lanes do nothing. Narrow warps waste fewer lane-cycles on irregular code ([Chapter 5](05-simt-execution.md)).
- **Readability.** An 8-bit active mask is two hex digits (`0xAA` means lanes 1, 3, 5, 7). Every trace in this chapter fits on a page.

There is also a neat match with the memory system: 8 lanes × 4-byte words = 32 bytes, half of a 64-byte cache line, so a unit-stride warp access touches one line.

### Why 8 warps per core

Warps are how a GPU hides latency ([Chapter 6](06-latency-hiding-and-scheduling.md)): while one warp waits, another issues. A dependent FP instruction must wait for the 4-stage FPU plus the surrounding pipeline stages, and a load that misses waits for DRAM, tens of cycles or more. With 8 warps, the scheduler usually has another ready warp for the FPU wait and some of the memory wait. 8 warps × 8 lanes = 64 threads also equals the largest workgroup, which makes "one workgroup per core" (below) use the whole core when the workgroup is full. Eight warps keep the bookkeeping small: a 3-bit warp ID, a 256-bit scoreboard, 8 instruction buffers and 8 SIMT stacks per core.

### Why 32 registers

A 5-bit register field holds 32 registers, and four 5-bit fields fit in a 32-bit instruction next to a 6-bit opcode (the R4 format: 6 + 4 × 5 = 26 bits). Thirty-two registers is the classic RISC choice (MIPS, RISC-V) and is enough for small kernels without spilling, which matters because v1 has no per-thread stack to spill to. Making r0 always zero gives free encodings: `ADD rd, rs, r0` is a move, `ADDI rd, r0, 5` loads a small constant, and a store of `r0` writes zero.

### Why the register file is stored three times

Each thread has 32 × 4 B = 128 bytes of registers; 64 threads make 8 KiB per core. The register file is split into 8 **lane slices**, one per lane, each holding that lane's registers for all 8 warps: 8 × 32 × 4 B = 1 KiB, or 256 words of 32 bits.

The problem is ports. `FFMA` and `MAD` read three registers (rs1, rs2, rs3) and every instruction may write one, all in the same cycle. FPGA block RAMs have only two ports ([Chapter 26](26-hardware-design-methodology.md)). The simplest fix is **replication**: each lane slice keeps three identical copies. Every write goes to all three copies through their write ports; each copy's other port serves one read port (copy 0 reads rs1, copy 1 rs2, copy 2 rs3). The cost is 3× the storage, 24 KiB of block RAM per core, in exchange for no bank conflicts and no stalls.

The alternatives, covered in [Chapter 10](10-register-file-design.md), are banking with an operand collector (cheaper in storage, but bank conflicts and more control logic) and running the RAM at twice the clock to get more ports (hard at our clock target). On an ASIC, where we can build a real 3-read, 1-write register file, replication would be a poor choice; [Chapter 33](33-toward-silicon.md) returns to this.

### Why 16 KiB of shared memory in 8 banks

Shared memory ([Chapter 12](12-shared-memory-and-caches.md)) is a software-managed scratchpad for a workgroup. 16 KiB holds, for example, two 32 × 32 FP32 tiles for a tiled matrix multiply (2 × 4 KiB) with room to spare. Eight banks, one per lane, allow a warp to access 8 different banks in one pass; with word interleaving (bank = (addr >> 2) & 7), consecutive words fall in consecutive banks, so unit-stride access is conflict-free. Each bank is 2 KiB = 512 × 32 bits, exactly one 18 Kb block RAM.

### Why small, direct-mapped, write-through caches

Each core has a 4 KiB instruction cache and a 4 KiB L1 data cache, direct-mapped with 64-byte lines: 64 lines each. Direct-mapped is the simplest cache to build and to explain (one tag comparison, no replacement policy). A 32-bit address splits as:

```text
 31                         12 11            6 5         0
+-----------------------------+---------------+-----------+
|        tag (20 bits)        | index (6 bits)| offset (6)|
+-----------------------------+---------------+-----------+
```

The L1 data cache is **write-through** and **no-write-allocate**: every store is sent to DRAM; if the line happens to be in L1 it is updated too, and if not, the line is not brought in. Write-through is what makes Ember's coherence rule simple. DRAM always holds every store that has drained from the core, there are no dirty lines to find or flush, invalidating a cache is just clearing valid bits, and when a kernel finishes the host reads its results from DRAM without any flush. The cost is DRAM bandwidth for every store, which is acceptable for kernels that write each output once. No-write-allocate avoids reading a whole line from DRAM just to overwrite one word of it (`vadd` never reads `C`).

The L1 is **blocking**: one miss outstanding per core. While one miss is serviced, other warps can still issue ALU and FPU instructions, but further memory instructions wait. This is the main performance limit of v1, chosen because a non-blocking cache needs miss-status holding registers (MSHRs) and out-of-order fills ([Chapter 13](13-load-store-path.md)), which is one of the first upgrades in Chapter 33.

### Why no L2 in v1

An L2 cache exists to cut DRAM traffic shared by many cores ([Chapter 11](11-memory-hierarchy-overview.md)). With four cores and one narrow DRAM channel, a useful L2 (say 64 KiB or more) would need block RAM that the register files already use, plus banking and a coherence point. Atomics, the other job an L2 often does, are handled by Ember's atomic unit next to the memory controller. Leaving the L2 out removes a large module from v1 without changing the programming model: adding an L2 later is invisible to software.

### Why one workgroup per core

Running several workgroups on one core needs per-workgroup shared-memory allocation (base and limit registers), per-workgroup barrier counters, per-warp workgroup IDs, and a dispatcher that tracks resources ([Chapter 6](06-latency-hiding-and-scheduling.md) on occupancy). With one workgroup per core, the whole 16 KiB of shared memory belongs to the running workgroup, there is one barrier, and every warp in the core shares `%wgid`. The price is occupancy: a workgroup of 16 threads uses only 2 of the 8 warp slots, leaving latency unhidden. Use 64-thread workgroups on Ember v1 whenever the algorithm allows.

Workgroup sizes are multiples of 8 so that every warp starts full: no warp ever needs a partial initial mask, and `%tid` maps simply onto warps (Section 27.6).

### Why INT32 and FP32 with simplified rules

Integer and single-precision float cover the kernels Ember is meant for: array arithmetic, reductions, matrix multiply, image processing. The FP32 rules simplify the FPU ([Chapter 9](09-execution-units-and-number-formats.md)):

- **Round-to-nearest-even only**: one rounding circuit, no mode register.
- **Flush denormals to zero** on input and output: denormals need extra normalization shifters, and GPUs have long offered a flush-to-zero fast mode for exactly this reason.
- **No exception flags**: nothing to track per lane.
- **One canonical NaN** (0x7FC00000): any operation that produces a NaN returns this exact bit pattern, so the RTL and the reference simulator can be compared bit for bit, even for NaNs.

### Why a 16-entry SIMT stack

Section 27.8 shows that an if/else uses at most 2 stack entries and a loop in which lanes leave at different times uses at most 1 + 7 = 8 entries (each divergent exit removes at least one lane, and a warp has 8 lanes). Sixteen entries therefore allow, for example, an if/else nested inside a loop inside another loop. A kernel that needs more gets ERROR 1. Each entry is a kind bit, a 32-bit PC and an 8-bit mask; 16 entries × 8 warps × 41 bits is about 5 Kbit per core.

### Why 100 MHz

100 MHz is a comfortable target for a design of this style on the Artix-7, it is the frequency of the Arty board's oscillator, and it gives round numbers: one cycle is 10 ns. A faster clock would need deeper pipelines in the FPU and the memory path, which would make the design harder to read.

## 27.3 The chip

![Figure 27.1: Ember v1 chip block diagram](images/ch27-chip-block.svg)

*Figure 27.1: Ember v1 on the Arty A7-100T. The host reaches both the control registers and DRAM through the AXI interconnect. All core memory traffic goes through one round-robin arbiter and the atomic unit to the DDR3 controller.*

The blocks, with the RTL module names used in Chapters 28 to 30:

- **Host bridge.** The host is either a PC connected through the board's USB-UART and a UART-to-AXI bridge, or a soft CPU built on the FPGA. Either way it is an AXI master. ([Chapter 22](22-host-interface-and-software-stack.md) explains host interfaces in general; a real GPU uses PCIe.)
- **AXI interconnect.** Routes host accesses to the control registers (an AXI4-Lite slave) or to DRAM, and carries the GPU's own memory traffic to the DDR3 controller.
- **Control registers** (`ember_host_if`). The nine 32-bit registers of Section 27.9.
- **Dispatcher** (`ember_dispatcher`). On START, hands workgroups 0, 1, 2, … to idle cores, one workgroup per core at a time, and sets DONE when all workgroups have finished.
- **Cores** (`ember_core`). Four identical compute cores, each with 8 warps of 8 lanes, an 8 KiB register file, a 4 KiB instruction cache, a 4 KiB L1 data cache and 16 KiB of shared memory.
- **Memory arbiter** (`ember_mem_arbiter`). Round-robin over the 8 cache ports (each core's I-cache and D-cache).
- **Atomic unit** (`ember_atomic_unit`). Executes `ATOMADD` next to memory (Section 27.5) and passes all other requests through.
- **DDR3 controller** (`ember_mem_ctrl_wrapper` around the FPGA vendor's DDR3 IP). Talks to the 256 MiB DDR3L chip on a 16-bit bus at roughly 1.3 GB/s peak.

The dispatcher's rule is exact: when a core starts a workgroup it creates WG_SIZE/8 warps, each with PC = KERNEL_PC, all 8 lanes active and an empty SIMT stack. A workgroup finishes when all its warps have executed `EXIT`; the core then reports done and becomes idle, and the dispatcher gives it the next unassigned workgroup, if any.

## 27.4 The core

![Figure 27.2: One Ember core and its F-D-I-R-X-W pipeline](images/ch27-core-pipeline.svg)

*Figure 27.2: One Ember core. Instructions flow left to right through six stages; the branch unit sends new PCs and masks back to fetch, and writeback updates the register file and clears scoreboard bits.*

The core is an in-order pipeline that issues **one warp-instruction per cycle**: one instruction for up to 8 lanes. Its six stages:

| Stage | Name | What happens |
|---|---|---|
| F | Fetch | Picks a warp whose 1-entry instruction buffer is empty (round-robin) and fetches its next instruction from the I-cache. |
| D | Decode | Decodes it into that warp's instruction buffer. |
| I | Issue | The warp scheduler picks one warp per cycle, loose round-robin among warps whose buffered instruction is ready: scoreboard clear (no pending write to any source or destination register), needed unit free, not waiting at a barrier. Scoreboard = 1 pending bit per register per warp (8 warps × 32 bits). |
| R | Register read | The register file is 8 lane slices; each slice keeps 3 replicated block-RAM copies (3 read ports: rs1, rs2, rs3) with 1 shared write port. |
| X | Execute | ALU (integer, 1 cycle); FPU (FP32 add/sub/mul/fma/min/max/compare/convert, 4-stage pipeline); LSU (global and shared memory, variable latency); branch unit (updates PC, active mask and the SIMT stack). |
| W | Writeback | One write port per lane slice; the issue stage reserves the writeback cycle so units never collide. |

Some consequences worth spelling out:

- **The scoreboard prevents all register hazards.** When an instruction issues, the pending bit of its destination register is set; writeback clears it. An instruction may issue only if none of its source registers *and* its destination register is pending. Checking the destination as well means two writes to the same register can never complete out of order (for example a slow load followed by a fast ALU write to the same register).
- **Different warps hide each other's latency.** A warp waiting for an FPU result or a load simply is not ready; the scheduler issues another warp. With 8 warps and loose round-robin, the pipeline stays busy as long as some warp is ready.
- **Writeback never collides.** Each lane slice has one write port, and units finish after different numbers of cycles (1 for the ALU, 4 FPU stages). The issue stage keeps track of which future writeback cycles are already taken and does not issue an instruction whose result would land in a taken cycle. [Chapter 28](28-compute-core-rtl.md) shows how, including how the variable-latency LSU fits in.
- **Inactive lanes do nothing.** Every unit receives the warp's active mask. Lanes whose mask bit is 0 do not write registers, do not access memory and do not raise errors.

## 27.5 The memory system

### Global memory and the coalescer

Global memory is the board's DRAM, addressed with 32-bit physical byte addresses, little-endian. Every global or shared access in v1 is a 32-bit word and must be 4-byte aligned; a misaligned access by any active lane raises ERROR 3.

The LSU's **coalescer** groups the 8 lane addresses of a warp by 64-byte line and sends one request per distinct line, one after another. Some cases (addresses in bytes, all lanes active):

| Access pattern | Lane addresses | Distinct 64 B lines | Requests |
|---|---|---|---|
| unit stride, line-aligned | 0x1000, 0x1004, …, 0x101C | 1 | 1 |
| unit stride, crossing a line | 0x1030, 0x1034, …, 0x104C | 2 | 2 |
| stride 2 words | 0x1000, 0x1008, …, 0x1038 | 1 | 1 |
| stride 16 words (64 B) | 0x1000, 0x1040, …, 0x11C0 | 8 | 8 |
| all lanes the same address | 0x2000 × 8 | 1 | 1 |

This is the same rule real GPUs follow at a larger scale ([Chapter 13](13-load-store-path.md)): arrange data so that neighboring lanes touch neighboring words.

### Shared memory

Shared memory has 8 banks of 32-bit words; bank = (addr >> 2) & 7. Bank conflicts are serialized, one extra pass for each extra distinct word in the same bank; lanes reading the same word get it by broadcast. So the number of passes for a warp access is the largest number of *distinct* words any one bank must deliver.

| Pattern (word index per lane) | Banks used | Passes |
|---|---|---|
| lane i reads word i | 0–7, one word each | 1 |
| lane i reads word 2i | 0, 2, 4, 6, two words each | 2 |
| lane i reads word 8i | bank 0, eight words | 8 |
| all lanes read word 5 | bank 5, one word (broadcast) | 1 |

Each pass delivers up to 8 words, so shared memory offers 8 × 4 B × 100 MHz = 3.2 GB/s per core, or 12.8 GB/s for the chip: ten times the DRAM bandwidth. That ratio is why tiled algorithms load data into shared memory once and reuse it.

### Memory path and atomics

A round-robin memory arbiter connects all cores' I-cache and D-cache traffic to an **atomic unit** and then to the DRAM controller (FPGA vendor DDR3 IP in v1).

`ATOMADD rd, rs1, rs2` is executed in the atomic unit next to the memory controller as a read-modify-write: it reads the old word at address rs1, writes old + rs2, and returns the old value to rd. It bypasses L1, and the L1 line is invalidated if present, so a later load on that core sees the new value. The lanes of a warp are processed one at a time in lane order. Because every core's memory traffic passes through the atomic unit, no other core's request can slip between an atomic's read and its write. If all 8 lanes add 1 to the same counter that holds 100, lane 0 gets 100, lane 1 gets 101, …, lane 7 gets 107, and the counter ends at 108.

### Coherence and visibility rules

These rules define what a program may rely on ([Chapter 16](16-synchronization-and-consistency.md) explains memory models in general):

1. **All L1s are invalidated at each kernel launch.** Data the host wrote to DRAM before START is visible to the kernel. Because the instruction caches are also first-level caches, they are invalidated too, so a new kernel loaded at an old address is fetched fresh.
2. **Within a kernel, plain stores from one core are not guaranteed visible to plain loads on another core.** Another core may hold a stale copy of the line in its L1.
3. **Cross-workgroup communication must use `ATOMADD`.** Atomics bypass L1 and are performed at memory, so all cores see a single order for them.
4. **Within a workgroup (one core), stores are visible to loads by other warps of that workgroup after a `BAR`.** Warps of a workgroup share the core's L1 and shared memory, and the write-through L1 is updated on a store hit.
5. **After the kernel completes**, its stores are in DRAM (the L1 is write-through), so the host reads the results without a cache flush.
6. **Kernel code must not be modified while the kernel runs.** The I-cache does not observe stores.

## 27.6 The programmer's model

### Threads, warps and workgroups

A kernel launch creates a **grid** of NUM_WG workgroups of WG_SIZE threads each. Within a workgroup, threads are packed into warps in order: threads 0–7 form the workgroup's first warp, threads 8–15 the second, and so on, so a thread's `%lane` is its `%tid` mod 8. All warps of a workgroup run on the same core, at the same time, and share its 16 KiB of shared memory. Different workgroups may run on different cores in any order and must not wait for each other (there is no grid-wide barrier).

```mermaid
stateDiagram-v2
    [*] --> Running: workgroup starts (PC = KERNEL_PC, mask 0xFF)
    Running --> AtBarrier: BAR
    AtBarrier --> Running: all warps of the workgroup arrived
    Running --> Exited: EXIT (converged)
    Exited --> [*]: last warp of the workgroup exited
```

*Figure 27.3: The life of a warp. A workgroup is done when all its warps have exited; the core then takes the next workgroup.*

### Special registers

`S2R rd, %sr` copies a special register into rd. The immediate field holds the register number.

| imm16 | Name | Value |
|---|---|---|
| 0 | `%tid` | thread index in workgroup |
| 1 | `%ntid` | workgroup size |
| 2 | `%wgid` | workgroup index |
| 3 | `%nwg` | number of workgroups |
| 4 | `%lane` | lane, 0–7 |
| 5 | `%warp` | warp slot in core, 0–7 |
| 6 | `%core` | core index |
| 7 | `%args` | ARGS_PTR |
| 8 | `%clock` | low 32 bits of the core's cycle counter |

The global thread index, which most kernels need first, is `%wgid × %ntid + %tid`, one `MAD`. `%warp`, `%core` and `%clock` are for debugging and measurement; correct kernels should not depend on which core or warp slot runs them.

### Registers

Each thread has 32 registers of 32 bits, r0–r31. r0 always reads 0 and writes to it are ignored. A register holds either an integer or an FP32 bit pattern; the instruction decides how to interpret it. Kernels must not assume that any register other than r0 has a known value when the kernel starts.

### Kernel arguments

The argument block at `%args` (the ARGS_PTR register) is consecutive 32-bit words, pointers or values, in the order the host passes them. A kernel reads argument k with `LDW rd, 4k(rargs)`. Since every thread loads the same address, the coalescer turns each argument load into a single request, and after the first warp it is an L1 hit.

### Memory spaces

| Space | Size | Addressed by | Scope and lifetime | Instructions |
|---|---|---|---|---|
| Registers | 32 per thread | register number | private to a thread | all |
| Shared memory | 16 KiB per core | byte offset 0–16383 | one workgroup; contents undefined when the workgroup starts | `LDS`, `STS` |
| Global memory | board DRAM (256 MiB) | 32-bit physical byte address | all threads and the host; persists across launches | `LDW`, `STW`, `ATOMADD` |
| Code | in global memory | PC (byte address) | read through the I-cache | fetch only |

Shared-memory addresses outside 0–16383 are undefined in v1. There is no per-thread private memory ("local memory" in CUDA's sense, a stack); a kernel must fit its variables in registers.

## 27.7 The instruction set

### Principles

Ember's ISA is a small load/store RISC design, in the spirit of MIPS and RISC-V ([Chapter 8](08-instruction-set-architecture.md)), extended with what SIMT needs: special registers, a SIMT stack, barriers and atomics. Every instruction is 32 bits; the PC is a byte address; instructions are 4-byte aligned. Each instruction operates on all active lanes of a warp. There are no condition codes: comparisons write 0 or 1 into a register and branches test a register. There is no separate predicate register file: divergence is handled entirely by the SIMT stack.

### Formats

![Figure 27.4: The six Ember instruction formats and two encoded examples](images/ch27-isa-formats.svg)

*Figure 27.4: Ember's instruction formats. The opcode is always bits 31:26, and the register fields sit in the same positions in every format that has them, so the decoder can read registers before it knows the format.*

Formats (bit ranges inclusive):

```text
R  : [31:26] op | [25:21] rd       | [20:16] rs1       | [15:11] rs2 | [10:0] 0
R4 : [31:26] op | [25:21] rd       | [20:16] rs1       | [15:11] rs2 | [10:6] rs3 | [5:0] 0
I  : [31:26] op | [25:21] rd       | [20:16] rs1       | [15:0] imm16
S  : [31:26] op | [25:21] rs2(data)| [20:16] rs1(base) | [15:0] imm16
B  : [31:26] op | [25:21] 0        | [20:16] rs1       | [15:0] imm16   (word offset)
J  : [31:26] op | [25:0] imm26                                          (word offset)
```

Fields an instruction does not use (for example rs2 of `I2F`, all register fields of `SYNC`) are encoded as 0.

### Immediates and addresses

- Immediates are sign-extended, except ANDI/ORI/XORI (zero-extended) and SHLI/SHRI/SRAI (use imm[4:0]).
- LUI: rd = imm16 << 16.
- Branch/jump/SSY target = PC + 4 + (sign_extend(imm) << 2).
- Loads/stores: address = rs1 + sign_extend(imm16).

So `ADDI` reaches −32768…32767, a branch reaches ±128 KiB around the next instruction, `JMP` reaches ±128 MiB, and a load or store reaches ±32 KiB around its base register. Zero-extending the logical immediates is what makes `LUI` + `ORI` build any 32-bit constant.

### The complete opcode table

| Op (hex) | Mnemonic | Fmt | Semantics (per active lane) |
|---|---|---|---|
| 0x00 | NOP | R | nothing |
| 0x01 | ADD rd, rs1, rs2 | R | rd = rs1 + rs2 |
| 0x02 | SUB | R | rd = rs1 − rs2 |
| 0x03 | MUL | R | rd = low 32 bits of rs1 × rs2 |
| 0x04 | AND | R | bitwise |
| 0x05 | OR | R | bitwise |
| 0x06 | XOR | R | bitwise |
| 0x07 | SHL | R | rd = rs1 << rs2[4:0] |
| 0x08 | SHR | R | logical right shift by rs2[4:0] |
| 0x09 | SRA | R | arithmetic right shift by rs2[4:0] |
| 0x0A | SLT | R | rd = (signed rs1 < signed rs2) ? 1 : 0 |
| 0x0B | SLTU | R | unsigned compare |
| 0x0C | MIN | R | signed minimum |
| 0x0D | MAX | R | signed maximum |
| 0x0E | MAD rd, rs1, rs2, rs3 | R4 | rd = low 32 bits of rs1 × rs2 + rs3 |
| 0x0F | SEQ | R | rd = (rs1 == rs2) ? 1 : 0 |
| 0x10 | ADDI rd, rs1, imm | I | rd = rs1 + sext(imm) |
| 0x11 | ANDI | I | rd = rs1 & zext(imm) |
| 0x12 | ORI | I | rd = rs1 \| zext(imm) |
| 0x13 | XORI | I | rd = rs1 ^ zext(imm) |
| 0x14 | SHLI | I | rd = rs1 << imm[4:0] |
| 0x15 | SHRI | I | logical right shift by imm[4:0] |
| 0x16 | SRAI | I | arithmetic right shift by imm[4:0] |
| 0x17 | SLTI | I | rd = (signed rs1 < sext(imm)) ? 1 : 0 |
| 0x18 | LUI rd, imm | I | rd = imm << 16 (rs1 field = 0) |
| 0x20 | FADD | R | FP32 add |
| 0x21 | FSUB | R | FP32 subtract |
| 0x22 | FMUL | R | FP32 multiply |
| 0x23 | FFMA rd, rs1, rs2, rs3 | R4 | rd = rs1 × rs2 + rs3, single rounding |
| 0x24 | FMIN | R | FP32 minimum |
| 0x25 | FMAX | R | FP32 maximum |
| 0x26 | FSLT | R | rd = (rs1 < rs2) ? 1 : 0 (integer result; false if either is NaN) |
| 0x27 | FSEQ | R | rd = (rs1 == rs2) ? 1 : 0 (integer result) |
| 0x28 | I2F rd, rs1 | R | signed int32 → FP32 (round to nearest even) |
| 0x29 | F2I rd, rs1 | R | FP32 → signed int32, truncate toward zero, saturate; NaN → 0 |
| 0x30 | LDW rd, imm(rs1) | I | rd = global[rs1 + sext(imm)] (32-bit) |
| 0x31 | STW rs2, imm(rs1) | S | global[rs1 + sext(imm)] = rs2 |
| 0x32 | LDS rd, imm(rs1) | I | rd = shared[rs1 + sext(imm)] (byte offset into the workgroup's 16 KiB) |
| 0x33 | STS rs2, imm(rs1) | S | shared[rs1 + sext(imm)] = rs2 |
| 0x34 | ATOMADD rd, rs1, rs2 | R | rd = old global[rs1]; global[rs1] = old + rs2 (atomic, integer) |
| 0x38 | JMP label | J | PC = target (always uniform) |
| 0x39 | BZ rs1, label | B | branch lanes where rs1 == 0 (see divergence rules) |
| 0x3A | BNZ rs1, label | B | branch lanes where rs1 != 0 |
| 0x3B | SSY label | B | push SYNC entry {pc = target, mask = active mask} (rs1 field = 0) |
| 0x3C | SYNC | R | pop SIMT stack (see below) |
| 0x3D | BAR | R | workgroup barrier |
| 0x3E | S2R rd, %sr | I | rd = special register number imm16 (rs1 = 0) |
| 0x3F | EXIT | R | warp finishes |

All other opcodes → ERROR code 2 (illegal instruction).

The opcodes are grouped so that the top bits tell the decoder which execution unit an instruction needs:

| Opcode range | Group | Formats | Count |
|---|---|---|---|
| 0x00–0x0F | integer register-register (and NOP) | R, R4 | 16 |
| 0x10–0x18 | integer with immediate | I | 9 |
| 0x19–0x1F | reserved (illegal in v1) | | 7 |
| 0x20–0x29 | FP32 | R, R4 | 10 |
| 0x2A–0x2F | reserved | | 6 |
| 0x30–0x34 | memory and atomic | I, S, R | 5 |
| 0x35–0x37 | reserved | | 3 |
| 0x38–0x3F | control, barrier, special registers, exit | J, B, R, I | 8 |

That is 48 defined opcodes and 16 reserved ones, which leaves room for the v2+ extensions of Chapter 33. Integer instructions run on the ALU (1 cycle), FP32 instructions on the FPU (4-stage pipeline), loads, stores and atomics on the LSU, and `JMP`, `BZ`, `BNZ`, `SSY` and `SYNC` on the branch unit.

Notes on a few instructions:

- **MUL and MAD** keep the low 32 bits, which are the same for signed and unsigned operands. `MAD` computes array indices (`i = wgid × ntid + tid`) in one instruction.
- **Comparisons** (`SLT`, `SLTU`, `SEQ`, `SLTI`, `FSLT`, `FSEQ`) produce integer 0 or 1, ready for `BZ`/`BNZ`. Other comparisons are built from these: `a > b` is `SLT` with the operands swapped, `a != b` is `SEQ` followed by `XORI 1`.
- **FFMA** rounds once, after the full-precision multiply-add, as in IEEE-754's fused multiply-add. It is also how Ember reaches its peak: one `FFMA` counts as 2 FLOP per lane.
- **F2I** saturates: values above 2,147,483,647 return 0x7FFFFFFF, values below −2,147,483,648 return 0x80000000, and NaN returns 0.
- **ATOMADD** has no immediate; the address is rs1 itself. Ember v1 has no other atomic operation; [Chapter 16](16-synchronization-and-consistency.md) shows how counters, work queues and locks can be built from fetch-and-add.
- **NOP is all zeros.** Zeroed memory decodes as NOPs, not as illegal instructions, so a kernel that runs off its end does not necessarily stop with an error. Always end a kernel with `EXIT`.

### Assembly syntax

`OP dst, src1, src2[, src3]`; memory operands `LDW r4, 8(r2)` and `STW r4, 0(r2)` (data register first); labels `name:`; comments start with `;`; special registers `%tid` etc.

Pseudo-instructions:

| Pseudo-instruction | Expands to |
|---|---|
| `LI rd, imm32` | `LUI rd, imm32[31:16]` then `ORI rd, rd, imm32[15:0]` |
| `MOV rd, rs` | `ADD rd, rs, r0` |

For example, `LI r3, 0x3F800000` (the FP32 bit pattern of 1.0) becomes `LUI r3, 0x3F80` followed by `ORI r3, r3, 0`. `LI` always expands to two instructions, so the assembler knows every label's address in its first pass. Small integer constants do not need `LI`: `ADDI r3, r0, -5` puts −5 in r3 in one instruction.

### Encoding examples

| Instruction | Fields | Word |
|---|---|---|
| `LDW r6, 12(r5)` | op 0x30, rd 6, rs1 5, imm 12 | 0xC0C5000C |
| `ADD r12, r8, r11` | op 0x01, rd 12, rs1 8, rs2 11 | 0x05885800 |
| `FFMA r1, r2, r3, r4` | op 0x23, rd 1, rs1 2, rs2 3, rs3 4 | 0x8C221900 |
| `STW r15, 0(r12)` | op 0x31, rs2 15, rs1 12, imm 0 | 0xC5EC0000 |
| `ADDI r6, r6, -1` | op 0x10, rd 6, rs1 6, imm 0xFFFF | 0x40C6FFFF |
| `JMP` to itself | op 0x38, imm26 = −1 (0x3FFFFFF) | 0xE3FFFFFF |
| `SYNC` | op 0x3C | 0xF0000000 |
| `EXIT` | op 0x3F | 0xFC000000 |

The `JMP` example shows the offset rule: the target is PC + 4 + (−1 << 2) = PC, the jump's own address.

## 27.8 Control flow and divergence

### The rules

Each warp has a PC, an 8-bit active mask, and a SIMT stack of up to 16 entries `{kind: SYNC or DIV, pc, mask}`.

- `SSY L`: push `{SYNC, pc = L, mask = active}`.
- `BZ rs1, L` / `BNZ rs1, L`: let T = active lanes whose condition holds, N = active & ~T.
  If N = 0: PC = L (uniform taken). If T = 0: PC = PC + 4 (uniform not taken).
  Otherwise: push `{DIV, pc = PC + 4, mask = N}`, active = T, PC = L.
- `SYNC`: pop the top entry e; active = e.mask; PC = e.pc. (SYNC with an empty stack → ERROR 2.)
- Pushing a 17th entry → ERROR 1. `JMP` is always uniform.
- `BAR` must be executed with all lanes active (no divergence); the warp waits until every warp of its workgroup arrives.
- `EXIT` must be executed by a converged warp (all lanes active, empty stack). Compilers emit one EXIT at the kernel end.

In words: `SSY` remembers where the warp will reconverge and which lanes it had. A divergent branch runs the taken lanes first and parks the other lanes on the stack with the address where they continue. Each `SYNC` resumes whatever is on top of the stack: first the parked lanes, and finally, when the `SYNC` entry is reached, the full warp at the reconvergence point. This is the stack-based reconvergence of [Chapter 5](05-simt-execution.md), with the reconvergence point made explicit by the compiler instead of found by the hardware. `JMP` changes the PC of the active lanes only; lanes parked on the stack are unaffected, so a `JMP` inside a divergent region is safe as long as control still reaches the matching `SYNC`.

Two patterns cover structured code:

```asm
; if / else                         ; loop with per-lane exit
        SSY   join                          SSY   done
        BZ    r5, else_                loop: ...body...
        ...then...                          BNZ   r6, loop     ; lanes with r6 != 0 iterate
        SYNC                                SYNC
else_:  ...else...                     done: ...
        SYNC
join:   ...
```

A plain `if` without `else` is the if/else pattern with an empty else part (the `else_:` label sits directly on its `SYNC`), as the `vadd` kernel in Section 27.10 shows.

### Worked trace 1: if/else

The code computes `r2 = lane + 100` for odd lanes and `r2 = lane × 2` for even lanes:

```asm
        S2R   r1, %lane         ; 0x00
        ANDI  r5, r1, 1         ; 0x04  r5 = 1 for odd lanes
        SSY   join              ; 0x08
        BZ    r5, else_         ; 0x0C  even lanes (r5 == 0) branch
        ADDI  r2, r1, 100       ; 0x10  then: odd lanes
        SYNC                    ; 0x14
else_:  SHLI  r2, r1, 1         ; 0x18  else: even lanes
        SYNC                    ; 0x1C
join:   EXIT                    ; 0x20
```

![Figure 27.5: Divergence trace of the if/else, with the active mask and SIMT stack after every instruction](images/ch27-divergence-ifelse.svg)

*Figure 27.5: The if/else trace. The taken side (`else_`, even lanes) runs first; the first `SYNC` pops the DIV entry and switches to the odd lanes; the second `SYNC` pops the SYNC entry and reconverges at `join`.*

| # | PC | Instruction | Active during | What happens | Stack after (top first) |
|---|---|---|---|---|---|
| 1 | 0x08 | `SSY join` | FF | push SYNC | {SYNC, 0x20, FF} |
| 2 | 0x0C | `BZ r5, else_` | FF | T = 0x55, N = 0xAA: push DIV; active = 0x55; PC = 0x18 | {DIV, 0x10, AA}, {SYNC, 0x20, FF} |
| 3 | 0x18 | `SHLI r2, r1, 1` | 55 | even lanes compute lane × 2 | {DIV, 0x10, AA}, {SYNC, 0x20, FF} |
| 4 | 0x1C | `SYNC` | 55 | pop DIV: active = 0xAA, PC = 0x10 | {SYNC, 0x20, FF} |
| 5 | 0x10 | `ADDI r2, r1, 100` | AA | odd lanes compute lane + 100 | {SYNC, 0x20, FF} |
| 6 | 0x14 | `SYNC` | AA | pop SYNC: active = 0xFF, PC = 0x20 | empty |
| 7 | 0x20 | `EXIT` | FF | converged warp finishes | empty |

Result: r2 = 0, 101, 4, 103, 8, 105, 12, 107 for lanes 0 to 7. Had all lanes been odd, `BZ` would have found T = 0 and fallen through; the `SYNC` at 0x14 would have popped the SYNC entry and jumped straight to `join`, never executing the else side. A uniform branch costs nothing extra.

### Worked trace 2: a loop with per-lane exit

Each lane adds up the numbers from its trip count down to 1, where the trip count is (lane & 3) + 1, so lanes leave the loop after 1, 2, 3 or 4 iterations:

```asm
        S2R   r1, %lane         ; 0x00
        ANDI  r6, r1, 3         ; 0x04
        ADDI  r6, r6, 1         ; 0x08  r6 = trip count = (lane & 3) + 1
        MOV   r7, r0            ; 0x0C  sum = 0
        SSY   done              ; 0x10
loop:   ADD   r7, r7, r6        ; 0x14  sum += r6
        ADDI  r6, r6, -1        ; 0x18  r6 -= 1
        BNZ   r6, loop          ; 0x1C  lanes with r6 != 0 iterate
        SYNC                    ; 0x20
done:   EXIT                    ; 0x24
```

Trip counts per lane 0–7 are 1, 2, 3, 4, 1, 2, 3, 4. The stack after every instruction from `SSY` on:

| # | PC | Instruction | Active during | What happens | Stack after (top first) |
|---|---|---|---|---|---|
| 1 | 0x10 | `SSY done` | FF | push SYNC | {SYNC, 0x24, FF} |
| 2 | 0x14 | `ADD` | FF | iteration 1 | same |
| 3 | 0x18 | `ADDI` | FF | r6 = 0 in lanes 0, 4 | same |
| 4 | 0x1C | `BNZ r6, loop` | FF | T = 0xEE, N = 0x11: push DIV | {DIV, 0x20, 11}, {SYNC, 0x24, FF} |
| 5 | 0x14 | `ADD` | EE | iteration 2 | same |
| 6 | 0x18 | `ADDI` | EE | r6 = 0 in lanes 1, 5 | same |
| 7 | 0x1C | `BNZ r6, loop` | EE | T = 0xCC, N = 0x22: push DIV | {DIV, 0x20, 22}, {DIV, 0x20, 11}, {SYNC, 0x24, FF} |
| 8 | 0x14 | `ADD` | CC | iteration 3 | same |
| 9 | 0x18 | `ADDI` | CC | r6 = 0 in lanes 2, 6 | same |
| 10 | 0x1C | `BNZ r6, loop` | CC | T = 0x88, N = 0x44: push DIV | {DIV, 0x20, 44}, {DIV, 0x20, 22}, {DIV, 0x20, 11}, {SYNC, 0x24, FF} |
| 11 | 0x14 | `ADD` | 88 | iteration 4 | same |
| 12 | 0x18 | `ADDI` | 88 | r6 = 0 in lanes 3, 7 | same |
| 13 | 0x1C | `BNZ r6, loop` | 88 | T = 0: uniform not taken, PC = 0x20 | same (4 entries) |
| 14 | 0x20 | `SYNC` | 88 | pop: active = 0x44, PC = 0x20 | {DIV, 0x20, 22}, {DIV, 0x20, 11}, {SYNC, 0x24, FF} |
| 15 | 0x20 | `SYNC` | 44 | pop: active = 0x22, PC = 0x20 | {DIV, 0x20, 11}, {SYNC, 0x24, FF} |
| 16 | 0x20 | `SYNC` | 22 | pop: active = 0x11, PC = 0x20 | {SYNC, 0x24, FF} |
| 17 | 0x20 | `SYNC` | 11 | pop SYNC: active = 0xFF, PC = 0x24 | empty |
| 18 | 0x24 | `EXIT` | FF | converged warp finishes | empty |

Final sums in r7: 1, 3, 6, 10, 1, 3, 6, 10. Three things to notice:

- Lanes that finish early are parked on the stack, one DIV entry per iteration in which some (but not all) lanes left. Their entries all point at the `SYNC` at 0x20.
- The stack drains through repeated `SYNC`s at the same address: each pop wakes the lanes that left at one iteration, which immediately execute the `SYNC` again. Here that costs 3 extra cycles of issue slots.
- The deepest stack was 4 entries. In the worst case, every iteration releases exactly one lane: 7 DIV entries plus the SYNC entry, 8 in total, which is why a single loop never overflows a 16-entry stack.

### Budgeting stack depth and the rules for BAR and EXIT

| Construct | Maximum entries it adds |
|---|---|
| if/else or plain if | 2 (SYNC + one DIV) |
| loop with per-lane exit | 8 (SYNC + up to 7 DIV) |

Nest them and the budgets add: an if inside a loop inside an if needs at most 2 + 8 + 2 = 12 entries. Compilers ([Chapter 31](31-software-for-our-gpu.md)) can compute this bound and refuse code that might exceed 16.

`BAR` and `EXIT` need a converged warp. Put `BAR` only where all lanes of all warps arrive, outside any divergent region, and make every warp of the workgroup execute the same sequence of `BAR`s, or the barrier never completes. v1 does not define what happens when a program breaks these rules, so a good reference simulator should report such programs as errors.

## 27.9 Host interface: control registers, launch and errors

Control registers (byte offsets, 32-bit each), reached through AXI4-Lite:

| Offset | Name | Access | Meaning |
|---|---|---|---|
| 0x00 | CTRL | W | bit0 START (write 1 to launch), bit1 SOFT_RESET |
| 0x04 | STATUS | R | bit0 BUSY, bit1 DONE, bit2 ERROR |
| 0x08 | KERNEL_PC | RW | byte address of the kernel's first instruction in global memory |
| 0x0C | ARGS_PTR | RW | address of the kernel argument block (read in kernels via `S2R rd, %args`) |
| 0x10 | NUM_WG | RW | number of workgroups in the grid |
| 0x14 | WG_SIZE | RW | threads per workgroup: 8–64, multiple of 8 |
| 0x18 | CYCLES | R | cycles taken by the last kernel |
| 0x1C | ERROR_CODE | R | 0 none, 1 SIMT stack overflow, 2 illegal instruction, 3 misaligned access, 4 bad launch configuration |
| 0x20 | CONFIG | R | [7:0] cores, [15:8] warp size, [23:16] warps per core, [31:24] version (= 1) |

For Ember v1, CONFIG reads 0x01080804: version 1, 8 warps per core, warp size 8, 4 cores. A runtime should read CONFIG first rather than hard-coding these numbers, so the same software works when the parameters grow.

The launch sequence:

```mermaid
sequenceDiagram
    participant H as Host runtime
    participant R as Control registers
    participant D as Dispatcher
    participant C as Cores 0-3
    H->>H: write code, data and argument block to DRAM
    H->>R: KERNEL_PC, ARGS_PTR, NUM_WG, WG_SIZE
    H->>R: CTRL.START = 1
    R->>D: launch (invalidate L1s, start CYCLES, BUSY = 1)
    D->>C: workgroups 0, 1, 2, 3 to the idle cores
    C-->>D: workgroup done
    D->>C: next workgroup to the core that finished
    D->>R: last workgroup finished, DONE = 1
    H->>R: poll STATUS until DONE or ERROR
    H->>H: read CYCLES, ERROR_CODE and results
```

*Figure 27.6: Launching a kernel. The host never talks to the cores directly; it writes registers and DRAM and waits for DONE.*

Error codes:

| Code | Name | Raised when |
|---|---|---|
| 0 | none | no error |
| 1 | SIMT stack overflow | an `SSY` or a divergent `BZ`/`BNZ` would push a 17th entry |
| 2 | illegal instruction | an opcode not in the table is fetched and issued, or `SYNC` executes with an empty stack |
| 3 | misaligned access | an active lane of `LDW`, `STW`, `LDS`, `STS` or `ATOMADD` uses an address that is not a multiple of 4 |
| 4 | bad launch configuration | START is written while WG_SIZE is outside 8–64 or not a multiple of 8 |

When an error occurs, STATUS.ERROR is set and ERROR_CODE says why. v1 makes no promise about how far other warps get after an error; the host treats the launch as failed, and SOFT_RESET returns the GPU to idle before the next launch.

## 27.10 The reference kernel, line by line

`vadd` computes C[i] = A[i] + B[i] for i < n, with arguments [A, B, C, n]:

```asm
; vadd: C[i] = A[i] + B[i] for i < n
        S2R   r1, %wgid
        S2R   r2, %ntid
        S2R   r3, %tid
        MAD   r4, r1, r2, r3        ; i = wgid * ntid + tid
        S2R   r5, %args
        LDW   r6, 12(r5)            ; n
        SLT   r7, r4, r6            ; r7 = (i < n)
        SSY   done
        BZ    r7, skip              ; lanes with i >= n skip the body
        LDW   r8, 0(r5)             ; A
        LDW   r9, 4(r5)             ; B
        LDW   r10, 8(r5)            ; C
        SHLI  r11, r4, 2            ; byte offset = i * 4
        ADD   r12, r8, r11
        LDW   r13, 0(r12)           ; A[i]
        ADD   r12, r9, r11
        LDW   r14, 0(r12)           ; B[i]
        FADD  r15, r13, r14
        ADD   r12, r10, r11
        STW   r15, 0(r12)           ; C[i] = A[i] + B[i]
        SYNC
skip:   SYNC
done:   EXIT
```

The same kernel in two high-level APIs, for comparison ([Chapter 4](04-gpu-programming-models.md)):

```c
// OpenCL C
__kernel void vadd(__global const float *A, __global const float *B,
                   __global float *C, int n) {
    int i = get_global_id(0);
    if (i < n) C[i] = A[i] + B[i];
}
```

```cpp
// CUDA / HIP
__global__ void vadd(const float *A, const float *B, float *C, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) C[i] = A[i] + B[i];
}
```

Line by line, with each instruction's address and encoding (the kernel assembled at address 0):

| Addr | Word | Instruction | Explanation |
|---|---|---|---|
| 0x00 | F8200002 | `S2R r1, %wgid` | workgroup index |
| 0x04 | F8400001 | `S2R r2, %ntid` | workgroup size, so the kernel works for any WG_SIZE |
| 0x08 | F8600000 | `S2R r3, %tid` | thread index within the workgroup |
| 0x0C | 388110C0 | `MAD r4, r1, r2, r3` | global index i, one instruction |
| 0x10 | F8A00007 | `S2R r5, %args` | address of the argument block |
| 0x14 | C0C5000C | `LDW r6, 12(r5)` | argument 3: n. All lanes load the same word: one request |
| 0x18 | 28E43000 | `SLT r7, r4, r6` | 1 in lanes with i < n |
| 0x1C | EC00000E | `SSY done` | reconverge at `done` (imm 14: 0x20 + 14 × 4 = 0x58) |
| 0x20 | E407000C | `BZ r7, skip` | lanes with i ≥ n go to `skip` (imm 12: 0x24 + 12 × 4 = 0x54) |
| 0x24 | C1050000 | `LDW r8, 0(r5)` | argument 0: pointer A |
| 0x28 | C1250004 | `LDW r9, 4(r5)` | argument 1: pointer B |
| 0x2C | C1450008 | `LDW r10, 8(r5)` | argument 2: pointer C |
| 0x30 | 51640002 | `SHLI r11, r4, 2` | byte offset i × 4 |
| 0x34 | 05885800 | `ADD r12, r8, r11` | &A[i] |
| 0x38 | C1AC0000 | `LDW r13, 0(r12)` | A[i]: 8 consecutive words, one or two lines |
| 0x3C | 05895800 | `ADD r12, r9, r11` | &B[i] |
| 0x40 | C1CC0000 | `LDW r14, 0(r12)` | B[i] |
| 0x44 | 81ED7000 | `FADD r15, r13, r14` | the one floating-point operation |
| 0x48 | 058A5800 | `ADD r12, r10, r11` | &C[i] |
| 0x4C | C5EC0000 | `STW r15, 0(r12)` | C[i]: write-through to DRAM |
| 0x50 | F0000000 | `SYNC` | end of the body |
| 0x54 | F0000000 | `skip: SYNC` | end of the (empty) skip side |
| 0x58 | FC000000 | `done: EXIT` | converged; the warp finishes |

How the two `SYNC`s work in each case:

- **All lanes in range** (every warp but possibly the last): `BZ` finds T = 0 and falls through. The body runs with all lanes; the `SYNC` at 0x50 pops the SYNC entry and jumps to `done`. The `SYNC` at 0x54 is never executed. Such a warp executes 22 instructions.
- **No lanes in range**: `BZ` finds N = 0 and jumps to `skip`; that `SYNC` pops the SYNC entry and jumps to `done`.
- **Some lanes in range**: take n = 1003. The warp holding i = 1000–1007 has lanes 0–2 in range. `BZ` sees T = 0xF8 (lanes 3–7, where r7 = 0) and N = 0x07, so it pushes {DIV, 0x24, 07} and sends lanes 3–7 to `skip`. That `SYNC` pops the DIV entry, and lanes 0–2 run the body from 0x24. The body's `SYNC` then pops the SYNC entry, and all eight lanes meet at `done`. Only the one warp that straddles n pays for the divergence.

On the host, launching `vadd` is a handful of register writes. In Python-flavored pseudo-code (Chapter 31's `ember_rt.py` wraps these steps; the addresses are illustrative):

```python
KERNEL_PC, ARGS_PTR, NUM_WG, WG_SIZE, CTRL, STATUS, ERROR_CODE, CYCLES = 0x08, 0x0C, 0x10, 0x14, 0x00, 0x04, 0x1C, 0x18
BUSY, DONE, ERROR = 0x1, 0x2, 0x4

code_addr, args_addr = 0x0000_1000, 0x0000_0800
a_addr, b_addr, c_addr = 0x0010_0000, 0x0050_0000, 0x0090_0000

write_dram(code_addr, vadd_words)               # the 23 words in the table above
write_dram(a_addr, a_values)
write_dram(b_addr, b_values)
write_dram(args_addr, [a_addr, b_addr, c_addr, n])
reg_write(KERNEL_PC, code_addr)
reg_write(ARGS_PTR, args_addr)
reg_write(WG_SIZE, 64)                          # 8 full warps per workgroup
reg_write(NUM_WG, (n + 63) // 64)               # enough workgroups to cover n
reg_write(CTRL, 1)                              # START
while not (reg_read(STATUS) & (DONE | ERROR)):
    pass
if reg_read(STATUS) & ERROR:
    raise RuntimeError(f"Ember error {reg_read(ERROR_CODE)}")
c_values = read_dram(c_addr, n)
print("kernel took", reg_read(CYCLES), "cycles")
```

**What to expect.** For n = 2^20 (about one million elements), `vadd` moves 12 bytes per element, 12.6 MB in total, which takes at least 9.7 ms at 1.3 GB/s. It also issues 22 warp-instructions per warp × 131,072 warps = 2.9 million warp-instructions, which take at least 7.2 ms at 4 instructions per cycle (one per core) and 100 MHz. Both limits are close, and the blocking L1 means memory and issue overlap imperfectly, so the real time will be higher; Chapter 32 measures it with the CYCLES register. One practical trap: the L1 is direct-mapped, so if A and B start at addresses that differ by a multiple of 4 KiB, A[i] and B[i] map to the same cache line and evict each other on every access. Offsetting one array by a line or two avoids it.

## 27.11 Resource estimate and peak performance

Everything in this section is an **estimate** made before writing the RTL. The real numbers come from Vivado's utilization report in [Chapter 32](32-verification-and-fpga.md).

The XC7A100T on the Arty A7-100T provides:

| Resource | Available |
|---|---|
| 6-input LUTs | 63,400 |
| Flip-flops | 126,800 |
| Block RAM | 135 × 36 Kb (each splits into 2 × 18 Kb), 4,860 Kb total |
| DSP48E1 slices | 240 |

**Block RAM budget.**

| Memory | Size (logical) | How it maps | 36 Kb blocks (estimate) |
|---|---|---|---|
| Register files | 4 cores × 8 KiB × 3 copies = 96 KiB | 8 lane slices × 3 copies per core; each copy is 256 × 32 bits in one 18 Kb half-block: 24 halves = 12 blocks per core | 48 |
| Shared memory | 4 × 16 KiB = 64 KiB | 8 banks per core, each 512 × 32 bits in one 18 Kb half-block: 4 blocks per core | 16 |
| Instruction caches | 4 × 4 KiB | 1K × 32-bit data array: 1 block per core; tags in LUT RAM | 4 |
| L1 data caches | 4 × 4 KiB | 1 block if read one word at a time; about 4 if built 256 bits wide so a half line reaches 8 lanes at once; budget 4 per core, tags in LUT RAM | 4–16 |
| Total for Ember | 96 + 64 + 32 KiB | | 72–84 of 135 |

That leaves roughly 50 blocks for FIFOs in the memory path, the host bridge and debugging logic. Note that the register files alone use more than a third of the chip's block RAM, because of the 3× replication and because each 1 KiB copy occupies a whole 18 Kb half-block (2.25 KiB). This is the main reason Ember stops at four cores on this board.

**DSP budget.** A DSP48E1 multiplies 25 × 18 bits.

- An FP32 multiplier needs a 24 × 24-bit mantissa product: split one operand into 17 + 7 bits and use two DSP slices, about **2 per lane**. The same multiplier serves `FMUL` and `FFMA`.
- `MUL` and `MAD` need the low 32 bits of a 32 × 32 product. Splitting each operand into 17-bit and 15-bit halves needs three partial products (the high × high term falls entirely above bit 31), about **3 per lane**.
- Total: 32 lanes × 5 = **160 of 240** DSP slices (67%). If that turns out too tight, the integer multiply can share the FP mantissa multiplier or be built from LUTs.

**LUTs** are harder to predict before writing the RTL. The FP32 adders (with alignment and normalization shifters) are the largest consumers, followed by the per-lane ALUs, the coalescer and the shifting and muxing in the LSU. Chapter 32 reports the real figure.

**Peak performance.**

| Quantity | Calculation | Value |
|---|---|---|
| Peak FP32 | 4 cores × 8 lanes × 2 FLOP (FMA) × 100 MHz | 6.4 GFLOP/s |
| Peak issue rate | 4 cores × 1 warp-instruction × 100 MHz | 400 M warp-instructions/s (3.2 G thread-instructions/s) |
| Shared-memory bandwidth | 4 cores × 8 banks × 4 B × 100 MHz | 12.8 GB/s |
| DRAM bandwidth | 16-bit DDR3L, peak | ~1.3 GB/s |
| Ridge point | 6.4 GFLOP/s ÷ 1.3 GB/s | ≈ 4.9 FLOP/byte |

![Figure 27.7: The roofline of Ember v1 on the Arty A7-100T](images/ch27-roofline.svg)

*Figure 27.7: Ember v1's roofline ([Chapter 25](25-performance-analysis.md)). Kernels below about 4.9 FLOP per byte of DRAM traffic are bandwidth-bound. `vadd`, at 1 FLOP per 12 bytes, can reach at most about 0.11 GFLOP/s, under 2% of peak; a tiled matrix multiply that reuses data from shared memory can approach the compute roof.*

The lesson of the roofline is the same for Ember as for a large GPU: arithmetic is cheap and data movement is expensive. A real GPU has far more of both, but its ridge point sits in the same general range, which is why the techniques of Part IV (coalescing, shared-memory tiling, caching) matter on Ember just as they do on production hardware.

## Key Takeaways

- Ember v1 is a compute-only SIMT GPU: 4 cores × 8 lanes × 8 warps, 32 registers per thread, 16 KiB shared memory, 4 KiB instruction and data caches per core, INT32 and FP32, at 100 MHz on an Arty A7-100T.
- Every parameter is a trade-off made for an FPGA and for teaching: 8-lane warps for DSP budget and readable masks, 8 warps for latency hiding, 3 register-file copies for 3 read ports from 2-port block RAMs, write-through L1s for a simple coherence rule, one workgroup per core for a simple dispatcher.
- The core is an in-order F-D-I-R-X-W pipeline issuing one warp-instruction per cycle, with a scoreboard (1 bit per register per warp) and round-robin scheduling among ready warps.
- The ISA has 48 opcodes in six formats, all 32 bits, with the opcode in bits 31:26 and fixed register-field positions; comparisons produce 0/1 integers that branches test.
- Divergence uses an explicit SIMT stack: `SSY` pushes the reconvergence point, a divergent `BZ`/`BNZ` parks the not-taken lanes, and each `SYNC` pops one entry. An if/else needs at most 2 entries, a loop at most 8.
- Coherence is deliberately weak: L1s are invalidated at launch, cross-core communication within a kernel needs `ATOMADD`, and within a workgroup stores are visible after `BAR`.
- The host launches kernels by writing nine memory-mapped control registers; errors (stack overflow, illegal instruction, misalignment, bad launch) are reported in ERROR_CODE.
- Ember's ridge point is about 4.9 FLOP/byte, so most simple kernels are bandwidth-bound; the register files dominate the block-RAM budget.

## Check Your Understanding

1. A warp executes `BNZ r3, L` with active mask 0xF0, and r3 is nonzero only in lanes 4 and 5. What are T and N, what is pushed, and what are the new PC and active mask?
   <details><summary>Answer</summary>

   T = active lanes with r3 ≠ 0 = lanes 4 and 5 = 0x30. N = 0xF0 & ~0x30 = 0xC0 (lanes 6 and 7). Both are nonzero, so the warp pushes {DIV, pc = PC + 4, mask = 0xC0}, sets active = 0x30 and jumps to L. Lanes 0–3 were already inactive and are unaffected.

   </details>

2. Encode `SLT r7, r4, r6` and `ADDI r6, r6, -1` by hand.
   <details><summary>Answer</summary>

   `SLT` is R format with op 0x0A: (0x0A << 26) | (7 << 21) | (4 << 16) | (6 << 11) = 0x28000000 + 0x00E00000 + 0x00040000 + 0x00003000 = 0x28E43000. `ADDI` is I format with op 0x10: (0x10 << 26) | (6 << 21) | (6 << 16) | 0xFFFF = 0x40000000 + 0x00C00000 + 0x00060000 + 0xFFFF = 0x40C6FFFF.

   </details>

3. Why does Ember's register file use 3 block-RAM copies per lane slice, and how many 18 Kb half-blocks does that cost for the whole chip?
   <details><summary>Answer</summary>

   `FFMA` and `MAD` read three registers per cycle while another instruction may write one, but a block RAM has only two ports. Replicating each slice three times gives each read operand its own copy; writes go to all three. Each copy is 256 × 32 bits and occupies one 18 Kb half-block, so the chip needs 4 cores × 8 slices × 3 copies = 96 half-blocks, or 48 of the 135 36 Kb blocks.

   </details>

4. A warp's 8 lanes load the words at byte addresses 0x2000 + 64 × lane. How many memory requests does the coalescer send, and what would it be for 0x2000 + 4 × lane? For shared memory, how many passes does `LDS` need with byte offsets 32 × lane?
   <details><summary>Answer</summary>

   With a 64-byte stride every lane touches a different 64-byte line: 8 requests, sent one after another. With a 4-byte stride all 8 words lie in the line 0x2000–0x203F: 1 request. For shared memory, offset 32 × lane is word 8 × lane, and (8 × lane) & 7 = 0, so all 8 distinct words are in bank 0: 8 passes, an 8-way bank conflict.

   </details>

5. Two workgroups on different cores both execute `STW` to the same flag word, and a third workgroup polls it with `LDW` in a loop. Why is this program not correct on Ember v1, and how should it be written?
   <details><summary>Answer</summary>

   Within a kernel, plain stores from one core are not guaranteed visible to plain loads on another core: the polling core may keep hitting a stale copy of the line in its own L1. Cross-workgroup communication must use `ATOMADD`, which is performed at memory and bypasses L1. For example, the writers do `ATOMADD` of 1 on the flag, and the reader polls with `ATOMADD rX, rflag, r0` (adding zero), which returns the current value from memory.

   </details>

6. A kernel performs 8 FLOP per 4 bytes of DRAM traffic. What is its arithmetic intensity, is it compute- or bandwidth-bound on Ember, and what is its performance ceiling?
   <details><summary>Answer</summary>

   Intensity = 8 / 4 = 2 FLOP/byte, below the ridge of about 4.9, so it is bandwidth-bound. Its ceiling is 2 FLOP/byte × 1.3 GB/s = 2.6 GFLOP/s, about 41% of the 6.4 GFLOP/s peak.

   </details>

## Further Reading

- Tor M. Aamodt, Wilson Wai Lun Fung and Timothy G. Rogers, *General-Purpose Graphics Processor Architectures*, Synthesis Lectures on Computer Architecture, Morgan & Claypool, 2018. SIMT stacks, scheduling and memory systems in depth.
- David A. Patterson and John L. Hennessy, *Computer Organization and Design RISC-V Edition*, 2nd ed., Morgan Kaufmann, 2020. The RISC instruction-set principles Ember's ISA follows.
- AMD (Xilinx), *7 Series FPGAs Memory Resources User Guide* (UG473) and *7 Series DSP48E1 Slice User Guide* (UG479). The block RAM and DSP details behind the resource estimate.
- IEEE Std 754-2019, *IEEE Standard for Floating-Point Arithmetic*. The format and rounding rules Ember's FP32 subset is drawn from.

---

[← Previous: Hardware Design Methodology](26-hardware-design-methodology.md) · [Index](README.md) · [Next: Building the Compute Core in RTL →](28-compute-core-rtl.md)
