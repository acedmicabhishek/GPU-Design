# Chapter 10: Register File Design

> **Part III: Inside the Compute Core** · [← Previous: Execution Units and Number Formats](09-execution-units-and-number-formats.md) · [Index](README.md) · [Next: Memory Hierarchy Overview →](11-memory-hierarchy-overview.md)

The register file is the largest and busiest memory in a compute unit. It holds the private registers of every resident thread, which is what lets the scheduler switch warps (AMD: wavefronts; Vulkan and OpenCL: subgroups; Metal: SIMD-groups) every cycle at no cost. It must also feed every lane two or three operands per instruction, every cycle. These two demands pull in opposite directions: large memories are slow and expensive to give many ports, and fast many-ported memories are small. This chapter shows how GPU designers resolve that tension with banks, operand collectors and small operand caches, what each choice costs in area and energy, and how Ember sidesteps the problem on an FPGA by keeping three copies of everything.

**What you'll learn**
- Why GPU register files are so large, with worked numbers
- What bandwidth the register file must deliver, and why multi-ported SRAM is expensive
- How banking works, what a bank conflict is, and how compilers and hardware avoid them
- How operand collectors hide bank conflicts by gathering operands over several cycles
- How register reuse caches and register-file caches save energy
- How Ember builds three read ports and one write port from FPGA block RAM

---

## 10.1 Why GPU Register Files Are Huge

A CPU switches threads rarely. When the operating system does switch, it saves the old thread's registers to memory and loads the new one's, which takes on the order of microseconds. A GPU compute unit switches between warps as often as every cycle ([Chapter 6](06-latency-hiding-and-scheduling.md)). It can only do that if every resident warp's registers are already on chip, ready to read. Nothing is saved or restored: **the register file is the context storage for all resident threads at once.**

So its size is simply

$$\text{register file} = \text{resident threads} \times \text{registers per thread} \times 4 \text{ bytes}$$

Take a compute unit that keeps 2,048 threads resident (64 warps of 32) and gives each thread 32 registers:

$$2048 \times 32 \times 4 \text{ B} = 262{,}144 \text{ B} = 256 \text{ KB}$$

That is exactly what several real designs provide. NVIDIA's V100, A100 and H100 SMs each have 65,536 32-bit registers (256 KB), and AMD's GCN compute unit has four 64 KB vector register files, also 256 KB in total. For comparison, the L1 data cache of a CPU core is typically 32 to 48 KB, and a CPU core's own register files hold a few kilobytes.

Across a whole chip the numbers are larger still. Figure 10.1 compares the total register file, L1 plus shared memory, and L2 cache of three NVIDIA data-center GPUs.

![Figure 10.1: Total register file, L1 + shared memory and L2 capacity of three GPUs](images/ch10-onchip-storage.svg)

*Figure 10.1: On-chip SRAM per chip for NVIDIA V100 (80 SMs), A100 (108 SMs) and H100 SXM (132 SMs). Register files total 256 KB per SM. On V100, there is more register storage (20 MB) than L1 and shared memory combined (10 MB), and more than three times the L2 cache (6 MB).*

Why not just give each thread fewer registers and keep more warps instead? Because registers are the only storage that can feed the lanes at full speed. A kernel that runs short of registers must **spill** values to memory ([Chapter 8](08-instruction-set-architecture.md)), and a spill turns a free register read into a load with tens or hundreds of cycles of latency. The register file's size is a balance between registers per thread (fewer spills) and threads per unit (more latency hiding).

## 10.2 What the Register File Must Deliver

Size is half the problem. The other half is bandwidth. Consider one scheduler issuing one `FFMA d, a, b, c` per cycle for a 32-thread warp:

- **Reads:** 3 operands × 32 lanes × 4 bytes = 384 bytes per cycle
- **Writes:** 1 result × 32 lanes × 4 bytes = 128 bytes per cycle

Since all 32 lanes of a warp read the same register number, the register file is organized so that one **entry** (one row) holds one register for all lanes of one warp: a 32 × 32 = 1,024-bit-wide row. An instruction then needs three 1,024-bit reads and one 1,024-bit write per cycle.

The textbook solution is a memory with **three read ports and one write port** (3R1W), each port able to access any row every cycle. The trouble is what ports cost.

### 10.2.1 Why SRAM ports are expensive

A standard SRAM cell uses six transistors and has **one port**: one word line to select the row and one pair of bit lines to carry the data. Every extra port adds access transistors, another word line running horizontally through the cell and more bit lines running vertically. The cell grows in both directions as ports are added, so its area grows roughly with the square of the number of ports. A cell with four ports can easily be several times larger than a single-ported cell, and its longer word and bit lines also make every access slower and use more energy.

For a 256 KB structure, multiplying the area several times over is not acceptable. So GPU register files are built from simple single-ported (or one-read, one-write) SRAM **banks**, and the parallelism comes from having several of them.

*Table 10.1: Ways to get several operands per cycle*

| Technique | How it works | Main cost |
|---|---|---|
| True multi-port SRAM | every port reaches every row | area and energy grow fast with port count |
| Banking | split registers across several single-ported banks; read different banks in parallel | bank conflicts when operands share a bank |
| Replication | keep one full copy per read port; every write goes to all copies | storage and write energy multiplied by the number of copies |
| Multi-cycle reads | take several cycles to read an instruction's operands while the instruction is busy anyway | needs instructions that occupy the unit for several cycles |
| Operand caching | keep recently used operands in small buffers next to the ALUs | extra buffers, compiler or hardware to manage them |

Real GPUs combine several of these. Ember uses replication (Section 10.7).

## 10.3 Banking and Bank Conflicts

Split the register file into $B$ banks, each a single-ported SRAM that can read or write one 1,024-bit entry per cycle. The simplest mapping puts register $r$ in bank $r \bmod B$. Figure 10.2 shows four banks.

![Figure 10.2: Banked register file and bank conflicts](images/ch10-bank-conflicts.svg)

*Figure 10.2: With four banks and bank = register mod 4, `FFMA r4, r1, r2, r3` reads banks 1, 2 and 3 in the same cycle. `FFMA r4, r1, r5, r9` needs three reads from bank 1, which take three cycles: a bank conflict.*

If an instruction's source registers are in different banks, all of them are read in one cycle. If two or three of them are in the same bank, the reads must happen one after another. That is a **bank conflict**, and it delays the instruction by one cycle per extra read.

Three things reduce conflicts:

1. **More banks.** With more banks, three random registers are less likely to collide. But each bank needs its own decoders and sense amplifiers, and its output must be routed to the lanes.
2. **Smarter mapping.** Many warps run the same code, so they use the same register numbers at the same time. Adding the warp number to the bank index, $(r + w) \bmod B$, spreads the same register of different warps over different banks. This helps when instructions from several warps are collecting operands at once (Section 10.4).
3. **The compiler.** A register allocator that knows the bank mapping can choose register numbers so that an instruction's sources fall in different banks. Microbenchmark studies of NVIDIA GPUs report a small number of banks (two to four, depending on the generation) and measurable slowdowns for conflicting operands, and hand-tuned assembly libraries assign registers specifically to avoid them.

Writes need bank access too. A result arriving at writeback competes with reads for its bank's single port, unless the banks are 1R1W (one read port and one separate write port), which is a common compromise because a dedicated write port is much cheaper than extra read ports.

AMD's GCN shows a different way to get bandwidth: in time rather than space. Each wave64 instruction occupies its SIMD16 unit for four cycles ([Chapter 7](07-anatomy-of-a-compute-unit.md)), so the register file has four cycles to deliver that instruction's operands, one quarter of the wave at a time.

## 10.4 Operand Collectors

With banking alone, a conflicting instruction stalls the issue pipeline, and every instruction behind it waits. **Operand collectors** decouple issue from operand reading. Figure 10.3 shows the organization.

![Figure 10.3: Operand collector organization](images/ch10-operand-collector.svg)

*Figure 10.3: Issued instructions wait in collector units, each with a slot per source operand. An arbiter grants at most one read per bank per cycle among all pending requests, a crossbar delivers each bank's output to the right slot, and an instruction dispatches as soon as all its operands are present.*

The steps:

1. The scheduler issues an instruction into a free **collector unit**, a small buffer with the instruction and one slot per source operand (three slots for an FMA).
2. Each collector sends a read request for every operand it still needs.
3. The **arbiter** looks at all requests from all collectors and grants at most one per bank per cycle, choosing a set of requests that do not conflict.
4. A **crossbar** routes each bank's 1,024-bit output to the collector slot that asked for it.
5. When all of an instruction's operands have arrived, the collector **dispatches** it to its execution unit and becomes free.

The trick is that conflicts now only delay the instruction that has them. While `W5: FADD` waits for bank 1, the arbiter can serve `W0: FFMA` from banks 0, 2 and 3. With enough collectors, the banks stay busy almost every cycle and the register file delivers close to $B$ operands per cycle. This organization is modeled in detail in the widely used GPGPU-Sim simulator.

Collectors have costs of their own:

- **Storage.** Each collector holds up to three 128-byte operands. Four collectors per scheduler is 4 × 3 × 128 = 1.5 KB of fast flip-flop storage, per scheduler.
- **The crossbar.** Any bank to any slot, with 1,024-bit-wide paths. Wires this wide are a real share of the unit's area and energy.
- **Ordering hazards.** Instructions may now leave the collectors in a different order than they were issued. If a later instruction from the same warp writes a register that an earlier instruction is still waiting to read (a write-after-read hazard), the earlier one would read the wrong value. The design must prevent this, for example by tracking pending reads in the scoreboard or by letting only one instruction per warp occupy the collectors at a time.

## 10.5 Register Reuse Caches and Register-File Caches

Reading 1,024 bits from a large SRAM bank costs far more energy than reading them from a small buffer next to the ALUs. Meanwhile, many operands are used again almost immediately. In a matrix multiply's inner loop, for example, one element of A is multiplied by several elements of B in consecutive FMAs. Two mechanisms exploit this.

### 10.5.1 Operand reuse caches

Public reverse-engineering work on NVIDIA GPUs since Maxwell (for example Jia et al., 2018) describes a small **operand reuse cache**: one buffer per source-operand position of the execution unit. The compiler sets a **reuse flag** on a source operand when the next instruction of the same warp reads the same register in the same position. The hardware then keeps the value in the buffer, and the next instruction takes it from there instead of reading the bank.

```text
FFMA R10, R2.reuse, R20, R10    ; R2 read from its bank, kept in the slot-0 reuse buffer
FFMA R11, R2.reuse, R21, R11    ; R2 comes from the buffer: no bank read
FFMA R12, R2, R22, R12          ; R2 from the buffer again; no flag, so the buffer is released
```

This saves energy and removes a source of bank conflicts. It is controlled entirely by compiler-written bits (the scheduling-control fields of [Chapter 8](08-instruction-set-architecture.md)), so the hardware stays simple.

### 10.5.2 Register-file caches

A more general idea, studied by Gebhart and colleagues (ISCA 2011), is a small **register-file cache** per warp that holds recently written results. Their observation was that a large fraction of values are read only once, shortly after being produced. If that read hits the small cache, the value often never needs to reach the large register file at all. Combined with a two-level scheduler that limits how many warps are active at once (so the caches stay small), they reported substantial reductions in register-file access energy.

The general lesson for a designer: **the register file is a memory hierarchy too.** Main register file, collector buffers, reuse buffers and forwarding paths form levels, and moving an operand a shorter distance always saves energy.

## 10.6 Area and Power Trade-offs

Every technique in this chapter trades area, energy, complexity and performance against each other. Table 10.2 collects them.

*Table 10.2: Register file design levers*

| Lever | Helps | Hurts |
|---|---|---|
| Larger register file | occupancy, fewer spills | area, leakage power, access energy and latency |
| More banks | fewer conflicts | decoders, sense amps and crossbar width |
| Replicating for read ports | no conflicts at all | storage and write energy × number of copies |
| Operand collectors | hides conflicts | collector storage, crossbar, hazard logic |
| Reuse flags or register-file cache | energy, conflicts | compiler complexity, small extra buffers |
| Per-partition register files | shorter wires, simpler ports | a warp can only use its own partition's lanes |
| Dynamic allocation | registers sized to the actual kernel | allocation hardware; Apple's M3-generation "Dynamic Caching" is one example |

Some rules of thumb a designer can use:

- **Energy follows distance.** Reading a wide operand from a large SRAM array and driving it across the compute unit is expensive; architects have often pointed out that delivering operands can cost as much energy as the arithmetic itself. Keep register files close to their lanes, which is one reason every vendor partitions the compute unit ([Chapter 7](07-anatomy-of-a-compute-unit.md)).
- **Ports cost more than capacity.** Doubling capacity roughly doubles area; adding ports to every cell multiplies it. Prefer more banks and smarter scheduling over more ports.
- **Leakage scales with capacity.** A 256 KB register file leaks power whether or not its registers are in use. When few warps are resident, unused banks can be power-gated ([Chapter 24](24-power-clocks-thermals.md)).
- **Spare capacity is wasted capacity.** If kernels use fewer registers than provided and occupancy is capped by something else (warp slots or shared memory), part of the register file sits idle. Designs that let the register file and shared memory share one pool, or allocate it dynamically, recover that space.

To put an illustrative number on area: suppose an SRAM bit cell takes 0.03 µm² and decoders, sense amplifiers and wiring double the total. A 256 KB register file is 2,097,152 bits, so about $2 \times 10^6 \times 0.03 \times 2 \approx 0.13$ mm². Built from 3R1W cells at, say, four times the area, it would be about 0.5 mm² per compute unit, and over 60 mm² on a chip with 132 compute units. Those illustrative numbers show why nobody builds GPU register files with true multi-port cells.

## 10.7 Design Notes for Ember

Ember's register file is small: 8 warps × 8 lanes × 32 registers × 4 bytes = 8 KiB per core. On an FPGA, the natural building block is a **block RAM** with one read port and one independent write port. Ember needs three reads (`rs1`, `rs2`, `rs3` for `FFMA` and `MAD`) and one write per cycle, so it uses **replication** (Figure 10.4).

![Figure 10.4: Ember register file](images/ch10-ember-register-file.svg)

*Figure 10.4: Ember's register file is 8 lane slices. Each slice keeps three identical copies of that lane's registers for all 8 warps; each copy serves one read port, and the single write port writes all three copies at once.*

- **Lane slices.** Slice *i* holds lane *i*'s registers for all 8 warps: 8 × 32 = 256 words of 32 bits, addressed by `{warp[2:0], reg[4:0]}`. All 8 slices see the same addresses each cycle, so together they deliver a full warp-wide register.
- **Three copies.** Each copy is 256 × 32 bits (1 KiB) and serves one read port. Per core that is 8 × 3 = 24 memories, 24 KiB of block RAM for 8 KiB of registers.
- **One write port** per slice, shared by all three copies so they always hold the same values. Its enable is "this instruction writes `rd`" AND the lane's active-mask bit AND `rd ≠ 0`. Since `r0` is never written, it can be initialized to zero, or the read path can force `r0` to read as 0 (the multiplexer in the figure); [Chapter 28](28-compute-core-rtl.md) picks one.
- **No conflicts, no collectors.** Every instruction reads all its sources in the R stage in one cycle, and the issue stage reserves the writeback cycle, so the write port never sees two writers.

The price is 3× storage, which is cheap on an FPGA at this size. Each copy fills less than half of an 18 Kb Artix-7 block RAM (which can be configured as 512 × 36), so the same block RAMs could hold 16 warps' registers if a later version wanted more. A v2 with many more warps or registers might switch to banks and operand collectors instead ([Chapter 33](33-toward-silicon.md)).

## Key Takeaways

- A GPU register file holds the registers of every resident thread; its size is threads × registers × 4 B, and 256 KB per compute unit is common.
- Feeding one FMA per cycle for a 32-thread warp takes 384 bytes of reads and 128 bytes of writes per cycle, organized as 1,024-bit rows, one register for all lanes of a warp.
- Multi-ported SRAM cells grow roughly with the square of the port count, so large register files are built from single-ported or 1R1W banks.
- Banking gives parallel reads cheaply but causes bank conflicts; more banks, warp-swizzled mapping and bank-aware register allocation reduce them.
- Operand collectors let conflicting instructions wait without stalling others; their costs are buffer storage, a wide crossbar and hazard tracking.
- Reuse flags and register-file caches serve operands from small buffers, saving energy and avoiding bank reads.
- Ember replicates each lane's registers three times in FPGA block RAM to get three read ports and one write port with no conflicts, at 3× storage.

## Check Your Understanding

1. A compute unit supports 48 resident warps of 32 threads, and the designers want kernels with up to 64 registers per thread to reach full occupancy. How large must the register file be?
   <details><summary>Answer</summary>

   48 × 32 = 1,536 threads. 1,536 × 64 registers × 4 B = 393,216 B = 384 KB.

   </details>

2. With 4 banks and bank = register mod 4, how many cycles does each instruction need to read its operands? (a) `FFMA r10, r2, r6, r7` (b) `FFMA r10, r1, r2, r3` (c) `FFMA r10, r4, r8, r12`
   <details><summary>Answer</summary>

   (a) r2 and r6 are both in bank 2, r7 in bank 3: 2 cycles. (b) banks 1, 2, 3: 1 cycle. (c) r4, r8 and r12 are all in bank 0: 3 cycles.

   </details>

3. You need 3 read ports and 1 write port for an 8 KiB register file. Compare replication from 1R1W memories with 4 single-ported banks. What does each cost?
   <details><summary>Answer</summary>

   Replication: 3 copies, 24 KiB of storage; every write updates all 3 copies (3× write energy); reads never conflict and need no arbiter or crossbar. Four banks: 8 KiB of storage, but reads conflict whenever two operands share a bank, and the single port per bank is shared between reads and writes. Hiding those conflicts needs operand collectors, an arbiter and a crossbar, which cost logic and wiring. For a small register file on an FPGA, replication is simpler; for a 256 KB register file on a chip, tripling storage is too expensive, so banking wins.

   </details>

4. A design has 4 collector units per scheduler, each with 3 operand slots, for 32-lane warps with 32-bit registers. How many bytes of collector storage does that take, and why does the crossbar matter more than that storage?
   <details><summary>Answer</summary>

   4 × 3 × 32 × 4 B = 1,536 B per scheduler. The storage is small. The crossbar must connect every bank to every slot with 1,024-bit-wide paths; with 4 banks and 12 slots, that is a large amount of wide wiring and multiplexing, which costs more area and energy than the buffers themselves.

   </details>

5. In the three-FFMA reuse example in Section 10.5.1, how many bank reads does the reuse flag save, and what condition must hold for the compiler to set it?
   <details><summary>Answer</summary>

   Without reuse, R2 would be read from its bank three times; with reuse it is read once, saving two bank reads (and any conflicts they would have caused). The compiler sets the flag only when the next instruction of the same warp reads the same register in the same operand position and nothing writes that register in between.

   </details>

6. Each Ember register copy is 256 × 32 bits, but the smallest Artix-7 block RAM is 18 Kb, configurable as 512 × 36. What fraction of each block RAM is used, and what parameter could Ember raise without using more block RAMs?
   <details><summary>Answer</summary>

   256 × 32 = 8,192 bits out of 18,432, about 44%. Doubling the address range to 512 entries fits in the same block RAM, so Ember could hold 16 warps of 32 registers per core (or 8 warps of 64 registers, if the ISA's 5-bit register fields were widened) without using more block RAMs, though the scoreboard, instruction buffers and warp state would grow.

   </details>

## Further Reading

- Mark Gebhart, Daniel R. Johnson, David Tarjan, Stephen W. Keckler, William J. Dally, Erik Lindholm and Kevin Skadron, "Energy-efficient Mechanisms for Managing Thread Context in Throughput Processors", *ISCA*, 2011. Register-file caches and two-level scheduling.
- Ali Bakhoda, George L. Yuan, Wilson W. L. Fung, Henry Wong and Tor M. Aamodt, "Analyzing CUDA Workloads Using a Detailed GPU Simulator", *ISPASS*, 2009. Introduces GPGPU-Sim, including its operand collector model.
- Tor M. Aamodt, Wilson Wai Lun Fung and Timothy G. Rogers, *General-Purpose Graphics Processor Architectures*, Morgan & Claypool (Synthesis Lectures on Computer Architecture), 2018. Covers register file and operand collector design.
- Zhe Jia, Marco Maggioni, Benjamin Staiger and Daniele P. Scarpazza, "Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking", arXiv:1804.06826, 2018. Measured register banks and reuse caches.

---

[← Previous: Execution Units and Number Formats](09-execution-units-and-number-formats.md) · [Index](README.md) · [Next: Memory Hierarchy Overview →](11-memory-hierarchy-overview.md)
