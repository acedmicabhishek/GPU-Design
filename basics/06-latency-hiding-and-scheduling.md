# Chapter 6: Latency Hiding and Scheduling

> **Part II: The Programming and Execution Model** · [← Previous: SIMT Execution](05-simt-execution.md) · [Index](README.md) · [Next: Anatomy of a Compute Unit →](07-anatomy-of-a-compute-unit.md)

A load from DRAM takes hundreds of cycles. Even an addition takes several cycles to come out of a pipelined ALU. A CPU spends much of its silicon trying to avoid waiting for these results: big caches, branch predictors, out-of-order execution. A GPU spends its silicon differently. It keeps many warps resident on each compute unit and, every cycle, issues an instruction from whichever warp is ready, so that while some warps wait, others work. This chapter explains how that works, how to calculate how many warps are enough, how the hardware tracks which warps are ready, which warp it should pick, and what limits the number of resident warps. These are the questions that size the register file, the scheduler and the scoreboard of every GPU, including Ember.

**What you'll learn**
- Why GPUs hide latency by switching warps instead of avoiding it with caches and speculation
- How to use Little's law to compute how many warps (or how many bytes in flight) a design needs
- How a scoreboard tracks pending register writes and decides when a warp can issue
- Scheduling policies: loose round-robin, greedy-then-oldest and two-level scheduling
- What occupancy is, how to calculate it, and why more is not always better
- How Ember's 8 warp slots, scoreboard and one-workgroup-per-core rule play out

---

## 6.1 The latency problem

**Latency** is the time from starting an operation to having its result. **Throughput** is how many operations finish per unit of time. Pipelined hardware can have high throughput and long latency at once: an FP32 multiply-add unit may accept a new operation every cycle but deliver each result four or more cycles later.

Here are typical orders of magnitude on a recent GPU, in core clock cycles. They are illustrative: exact values vary by product and are usually measured with microbenchmarks rather than published.

| Operation | Typical latency (cycles, illustrative) |
|---|---|
| Integer or FP32 add, multiply, FMA (until a dependent instruction can use the result) | 4–6 |
| Shared memory load | 20–30 |
| L1 cache hit | 20–40 |
| L2 cache hit | 150–300 |
| DRAM access | 400–800 |

A thread that issues a DRAM load and then needs the value must wait hundreds of cycles. If the hardware ran only that thread, the lanes would sit idle almost all the time. Something must fill the gap.

## 6.2 Two answers: avoid the wait, or hide it

**The CPU answer: avoid waiting.** A CPU core is built to make one thread fast. Large caches (several MiB) keep data close so most loads take a few cycles. Hardware prefetchers fetch data before it is asked for. Branch predictors and out-of-order execution let the core run ahead and find independent instructions while a load is outstanding, up to a few hundred instructions ahead. All of this costs area and power per thread, and it only works when the program has enough independent work within its next few hundred instructions.

**The GPU answer: hide the wait.** A GPU compute unit keeps many warps resident at once, often 32 to 64. Each cycle, the warp scheduler picks a warp whose next instruction is ready and issues it. When a warp stalls on a load, it simply is not picked until its data arrives; other warps use the issue slots meanwhile. This is **fine-grained multithreading**: switching between threads every cycle.

Switching is free because nothing has to be saved or restored. Every resident warp's state (its PC, active mask, SIMT stack and all its registers) stays in the compute unit the whole time. Compare an operating-system context switch, which copies registers to memory and takes microseconds, or CPU simultaneous multithreading, which keeps 2 (sometimes up to 8) threads per core. A GPU keeps dozens of warps, each of 32 or 64 threads, per compute unit. The price is a huge register file: [Chapter 10](10-register-file-design.md) explains why a compute unit holds hundreds of KiB of registers, more than its L1 cache.

The idea is old. The CDC 6600 (1964) ran its peripheral processors as a "barrel" of contexts taking turns, and the Denelcor HEP (1982) and Tera MTA (1990s; 128 hardware threads per processor) were general-purpose machines built entirely on fine-grained multithreading to hide memory latency. GPUs brought the idea to the mass market, combined with SIMD lanes.

The approach has a precondition: there must be **many independent threads**. That is exactly what the programming model of [Chapter 4](04-gpu-programming-models.md) provides. It also makes GPUs bad at what CPUs are good at: a single thread on a GPU runs slowly, because nothing hides its latency.

## 6.3 Fine-grained multithreading in action

Figure 6.1 shows the effect with small numbers. Each warp issues four instructions, the fourth of which is a load, and then must wait 12 cycles for the load's data before it can continue.

![Figure 6.1: Warps interleaving to cover a memory stall](images/ch06-warp-interleaving.svg)

*Figure 6.1: (a) With one warp, the issue slot is idle for the whole 12-cycle wait. (b) With four warps, each warp's wait is covered by the other three warps' instructions, and the scheduler issues every cycle.*

With one warp, the scheduler issues 8 instructions in 20 cycles: 40% busy. With four warps, while warp 0 waits during cycles 4 to 15, warps 1, 2 and 3 each issue their four instructions, which takes exactly 12 cycles. Warp 0's data arrives just as warp 3 runs out of work, and the issue slot is never idle.

Two things to notice. First, the *latency* of each warp did not change: warp 0 still waits 12 cycles. What improved is *throughput*: the compute unit finishes four warps' worth of work (32 instructions) in 32 cycles, where one warp alone needed 20 cycles for 8 instructions. GPUs trade single-thread latency for throughput, deliberately. Second, the number of warps needed depends on the ratio of latency to work: with 3 warps there would be 4 idle cycles per round, and with 5 warps there would always be one more ready warp than the scheduler can use. The next section turns that into a formula.

## 6.4 How many warps? Little's law

**Little's law**, from queueing theory, says that in any steady system:

$$\text{items in flight} = \text{latency} \times \text{throughput}$$

If a pipe delivers one item per cycle and each item spends 400 cycles in the pipe, then 400 items must be inside the pipe at any moment. If fewer are in flight, the pipe cannot deliver one per cycle. The law needs no assumptions about how items arrive; it is just counting.

### 6.4.1 Warps needed to keep the scheduler busy

Suppose each warp issues C instructions and then waits L cycles on a long-latency result before it can continue. One warp contributes C instructions every C + L cycles. To issue one instruction per cycle we need

$$N \ge \frac{C + L}{C} = 1 + \frac{L}{C}$$

warps. Check against Figure 6.1: C = 4, L = 12 gives N = 1 + 3 = 4.

Some realistic illustrations:

- **Arithmetic chains.** If every instruction depends on the one before it and the dependent-use latency is 4 cycles, then C = 1 and L = 3 extra cycles of waiting, so N = 4 warps. With two independent chains per warp (instruction-level parallelism, ILP), C = 2 and 2 warps suffice.
- **Memory-bound loops.** If a warp runs C = 10 instructions between loads and a load takes L = 400 cycles, then N = 1 + 400 / 10 = 41 warps. This is why compute units are built with room for dozens of resident warps: 40 wavefronts on an AMD GCN compute unit, and up to 64 warps per SM on many NVIDIA generations.

### 6.4.2 Bytes in flight to keep DRAM busy

Little's law also sizes the memory system. Take an illustrative GPU with 80 compute units at 1.5 GHz, 1 TB/s of DRAM bandwidth and an average load latency of 400 ns (600 cycles):

- Across the chip, bytes in flight = 1 TB/s × 400 ns = **400 KB**.
- Per compute unit, its fair share of bandwidth is 10¹² / (80 × 1.5 × 10⁹) ≈ 8.3 bytes per cycle. Bytes in flight per compute unit = 8.3 × 600 = 5,000 bytes.
- A fully coalesced warp load of 32 lanes × 4 bytes is 128 bytes, so each compute unit needs about 5,000 / 128 ≈ 39 loads in flight. If each warp has one outstanding load, that is about 39 warps.

![Figure 6.2: Little's law drawn to scale](images/ch06-littles-law.svg)

*Figure 6.2: Little's law drawn to scale for one compute unit of the illustrative GPU. With 40 requests in flight the memory pipe is full; with 10 it delivers only a quarter of the available bandwidth.*

With only 10 warps, the compute unit has 10 × 128 = 1,280 bytes in flight and gets 1,280 / 600 ≈ 2.1 bytes per cycle, about a quarter of its share, no matter how fast DRAM is. Latency, not bandwidth, becomes the limit. This calculation drives several design decisions: the number of warp slots, the size of the register file (to hold those warps), and the number of outstanding misses the caches must track ([Chapter 13](13-load-store-path.md) calls these MSHRs).

There are two ways to get more in flight: more warps (**thread-level parallelism**, TLP) or more independent operations per warp (**instruction-level parallelism**, ILP), such as a warp that issues four independent loads before using any of them. The hardware does not care which; Little's law counts operations in flight, not warps.

## 6.5 Tracking dependencies: the scoreboard

To pick a ready warp, the scheduler has to know which warps are *not* ready, and the main reason a warp is not ready is that its next instruction needs a result that has not been written yet. GPUs issue instructions in order within each warp, so the problem is simpler than in an out-of-order CPU, but it still needs hardware.

The classic structure is a **scoreboard**: one *pending* bit per register per warp.

- When an instruction that writes register rd **issues**, set warp w's bit for rd.
- When its result is **written back**, clear the bit.
- An instruction **may issue** only if the bits for all its source registers and its destination register are clear.

![Figure 6.3: A scoreboard and the issue check for one warp](images/ch06-scoreboard.svg)

*Figure 6.3: Warp 3's next instruction, FADD r7, r4, r5, cannot issue because r4 is still pending from an earlier load. The bottom row shows the life of the r4 bit.*

The source check prevents a read-after-write hazard: reading r4 before the load has written it. The destination check prevents a write-after-write hazard: if a slow load to r7 were still in flight when a fast ADD to r7 issued, the load's late writeback could overwrite the ADD's newer value. A write-after-read hazard cannot happen here, because an in-order pipeline reads an instruction's operands right after issue, before any younger instruction can write. [Chapter 3](03-hardware-foundations.md) introduced pipeline hazards.

The cost is small for a small core and large for a big one. Ember needs 8 warps × 32 registers = 256 bits. A compute unit with 64 warps and up to 255 registers per thread would need over 16,000 bits, checked every cycle for several warps. Larger designs therefore often keep a short list of pending destination registers per warp instead, and compare each instruction's operands against that list.

Not every dependency needs dynamic tracking. Arithmetic latencies are fixed and known to the compiler, so some instruction sets move that part of the job into software. AMD's GCN and RDNA instruction sets have explicit wait instructions (`s_waitcnt`) that stall a wavefront until its count of outstanding memory operations of a given kind drops to a value the compiler chooses. NVIDIA's native instruction sets since the Kepler and Maxwell generations are reported, from reverse-engineering studies, to carry compiler-generated stall counts and dependency-barrier indices alongside each instruction. Either way, variable-latency operations such as memory accesses still need some hardware tracking.

A warp can also be not-ready for reasons other than register dependencies:

```mermaid
stateDiagram-v2
    [*] --> Ready: warp created
    Ready --> Ready: issued, next instruction independent
    Ready --> WaitOperand: next instruction needs a pending register
    WaitOperand --> Ready: writeback clears the bit
    Ready --> WaitUnit: needed execution unit busy
    WaitUnit --> Ready: unit free
    Ready --> AtBarrier: issued a barrier
    AtBarrier --> Ready: whole workgroup arrived
    Ready --> NoInstruction: instruction buffer empty
    NoInstruction --> Ready: fetch and decode done
    Ready --> [*]: issued EXIT
```

*Figure 6.4: The states of one warp slot as the scheduler sees it. Only warps in Ready are candidates each cycle.*

Profilers report exactly these states as "stall reasons" ([Chapter 25](25-performance-analysis.md)), which tells you which one is limiting a kernel.

## 6.6 The warp scheduler and its policies

Every cycle, the warp scheduler does three things:

1. **Find the candidates**: warps with a decoded instruction waiting, scoreboard clear, the needed unit free and not waiting at a barrier.
2. **Pick one** according to a policy.
3. **Issue it**: send it to register read, update the scoreboard, and advance that warp's PC.

The selection is a priority encoder over the ready bits, and it is on the critical path of the core, so it must be simple. Large compute units split their warps among several schedulers, each with its own slice of the execution units, to keep each selection small. NVIDIA compute units since the Maxwell generation are divided into four partitions, each with its own scheduler. AMD's GCN compute units have four SIMD units, each holding up to 10 wavefronts.

When several warps are ready, the choice does not change correctness, but it changes performance, sometimes a lot.

### 6.6.1 Loose round-robin

**Loose round-robin** (LRR) takes the warps in a fixed circular order, starting after the last one issued, and skips any that are not ready ("loose" because of the skipping). It is simple and fair: every ready warp gets its turn.

Its weakness is that it makes warps advance at the same speed. If all warps run the same code, they reach their long-latency loads at almost the same moment, all stall together, and nobody is left to fill the gap.

### 6.6.2 Greedy-then-oldest

**Greedy-then-oldest** (GTO) keeps issuing from the same warp as long as it is ready, and when it stalls, switches to the *oldest* ready warp (the one that started first). This staggers the warps: one runs ahead to its load while the others are still in their compute phase, so each warp's wait is covered by others' work.

![Figure 6.5: Loose round-robin versus greedy-then-oldest](images/ch06-scheduling-policies.svg)

*Figure 6.5: Four warps, each running 3 instructions, a load and 4 instructions that use the load. Round-robin brings all four to their loads together and leaves a 9-cycle hole; greedy-then-oldest staggers them and finishes in 32 cycles instead of 41.*

GTO has a second benefit: a warp that runs for a while tends to reuse the cache lines it just brought in before other warps evict them, so cache hit rates improve. Rogers, O'Connor and Aamodt used GTO as a strong baseline in their 2012 study of cache-conscious scheduling, which goes one step further and limits the number of warps allowed to run when it detects that they are thrashing the L1 cache. GTO is less fair than round-robin: a warp that always stays ready can delay the others, which matters when warps must reach a barrier together.

### 6.6.3 Two-level scheduling

A **two-level scheduler** splits the resident warps into a small **active set** (say 8 warps) that the scheduler chooses from every cycle, and a larger **pending set**. When an active warp hits a long-latency operation, it is moved to the pending set and a ready pending warp takes its place. Two papers proposed this in 2011:

- Narasiman and colleagues grouped warps into fetch groups and prioritized one group at a time, so that groups reach their long-latency operations at different times, the same staggering effect as GTO.
- Gebhart and colleagues used the small active set to save energy: the selection logic is smaller, and a small register-file cache only needs to hold the active warps' operands ([Chapter 10](10-register-file-design.md)).

| Policy | Rule | Strength | Weakness |
|---|---|---|---|
| Loose round-robin | next ready warp in circular order | simple, fair | warps stall together |
| Greedy-then-oldest | same warp while ready, else oldest ready | staggers stalls, better cache locality | less fair |
| Two-level | choose from a small active set; swap stalled warps out | small fast selection logic, energy savings | more state to manage |

Vendors do not publish their exact policies, but the published research and measured behaviour suggest that commercial schedulers blend these ideas.

## 6.7 Occupancy

Latency hiding needs resident warps, and resident warps need resources. **Occupancy** is the ratio

$$\text{occupancy} = \frac{\text{resident warps on a compute unit}}{\text{maximum warps the compute unit can hold}}$$

Warps become resident a whole workgroup at a time, so occupancy is computed in workgroups. A workgroup can start on a compute unit only if the unit has enough of **every** resource the workgroup needs:

- **Registers**: threads per workgroup × registers per thread (the compiler reports registers per thread).
- **Shared memory**: whatever the kernel declares per workgroup.
- **Warp slots**: warps per workgroup.
- **Workgroup slots**: a hardware limit on the number of resident workgroups.

The number of resident workgroups is the minimum over all four limits.

### 6.7.1 A worked calculation

Take an illustrative compute unit with 65,536 32-bit registers, 64 KiB of shared memory, 48 warp slots and 16 workgroup slots, and a kernel with 256 threads per workgroup (8 warps of 32), 40 registers per thread and 12 KiB of shared memory per workgroup.

![Figure 6.6: Occupancy calculator](images/ch06-occupancy-calculator.svg)

*Figure 6.6: Each resource allows a different number of resident workgroups. The smallest, shared memory at 5, decides: 40 of 48 warps, 83% occupancy.*

1. **Registers:** one workgroup needs 256 × 40 = 10,240 registers; 65,536 / 10,240 = 6.4, so 6 workgroups.
2. **Shared memory:** 64 KiB / 12 KiB = 5.3, so 5 workgroups.
3. **Warp slots:** 48 / 8 = 6 workgroups.
4. **Workgroup slots:** 16.

Resident workgroups = min(6, 5, 6, 16) = 5, which is 40 warps out of 48: **83% occupancy**, limited by shared memory.

What if the compiler needed 64 registers per thread? Then each workgroup needs 16,384 registers, only 4 fit, and occupancy drops to 32 / 48 = 67% with registers as the limiter. What if you used 1,024-thread workgroups? Each is 32 warps, only one fits in 48 slots, and occupancy is 67% regardless of registers or shared memory. Workgroup size quantizes occupancy.

Real hardware adds **allocation granularity**: registers and shared memory are handed out in fixed-size chunks (per warp or per workgroup), so a kernel may use a little more than it asks for. Vendors publish occupancy calculators and the exact rules. The structure of the calculation, a minimum over resources, does not change.

### 6.7.2 The register trade-off

Registers per thread are the most common limiter, and they are a two-sided trade. Fewer registers per thread means more resident warps, but if the compiler is forced below what the kernel needs, it **spills** values to memory (CUDA's "local memory", [Chapter 4](04-gpu-programming-models.md)), adding loads and stores. APIs let the programmer steer the compiler, for example CUDA's `__launch_bounds__` attribute, which states the workgroup size and minimum resident workgroups the kernel should allow.

### 6.7.3 More occupancy is not always better

Occupancy is a means, not a goal. Little's law asks for enough operations *in flight*, not enough warps. A kernel with a lot of ILP, such as one that keeps several independent loads or several independent accumulators per thread, can saturate the hardware at low occupancy, and it gains from the extra registers each thread gets. Vasily Volkov's 2010 talk "Better Performance at Lower Occupancy" showed kernels, including matrix multiply, running faster at lower occupancy for exactly this reason. Conversely, more warps can hurt when they compete for a small L1 cache and evict each other's data, which is the effect cache-conscious scheduling throttles. The useful question is: *how many independent operations are in flight, and is that enough to cover the latency?*

## 6.8 Design Notes for Ember

Ember is a small instance of everything in this chapter.

**Scheduler and scoreboard.** Each core holds 8 warps. The issue stage picks one warp per cycle by loose round-robin among warps whose buffered instruction is ready: scoreboard clear for all sources and the destination, needed unit free, not waiting at a barrier. The scoreboard is one pending bit per register per warp, 8 × 32 = 256 bits, exactly the structure of Figure 6.3. Fetch rotates separately among warps whose 1-entry instruction buffer is empty.

**Occupancy.** The register file holds all 32 registers of all 64 threads (8 KiB, stored three times for three read ports), so registers never limit occupancy. A core runs one workgroup at a time, and that workgroup gets all 16 KiB of shared memory, so shared memory never limits it either. The only limiter is workgroup size, and occupancy = WG_SIZE / 64:

| WG_SIZE | Warps per core | Occupancy |
|---|---|---|
| 8 | 1 | 12.5% |
| 16 | 2 | 25% |
| 32 | 4 | 50% |
| 64 | 8 | 100% |

Ember kernels should use 64-thread workgroups where the algorithm allows. Several workgroups per core, which would let small workgroups fill the core, is a v2 extension ([Chapter 33](33-toward-silicon.md)).

**Arithmetic latency.** If a scoreboard bit clears at the end of writeback, an FPU result (4 execute stages) is usable about 7 cycles after its instruction issues, and an ALU result about 4 cycles after; [Chapter 28](28-compute-core-rtl.md) fixes the exact timing. By Little's law, warps that each run dependent FP chains need about 7 warps to issue every cycle. Eight is just enough.

**Memory latency.** The L1 is blocking: one miss outstanding per core. While one warp waits on a miss, other warps can issue ALU and FPU work, but every other memory instruction waits for the LSU, so Ember hides memory latency only with arithmetic. If a miss takes about 30 core cycles (an assumption; it depends on the DDR3 controller and arbitration), one core pulls at most 64 B / 30 cycles ≈ 2.1 B per cycle, about 213 MB/s at 100 MHz, and four cores about 850 MB/s, below the board's roughly 1.3 GB/s peak. A non-blocking L1 with MSHRs ([Chapter 13](13-load-store-path.md)) is the natural upgrade.

## Key Takeaways

- GPUs hide latency by keeping many warps resident and issuing from a ready one every cycle; switching costs nothing because all warp state stays on-chip.
- This trades single-thread latency for throughput and needs many independent threads, which the programming model supplies.
- Little's law (in flight = latency × throughput) sizes everything: about 1 + L/C warps to keep the issue slot busy, and bandwidth × latency bytes in flight to keep DRAM busy.
- A scoreboard of pending-write bits, checked for sources and destination, decides when a warp's next instruction can issue.
- Loose round-robin is simple and fair but lets warps stall together; greedy-then-oldest and two-level scheduling stagger stalls and improve locality.
- Occupancy is the minimum over registers, shared memory, warp slots and workgroup slots; enough operations in flight is the real goal, and ILP can substitute for occupancy.
- Ember: 8 warp slots, a 256-bit scoreboard, loose round-robin, occupancy = WG_SIZE / 64, and one outstanding miss per core.

## Check Your Understanding

1. Each warp of a kernel runs 20 instructions between DRAM loads, and a load takes 500 cycles. How many warps does a single-issue scheduler need to stay busy?
   <details><summary>Answer</summary>

   N = 1 + L / C = 1 + 500 / 20 = 26 warps. With fewer, the scheduler has idle cycles; with ILP (say two independent loads per warp in flight) roughly half as many would do.

   </details>

2. A GPU has 2 TB/s of DRAM bandwidth and an average memory latency of 500 ns. How many bytes must be in flight across the chip to use all the bandwidth? How many 128-byte requests is that?
   <details><summary>Answer</summary>

   2 × 10¹² B/s × 500 × 10⁻⁹ s = 10⁶ bytes = 1 MB in flight, which is 10⁶ / 128 ≈ 7,800 requests.

   </details>

3. A compute unit has 65,536 registers, 96 KiB of shared memory, 64 warp slots and 32 workgroup slots. A kernel uses 128-thread workgroups (32-wide warps), 48 registers per thread and 8 KiB of shared memory per workgroup. What is the occupancy and what limits it? What happens at 40 registers per thread?
   <details><summary>Answer</summary>

   Registers: 128 × 48 = 6,144 per workgroup, 65,536 / 6,144 = 10.7, so 10. Shared memory: 96 / 8 = 12. Warp slots: 64 / 4 = 16. Workgroup slots: 32. Minimum is 10 workgroups = 40 warps, 40 / 64 = 62.5%, limited by registers. At 40 registers: 5,120 per workgroup, 12.8, so 12; shared memory also allows 12; 48 warps = 75%, limited by both.

   </details>

4. Why does the scoreboard check the destination register of an instruction, not only its sources?
   <details><summary>Answer</summary>

   To prevent a write-after-write hazard. If an older, slow instruction (such as a load) is still going to write r7 and a younger, fast instruction also writes r7, the younger one could finish first and then be overwritten by the older one's late result, leaving the wrong value in r7. Waiting until the pending write completes keeps writes in program order.

   </details>

5. Why does loose round-robin tend to make all warps stall at the same time, and how does greedy-then-oldest avoid it?
   <details><summary>Answer</summary>

   Round-robin gives every ready warp one issue slot in turn, so warps running the same code advance at the same rate and reach their long-latency instructions within a few cycles of each other; then all are waiting and none can fill the gap. Greedy-then-oldest runs one warp until it stalls before moving on, so warps reach their loads at staggered times and each warp's wait overlaps other warps' compute.

   </details>

6. An Ember kernel is launched with WG_SIZE = 24. What is the occupancy, and if every warp runs dependent FP32 chains, roughly what fraction of cycles can the core issue?
   <details><summary>Answer</summary>

   24 / 8 = 3 warps out of 8: 37.5% occupancy. With about 7 cycles between dependent FP instructions in one warp, 3 warps can issue at most 3 instructions per 7 cycles, so the issue slot is busy roughly 3 / 7 ≈ 43% of the time. Using 64-thread workgroups would give 8 warps, enough to issue nearly every cycle.

   </details>

## Further Reading

- John D. C. Little, "A Proof for the Queuing Formula: L = λW," *Operations Research*, 1961.
- Veynu Narasiman, Michael Shebanow, Chang Joo Lee, Rustam Miftakhutdinov, Onur Mutlu and Yale N. Patt, "Improving GPU Performance via Large Warps and Two-Level Warp Scheduling," MICRO 2011.
- Mark Gebhart, Daniel R. Johnson, David Tarjan, Stephen W. Keckler, William J. Dally, Erik Lindholm and Kevin Skadron, "Energy-efficient Mechanisms for Managing Thread Context in Throughput Processors," ISCA 2011.
- Timothy G. Rogers, Mike O'Connor and Tor M. Aamodt, "Cache-Conscious Wavefront Scheduling," MICRO 2012.
- Vasily Volkov, "Better Performance at Lower Occupancy," NVIDIA GPU Technology Conference, 2010; and his PhD thesis, *Understanding Latency Hiding on GPUs*, University of California, Berkeley, 2016.
- Tor M. Aamodt, Wilson Wai Lun Fung and Timothy G. Rogers, *General-Purpose Graphics Processor Architectures*, Morgan & Claypool, 2018.

---

[← Previous: SIMT Execution](05-simt-execution.md) · [Index](README.md) · [Next: Anatomy of a Compute Unit →](07-anatomy-of-a-compute-unit.md)
