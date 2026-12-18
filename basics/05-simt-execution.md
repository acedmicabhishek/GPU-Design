# Chapter 5: SIMT Execution

> **Part II: The Programming and Execution Model** · [← Previous: GPU Programming Models](04-gpu-programming-models.md) · [Index](README.md) · [Next: Latency Hiding and Scheduling →](06-latency-hiding-and-scheduling.md)

[Chapter 4](04-gpu-programming-models.md) let every thread run its own copy of the kernel, with its own `if` statements and its own loop counts. The hardware, however, runs threads in warps: one instruction, fetched and decoded once, executed by every lane of the warp in the same cycle. This chapter explains how a GPU reconciles the two. The answer, called SIMT (single instruction, multiple threads), rests on a per-warp **active mask** that switches lanes on and off, and on a mechanism that splits a warp when its threads disagree about a branch and joins it back together afterwards. These mechanisms decide how fast branchy code runs, and they are a piece of hardware you will design for Ember.

**What you'll learn**
- How a warp executes one instruction for many threads, and why this saves hardware
- What the active mask is and exactly what a masked-off lane does (nothing)
- How a warp splits at a divergent branch and where it should reconverge
- How a reconvergence stack works, traced entry by entry
- When predication beats branching, and what divergence costs in numbers
- How NVIDIA, AMD and Intel GPUs handle divergence, and how Ember does it

---

## 5.1 Lockstep: one instruction, many threads

A warp has **one program counter (PC)**. Each cycle that the warp is chosen to issue, the hardware fetches the instruction at that PC, decodes it once, reads the operands for all lanes from the register file, and sends the same operation to all lanes. Lane *k* uses thread *k*'s registers, so the lanes compute different values from the same instruction. The register file is the only per-thread state: each thread has its own registers, but the warp shares the PC, the instruction fetch, the decoder and the scheduler.

That sharing is the whole point. A CPU core spends most of its area and energy on deciding *what* to do (fetch, predict, decode, rename, schedule) and a small part on *doing* it ([Chapter 1](01-why-gpus-exist.md)). A warp of 32 lanes pays the "deciding" cost once per 32 operations. This is why a GPU fits thousands of lanes on a chip that could hold only a few dozen CPU cores.

**SIMT versus SIMD.** A CPU's SIMD unit (SSE, AVX, NEON) uses the same kind of datapath: one instruction, several data lanes. The difference is in the programming model. With SIMD, the programmer or the compiler writes vector instructions and must handle masks by hand: the vector width is visible in the code. With SIMT, the programmer writes ordinary scalar code for one thread, and the hardware and compiler group threads into warps and manage the masks automatically. NVIDIA coined the name SIMT for its Tesla architecture (2006). Flynn's taxonomy ([Chapter 2](02-parallel-computing-fundamentals.md)) would file SIMT under SIMD; it is SIMD hardware presented as many threads.

A warp does not have to execute in a single cycle. AMD's GCN architecture, for example, runs a 64-thread wavefront on a 16-lane SIMD unit over 4 cycles. The warp is the unit of *control* (one PC, one instruction); the number of physical lanes is a separate design choice.

## 5.2 The active mask

Each warp carries an **active mask**: one bit per lane. Bit *k* = 1 means thread *k* takes part in the current instruction; bit *k* = 0 means lane *k* sits this one out. In this book, masks are written in hex with bit *i* standing for lane *i*, so for an 8-lane warp `0xA5` = binary `1010 0101` means lanes 0, 2, 5 and 7 are active.

![Figure 5.1: An ADD executed with an active mask](images/ch05-execution-mask.svg)

*Figure 5.1: ADD r3, r1, r2 with active mask 0xA5. Active lanes write their sum; masked-off lanes keep their old r3.*

What does a masked-off lane do? Nothing that anyone can observe:

- It does **not write its destination register**. In hardware the mask bit gates the register file's write enable for that lane.
- It does **not access memory**. A masked-off lane's load or store is never sent to the memory system, so it cannot fault even if its address is garbage. (This is why the out-of-range threads in [Chapter 4](04-gpu-programming-models.md)'s `if (i < n)` are safe.)
- It does not change any other state: no atomics, no flags.

The lane's ALU may still compute a value whose result is thrown away, or the design may clock-gate it to save power. Either way, the lane's slot is lost for that cycle: **an inactive lane is wasted throughput**.

Masks start off partly empty in two common cases. If a workgroup has fewer threads than a multiple of the warp size, the last warp is created with the missing lanes already off. And when some threads of a warp finish early (for example by returning from the kernel), their lanes stay off until the whole warp finishes.

## 5.3 Branch divergence

Consider this kernel fragment, run by one 8-lane warp:

```c
float x = in[i];
float y;
if (x > 0) {
    y = x * 2;
    y = y + 1;
} else {
    y = -x;
}
out[i] = y;
```

The branch condition is computed per lane, so the lanes can disagree. If all eight lanes agree, the branch is **uniform** and the warp simply jumps, exactly like a CPU. If they disagree, the branch is **divergent**: one PC cannot be in two places, so the warp must run the *then* path with one set of lanes enabled and the *else* path with the other set enabled, one after the other.

Figure 5.2 follows the warp issue slot by issue slot, with the values each lane computes. The input is x = [3, −1, 4, −1, −5, 9, −2, 6] for lanes 0 to 7.

![Figure 5.2: A warp diverging at an if/else and reconverging](images/ch05-divergence.svg)

*Figure 5.2: A warp diverging at an if/else and reconverging. Gray lanes are masked off.*

Step by step:

1. **Slots 1–2.** All 8 lanes load x and compute c = (x > 0). Lanes 0, 2, 5, 7 get c = 1; lanes 1, 3, 4, 6 get c = 0.
2. **Slot 3, the branch.** The branch unit collects the 8 condition bits into a mask: taken lanes `0xA5`, not-taken lanes `0x5A`. Both are non-empty, so the warp diverges.
3. **Slots 4–5, then path.** The active mask is set to `0xA5`. Lanes 0, 2, 5, 7 compute y = 7, 9, 19, 13. The other four lanes are idle.
4. **Slot 6, else path.** The mask switches to `0x5A`. Lanes 1, 3, 4, 6 compute y = 1, 1, 5, 2.
5. **Slot 7, join.** The mask returns to `0xFF` and all 8 lanes store their y.

During the three slots of the divergent region, the warp used 12 of 24 lane-slots: 50% efficiency. Which path runs first is a hardware or compiler choice; the result is the same either way, because the two sets of lanes never touch each other's registers.

Two points are easy to miss:

- **Divergence only happens inside a warp.** Different warps have different PCs and are scheduled independently, so warp 0 taking the *then* path while warp 1 takes the *else* path costs nothing extra. A condition such as `if (local_id / 32 == 0)` splits work at warp boundaries (on 32-wide warps) and never diverges; `if (local_id % 2 == 0)` diverges in every warp.
- **Divergence is about the data, not the code.** The same `if` can be uniform for one input and divergent for another. When the condition is spatially coherent (nearby pixels usually take the same path), most warps stay uniform.

## 5.4 Reconvergence at the immediate post-dominator

After a divergence, the warp should join back up (**reconverge**) as soon as possible, because every slot spent with half the lanes off is wasted. But it must not reconverge too early, before each lane has executed everything it is supposed to. Where is the right point?

Look at the kernel as a **control-flow graph** (CFG): basic blocks connected by possible jumps.

```mermaid
flowchart TD
    A["A: x = in[i]<br/>c = (x > 0)<br/>branch on c"] -->|"c = 1"| B["B (then)<br/>y = x * 2<br/>y = y + 1"]
    A -->|"c = 0"| C["C (else)<br/>y = -x"]
    B --> D["D: out[i] = y<br/>immediate post-dominator of A"]
    C --> D
    D --> E["exit"]
```

*Figure 5.3: Control-flow graph of the example. Every path from A to the exit passes through D, and D is the first such block, so D is A's immediate post-dominator.*

A block P **post-dominates** a block B if every path from B to the end of the kernel passes through P. The **immediate post-dominator** (IPDOM) of B is the closest such block. For an if/else, it is the block right after the `if` statement. Since every lane that leaves the branch is guaranteed to reach the IPDOM, it is the earliest point where the warp can safely wait for all its lanes. Compilers compute post-dominators with standard algorithms, so the reconvergence point of every branch is known at compile time.

The IPDOM is not always close. If the *then* path contains a `return`, some lanes never reach the block after the `if`, and the IPDOM moves all the way to the end of the kernel. That is safe but slower, and it is one reason why GPU compilers try to restructure early exits.

### 5.4.1 The reconvergence stack

The classic hardware mechanism (described in this form by Fung and colleagues in 2007, and used in various guises by GPUs for years) is a small per-warp stack. Each entry holds three fields:

- **RPC**: the reconvergence PC, where this entry's lanes must stop and wait;
- **PC**: where this entry's lanes should execute next;
- **mask**: which lanes this entry covers.

The top entry is the warp's current state: the warp fetches from its PC with its mask. The rules are:

1. **Divergent branch.** Change the top entry's PC to the branch's IPDOM (that is where the whole group will resume). Then push one entry per path, each with RPC = IPDOM, its target PC and its lanes. The path pushed last runs first.
2. **Reaching the reconvergence point.** When the top entry's next PC equals its RPC, pop it. The next entry down becomes current, which is either the other path or, when both paths are done, the merged group.
3. **Uniform branch.** Just update the top entry's PC; no push.

Here is the example of Figure 5.2 traced through the stack (top entry last, "—" means no reconvergence point):

| Moment | Stack after (bottom → top) | Warp runs |
|---|---|---|
| Start | (—, A, 0xFF) | block A with 0xFF |
| Divergent branch at end of A | (—, D, 0xFF), (D, C, 0x5A), (D, B, 0xA5) | block B with 0xA5 |
| B finishes; next PC = D = RPC, pop | (—, D, 0xFF), (D, C, 0x5A) | block C with 0x5A |
| C finishes; next PC = D = RPC, pop | (—, D, 0xFF) | block D with 0xFF, converged |

Nesting simply pushes more entries: an if/else inside the *then* path pushes two more entries above B's entry and pops them before B reaches D. The stack depth grows with the nesting depth of divergent branches. A hardware stack has a fixed number of entries, so either the compiler must keep nesting within that bound or the hardware must spill entries to memory.

Real designs often let the compiler mark reconvergence with explicit instructions instead of comparing every PC against the RPC. Ember does this, with an instruction that pushes the reconvergence point and another that pops (Section 5.10).

## 5.5 Loops with per-lane exits

Loops diverge too. In `while (k < trips[i]) { ...; k++; }` each lane may run a different number of iterations. The warp keeps looping while *any* lane still wants to; each lane that has finished is masked off and waits for the others at the loop exit (the IPDOM of the loop branch).

![Figure 5.4: Lanes leaving a loop at different iterations](images/ch05-loop-exits.svg)

*Figure 5.4: Lanes with trip counts [3, 1, 4, 1, 5, 9, 2, 6]. The warp runs 9 iterations because lane 5 needs 9. Only 31 of 72 lane-iterations do useful work.*

The cost rule for loops is simple: **a warp runs for as many iterations as its slowest lane**. In Figure 5.4 the average lane needs 31 / 8 ≈ 3.9 iterations, but the warp runs 9, so SIMD efficiency is 31 / 72 = 43%. One long-running lane holds up seven idle ones for six iterations.

This is common in real workloads: a sparse-matrix kernel where each thread handles one row with a different number of non-zeros, a ray tracer where each ray takes a different number of steps, an iterative solver where pixels converge at different rates. The software fixes are about making lanes in the same warp do similar amounts of work: sort or bin the work items by size, split long items into pieces, or have one warp cooperate on one long item. Hardware cannot remove this cost, but Section 5.8.5 mentions research that tries.

## 5.6 Predication and select: not branching at all

For short branches, the cheapest divergence handling is to not branch. The compiler computes both sides for every lane and then picks the right result per lane with a **select** instruction (`y = c ? a : b`, evaluated per lane):

```c
// branch-free version of: if (x > 0) y = x * 2 + 1; else y = -x;
t = x * 2;
t = t + 1;
e = -x;
c = x > 0;
y = select(c, t, e);     // per lane: c ? t : e
```

That is 5 instructions, always, with every lane active: no branch and no stack activity. The branching version costs a compare, a branch, the 2 + 1 path instructions, plus whatever bookkeeping the divergence mechanism needs (on Ember, three more instructions: `SSY` and two `SYNC`s). When the paths are this short and the hardware has a select instruction, the select version is as fast or faster even when the branch would have been uniform.

A more general form is **predication**: each instruction carries a predicate register, and lanes whose predicate bit is 0 do not write their result. NVIDIA's instruction sets have per-lane predicate registers that guard instructions (written `@p` in PTX) and a select instruction (`selp`); AMD's has a per-lane select (`v_cndmask_b32`) driven by a condition mask. A predicated instruction is just an instruction with a temporary, extra mask ANDed into the active mask.

An instruction set with neither predicates nor a select instruction can still avoid the branch with bitwise logic. Ember v1 is such an ISA (Section 5.10). With the condition c in r5 (0 or 1), `r8 = c ? r6 : r7` takes four ALU instructions:

```asm
        SUB   r9, r0, r5        ; 0 - c: all ones if c = 1, zero if c = 0
        XOR   r10, r6, r7       ; bits where the two values differ
        AND   r10, r10, r9      ; keep them only where c = 1
        XOR   r8, r7, r10       ; c ? r6 : r7  (works for float bit patterns too)
```

The trade-off, with paths of length T (then) and E (else) instructions:

| | Uniform warp | Divergent warp |
|---|---|---|
| Branch | T or E, plus branch overhead | T + E, plus branch overhead |
| Predicate / select | T + E (+1 select) | T + E (+1 select) |

Predication wins when T and E are short (the overhead of branching is comparable to the paths) or when warps almost always diverge. Branching wins when paths are long and warps are often uniform, because a uniform warp skips the untaken path entirely. Compilers choose with heuristics based on path length; programmers can sometimes influence the choice, but usually should not need to.

## 5.7 What divergence costs, in numbers

The useful measure is **SIMD efficiency**: the average fraction of lanes active per issued instruction.

**If/else.** A warp that diverges spends T + E slots instead of T or E. If T = 20 and E = 30 instructions and the lanes split evenly, a 32-wide warp issues 50 instructions and uses 16 × 20 + 16 × 30 = 800 of 32 × 50 = 1,600 lane-slots: 50%. A warp that stays uniform issues only 20 or 30.

**Multi-way branches.** A `switch` whose 32 lanes fall into k different cases runs up to k paths one after another, so efficiency drops to about 1/k. In the worst case, every lane of a 32-wide warp takes its own path and efficiency is 1/32 ≈ 3%. Nested ifs multiply: two levels of balanced if/else can leave a quarter of the lanes active.

**How often warps diverge.** Suppose each lane independently takes the branch with probability p. The warp is uniform only if all W lanes agree, which happens with probability $p^W + (1-p)^W$:

| Probability that a warp is uniform | W = 8 | W = 16 | W = 32 | W = 64 |
|---|---|---|---|---|
| p = 0.99 (rare branch) | 92% | 85% | 73% | 53% |
| p = 0.95 | 66% | 44% | 19% | 4% |
| p = 0.5 (coin flip) | 0.8% | ≈ 0 | ≈ 0 | ≈ 0 |

Two lessons. First, a branch that is taken by "only 5% of threads" still makes 81% of 32-wide warps diverge, so rare-case code paths are not free. Second, **warp width is a design trade-off**: narrow warps diverge less often but pay the fetch, decode and scheduling cost over fewer lanes. Real data is rarely independent per lane (neighbouring threads tend to agree), so measured divergence is usually much lower than the independent-lane model predicts, but the trend holds. Profilers report SIMD efficiency directly ([Chapter 25](25-performance-analysis.md)).

## 5.8 How real GPUs handle divergence

All GPUs need an active mask and some way to remember the lanes that are waiting. They differ in who manages that memory (hardware or compiler) and in whether a warp's threads can make progress independently. Vendors document these mechanisms to different degrees; the descriptions below stay at the level that is public.

### 5.8.1 A hardware stack (older NVIDIA GPUs)

NVIDIA GPUs before the Volta generation (2017) kept a per-warp reconvergence stack in hardware, managed with instructions that the compiler inserted and that are visible in disassembled native code: `SSY` ("set synchronization point") marks a reconvergence point before a potentially divergent branch, and a matching sync operation pops the stack when a path reaches it. This is the scheme Section 5.4.1 described, with compiler-marked rather than PC-compared reconvergence, and it is the model Ember copies.

### 5.8.2 Independent thread scheduling (NVIDIA Volta and later)

The stack scheme has a hidden flaw: once a warp diverges, the waiting lanes cannot run until the running lanes reach the reconvergence point. Usually that is fine. But consider a lock taken by threads of the same warp:

```cuda
__device__ int lock = 0;
// ...
while (atomicCAS(&lock, 0, 1) != 0) { }   // spin until this thread owns the lock
counter += 1;                              // critical section
__threadfence();
atomicExch(&lock, 0);                      // release
```

One lane, say lane 0, wins the compare-and-swap. The loop branch diverges: lane 0 leaves the loop, the other 31 lanes loop again. If the hardware runs the looping lanes first, they spin forever waiting for the lock, while lane 0, which holds it, sits on the stack waiting for them to reach the reconvergence point after the loop. The warp deadlocks, even though the program is a correct lock on a CPU.

Starting with Volta, NVIDIA describes each thread as having its own PC and call stack. The scheduler still issues instructions for a group of threads that are at the same PC (so execution is still SIMD underneath, and divergent code still costs what Section 5.7 says), but it can switch between the diverged groups of a warp, so the lane holding the lock eventually runs and releases it. NVIDIA calls this **independent thread scheduling**. Its consequences:

- Starvation-free algorithms such as the lock above work within a warp.
- Reconvergence is no longer guaranteed at the end of an `if`; it is an optimization. Code that assumes the lanes of a warp are in lockstep must say so explicitly, with `__syncwarp()` and the warp intrinsics that take a lane mask (`__shfl_sync`, `__ballot_sync` and others, introduced in CUDA 9).
- The hardware must track more state per thread.

### 5.8.3 Compiler-managed EXEC masks (AMD)

AMD's GCN and RDNA architectures have no hardware divergence stack. Each wavefront has an architecturally visible 64-bit **EXEC** register (32 bits are used in wave32 mode) that is the active mask, plus a scalar unit that runs instructions once per wavefront. The compiler implements divergence by saving, modifying and restoring EXEC with scalar instructions. The if/else of Section 5.3 compiles to something like this (simplified GCN-style assembly):

```asm
    v_cmp_lt_f32       vcc, 0, v1          ; per lane: 0 < x ?   (VCC = condition mask)
    s_and_saveexec_b64 s[0:1], vcc         ; s[0:1] = old EXEC; EXEC = EXEC & VCC
    s_cbranch_execz    ELSE                ; no lane wants 'then'? skip it
    ; ... then block, runs with EXEC = then-lanes ...
ELSE:
    s_xor_b64          exec, s[0:1], exec  ; EXEC = old & ~then-lanes = else-lanes
    s_cbranch_execz    JOIN                ; no lane wants 'else'? skip it
    ; ... else block ...
JOIN:
    s_or_b64           exec, exec, s[0:1]  ; restore the mask saved before the if
```

The "stack" lives in ordinary scalar registers chosen by the compiler (here `s[0:1]`), and `s_cbranch_execz` ("branch if EXEC is zero") makes uniform branches cheap by skipping paths that no lane needs. The cost is a few scalar instructions per branch; the benefit is simpler hardware and full compiler control. Loops work the same way: the compiler keeps a mask of lanes that have exited and loops until EXEC becomes zero.

### 5.8.4 Structured control flow in the ISA (Intel)

Intel's GPU instruction sets provide structured control-flow instructions (`IF`, `ELSE`, `ENDIF`, `WHILE`, `BREAK`, `CONT` and others) whose semantics include the per-channel mask updates. The compiler emits instructions that mirror the source program's structure, and the hardware maintains the channel masks for nested regions itself. It is a middle ground: the reconvergence points are explicit in the code, as with SSY, but mask bookkeeping is done by hardware, as with a stack.

### 5.8.5 Research directions

Academic work has tried to recover the lanes lost to divergence rather than just manage them. **Dynamic warp formation** (Fung et al., 2007) regroups threads from different warps that are at the same PC into new, fuller warps. **Thread block compaction** (Fung and Aamodt, 2011) does this within a workgroup at divergent branches. These ideas trade lost lane-slots for more complex register-file access, because a regrouped warp's threads have their registers in different places. Commercial GPUs have not, as far as is publicly known, adopted them in full.

| Design | Who tracks waiting lanes | Reconvergence | Forward progress within a warp |
|---|---|---|---|
| Hardware stack (pre-Volta NVIDIA, Ember) | per-warp hardware stack | compiler-marked IPDOM | not guaranteed in general |
| Independent thread scheduling (NVIDIA Volta+) | per-thread PCs in hardware | optimization, explicit sync when needed | guaranteed |
| EXEC mask (AMD) | compiler, in scalar registers | compiler-placed mask restores | not guaranteed in general |
| Structured instructions (Intel) | hardware, driven by IF/ELSE/ENDIF/WHILE | at the structured end markers | not guaranteed in general |

## 5.9 Barriers and warp operations under divergence

Two kinds of operation need the warp to be whole.

A **workgroup barrier** ([Chapter 4](04-gpu-programming-models.md), Section 4.7) waits until all threads of the workgroup arrive. If it sits inside a divergent `if`, the lanes on the other path are parked waiting for reconvergence and never arrive, while the lanes at the barrier wait for them: a deadlock. The APIs therefore require barriers to be in control flow that is uniform across the workgroup (they leave the other case undefined), and compilers warn where they can. Ember's rule is stricter and simple to check: `BAR` must be executed with all lanes of the warp active.

**Warp-level operations** (shuffles that read another lane's register, votes, warp-wide sums) read values from other lanes. A lane that is masked off has no new value to contribute, so these operations either take an explicit mask of participating lanes (CUDA's `_sync` intrinsics) or are defined only over the currently active lanes (Vulkan subgroup operations, for example).

## 5.10 Design Notes for Ember

Ember uses a compiler-marked reconvergence stack, the scheme of Section 5.8.1. Each warp has a PC, an 8-bit active mask, and a stack of up to 16 entries `{kind, pc, mask}`, where kind is `SYNC` or `DIV`. Three instructions drive it:

- `SSY L` pushes `{SYNC, L, active}`: "when everyone is done, resume at L with this mask".
- `BZ rs1, L` / `BNZ rs1, L` compute T (active lanes whose condition holds) and N = active & ~T. If N = 0 the branch is uniformly taken; if T = 0 it is uniformly not taken; no push in either case. Otherwise the branch pushes `{DIV, PC + 4, N}`, sets active = T and jumps to L: the taken lanes go first, the fall-through lanes wait on the stack.
- `SYNC` pops the top entry and loads its mask and PC.

Here is `if (x > 0) y = x + x; else y = -x;` compiled with the standard pattern, at illustrative addresses:

```asm
        LDW   r4, 0(r9)         ;        x = in[i]
        FSLT  r5, r0, r4        ;        r5 = (0.0 < x) ? 1 : 0
        SSY   join              ; 0x40
        BZ    r5, else_         ; 0x44   lanes with r5 == 0 jump to else_
        FADD  r6, r4, r4        ; 0x48   then: y = x + x
        SYNC                    ; 0x4C
else_:  FSUB  r6, r0, r4        ; 0x50   else: y = 0.0 - x
        SYNC                    ; 0x54
join:   STW   r6, 0(r8)         ; 0x58   out[i] = y
```

![Figure 5.5: Ember's SIMT stack traced through an if/else](images/ch05-ember-simt-stack.svg)

*Figure 5.5: Ember executing the if/else for x = [3, −1, 4, −1, −5, 9, −2, 6]. The else lanes (BZ's taken lanes) run first; each SYNC pops one entry.*

The trace in Figure 5.5, with T = `0x5A` (lanes 1, 3, 4, 6, where r5 = 0) and N = `0xA5`:

| Step | Instruction | Active after | Stack after (bottom → top) |
|---|---|---|---|
| 1 | `SSY join` | 0xFF | {SYNC, 0x58, 0xFF} |
| 2 | `BZ r5, else_` | 0x5A | {SYNC, 0x58, 0xFF}, {DIV, 0x48, 0xA5} |
| 3 | `FSUB` (else) | 0x5A | unchanged |
| 4 | `SYNC` at 0x54 | 0xA5, PC = 0x48 | {SYNC, 0x58, 0xFF} |
| 5 | `FADD` (then) | 0xA5 | unchanged |
| 6 | `SYNC` at 0x4C | 0xFF, PC = 0x58 | empty |
| 7 | `STW` | 0xFF | empty |

Both uniform cases also end correctly: if every lane has r5 ≠ 0, BZ falls through, the then path runs, and its SYNC pops the SYNC entry straight to `join`; if every lane has r5 = 0, BZ jumps, and the else path's SYNC does the same. The vector-add kernel of [Chapter 4](04-gpu-programming-models.md) uses this pattern with an empty else path (`skip: SYNC`).

**Loops.** In the loop pattern (`SSY done` / body / `BNZ r6, loop` / `SYNC`), each iteration where some but not all lanes leave pushes a `DIV` entry holding the leavers. When the last lanes leave, the `SYNC` after the loop pops those entries one by one (each restored group immediately executes the same `SYNC` again) until it pops the `SYNC` entry and resumes at `done` with the full mask. For the trip counts of Figure 5.4: 6 `DIV` pushes, peak depth 7, and 7 executions of the `SYNC`.

**Stack size.** With 8 lanes, one loop needs at most 1 + 7 = 8 entries, and each nesting level of if/else needs at most 2, so 16 entries cover realistic kernels; a 17th push stops the kernel with ERROR_CODE 1. `EXIT` must run converged (all lanes active, empty stack).

**No predicates.** Ember v1 has no predicate registers, so a compiler can turn short branches into the four-instruction bitwise select of Section 5.6. [Chapter 28](28-compute-core-rtl.md) builds `ember_simt_stack` in RTL.

## Key Takeaways

- A warp shares one PC, one fetch and one decode across all its lanes; each lane has its own registers. That sharing is where GPU efficiency comes from.
- The active mask decides which lanes take part. A masked-off lane writes no register and touches no memory, and its slot is wasted.
- At a divergent branch the warp runs each path in turn with a partial mask, then reconverges, ideally at the branch's immediate post-dominator.
- A reconvergence stack records the waiting paths; depth grows with nesting, and loops run as long as their slowest lane.
- Short branches are often cheaper as predicated or select code; long, usually-uniform branches are cheaper as real branches.
- Divergence costs up to 1/k of throughput for k-way splits, and wider warps diverge more often.
- NVIDIA (pre-Volta stack, then independent thread scheduling), AMD (compiler-managed EXEC) and Intel (structured instructions) solve the same problem in different places. Ember uses a 16-entry stack driven by SSY, BZ/BNZ and SYNC.

## Check Your Understanding

1. A 32-wide warp executes an if/else whose *then* path has 12 instructions and *else* path has 4. Lanes 0–23 take *then*, lanes 24–31 take *else*. How many instructions does the warp issue for the if/else, and what is its SIMD efficiency there?
   <details><summary>Answer</summary>

   It issues 12 + 4 = 16 instructions. Useful lane-slots: 24 × 12 + 8 × 4 = 288 + 32 = 320, out of 32 × 16 = 512, so efficiency is 320 / 512 = 62.5%.

   </details>

2. Why is `if (threadIdx.x / 32 == 3)` free of divergence on a 32-wide GPU (for a 1D workgroup), while `if (threadIdx.x % 4 == 3)` is not?
   <details><summary>Answer</summary>

   In a 1D workgroup, threads 32w to 32w + 31 form warp w, so `threadIdx.x / 32` is the same for all lanes of a warp; the condition is uniform within each warp. `threadIdx.x % 4 == 3` is true for every fourth lane of every warp, so every warp diverges.

   </details>

3. On Ember, a warp with all 8 lanes active runs the if/else pattern of Section 5.10, and r5 is nonzero for lanes 0–5 only. List the active mask during the else path and during the then path, and the stack contents while the else path runs.
   <details><summary>Answer</summary>

   BZ's taken lanes are those with r5 = 0: lanes 6 and 7, T = 0xC0. N = 0x3F. The else path runs first with mask 0xC0 while the stack holds {SYNC, join, 0xFF} and {DIV, then-address, 0x3F}. The first SYNC pops the DIV entry, and the then path runs with 0x3F. The second SYNC pops the SYNC entry and the warp resumes at join with 0xFF.

   </details>

4. Each lane of a 32-wide warp independently takes a branch with probability 0.02. What fraction of warps is uniform? What if the warp were 8 wide?
   <details><summary>Answer</summary>

   0.98³² + 0.02³² ≈ 0.524, so about 52% of 32-wide warps are uniform and 48% diverge. For 8 lanes, 0.98⁸ ≈ 0.851, so about 85% are uniform.

   </details>

5. Explain why a spin lock taken by two threads of the same warp can deadlock on a GPU with a reconvergence stack but not on one with independent thread scheduling.
   <details><summary>Answer</summary>

   With a stack, the lanes that leave the spin loop (the lock holder) wait on the stack until the lanes still spinning reach the reconvergence point. The spinning lanes are waiting for the lock holder to release, which it cannot do until it runs. If the hardware keeps running the spinning group, neither side progresses. With independent thread scheduling, the scheduler can switch to the lock holder's group, which runs the critical section and releases the lock.

   </details>

6. A loop body is 10 instructions. In one 8-lane Ember warp the lanes need [2, 2, 2, 2, 2, 2, 2, 10] iterations. How many body instructions does the warp issue, what is the SIMD efficiency, and how many DIV entries are pushed?
   <details><summary>Answer</summary>

   The warp runs 10 iterations × 10 instructions = 100 body issues. Useful lane-iterations: 7 × 2 + 10 = 24 of 8 × 10 = 80, so 30% efficiency. Lanes leave at only one iteration where some but not all leave (after iteration 2), so one DIV entry is pushed; at iteration 10 the last lane leaves with T = 0 and no push.

   </details>

## Further Reading

- Wilson W. L. Fung, Ivan Sham, George Yuan and Tor M. Aamodt, "Dynamic Warp Formation and Scheduling for Efficient GPU Control Flow," MICRO 2007. Describes the post-dominator reconvergence stack and proposes regrouping threads.
- Wilson W. L. Fung and Tor M. Aamodt, "Thread Block Compaction for Efficient SIMT Control Flow," HPCA 2011.
- Tor M. Aamodt, Wilson Wai Lun Fung and Timothy G. Rogers, *General-Purpose Graphics Processor Architectures*, Morgan & Claypool (Synthesis Lectures on Computer Architecture), 2018. Chapter on the SIMT core covers divergence handling in depth.
- Erik Lindholm, John Nickolls, Stuart Oberman and John Montrym, "NVIDIA Tesla: A Unified Graphics and Computing Architecture," *IEEE Micro*, 2008. The architecture that introduced the SIMT name.
- NVIDIA, *NVIDIA Tesla V100 GPU Architecture* whitepaper, 2017. Introduces independent thread scheduling.
- AMD's published instruction set architecture reference guides for GCN and RDNA, which document EXEC, VCC and the scalar control-flow instructions.

---

[← Previous: GPU Programming Models](04-gpu-programming-models.md) · [Index](README.md) · [Next: Latency Hiding and Scheduling →](06-latency-hiding-and-scheduling.md)
