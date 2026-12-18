# Chapter 8: Instruction Set Architecture

> **Part III: Inside the Compute Core** · [← Previous: Anatomy of a Compute Unit](07-anatomy-of-a-compute-unit.md) · [Index](README.md) · [Next: Execution Units and Number Formats →](09-execution-units-and-number-formats.md)

An instruction set architecture (ISA) is the contract between software and hardware: the list of instructions, the registers they name, how they are encoded as bits, and what each one does. On a CPU there is one such contract, and programs ship as machine code for it. GPUs usually have two: a portable, virtual instruction set that applications ship, and a native one that changes with every hardware generation and that only the driver's compiler sees. This chapter covers both layers. It explains what a GPU ISA has to express that a CPU ISA does not, how the bits are laid out, and how much of the work is pushed onto the compiler. Designing Ember's ISA, at the end of the chapter, is the first concrete step toward building our own GPU.

**What you'll learn**
- What a GPU instruction set must express: per-lane and scalar operations, predicates and masks, memory spaces, barriers and cross-lane operations
- How instructions are encoded: fixed and variable length, register fields, immediates, modifiers and compiler-written scheduling bits
- Why GPUs ship a virtual ISA or IR (PTX, SPIR-V, DXIL, AIR) and compile it to a native ISA at run time
- What the GPU compiler does: register allocation, instruction scheduling and divergence handling
- How Ember's six instruction formats are laid out, and why

---

## 8.1 What a GPU ISA Must Express

A GPU instruction is written from the point of view of **one thread**. `FADD r3, r1, r2` means "add my `r1` to my `r2` and put the result in my `r3`". The hardware runs it for every active lane of a warp at once (a wavefront on AMD, a subgroup in Vulkan and OpenCL, a SIMD-group in Metal; [Chapter 5](05-simt-execution.md)). This is the SIMT (single instruction, multiple threads) style, and it is the main difference from CPU vector instruction sets such as x86 AVX or Arm SVE, where the program names whole vectors and the vector width is part of the instruction.

The per-thread style has a big advantage: the same program works for any warp width. The hardware, not the instruction, decides whether 8, 32 or 64 threads run together. It also means that ordinary arithmetic instructions look just like CPU instructions. What makes a GPU ISA different is everything around them. Table 8.1 lists the categories.

*Table 8.1: What a GPU instruction set has to cover*

| Category | Examples | Why it is different on a GPU |
|---|---|---|
| Per-lane arithmetic | integer add, multiply, shifts, compares; FP32 add, multiply, FMA; conversions | same as a CPU, but every lane does it; FP16 is often packed two per register |
| Uniform (scalar) arithmetic | loop counters, base addresses, kernel arguments | some ISAs compute these once per warp instead of once per lane (Section 8.2) |
| Special functions | reciprocal, reciprocal square root, sine, cosine, $2^x$, $\log_2 x$ | usually fast approximations on a separate unit ([Chapter 9](09-execution-units-and-number-formats.md)) |
| Memory | loads and stores to global, shared, constant and per-thread private memory | several address spaces, each with its own hardware path |
| Atomics | add, min, max, exchange, compare-and-swap | many threads update the same address at once ([Chapter 16](16-synchronization-and-consistency.md)) |
| Control flow | branches, loops, calls | lanes may disagree, so the ISA needs masks, predicates or reconvergence instructions |
| Synchronization | workgroup barrier, memory fences | thousands of threads must coordinate |
| Thread identity | thread index, workgroup index, lane index | read from special registers that the hardware fills in at launch |
| Cross-lane operations | shuffle, vote (any, all, ballot), reductions | lanes of a warp exchange values directly, without memory |
| Graphics | texture sample, attribute interpolation, output export | talk to fixed-function hardware ([Part V](17-graphics-pipeline.md)) |
| Matrix | matrix multiply-accumulate on small tiles | the whole warp cooperates on one operation ([Chapter 9](09-execution-units-and-number-formats.md)) |

Cross-lane operations show how one hardware feature surfaces in every API. A **ballot** gives every lane a bit mask saying which lanes of the warp have a true condition:

| API | Ballot call |
|---|---|
| CUDA / HIP | `__ballot_sync(mask, cond)` (CUDA), `__ballot(cond)` (HIP) |
| HLSL (Shader Model 6) | `WaveActiveBallot(cond)` |
| GLSL / Vulkan | `subgroupBallot(cond)` (extension `GL_KHR_shader_subgroup_ballot`) |
| Metal | `simd_ballot(cond)` |
| OpenCL C | `sub_group_ballot(cond)` (extension `cl_khr_subgroup_ballot`) |

All of them compile to one native instruction (or a short sequence) that reads a predicate from every active lane and packs the results into a mask.

## 8.2 Vector and Scalar Instructions

In a pure SIMT ISA every instruction is a **vector** instruction: it runs once per lane. But many values in a kernel are the same in every lane of a warp. The workgroup index, the size of the array, a pointer passed as a kernel argument, a loop counter in a loop that every thread runs the same number of times: computing these 32 or 64 times is wasted energy, and storing 32 or 64 identical copies wastes register space.

AMD's GCN, RDNA and CDNA instruction sets make this explicit. Each compute unit has a **scalar unit** next to its vector units ([Chapter 7](07-anatomy-of-a-compute-unit.md)), and the ISA has two kinds of registers and instructions:

- **VGPRs** (vector general-purpose registers) hold one 32-bit value per lane. Instructions that use them start with `v_`.
- **SGPRs** (scalar general-purpose registers) hold one 32-bit value per wave. Instructions that use them start with `s_`. The execution mask `EXEC` and the vector-compare result `VCC` also live in scalar registers.

A vector instruction may read an SGPR as one of its sources; the value is broadcast to every lane. Figure 8.1 shows the two kinds side by side.

![Figure 8.1: Vector and scalar instructions](images/ch08-vector-vs-scalar.svg)

*Figure 8.1: A vector instruction produces one result per lane from per-lane registers. A scalar instruction produces one result for the whole warp, which later vector instructions can read as a broadcast operand.*

Here is a short GCN-style fragment (wave64) that loads a pointer once for the whole wave and then does per-lane work:

```asm
s_load_dwordx2  s[0:1], s[4:5], 0x0   ; scalar: load a 64-bit pointer from the argument block, once per wave
v_add_f32       v2, v0, v1            ; vector: v2 = v0 + v1 in each of 64 lanes
v_mul_f32       v3, s6, v2            ; vector: s6 is broadcast to every lane, v3 = s6 * v2
```

The savings are real. For a wave of 64 threads, one SGPR holds 4 bytes where a VGPR holds 256, and one scalar instruction does the work of 64 lane operations.

Other vendors reach a similar result in different ways. NVIDIA's native instruction listings for recent generations (Turing onward) include uniform registers and uniform instructions for warp-wide values. Intel's native ISA lets an operand name a single register element and broadcast it to all channels through its register "region" description. Whichever way it is done, the compiler must first prove that a value really is the same in every lane. That proof is called **uniformity analysis** (Section 8.6).

## 8.3 Predicates and Execution Masks

Every GPU ISA needs a way to say "this instruction should only change some lanes". There are two mechanisms, and most ISAs have both.

- The **execution mask** (or active mask) is warp-wide state: one bit per lane, saying which lanes are currently executing at all. It changes when the warp diverges and reconverges ([Chapter 5](05-simt-execution.md)).
- A **predicate** is a per-instruction guard: an instruction names a one-bit-per-lane predicate register, and only lanes where it is true (and that are active) write their result.

A lane writes its result only if both bits are 1. Figure 8.2 works an example.

![Figure 8.2: Execution mask and predicate](images/ch08-masks-and-predicates.svg)

*Figure 8.2: The execution mask (from earlier divergence) and the predicate (from a compare) are combined with AND. Only lanes where both are 1 write the new value of y; the others keep their old value.*

The same idea looks different in each ISA:

- **NVIDIA PTX** has per-thread predicate registers set by `setp` and an `@p` guard prefix on any instruction:

  ```text
  setp.lt.s32   %p1, %r1, 5;        // p1 = (r1 < 5), per thread
  @%p1 add.s32  %r2, %r2, %r2;      // only threads with p1 true double r2
  ```

- **AMD GCN/RDNA** has no per-instruction predicate. Compares write a bit mask into `VCC` or an SGPR pair, and the compiler edits `EXEC` directly with scalar instructions. Divergence is handled entirely in software:

  ```asm
  v_cmp_gt_i32        vcc, 5, v1       ; vcc bit per lane = (5 > v1), i.e. v1 < 5
  s_and_saveexec_b64  s[2:3], vcc      ; s[2:3] = old exec; exec = exec & vcc
  v_lshlrev_b32       v2, 1, v2        ; v2 = v2 << 1, only in lanes still enabled
  s_mov_b64           exec, s[2:3]     ; restore the saved mask
  ```

- **Intel's** native ISA has flag registers that can predicate instructions, plus per-channel enable masks maintained by the hardware.
- **Ember** has no predicate registers at all. Compares write 0 or 1 into an ordinary register, branches test it per lane, and a hardware SIMT stack manages the execution mask (Section 8.7).

Predication and branching are interchangeable, and the compiler chooses between them. Predication (also called **if-conversion**) runs both sides of a short `if` with complementary guards: no branch, no reconvergence bookkeeping, but every lane pays for both sides. A real branch skips a side entirely when no lane needs it. Compilers predicate short bodies and branch around long ones.

## 8.4 Encoding Instructions

### 8.4.1 Fixed or variable length

An instruction must fit an opcode, up to four register numbers, possibly an immediate, and various flags into a bit pattern. Real GPUs make different choices:

| ISA | Instruction length | Source |
|---|---|---|
| NVIDIA native (SASS) | 64 bits in older generations (Fermi to Pascal); 128 bits from Volta on | public disassembler output and reverse-engineering studies; the encoding is not documented |
| AMD GCN, RDNA, CDNA | 32 or 64 bits, optionally followed by a 32-bit literal constant | AMD's published ISA manuals |
| Intel Gen / Xe | 128 bits, with a compacted 64-bit form for common cases | Intel's published programmer's reference manuals |
| Ember | 32 bits, fixed | Section 8.7 |

GPUs can afford long instructions more easily than CPUs. A kernel is usually small, every warp shares one copy in the instruction cache, and one instruction does the work of 32 or 64 lanes, so instruction fetch is a small fraction of the energy per operation. Long, regular encodings make decoding simple and leave room for scheduling information. Compact forms (AMD's 32-bit encodings, Intel's compacted instructions) exist because instruction cache capacity still matters.

### 8.4.2 Register addressing

Each register operand is a field in the instruction, and its width sets the number of registers a thread can name. An 8-bit field names 256 registers; a 5-bit field names 32. NVIDIA's native ISA, for example, names registers R0 to R254 plus RZ, a register that always reads as zero, which is why a CUDA thread can use at most 255 registers.

The field width is a real cost. An instruction with three sources and one destination spends four register fields, so going from 5-bit to 8-bit fields costs 12 bits in every instruction. Designers squeeze. AMD's 32-bit VOP2 vector format, for example, has a 9-bit first source field that can name a VGPR, an SGPR, a special register, a small inline constant, or "a 32-bit literal follows". The second source field is only 8 bits and can only name a VGPR. Code that needs more flexibility uses the 64-bit VOP3 format instead.

Some ISAs also let a register field name a **register pair or quad**, for 64-bit or 128-bit values: `v[2:3]` in AMD syntax is a 64-bit value in two consecutive VGPRs. Wide loads such as "load 128 bits into four consecutive registers" use this to move more data per instruction.

### 8.4.3 Immediates and constants

Programs are full of constants: `0`, `1`, `4` for array strides, `0.5f`, masks. There are four common ways to supply them:

1. **A field in the instruction.** Ember has 16-bit immediates. Small, fast, but limited in range.
2. **Inline constants.** AMD's source fields reserve some codes for frequent values: the integers −16 to 64 and floating-point values such as ±0.5, ±1.0, ±2.0 and ±4.0. They cost no extra bits.
3. **A trailing literal.** An extra 32-bit word after the instruction, as in AMD's encodings.
4. **A constant bank.** NVIDIA's native instructions can name an operand in a constant buffer directly, written like `c[0x0][0x160]` in disassembly. Kernel arguments are delivered this way.

A full 32-bit constant can also be built from two instructions, an upper half and a lower half, as Ember does with `LUI` and `ORI`.

### 8.4.4 Modifiers

Many GPU instructions take **modifiers** that are almost free in hardware: negate or take the absolute value of an input, clamp ("saturate") the result to [0, 1], choose FP16 or FP32. `FFMA` with a negate modifier gives $-a \times b + c$ in one instruction. Graphics shaders use these constantly, which is why GPU ISAs carry them.

### 8.4.5 Scheduling information in the instruction

[Chapter 6](06-latency-hiding-and-scheduling.md) described the scoreboard: hardware that tracks pending register writes and stops a warp from issuing an instruction too early. There is an alternative: let the compiler work out the timing and write it into the code.

- **NVIDIA** (as documented by public reverse-engineering work on Maxwell through Volta and later, for example Jia et al. 2018) attaches control bits to each instruction: a stall count telling the scheduler how many cycles to wait before the warp's next instruction, a yield hint, the index of a dependency counter to set when a variable-latency instruction such as a load is issued, a mask of counters to wait on before issuing, and operand-reuse flags ([Chapter 10](10-register-file-design.md)). Fixed-latency arithmetic needs no hardware scoreboard at all; the compiler has already inserted the right stalls.
- **AMD** uses explicit wait instructions. Each wave has counters of outstanding memory operations (for vector memory, for LDS and scalar memory, and for exports), and `s_waitcnt` waits until a counter drops to a given value:

  ```asm
  global_load_dword  v1, v[2:3], off    ; start a load; the vector-memory counter goes up
  v_mul_f32          v4, v5, v6         ; independent work runs while the load is in flight
  s_waitcnt          vmcnt(0)           ; wait until all vector loads of this wave have returned
  v_add_f32          v4, v4, v1         ; v1 is now safe to read
  ```

- **Intel's** Xe ISA similarly carries "software scoreboard" annotations written by the compiler.

Figure 8.3 puts all of these fields together in one made-up, but typical, 64-bit instruction.

![Figure 8.3: Anatomy of a GPU instruction](images/ch08-instruction-anatomy.svg)

*Figure 8.3: An illustrative 64-bit GPU instruction. Real encodings differ in widths and order, but contain the same kinds of fields: opcode, guard predicate, register numbers, modifiers and type, and compiler-written scheduling hints.*

The trade-off is hardware versus compiler. Compiler-written timing removes scoreboard logic and its power, and the compiler can make smarter choices (such as yielding at the right moment). But the code now depends on exact pipeline latencies, so it only runs correctly on the microarchitecture it was compiled for. That is one strong reason GPUs ship a virtual ISA, the subject of the next section.

## 8.5 Virtual ISAs and Native ISAs

A CPU vendor keeps its instruction set stable for decades, because programs ship as machine code. GPU vendors change their native instruction sets often: new instruction lengths, new register files, new scheduling bits. They can do so because applications almost never ship native GPU code. They ship a portable intermediate form, and the driver compiles it for the actual GPU on the user's machine.

### 8.5.1 The common intermediate forms

*Table 8.2: Portable GPU program representations*

| Form | Owner | Used by | What it looks like |
|---|---|---|---|
| PTX | NVIDIA | CUDA | a documented, textual virtual assembly language with unlimited typed virtual registers |
| SPIR-V | Khronos Group | Vulkan, OpenCL, OpenGL 4.6 | a documented binary format in SSA form (each value assigned once) |
| DXIL | Microsoft | Direct3D 12 (Shader Model 6 and later) | LLVM bitcode with restrictions, produced by the DXC compiler |
| AIR | Apple | Metal | an LLVM-based IR stored in `.metallib` libraries; not publicly specified |
| LLVM IR | LLVM project | HIP, OpenCL and others, inside the compiler | not shipped for AMD GPUs: the AMDGPU back end compiles to native code at build time, one binary per GPU target (such as `gfx90a`) |

Figure 8.4 shows how source languages flow through these forms.

![Figure 8.4: Compilation paths](images/ch08-compilation-paths.svg)

*Figure 8.4: Common compilation paths. Most APIs ship a portable IR and let the driver compile it to the native ISA at run time. HIP is the main exception: it compiles to native AMD code ahead of time. CUDA can do either, and usually ships both native code for known GPUs and PTX as a fallback. WebGPU ships WGSL source, which the browser translates at run time.*

Native ISAs, by contrast, are documented unevenly. AMD publishes full ISA manuals for GCN, RDNA and CDNA, and Intel publishes its programmer's reference manuals. NVIDIA publishes a list of native (SASS) instruction names but not their encodings. Apple and Arm do not publish theirs; what is publicly known comes from reverse engineering.

### 8.5.2 What a virtual ISA looks like

Here are the first few lines of a vector-add kernel in PTX:

```text
mov.u32      %r1, %ctaid.x;           // workgroup index
mov.u32      %r2, %ntid.x;            // workgroup size
mov.u32      %r3, %tid.x;             // thread index within the workgroup
mad.lo.s32   %r4, %r1, %r2, %r3;      // i = wgid * ntid + tid
setp.ge.s32  %p1, %r4, %r5;           // p1 = (i >= n)
@%p1 bra     DONE;                    // threads past the end skip the body
```

Notice what is absent. Registers are virtual and unlimited (`%r1`, `%r2`, ...); there is no stall count, no bank information, no instruction length. The back-end compiler (`ptxas` or the driver) assigns physical registers, schedules the instructions, adds the control bits and encodes them for the specific GPU. A good virtual ISA keeps exactly the information that is the same across hardware generations: types, address spaces, control flow and synchronization.

### 8.5.3 The price of compiling late

Compiling at run time has costs. The first launch of a program pays for compilation, so drivers keep on-disk **shader caches**, and games precompile shaders during loading screens to avoid stutter. A bug or a performance problem may come from the driver's compiler rather than from the application. And because every vendor's compiler is different, the same SPIR-V can perform differently on two GPUs. The benefit, one shipped binary that runs on GPUs that did not exist when it was built, has so far outweighed these costs.

## 8.6 The Compiler's Job

On a CPU, a good compiler makes code faster. On a GPU, the compiler is part of the machine: many decisions that a CPU makes in hardware (scheduling, hazard avoidance, sometimes divergence) are made by the GPU compiler instead. The back end typically runs these steps:

```mermaid
flowchart TD
    A["Portable IR<br/>(PTX, SPIR-V, DXIL, AIR)"] --> B["Uniformity analysis<br/>which values are the same in all lanes?"]
    B --> C["Instruction selection<br/>vector vs. scalar ops, intrinsics"]
    C --> D["Control-flow structurization<br/>reconvergence points, if-conversion"]
    D --> E["Scheduling before allocation<br/>hide latency, group loads"]
    E --> F["Register allocation<br/>spill if over the limit"]
    F --> G["Scheduling after allocation<br/>stall counts, wait counters"]
    G --> H["Encode native instructions"]
```

*Figure 8.5: Typical steps in a GPU back-end compiler.*

### 8.6.1 Register allocation and occupancy

Every register a thread uses is multiplied by every resident thread. Take a compute unit with 65,536 32-bit registers (256 KB) that can hold at most 2,048 threads:

| Registers per thread | Threads that fit | Warps of 32 |
|---|---|---|
| 32 | 65,536 / 32 = 2,048 | 64 (the hardware maximum) |
| 64 | 1,024 | 32 |
| 128 | 512 | 16 |
| 255 | 256 (allocation is rounded, so in practice a little less) | 8 |

Fewer resident warps means less latency hiding ([Chapter 6](06-latency-hiding-and-scheduling.md)). So the compiler balances two goals: use more registers to avoid recomputation and memory traffic, or use fewer to keep more warps resident. When it must cap the count, it **spills** values to per-thread memory in DRAM (cached in L1). CUDA calls this per-thread memory "local memory"; be careful, because OpenCL uses "local memory" to mean shared memory.

### 8.6.2 Instruction scheduling

The compiler reorders independent instructions so that a long-latency operation's result is not needed immediately. The classic move is to hoist loads early and place arithmetic between the load and its first use, as in the `s_waitcnt` example above. Unrolling loops gives it more independent instructions to interleave. On ISAs with compiler-written control bits, this step also computes stall counts and dependency counters. There is a tension with register allocation: issuing many loads early keeps more values live at once, which needs more registers.

### 8.6.3 Divergence handling

Using uniformity analysis, the compiler knows which branches are **uniform** (all lanes go the same way) and which may **diverge**. Uniform branches become plain jumps, and uniform values go to the scalar unit where there is one. For divergent branches, the compiler must make sure the warp reconverges. Depending on the ISA, it:

- inserts explicit reconvergence instructions (Ember's `SSY` and `SYNC`, Chapter 5's SIMT stack)
- emits mask manipulation code (AMD's `s_and_saveexec` and `EXEC` restore)
- or if-converts short regions into predicated straight-line code

Graphics IRs such as SPIR-V for Vulkan shaders require **structured control flow**, where every branch has a declared merge point, precisely so that GPU back ends can find reconvergence points easily.

### 8.6.4 Everything else

The back end also expands intrinsics (an accurate `sin` becomes range reduction plus a hardware approximation plus correction), merges adjacent 32-bit loads into one 128-bit load, chooses between recomputing a value and keeping it in a register, and lays out the kernel's use of shared memory. Each of these is a decision that, on a CPU, the hardware might handle at run time.

## 8.7 Design Notes for Ember

Ember's ISA (Figure 8.6) is deliberately RISC-like: 32-bit fixed-length instructions, 32 registers, six formats.

![Figure 8.6: Ember instruction formats](images/ch08-ember-formats.svg)

*Figure 8.6: Ember's R, R4, I, S, B and J formats, and two worked encodings. The opcode is always bits [31:26] and `rs1` is always bits [20:16].*

The choices follow from the chapter:

- **Fixed 32-bit encoding.** The decoder is a few multiplexers, and a 64-byte I-cache line holds 16 instructions. A 6-bit opcode allows 64 operations; v1 defines 48, and the rest raise ERROR code 2.
- **5-bit register fields.** 32 registers per thread, with `r0` hard-wired to zero. With 64 resident threads per core, that is the 8 KiB register file of [Chapter 10](10-register-file-design.md). One quirk: stores put their data register `rs2` in bits [25:21] so the 16-bit offset fits in [15:0], so the decoder routes that field to a read port for `STW` and `STS`.
- **No predicate registers, no scalar unit.** Compares (`SLT`, `SEQ`, `FSLT`, `FSEQ`) write 0 or 1 into a normal register; `BZ`/`BNZ` branch per lane; `SSY`/`SYNC` drive the hardware SIMT stack.
- **No scheduling bits.** A hardware scoreboard handles all dependencies, so one binary runs on any Ember configuration, and the assembler can emit native code directly. Ember needs no virtual ISA.
- **Immediates.** 16 bits, sign-extended, except `ANDI`/`ORI`/`XORI`, which zero-extend. That is what makes the two-instruction constant work: `LI r1, 0x40490FDB` (π as FP32) becomes `LUI r1, 0x4049` (0x60204049) then `ORI r1, r1, 0x0FDB` (0x48210FDB). A sign-extending add would corrupt the upper half whenever bit 15 of the low half is 1.

## Key Takeaways

- GPU instructions are written per thread and executed per warp; what sets a GPU ISA apart is masks, memory spaces, barriers, cross-lane operations and special registers.
- Uniform values can be computed once per warp: AMD exposes a scalar unit with SGPRs, and other vendors have uniform registers or broadcast operands. Uniformity analysis in the compiler makes this possible.
- A lane writes a result only if it is active in the execution mask and its predicate (if any) is true. Short `if` bodies are often predicated instead of branched.
- Encodings trade density against simplicity; register field width caps registers per thread; immediates come from fields, inline constants, literals or constant banks.
- Hazards can be tracked by hardware scoreboards or by compiler-written stall counts and wait counters; the latter ties code to one microarchitecture.
- Applications ship portable IR (PTX, SPIR-V, DXIL, AIR); the driver compiles it to a native ISA that may change every generation.
- The GPU compiler allocates registers (trading against occupancy), schedules to hide latency, and structures divergent control flow so warps reconverge.

## Check Your Understanding

1. Encode the Ember instruction `ADDI r3, r3, -1` in hex.
   <details><summary>Answer</summary>

   `ADDI` is opcode 0x10 in I format: op = 010000, rd = 3 = 00011, rs1 = 3 = 00011, imm16 = −1 = 0xFFFF. Concatenated: 010000 00011 00011 1111111111111111 = 0100 0000 0110 0011 1111 1111 1111 1111 = **0x4063FFFF**.

   </details>

2. An ISA designer wants to go from 64 to 128 registers per thread in a 3-source format. How many extra bits does each such instruction need, and what other cost does the change bring?
   <details><summary>Answer</summary>

   Register fields grow from 6 to 7 bits; with three sources and one destination that is 4 extra bits per instruction. The larger cost is in the register file: if each thread may use twice as many registers, either the register file doubles in size, or fewer threads fit when kernels actually use them, which reduces occupancy.

   </details>

3. Why does NVIDIA ship PTX inside CUDA binaries even when native code for current GPUs is also included?
   <details><summary>Answer</summary>

   Native code (SASS) is tied to a GPU generation: its encoding and its compiler-written scheduling bits are specific to one microarchitecture, so it will not run on a future GPU. PTX is a stable virtual ISA. Including it lets the driver compile the kernel for GPUs that did not exist when the program was built.

   </details>

4. A compute unit has 65,536 registers and a maximum of 64 warps of 32 threads. A kernel needs 80 registers per thread. How many warps fit, and what are the compiler's options to raise that number?
   <details><summary>Answer</summary>

   65,536 / 80 = 819 threads, which is 25 full warps (800 threads), ignoring allocation granularity. To fit more, the compiler can cap registers (for example at 64, giving 32 warps) and spill the excess values to per-thread memory, or recompute cheap values instead of keeping them live. Whether this is faster depends on how much the spills cost versus how much the extra warps help hide latency.

   </details>

5. Compare AMD's `s_waitcnt` approach with Ember's hardware scoreboard. Name one advantage of each.
   <details><summary>Answer</summary>

   `s_waitcnt`: the hardware only needs a few counters per wave instead of a pending bit per register, and the compiler can let several loads run in flight and wait for all of them at once at the best point. Ember's scoreboard: the code carries no timing assumptions, so it runs correctly on any Ember configuration, and the assembler or compiler does not need to know any latencies.

   </details>

6. A short `if (x < 5) y = y * 2;` can be compiled as a branch or as predication. When is predication the better choice?
   <details><summary>Answer</summary>

   When the body is short. Predication costs every lane the time of the body whether or not it needs it, but avoids the branch, the mask bookkeeping and any reconvergence overhead. For a one- or two-instruction body this is cheaper than the branch machinery. For a long body, especially one that is often skipped by all lanes, a branch is better because a warp with no lanes taking the body skips it entirely.

   </details>

## Further Reading

- NVIDIA, *Parallel Thread Execution ISA* (the PTX reference), updated with each CUDA release.
- The Khronos Group, *SPIR-V Specification*.
- AMD, the *Instruction Set Architecture* reference guides for GCN, RDNA and CDNA, published for each generation.
- Zhe Jia, Marco Maggioni, Benjamin Staiger and Daniele P. Scarpazza, "Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking", arXiv:1804.06826, 2018. Includes a reverse-engineered description of the instruction encoding and control bits.

---

[← Previous: Anatomy of a Compute Unit](07-anatomy-of-a-compute-unit.md) · [Index](README.md) · [Next: Execution Units and Number Formats →](09-execution-units-and-number-formats.md)
