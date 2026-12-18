# Chapter 31: Software for Our GPU

> **Part VII: Designing Our Own GPU** · [← Previous: Assembling the Chip](30-assembling-the-chip.md) · [Index](README.md) · [Next: Verification and FPGA Prototyping →](32-verification-and-fpga.md)

A GPU with no software is a very expensive space heater. Before Ember can add two vectors, someone has to turn a kernel into 32-bit instruction words, put those words and the data into DRAM, fill in the control registers and wait for the DONE bit. This chapter builds that software: an assembler, a functional simulator of the whole chip, a host runtime, and a tiny compiler for a C-like kernel language. The simulator matters more than its size suggests. It is the executable form of the specification in [Chapter 27](27-specifying-our-gpu.md), and in [Chapter 32](32-verification-and-fpga.md) every result from the RTL and from the FPGA is checked against it. All the code is in [`code/ember-sw/`](code/ember-sw/), uses only the Python standard library, and comes with 100 passing tests.

**What you'll learn**
- How the layers of a real GPU software stack map onto four small programs
- How a two-pass assembler turns Ember assembly into machine words, bit field by bit field
- How a functional simulator models warps, the SIMT stack and FP32 rounding exactly, and why that makes it the golden model
- How a runtime allocates device memory, passes kernel arguments and launches work through control registers
- How a small compiler assigns registers and maps `if`, `else` and `while` onto `SSY`, `BZ` and `SYNC`
- What the first kernels (vector add, reduction, matrix multiply) teach about Ember's performance

---

## 31.1 The software stack for Ember

[Chapter 22](22-host-interface-and-software-stack.md) described the software stack of a commercial GPU: an API runtime (the CUDA runtime, HIP, an OpenCL or Vulkan implementation), a user-mode driver that builds command buffers, a kernel-mode driver that owns the hardware, and a shader compiler, usually in two stages (a front end to an intermediate representation, then a back end to the machine ISA). Ember needs the same jobs done, at a much smaller scale.

| Job | Commercial GPU | Ember |
|---|---|---|
| Turn source into machine code | front-end compiler + IR (PTX, SPIR-V, DXIL) + back-end compiler | `emberc.py` (Ember-C to assembly) + `ember_as.py` (assembly to words) |
| Manage device memory | allocator in the user-mode and kernel-mode drivers | `Allocator` in `ember_rt.py` |
| Launch work | command packets in a ring buffer, doorbell write | direct writes to Ember's control registers |
| Talk to the device | PCIe, memory-mapped registers, DMA | a 4-function backend: simulator or UART-to-AXI bridge |
| Reference behaviour | architecture simulator, vendor test suites | `ember_sim.py`, the golden model |

Ember has no command processor, no ring buffer and no interrupts. The host writes `KERNEL_PC`, `ARGS_PTR`, `NUM_WG` and `WG_SIZE`, writes 1 to `CTRL.START`, and polls `STATUS` (the register map is in [Chapter 27](27-specifying-our-gpu.md)). That is the simplest interface that can work, and it keeps the driver small enough to read in one sitting.

![Figure 31.1: Ember's software stack](images/ch31-software-stack.svg)

*Figure 31.1: Ember's software stack. The host program calls the runtime; the runtime talks to a backend that offers only four operations. The same runtime and the same kernel binaries drive the functional simulator or the FPGA board. Kernels are built offline by the compiler and the assembler.*

The narrow waist of the design is the **backend interface**: `reg_read`, `reg_write`, `mem_read`, `mem_write`. Everything above it is identical whether the GPU is a Python object or a board on a USB cable. This is the same idea as a hardware abstraction layer in a real driver, and it pays off in Chapter 32: a test that passes on the simulator can be rerun on the FPGA by changing one constructor.

The files:

```text
code/ember-sw/
  ember_as.py        assembler and disassembler
  ember_sim.py       functional simulator (golden model)
  ember_rt.py        host runtime, SimBackend, UartAxiBackend (sketch)
  emberc.py          Ember-C compiler
  ember_randprog.py  random program generator (used in Chapter 32)
  kernels/           vadd.s, reduce.s, matmul.s, and Ember-C kernels (*.ec) with their output (*_ec.s)
  tests/             unittest suite
```

## 31.2 The assembler

### 31.2.1 What it has to do

The assembler reads text like this (the reference kernel from the spec, `kernels/vadd.s`):

```asm
        S2R   r1, %wgid
        S2R   r2, %ntid
        S2R   r3, %tid
        MAD   r4, r1, r2, r3        ; i = wgid * ntid + tid
        ...
        SSY   done
        BZ    r7, skip              ; lanes with i >= n skip the body
        ...
        SYNC
skip:   SYNC
done:   EXIT
```

and produces one 32-bit word per instruction. The syntax rules come straight from the spec: `OP dst, src1, src2[, src3]`; memory operands written `LDW r4, 8(r2)` and `STW r4, 0(r2)` with the data register first; labels end with a colon; comments start with `;`; special registers are written `%tid`, `%args` and so on; and two **pseudo-instructions** (instructions the assembler expands into real ones) exist: `LI rd, imm32` becomes `LUI` plus `ORI`, and `MOV rd, rs` becomes `ADD rd, rs, r0`. Our assembler adds one **directive** (a command to the assembler, not an instruction): `.word value` emits a raw 32-bit word, which the tests use to build illegal instructions on purpose.

### 31.2.2 Why two passes

Look at `BZ r7, skip` above. When the assembler reaches that line, it has not seen `skip:` yet, so it cannot compute the branch offset. This is a **forward reference**, and every assembler must deal with it. The classic solution is to read the program twice:

1. **Pass 1** walks the lines, strips comments, records each label's address, and advances an address counter by the size of each instruction. Nothing is encoded yet.
2. **Pass 2** walks the instructions again. Now every label has an address, so each instruction can be encoded completely.

Pass 1 only works if it knows each instruction's size without encoding it. Ember's instructions are all 4 bytes, but `LI` expands to two words. We make `LI` *always* two words, even for small constants, so its size never depends on its operand. (A smarter assembler could pick one `ADDI` for small values; that would be safe here because `LI` takes a literal, but the rule "every mnemonic has a fixed size" keeps pass 1 trivial.) The heart of `assemble()`:

```python
    # ---- pass 1: find every label's address --------------------------------
    labels = {}
    items = []                            # (addr, lineno, mnemonic, operands, raw)
    addr = base
    for lineno, raw in enumerate(lines, 1):
        try:
            lbls, mnem, ops = _tokenize_line(raw)
            for name in lbls:
                if name in labels:
                    raise _LineError(f"label '{name}' already defined")
                labels[name] = addr
            if mnem is None:
                continue
            if mnem in ISA or mnem == '.WORD':
                size = 1
            elif mnem in PSEUDO_SIZES:
                size = PSEUDO_SIZES[mnem]
            else:
                raise _LineError(f"unknown instruction '{mnem}'")
            items.append((addr, lineno, mnem, ops, raw))
            addr += 4 * size
        except _LineError as e:
            errors.append((filename, lineno, str(e), raw))
    if errors:
        raise AsmError(errors)

    # ---- pass 2: encode, now that every label is known ---------------------
    words, listing = [], []
    for addr, lineno, mnem, ops, raw in items:
        try:
            enc = _encode_line(addr, mnem, split_operands(ops), labels)
            words.extend(enc)
            listing.append((addr, enc, lineno, raw))
        except _LineError as e:
            errors.append((filename, lineno, str(e), raw))
```

Each pass collects errors instead of stopping at the first one, so a file with three mistakes produces three messages.

### 31.2.3 Encoding, field by field

The ISA table in `ember_as.py` gives each mnemonic its opcode, its format and how its operands are written:

```python
ISA = {
    'NOP':     (0x00, 'R',  'none',   None),
    'ADD':     (0x01, 'R',  'rrr',    None),
    ...
    'MAD':     (0x0E, 'R4', 'rrrr',   None),
    'ADDI':    (0x10, 'I',  'rri',    'sext'),
    'ANDI':    (0x11, 'I',  'rri',    'zext'),
    'SHLI':    (0x14, 'I',  'rri',    'shamt'),
    'LDW':     (0x30, 'I',  'load',   'sext'),
    'STW':     (0x31, 'S',  'store',  'sext'),
    'BZ':      (0x39, 'B',  'branch', None),
    'S2R':     (0x3E, 'I',  's2r',    None),
    ...
}
```

The fourth column is the immediate's kind, which decides its legal range: `sext` fields hold −32768 to 32767, `zext` fields (`ANDI`, `ORI`, `XORI`, `LUI`) hold 0 to 65535, and shift amounts hold 0 to 31. One encoder per format then places the fields, exactly as the spec's bit ranges say:

```python
def encode_r(op, rd=0, rs1=0, rs2=0):
    return (op << 26) | (rd << 21) | (rs1 << 16) | (rs2 << 11)

def encode_r4(op, rd, rs1, rs2, rs3):
    return (op << 26) | (rd << 21) | (rs1 << 16) | (rs2 << 11) | (rs3 << 6)

def encode_i(op, rd, rs1, imm16):
    return (op << 26) | (rd << 21) | (rs1 << 16) | (imm16 & 0xFFFF)

def encode_s(op, rs2, rs1, imm16):
    return (op << 26) | (rs2 << 21) | (rs1 << 16) | (imm16 & 0xFFFF)

def encode_b(op, rs1, imm16):
    return (op << 26) | (rs1 << 16) | (imm16 & 0xFFFF)

def encode_j(op, imm26):
    return (op << 26) | (imm26 & 0x3FFFFFF)
```

The `& 0xFFFF` turns a negative offset into its 16-bit two's complement pattern: −1 becomes `0xFFFF`, which the hardware sign-extends back to −1.

![Figure 31.2: Worked encodings of four vadd instructions](images/ch31-encoding.svg)

*Figure 31.2: Four instructions of `vadd`, encoded field by field. Loads (I format) and stores (S format) keep the base register in bits [20:16] and the offset in bits [15:0], so address generation is the same for both; a store puts its data register in bits [25:21], the field a load uses for `rd`.*

Two worked examples, by hand:

- `MAD r4, r1, r2, r3` (R4 format). `0x0E << 26 = 0x38000000`; `4 << 21 = 0x00800000`; `1 << 16 = 0x00010000`; `2 << 11 = 0x00001000`; `3 << 6 = 0x000000C0`. The sum is `0x388110C0`.
- `BZ r7, skip` at address `0x20`, with `skip` at `0x54`. The spec defines the target as PC + 4 + (offset × 4), so the offset is (0x54 − 0x24) / 4 = 12 words. `0x39 << 26 = 0xE4000000`, `7 << 16 = 0x00070000`, offset `0x000C`: the word is `0xE407000C`.

Branch offsets count words, not bytes, because instructions are 4-byte aligned and the two low bits of every target are always zero. Counting words gives a 16-bit offset a reach of ±128 KiB instead of ±32 KiB. The `_branch_offset` helper also checks the range and reports `target 'x' is too far away` instead of silently wrapping.

`LI r7, 0x12345678` becomes `LUI r7, 0x1234` (`0x60E01234`) followed by `ORI r7, r7, 0x5678` (`0x48E75678`). This only works because `ORI` zero-extends its immediate. If it sign-extended, any value whose low half had bit 15 set would corrupt the upper half, and `LI` would need a correction step.

### 31.2.4 Listings and error messages

`python3 ember_as.py kernels/vadd.s --list` prints the address, the word and the source line:

```text
000000  f8200002          S2R   r1, %wgid
000004  f8400001          S2R   r2, %ntid
000008  f8600000          S2R   r3, %tid
00000c  388110c0          MAD   r4, r1, r2, r3        ; i = wgid * ntid + tid
000010  f8a00007          S2R   r5, %args
000014  c0c5000c          LDW   r6, 12(r5)            ; n
000018  28e43000          SLT   r7, r4, r6            ; r7 = (i < n)
00001c  ec00000e          SSY   done
000020  e407000c          BZ    r7, skip              ; lanes with i >= n skip the body
...
000054  f0000000  skip:   SYNC
000058  fc000000  done:   EXIT
```

A file with mistakes produces one message per mistake, with the file name and line number, in the format editors understand:

```text
bad.s:2: error: ADD takes 3 operand(s): ADD rd, rs1, rs2
    ADD  r2, r1
bad.s:3: error: undefined label 'finish'
    BNZ  r1, finish
bad.s:4: error: shift amount 40 out of range (0..31)
    SHLI r3, r1, 40
```

### 31.2.5 The disassembler

`disassemble(word, pc)` reverses the process: it extracts the opcode from bits [31:26], looks up the format, and prints the operands. Given a PC it prints branch targets as absolute addresses (or label names, if it has a label table). An unknown opcode prints as `.word 0x64000000 ; illegal opcode 0x19`, so the output can always be fed back into the assembler. A test round-trips every opcode: assemble, disassemble, assemble again, and compare the words. The simulator uses the disassembler for its trace output, and in Chapter 32 we use it to make RTL commit traces readable.

## 31.3 The reference simulator

### 31.3.1 What a functional model is, and is not

`ember_sim.py` is a **functional model**: it computes exactly what Ember computes (every register write, every memory write, every error code) but not exactly when. It has no pipeline, no caches, no DRAM latency. Each core issues one warp-instruction per tick, round-robin over its warps, so the `CYCLES` it reports is an **issue-cycle estimate**: the time the kernel would take if nothing ever stalled. It is a lower bound, useful for comparing instruction counts, not a prediction of FPGA run time.

Why build it at all, when the RTL will exist?

- **It is the spec, executable.** Ambiguities in [Chapter 27](27-specifying-our-gpu.md) surface the moment you try to write the model (section 31.3.6 lists the ones we found).
- **It is fast to change.** A new instruction is ten lines of Python, not a pipeline change.
- **It is the golden model.** "Does the RTL work?" becomes "does the RTL produce the same register writes and memory contents as the model, for the same program?". That question can be asked millions of times by a machine (Chapter 32).
- **Software can start early.** The assembler, compiler, runtime and kernels in this chapter were all developed and tested against the simulator, before any hardware existed.

One rule keeps the model useful as a reference: it is written **independently** of the assembler. It has its own copy of the opcode table and decodes bits itself. If the two shared one table, a typo in that table would make both wrong in the same way, and tests comparing them would pass.

### 31.3.2 State

| State | Where in `ember_sim.py` | Notes |
|---|---|---|
| Control registers | `regs`, `status`, `error_code`, `cycles` | same offsets as the hardware (0x00 to 0x20) |
| Global memory | `mem`: a dictionary from word index to 32-bit value | sparse, so the whole 32-bit address space is usable; unwritten words read 0 |
| Workgroup | `Workgroup`: id, core, size, list of warps, 4096-word shared memory, round-robin pointer | shared memory starts at zero for each workgroup |
| Warp | `Warp`: PC, 8-bit active mask, SIMT stack (list of `(kind, pc, mask)`), 8 × 32 registers, done flag, barrier flag | one `Warp` per 8 threads |

### 31.3.3 The main loop

On `START`, the model checks the launch configuration (8 ≤ `WG_SIZE` ≤ 64, a multiple of 8, `NUM_WG` ≥ 1, `KERNEL_PC` 4-byte aligned; otherwise `ERROR_CODE` 4) and then runs the dispatcher and the cores together, one tick at a time:

```python
    def _run(self, pc, nwg, wgs):
        cores = [None] * self.num_cores     # the workgroup each core is running
        next_wg = 0
        self.cycle = 0
        while True:
            for c in range(self.num_cores):  # dispatcher: idle cores get the next WG
                if cores[c] is None and next_wg < nwg:
                    cores[c] = Workgroup(next_wg, c, wgs, pc)
                    next_wg += 1
            if all(wg is None for wg in cores):
                break
            for c, wg in enumerate(cores):
                if wg is None:
                    continue
                warp = self._pick_warp(wg)
                ...
                self._step(wg, warp)
                if wg.finished():
                    cores[c] = None
            self.cycle += 1
            ...
```

This mirrors the hardware's structure (four cores, one workgroup per core, the dispatcher handing out workgroups 0, 1, 2, ... to idle cores) without its timing. `_pick_warp` skips warps that have exited or are waiting at a barrier. A second scheduling mode, `schedule='random'`, picks a random ready warp each tick; tests use it to show that correct kernels give the same results under any interleaving, which is exactly what we will need when comparing against RTL whose scheduler interleaves differently.

### 31.3.4 One warp-instruction

`_step` fetches the word at the warp's PC, extracts the fields, and computes a result for each *active* lane. Inactive lanes compute nothing, write nothing and touch no memory. Arithmetic goes through two pure functions, `alu(op, a, b, c, imm)` and `fpu(op, a, b, c)`. The first has the same inputs as the RTL's `ember_alu` (rs1, rs2, rs3 and the already-extended immediate), so Chapter 32 can call it directly to check that module. The branch unit is where the SIMT stack lives, and it is a direct transcription of the spec's divergence rules:

```python
        elif op in ('BZ', 'BNZ'):
            target = (pc + 4 + (sext16(imm16) << 2)) & MASK32
            want_zero = op == 'BZ'
            taken = 0
            for l in lanes:
                if (R[l][rs1] == 0) == want_zero:
                    taken |= 1 << l
            not_taken = mask & ~taken
            if not_taken == 0:
                next_pc = target                    # uniform taken
            elif taken == 0:
                pass                                # uniform not taken
            else:                                   # divergent
                self._push(w, ('DIV', next_pc, not_taken), where)
                w.active = taken
                next_pc = target
                st['divergent_branches'] += 1
        elif op == 'SSY':
            target = (pc + 4 + (sext16(imm16) << 2)) & MASK32
            self._push(w, ('SYNC', target, mask), where)
        elif op == 'SYNC':
            if not w.stack:
                raise GpuFault(ERR_ILLEGAL, f'{where}: SYNC with an empty SIMT stack')
            _, next_pc, w.active = w.stack.pop()
```

`_push` raises `ERROR_CODE` 1 when a 17th entry would be pushed. `BAR` marks the warp as waiting; when every warp of the workgroup that has not exited is waiting, all are released. `ATOMADD` walks the active lanes in lane order, reading, adding and writing one lane at a time, as the atomic unit does. Every memory instruction first checks every active lane's address for 4-byte alignment and raises `ERROR_CODE` 3 before any lane's access happens.

### 31.3.5 Getting FP32 exactly right

A golden model that is "close" is useless: the RTL either matches bit for bit or it does not. Python floats are IEEE-754 doubles, so the model must convert carefully to Ember's FP32 rules (Chapter 27): round to nearest even, denormal inputs and outputs flushed to zero with their sign, NaN results always `0x7FC00000`.

For `FADD`, `FSUB` and `FMUL` the model computes in double precision and then rounds to single. For multiplication the double result is exact (a 24-bit × 24-bit product has at most 48 significant bits; a double holds 53). For addition it may not be, but a classical result about **double rounding** says that rounding an add, subtract, multiply, divide or square root first to 53 bits and then to 24 bits gives the same answer as rounding once, because 53 ≥ 2 × 24 + 2. Near the edges of the range, where the C cast would produce a denormal or overflow, the model switches to exact arithmetic.

`FFMA` is different. Its whole point is one rounding of `a × b + c`, and computing it in doubles would round twice (once to 53 bits inside the double add, once to 24 bits), which is sometimes wrong. The model computes the exact rational value with Python's `fractions.Fraction` and rounds it once:

```python
def _round_exact(q, negative_zero=False):
    """Round an exact rational q to FP32 bits: RNE, overflow -> inf,
    results below the smallest normal (2^-126) flushed to zero."""
    if q == 0:
        return 0x80000000 if negative_zero else 0
    sign = 0x80000000 if q < 0 else 0
    q = abs(q)
    n, d = q.numerator, q.denominator
    e = n.bit_length() - d.bit_length()          # floor(log2 q) is e or e-1
    if (n << max(0, -e)) < (d << max(0, e)):
        e -= 1                                   # now 2^e <= q < 2^(e+1)
    shift = 23 - e                               # scale to a 24-bit significand
    num, den = (n << shift, d) if shift >= 0 else (n, d << -shift)
    m, rem = divmod(num, den)
    if 2 * rem > den or (2 * rem == den and (m & 1)):
        m += 1                                   # round to nearest, ties to even
    if m == 1 << 24:
        m >>= 1
        e += 1
    if e > 127:
        return sign | F32_INF
    if e < -126:
        return sign                              # flush-to-zero
    return sign | ((e + 127) << 23) | (m & 0x7FFFFF)


def fp_fma(a, b, c):
    """a*b + c with a single rounding (exact rational arithmetic)."""
    fa, fb, fc = bits_f32(ftz(a)), bits_f32(ftz(b)), bits_f32(ftz(c))
    if not (math.isfinite(fa) and math.isfinite(fb) and math.isfinite(fc)):
        return f32_from_double(fa * fb + fc)     # inf/NaN cases
    q = Fraction(fa) * Fraction(fb) + Fraction(fc)
    if q == 0:                                   # sign of an exact zero, IEEE rules
        return f32_from_double(fa * fb + fc)
    return _round_exact(q)
```

A test shows why this matters. Let a = 1 + 2⁻¹² and c = −(1 + 2⁻¹¹). Exactly, a × a = 1 + 2⁻¹¹ + 2⁻²⁴. `FFMA(a, a, c)` keeps the 2⁻²⁴ and returns `0x33800000`. `FMUL` followed by `FADD` rounds a × a first; 2⁻²⁴ is exactly half a unit in the last place of 1.0, the tie goes to the even neighbour 1 + 2⁻¹¹, and the subtraction gives 0. An FPU that "fuses" by computing the product, rounding it and adding would fail this test, and the model would catch it.

### 31.3.6 Where the spec leaves a choice

Writing the model forced a decision everywhere the spec says "must" or says nothing. These are the choices `ember_sim.py` makes; the RTL must make the same ones or the comparison in Chapter 32 will flag them:

| Situation | Spec | `ember_sim` |
|---|---|---|
| `BAR` with some lanes inactive, `EXIT` with a partial mask or non-empty stack | undefined; a reference simulator "should report such programs as errors" | stop with `ERROR_CODE` 2 |
| `S2R` with a special-register number above 8 | not defined | `ERROR_CODE` 2 |
| `NUM_WG` = 0, or `KERNEL_PC` not 4-byte aligned | not listed (code 4 covers a bad `WG_SIZE`) | `ERROR_CODE` 4 |
| A warp exits while others wait at a barrier | "every warp arrives" | release when every warp that has not exited has arrived |
| Shared-memory address of 16 KiB or more | undefined | wraps (only the low 14 bits are used) |
| Shared-memory contents when a workgroup starts | undefined | zero (a kernel must not rely on this) |
| `FMIN`/`FMAX` with a NaN operand; −0 versus +0 | not defined | return the non-NaN operand; −0 is smaller than +0 |
| Result just below 2⁻¹²⁶ that rounds up to 2⁻¹²⁶ | "flushed to zero" | round first (unbounded exponent), flush only if still below 2⁻¹²⁶ |
| One lane misaligned in an 8-lane access | `ERROR_CODE` 3 | checked for all lanes before any access, so no partial side effects |
| Several lanes `STW` to the same address | not defined | lanes write in lane order, so the highest lane wins |

None of these affect correct programs. They matter for verification, because random tests (Chapter 32) and buggy kernels will hit them.

### 31.3.7 Traces and statistics

With `trace=True` the model records one entry per issued warp-instruction: core, workgroup, warp, PC, word, active mask, the value written to `rd` in each active lane, and any stores. Here is `vadd` with n = 5 in a single 8-thread workgroup, so lanes 5 to 7 are out of range:

```text
c0 wg0 w0 pc=000101d8 m=ff  SLT r7, r4, r6             r7=[00000001 00000001 00000001 00000001 00000001 00000000 00000000 00000000]
c0 wg0 w0 pc=000101dc m=ff  SSY 0x10218
c0 wg0 w0 pc=000101e0 m=ff  BZ r7, 0x10214
c0 wg0 w0 pc=00010214 m=e0  SYNC
c0 wg0 w0 pc=000101e4 m=1f  LDW r8, 0(r5)              r8=[00010100 00010100 00010100 00010100 00010100 -------- -------- --------]
...
c0 wg0 w0 pc=00010204 m=1f  FADD r15, r13, r14         r15=[41300000 41b00000 42040000 42300000 425c0000 -------- -------- --------]
c0 wg0 w0 pc=00010208 m=1f  ADD r12, r10, r11          r12=[00010180 00010184 00010188 0001018c 00010190 -------- -------- --------]
c0 wg0 w0 pc=0001020c m=1f  STW r15, 0(r12)            g[00010180]=41300000 g[00010184]=41b00000 g[00010188]=42040000 ...
c0 wg0 w0 pc=00010210 m=1f  SYNC
c0 wg0 w0 pc=00010218 m=ff  EXIT
```

Read it with the divergence rules in hand. `BZ` finds lanes 5 to 7 taken (mask `e0`) and lanes 0 to 4 not taken, so it pushes a DIV entry for lanes 0 to 4 and jumps. The taken lanes run first: they execute `skip: SYNC`, which pops the DIV entry and switches to lanes 0 to 4 (mask `1f`) at the body. The body's final `SYNC` pops the SYNC entry that `SSY` pushed, restoring all eight lanes at `done`. `0x41300000` is 11.0, which is 1.0 + 10.0.

The model also keeps counters in `sim.stats`: warp-instructions, thread-instructions (warp-instructions times active lanes), global requests after coalescing (distinct 64-byte lines per instruction, as the coalescer of [Chapter 13](13-load-store-path.md) would send), shared-memory passes (bank conflicts, [Chapter 12](12-shared-memory-and-caches.md)), divergent branches, maximum SIMT stack depth, barriers and atomics. These counters are the software equivalent of the hardware performance counters of [Chapter 25](25-performance-analysis.md).

## 31.4 The host runtime

### 31.4.1 The backend interface

```python
class Backend:
    """What the runtime needs from the transport to the GPU."""
    dram_size = 0

    def reg_read(self, offset):
        raise NotImplementedError

    def reg_write(self, offset, value):
        raise NotImplementedError

    def mem_read(self, addr, nbytes):
        raise NotImplementedError

    def mem_write(self, addr, data):
        raise NotImplementedError
```

`SimBackend` forwards each call to an `EmberSim` object. `UartAxiBackend` turns each call into frames on a serial port: a register write becomes `'W'` plus a 4-byte address and 4-byte data, a read becomes `'R'` plus an address, and the FPGA's bridge answers with an acknowledge byte or 4 data bytes. It is marked in the code as a **sketch**: it cannot be tested without the board. Chapter 32 describes the bridge on the other end.

### 31.4.2 Device memory

The runtime owns DRAM. `Allocator` keeps a sorted list of free holes and hands out the first hole that is big enough (**first fit**); `free` puts the block back and merges neighbouring holes so memory does not fragment into useless slivers. Two details matter for a GPU:

- **Every allocation starts on a 64-byte boundary**, Ember's cache-line size. If array `A` starts on a line boundary, then the 8 lanes of a warp reading `A[i]` for 8 consecutive `i` touch exactly one 32-byte half of one line, and the coalescer sends one request. If `A` started 40 bytes into a line, every other warp's 32 bytes would straddle two lines and cost two requests.
- **Low memory is left unused.** The heap starts at `0x10000`, so a null pointer (address 0) passed to a kernel points at nothing the runtime ever allocated, and a wild access there corrupts nothing important.

### 31.4.3 Launching a kernel

A launch is a status check, five register writes and one memory write:

```python
    def launch(self, kernel, num_wg, wg_size, args=()):
        """Write the argument block and control registers, then START."""
        if not (8 <= wg_size <= 64 and wg_size % self.warp_size == 0):
            raise EmberRuntimeError(f'wg_size must be 8..64 and a multiple of 8, got {wg_size}')
        ...
        st = self.be.reg_read(hw.STATUS)
        if st & hw.STATUS_BUSY:
            raise EmberRuntimeError('the GPU is still busy with the previous launch')
        if st & hw.STATUS_ERROR:                    # Chapter 27: SOFT_RESET after a failed launch
            self.be.reg_write(hw.CTRL, hw.CTRL_SOFT_RESET)
        if args:
            self.write_u32(self.args_block, [self._arg_word(a) for a in args])
        pc = kernel.addr if isinstance(kernel, Kernel) else kernel
        self.be.reg_write(hw.KERNEL_PC, pc)
        self.be.reg_write(hw.ARGS_PTR, self.args_block)
        self.be.reg_write(hw.NUM_WG, num_wg)
        self.be.reg_write(hw.WG_SIZE, wg_size)
        self.be.reg_write(hw.CTRL, hw.CTRL_START)

    def wait(self, timeout=30.0, poll=0.001):
        """Poll STATUS until DONE or ERROR. Returns CYCLES."""
        deadline = time.monotonic() + timeout
        while True:
            st = self.be.reg_read(hw.STATUS)
            if st & hw.STATUS_ERROR:
                raise KernelError(self.be.reg_read(hw.ERROR_CODE), self.be.fault_detail())
            if st & hw.STATUS_DONE:
                self.last_cycles = self.be.reg_read(hw.CYCLES)
                return self.last_cycles
            ...
```

The **argument block** follows the kernel ABI of the spec: consecutive 32-bit words in the order the host passes them. A pointer is just its device address; an `int` is stored as its 32-bit two's complement pattern; a Python `float` is stored as its FP32 bit pattern. The kernel reads its arguments with `S2R rX, %args` followed by `LDW` at offsets 0, 4, 8, and so on. The runtime checks the launch configuration itself, so a mistake becomes a Python exception with a clear message rather than an `ERROR_CODE` 4 from the hardware; the hardware check stays as the last line of defence.

```mermaid
sequenceDiagram
    participant H as Host program
    participant R as ember_rt.Device
    participant B as Backend
    participant G as GPU (model or FPGA)
    H->>R: run(kernel, num_wg, wg_size, args)
    R->>B: mem_write(args_block, [A, B, C, n])
    R->>B: reg_write(KERNEL_PC, ARGS_PTR, NUM_WG, WG_SIZE)
    R->>B: reg_write(CTRL, START)
    B->>G: workgroups dispatched to cores
    loop until DONE or ERROR
        R->>B: reg_read(STATUS)
    end
    R->>B: reg_read(CYCLES)
    R-->>H: cycles, or KernelError(code)
```

*Figure 31.3: One kernel launch. The runtime never touches the GPU except through the four backend calls.*

A complete host program for `vadd` on 1,000 elements:

```python
from ember_rt import Device, SimBackend

dev = Device(SimBackend())                     # reads CONFIG: 4 cores, warp 8, 8 warps/core, v1
n = 1000
a = dev.alloc_f32([float(i) for i in range(n)])
b = dev.alloc_f32([2.0 * i for i in range(n)])
c = dev.alloc(4 * n)
kernel = dev.load_kernel(open('kernels/vadd.s').read())   # assembles, copies code to DRAM
cycles = dev.run(kernel, num_wg=(n + 63) // 64, wg_size=64, args=[a, b, c, n])
print(dev.read_f32(c, 4), cycles)              # [0.0, 3.0, 6.0, 9.0] 704
```

### 31.4.4 Errors

If a kernel faults, `wait` raises `KernelError` carrying the `ERROR_CODE` and, on the simulator, a line saying which workgroup, warp and PC faulted. For example:

```text
kernel failed: ERROR_CODE=2 (illegal instruction)
  ERROR 2 (illegal instruction): wg0 warp0 pc=0x10100: illegal opcode 0x19 (word 0x64000000)
```

The FPGA can only report the code; Chapter 32 adds an on-chip logic analyzer for the rest. After a failed launch the GPU stays in the error state; as [Chapter 27](27-specifying-our-gpu.md) requires, `launch` writes `CTRL.SOFT_RESET` before the next launch when it finds `STATUS.ERROR` set.

## 31.5 A tiny compiler: Ember-C

Writing every kernel in assembly gets old quickly, and it hides the most interesting question about SIMT hardware: how does structured code (`if`, `while`) become the SSY/BZ/SYNC patterns the hardware needs? `emberc.py` answers that with a compiler for a minimal C-like language. The compiler is about 800 lines including comments, small enough to read in an evening.

### 31.5.1 The language

```c
// vadd.ec: C[i] = A[i] + B[i], the same kernel as vadd.s, in Ember-C
kernel void vadd(float* a, float* b, float* c, int n) {
    int i = wgid() * ntid() + tid();
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}
```

| Feature | Ember-C |
|---|---|
| Kernel | `kernel void name(params) { ... }`; parameters are `int`, `float`, `int*` or `float*` (pointers into global memory), passed in the argument block in order |
| Variables | `int` and `float` scalars, block-scoped; `shared int buf[64];` declares a per-workgroup array in shared memory |
| Statements | declaration with optional initializer, assignment (`=`, `+=`, `-=`, `*=`, `&=`, `\|=`, `^=`, `<<=`, `>>=`), `if`/`else`, `while`, `for`, blocks, `barrier();` |
| Operators | `+ - * << >> & \| ^ ~ !`, comparisons, `&&` and `\|\|` (both sides always evaluated), casts `(int)` and `(float)`; `int` is converted to `float` when mixed |
| Built-ins | `tid()`, `ntid()`, `wgid()`, `nwg()`, `lane()`, `atomic_add(int_ptr, index, value)` (returns the old value) |
| Not supported | `/` and `%` (Ember v1 has no divide), function calls, pointer arithmetic, `break`/`continue`, `return` |

Each built-in maps to one instruction (`tid()` is `S2R rd, %tid`), so the language is a thin layer over the ISA, in the spirit of OpenCL C, CUDA C++ or GLSL compute shaders, without their libraries.

### 31.5.2 From text to tree

A compiler is a pipeline of small translations (Chapter 8 introduced the stages).

![Figure 31.4: The compiler pipeline on one statement](images/ch31-compiler-pipeline.svg)

*Figure 31.4: One statement of `vadd.ec` through each stage. The lexer produces tokens, the parser a syntax tree, the code generator assembly text, and the assembler machine words.*

1. The **lexer** (`tokenize`) uses one regular expression with a named group per token kind (whitespace, comment, float literal, integer literal, identifier, operator) and returns a list of `(kind, text, line)` tuples. Keeping the line number on every token is what lets later stages say `vadd.ec:5: error: ...`.
2. The **parser** (`Parser`) is a **recursive-descent parser**: one method per grammar rule (`kernel`, `block`, `statement`, `simple`, `expr`, `unary`, `primary`), each consuming tokens and returning a tree node. Binary operators use **precedence climbing**, which handles all ten precedence levels of C's operators in one short loop:

```python
PREC = {'||': 1, '&&': 2, '|': 3, '^': 4, '&': 5, '==': 6, '!=': 6,
        '<': 7, '<=': 7, '>': 7, '>=': 7, '<<': 8, '>>': 8, '+': 9, '-': 9,
        '*': 10, '/': 10, '%': 10}

    def expr(self, min_prec=1):
        left = self.unary()
        while True:
            kind, op, line = self.peek()
            if kind != 'op' or op not in PREC or PREC[op] < min_prec:
                return left
            self.next()
            right = self.expr(PREC[op] + 1)
            left = Node('bin', line, op=op, l=left, r=right)
```

   For `1 + 2 * 3`, the loop reads `1`, sees `+` (precedence 9), and parses the right side with a minimum precedence of 10; that call reads `2`, sees `*` (10, allowed), and builds `2 * 3` before returning. The result is `1 + (2 * 3)`. The `+ 1` in `PREC[op] + 1` makes operators of equal precedence group to the left: `a - b - c` is `(a - b) - c`.

3. A `for` loop is **desugared** (rewritten in terms of simpler constructs) by the parser: `for (init; cond; step) body` becomes `{ init; while (cond) { body; step; } }`. The code generator never sees `for`.

`python3 emberc.py kernels/vadd.ec --tokens` and `--ast` print the first two stages, which is the fastest way to understand a parser.

### 31.5.3 Expressions and registers

The code generator walks the tree and emits assembly text. Its main job is deciding which register holds which value, called **register allocation**. Production compilers do this with graph colouring or linear scan over the whole kernel, and they **spill** values to memory when registers run out (Chapter 8). Ember-C uses the simplest scheme that works:

- Every **variable** gets its own register for its whole scope, taken from a free set when it is declared and returned when its block ends. Parameters are loaded from the argument block into registers at kernel entry.
- Every intermediate result gets a **temporary** register from the same free set, released the moment the instruction that consumes it has been emitted.
- `r0` is never allocated; it serves as the constant 0 (an `int` 0 or a `float` 0.0 costs no instruction).
- If the free set is empty, compilation fails with `out of registers`. There is no spilling.

`expr(node, dest)` returns the register that holds the node's value. Its `dest` argument lets an assignment ask for the result directly in the variable's register, so `x = a + b` compiles to `ADD rx, ra, rb` with no extra `MOV`. Only the top node of an expression writes `dest`, after all of its operands have been read, so `x = y - x` safely becomes `SUB rx, ry, rx`.

A few local choices make the output closer to hand-written code:

- **Fused multiply-add.** `x * y + z` becomes one `FFMA` (or `MAD` for integers). This is one instruction instead of two and one rounding instead of two, which changes results slightly; C compilers call this floating-point contraction and usually allow it by default. Ember-C always contracts.
- **Immediate forms.** `i + 1` becomes `ADDI`, `x & 7` becomes `ANDI`, `x << 3` becomes `SHLI`, `x * 8` becomes `SHLI x, 3`, `i < 8` becomes `SLTI`.
- **Address folding.** `a[5]` becomes `LDW rd, 20(ra)`, and `a[i + 2]` puts the `+ 8` into the load's offset.
- **Comparisons.** Ember has only "less than" and "equal". `a > b` is emitted as `b < a`; `a <= b` for integers as `!(b < a)`, that is `SLT` then `XORI 1`. For floats, `!(b < a)` would be true when either side is NaN, so `a <= b` is emitted as `(a < b) | (a == b)`, three instructions that give false for NaN as C requires.

```python
        # Fused multiply-add: x*y + z  ->  FFMA / MAD (one instruction, one rounding)
        if op == '+':
            for m, z in ((e.l, e.r), (e.r, e.l)):
                if m.kind == 'bin' and m.op == '*' and self.typeof(m) == ty:
                    a, b = self.operands(m, ty)
                    c, ct = self.expr(z)
                    c = self.convert(c, ct, ty, e)
                    d = self.target(dest, e)
                    self.emit(f'{"FFMA" if ty == "float" else "MAD"} r{d}, r{a}, r{b}, r{c}')
                    for r in (a, b, c):
                        self.release(r)
                    return d, ty
```

### 31.5.4 Structured control flow on the SIMT stack

This is the part of the compiler that is specific to a GPU. On a CPU, `if` is a conditional branch. On Ember, some lanes may take the branch and others not, so the compiler must bracket every conditional construct with an `SSY` (which remembers where all lanes meet again) and `SYNC`s (which switch between the two groups of lanes and finally reunite them). [Chapter 5](05-simt-execution.md) explained the mechanism; here is the code that uses it.

```python
    def gen_if(self, s):
        #       SSY  join            push {SYNC, join, active}
        #       BZ   c, else_        lanes with c == 0 go to else_ (a DIV entry remembers the rest)
        #       ...then...
        #       SYNC                 pop
        # else_: ...else...
        #       SYNC                 pop
        # join:
        self.comment(s)
        self.enter(s)
        join, other = self.new_label('join'), self.new_label('else')
        c = self.condition(s.cond)
        self.emit(f'SSY {join}')
        self.emit(f'BZ r{c}, {other}')
        self.release(c)
        self.stmt(s.then)
        self.emit('SYNC')
        self.label(other)
        if s.els is not None:
            self.stmt(s.els)
        self.emit('SYNC')
        self.label(join)
        self.depth -= 1

    def gen_while(self, s):
        #       SSY  done            push {SYNC, done, active}
        # top:  c = ...
        #       BZ   c, leave        lanes whose condition is false leave
        #       ...body...
        #       JMP  top
        # leave: SYNC                pop: resume the lanes still looping, or reconverge
        # done:
        self.comment(s)
        self.enter(s)
        top, leave, done = self.new_label('top'), self.new_label('leave'), self.new_label('done')
        self.emit(f'SSY {done}')
        self.label(top)
        c = self.condition(s.cond)
        self.emit(f'BZ r{c}, {leave}')
        self.release(c)
        self.stmt(s.body)
        self.emit(f'JMP {top}')
        self.label(leave)
        self.emit('SYNC')
        self.label(done)
        self.depth -= 1
```

The `if` pattern is the spec's. An `if` without `else` keeps the second `SYNC` with nothing in front of it, exactly as in `vadd.s`: that `SYNC` is where the skipping lanes hand control to the lanes that run the body.

The `while` pattern differs from the spec's loop example, which tests at the bottom with `BNZ` and pushes a new DIV entry every time some lanes drop out, up to 7 entries for 8 lanes. Ember-C tests at the top and branches the *leaving* lanes to a `SYNC`. When the loop diverges, the leaving lanes run that `SYNC` at once, which pops the DIV entry and resumes the lanes that are still looping. So a `while` never holds more than two entries (its SYNC entry and at most one DIV entry), however many iterations its lanes disagree about. The lanes that left early are not lost: they are recorded in the SYNC entry's mask, which still holds every lane that entered the loop, and are restored when the last looping lane leaves.

![Figure 31.5: if/else and while on the SIMT stack](images/ch31-control-flow.svg)

*Figure 31.5: The compiled patterns executed by one warp. In the `if`, even lanes take the branch to `else` and run first; the `SYNC` at the end of the else body pops the DIV entry and runs the odd lanes through `then`. In the `while`, the even lanes leave after one iteration; their `SYNC` hands the warp to the odd lanes, which loop once more and then leave together.*

Because each nesting level of `if` or `while` can hold at most two stack entries, the compiler can check the 16-entry limit statically: `enter()` refuses more than 8 levels of nesting with `if/while nested more than 8 deep may overflow the 16-entry SIMT stack`. A real compiler for a GPU with a hardware stack has to do the same kind of accounting, or fall back to saving the stack in memory.

What the compiler does *not* check: `barrier()` must be executed by every thread of the workgroup with no divergence. Inside an `if` or `while` whose condition differs between lanes, that is a bug, and the hardware (and the simulator) stop with `ERROR_CODE` 2. Inside a loop whose condition is the same for every thread, like the tile loop of the matrix multiply below, it is fine: the `BZ` is always uniform, so the warp never diverges. Proving that a condition is **uniform** (the same in all lanes) is a real compiler analysis, called divergence or uniformity analysis; Ember-C leaves it to the programmer.

Here is `collatz.ec`, a deliberately divergent kernel: each thread counts the steps of the Collatz sequence from its own starting value, so every lane loops a different number of times.

```c
kernel void collatz(int* start, int* steps, int n) {
    int i = wgid() * ntid() + tid();
    if (i < n) {
        int x = start[i];
        int count = 0;
        while (x > 1) {
            if (x & 1) {
                x = 3 * x + 1;
            } else {
                x = x >> 1;
            }
            count += 1;
        }
        steps[i] = count;
    }
}
```

The core of its compiled output (`kernels/collatz_ec.s`), with the source lines the compiler prints as comments:

```asm
        ; 8: while (x > 1) {
        SSY done5
top3:
        ADDI r7, r0, 1
        SLT r8, r7, r5
        BZ r8, leave4
        ; 9: if (x & 1) {
        ANDI r7, r5, 1
        SSY join6
        BZ r7, else7
        ; 10: x = 3 * x + 1;
        ADDI r7, r0, 3
        ADDI r8, r0, 1
        MAD r5, r7, r5, r8
        SYNC
else7:
        ; 12: x = x >> 1;
        SRAI r5, r5, 1
        SYNC
join6:
        ; 14: count += 1;
        ADDI r6, r6, 1
        JMP top3
leave4:
        SYNC
done5:
```

Running it on the starting values 1 to 100 (4 workgroups of 32 threads; the longest sequence takes 118 steps) produces 388 divergent branches, yet the stack never holds more than 4 entries (an `if` inside a `while` inside an `if`). The cost of divergence shows in another counter: 36,294 thread-instructions in 12,961 warp-instructions means only 2.8 of the 8 lanes did useful work on average.

### 31.5.5 What a real compiler would add

Compare the compiled `vadd` (25 words) with the hand-written one (23 words). The compiled body computes `i * 4` three times, once per array access, because Ember-C has no **common subexpression elimination**. It also has no **loop-invariant code motion** (hoisting computations that do not change inside a loop), no **instruction scheduling** (reordering to hide the 4-cycle FPU latency and the memory latency), no unrolling and no spilling. These are exactly the optimizations that make production GPU compilers large (Chapter 8). Section 31.6.3 measures what their absence costs.

## 31.6 First kernels

### 31.6.1 Vector add

The host program in section 31.4.3 adds two 1,000-element vectors with 16 workgroups of 64 threads and prints `[0.0, 3.0, 6.0, 9.0]` and 704 cycles. The statistics explain the number:

- Each warp that has work issues 22 instructions (the 23 in the listing minus the `skip: SYNC`, which only runs when a warp diverges). 125 warps have work. The last workgroup covers elements 960 to 1023, so its warps 5 to 7 are entirely out of range; they take the uniform branch and issue 11 instructions each. Total: 125 × 22 + 3 × 11 = 2,783 warp-instructions.
- 16 workgroups on 4 cores is 4 rounds of 8 warps × 22 instructions = 704 issue cycles.
- 878 global requests: each working warp makes 7 (the broadcast load of `n`, three broadcast loads of the pointers, two coalesced loads of 32 bytes, one coalesced store), and each idle warp makes 1.

At 100 MHz, 704 cycles is 7 µs. The kernel moves 12 KB (two 4 KB inputs, one 4 KB output), which takes about 9 µs at the board's roughly 1.3 GB/s peak DRAM bandwidth. Even with zero memory latency, `vadd` on Ember is bandwidth-bound, as the roofline of [Chapter 25](25-performance-analysis.md) predicts for a kernel that does one FLOP per 12 bytes.

### 31.6.2 Reduction

Summing an array needs threads to cooperate, which is what shared memory and barriers are for. `kernels/reduce.s` has each thread load one element (or 0 past the end) into `sh[tid]`, then halves the number of active threads at each step: with stride s = `ntid` / 2, then s / 2, down to 1, thread `tid < s` adds `sh[tid + s]` into `sh[tid]`. A barrier separates the steps so nobody reads a slot before it is written. Thread 0 finally writes the workgroup's sum to `partial[wgid]` and adds it to a global total with `ATOMADD`.

![Figure 31.6: Tree reduction in shared memory](images/ch31-reduction-tree.svg)

*Figure 31.6: The tree reduction for one 16-thread workgroup. Each step halves the active threads; a `BAR` separates the steps.*

The step loop is the interesting part of the assembly:

```asm
        SHRI  r12, r2, 1            ; s = ntid / 2
step:   SLT   r7, r3, r12           ; r7 = (tid < s)
        SSY   stepend
        BZ    r7, idle              ; threads with tid >= s sit this step out
        SHLI  r13, r12, 2
        ADD   r13, r11, r13         ; byte address of sh[tid + s]
        LDS   r14, 0(r13)
        LDS   r15, 0(r11)
        ADD   r15, r15, r14
        STS   r15, 0(r11)           ; sh[tid] += sh[tid + s]
        SYNC
idle:   SYNC
stepend: BAR                        ; finish this level before the next one reads it
        SHRI  r12, r12, 1           ; s >>= 1
        BNZ   r12, step             ; uniform branch (same s in every lane): no SSY needed
```

Two details are worth noticing. The `BAR` sits after the `if` has reconverged, so every warp arrives with all lanes active, as the spec requires; warps with no work in this step still execute the `BAR`. And the loop's `BNZ` has no `SSY`: `s` is the same in every lane, so the branch can never diverge and nothing needs to be pushed. A hand-writer can know this; Ember-C cannot, so it always emits the full pattern.

Summing 1 to 1000 with 16 workgroups of 64 threads gives `total = 500500` and `partial[0] = 2080` (1 + ... + 64). The statistics show the structure: 896 barriers (8 warps × 7 barriers × 16 workgroups), 64 divergent branches (in each workgroup, warp 0 diverges at strides 4, 2 and 1, and once more when thread 0 alone publishes the result), and a maximum stack depth of 2.

### 31.6.3 Matrix multiply

`kernels/matmul.s` computes C = A × B for N × N FP32 matrices with one thread per element of C: workgroup `wgid` is a row, thread `tid` a column, so N must be between 8 and 64. Its inner loop is seven instructions:

```asm
loop:   LDW   r15, 0(r10)           ; A[row][k]
        LDW   r16, 0(r12)           ; B[k][col]
        FFMA  r13, r15, r16, r13    ; acc += A[row][k] * B[k][col]
        ADDI  r10, r10, 4           ; next element of A's row
        ADD   r12, r12, r8          ; next row of B
        ADDI  r14, r14, -1
        BNZ   r14, loop             ; uniform: every lane has the same N
```

All 8 lanes of a warp share a row, so the load of `A[row][k]` is a broadcast (one request), and they read 8 consecutive columns of B (one coalesced request). `kernels/matmul_tiled.ec` is the classic **tiled** version in Ember-C ([Chapter 11](11-memory-hierarchy-overview.md)): a 64-thread workgroup computes an 8 × 8 tile of C, and for each step loads an 8 × 8 tile of A and of B into shared memory, synchronizes, and runs 8 multiply-adds from shared memory, so each element fetched from global memory is used 8 times.

```c
    for (int t = 0; t < n; t += 8) {
        As[ty * 8 + tx] = A[row * n + t + tx];
        Bs[ty * 8 + tx] = B[(t + ty) * n + col];
        barrier();                            // tiles complete before anyone reads
        for (int k = 0; k < 8; k += 1) {
            acc = acc + As[ty * 8 + k] * Bs[k * 8 + tx];
        }
        barrier();                            // everyone done before the next load
    }
```

For N = 32 both produce the exact product (the test inputs are small integers, so every FP32 sum is exact) and the simulator reports:

| N = 32 | Simple (`matmul.s`) | Tiled (`matmul_tiled_ec.s`) |
|---|---|---|
| Warp-instructions | 30,976 | 72,192 |
| Issue cycles (4 cores) | 7,744 | 18,048 |
| Global requests after coalescing | 8,832 | 1,792 |
| Shared-memory passes | 0 | 9,216 |
| Barriers | 0 | 1,024 |

The tiled kernel issues 2.3 times as many instructions, because the compiler recomputes `ty * 8 + k` and `k * 8 + tx` in every iteration of the inner loop. But it sends 4.9 times fewer requests to the memory system. Which matters more on Ember? A rough answer: if every request went to DRAM as a 64-byte line, the simple kernel would move 8,832 × 64 B ≈ 565 KB, about 43,000 cycles at 1.3 GB/s and 100 MHz, while the tiled kernel would move about 115 KB, about 8,800 cycles. Then the simple kernel is memory-bound at about 43,000 cycles and the tiled one issue-bound at about 18,000. The 4 KiB L1 caches will catch some of the simple kernel's requests, so the real gap is smaller; the `CYCLES` register on the FPGA (Chapter 32) gives the true answer. Either way the lesson is the one the roofline teaches: on a GPU with little bandwidth per FLOP, extra instructions that save memory traffic are usually a good trade.

Note also the simple kernel's efficiency even when nothing stalls: 2 × 32³ = 65,536 FLOPs in 7,744 cycles is 8.5 FLOPs per cycle, against Ember's peak of 64 (4 cores × 8 lanes × 2). Only one instruction in seven in its loop is an `FFMA`. Unrolling the loop and keeping more of A in registers would raise that ratio; that is what production compilers and hand-tuned libraries do.

## 31.7 Testing the toolchain

Every tool in this chapter is covered by `unittest` tests in `code/ember-sw/tests/`. Run them with `python3 -m unittest discover -s tests -v` from `code/ember-sw`; all 100 pass in about 2 seconds.

| Test file | What it checks |
|---|---|
| `test_assembler.py` | Encodings of every format against words computed by hand from the bit layouts; pseudo-instructions; every error message with its line number; disassembler round trip for every opcode |
| `test_simt.py` | if/else, uniform branches, nested ifs, the spec's loop pattern (stack depth 8), Ember-C's while pattern (depth 2), exactly 16 entries, stack overflow (`ERROR_CODE` 1), `SYNC` on an empty stack, illegal opcodes, misaligned accesses in one lane, bad launches, barriers under random scheduling, special registers |
| `test_fp32.py` | Rounding ties, `0.1 + 0.2`, overflow, canonical NaN, denormal inputs and outputs, signed zeros, FFMA single rounding, conversions with saturation, min/max/compare with NaN; random cross-checks against exact arithmetic |
| `test_memory.py` | `ATOMADD` lane order and atomicity across 16 workgroups, inactive lanes, wraparound; bank-conflict passes; coalescing counts |
| `test_kernels.py` | `vadd` (assembly and Ember-C) for several sizes and tails, reduction for every power-of-two workgroup size, simple and tiled matrix multiply, histogram with atomics, Collatz; checks the committed `*_ec.s` files match the compiler's output |
| `test_compiler.py` | Every integer and float operator against Python, casts, shared memory with barriers, nested loops, `atomic_add`, error messages, the nesting limit, register exhaustion |
| `test_runtime.py` | Allocator alignment, reuse and merging; copies; `int` and `float` arguments; `KernelError`; launch validation; register read-back |
| `test_random.py` | 60 random legal programs: no faults, identical per-warp traces under round-robin and random warp scheduling, no dependence on undefined register or shared-memory contents, functional coverage, and the reader for RTL commit traces (all used in Chapter 32) |

The habit to copy is the one in `test_assembler.py`: expected values computed **by hand**, not by running the code under test and pasting its output. A test that compares the assembler with itself proves nothing.

## Key Takeaways

- A GPU software stack is a compiler, a runtime that manages memory and launches, and a driver that talks to the hardware. Ember's version is four small Python programs joined by a four-function backend interface.
- A two-pass assembler resolves forward references by collecting label addresses first; fixed instruction sizes (including a two-word `LI`) keep pass 1 trivial.
- The functional simulator is the specification in executable form. It must be bit-exact, including FP32 rounding (exact arithmetic for `FFMA`) and every error code, and it must be written independently of the tools it checks.
- Writing the model exposes every place the spec is silent; record the choices, because the RTL has to make the same ones.
- The runtime's job on Ember is simple: 64-byte-aligned allocations, an argument block of 32-bit words, a handful of register writes and a polling loop.
- Structured control flow maps onto the SIMT stack with fixed patterns. Testing a loop at the top and branching the leaving lanes to a `SYNC` bounds its stack use to two entries, which lets the compiler check the 16-entry limit statically.
- `vadd` is bandwidth-bound on Ember; a tiled matrix multiply trades more instructions for far fewer memory requests, which is usually the right trade on a GPU.

## Check Your Understanding

1. Why does the assembler expand `LI` into two instructions even when the constant fits in 16 bits? What would pass 1 need to know otherwise?
   <details><summary>Answer</summary>

   Pass 1 assigns addresses to labels by adding up instruction sizes without encoding anything. If `LI` were sometimes one word and sometimes two, pass 1 would have to evaluate its operand to know the size. For a literal that is easy, but for any operand that depended on a label address (which Ember's assembler does not allow, but many assemblers do) the size could depend on an address that itself depends on the size, which requires iterating to a fixed point. A fixed size avoids the question at the cost of one wasted instruction for small constants; the compiler avoids that cost by emitting `ADDI rd, r0, imm` itself for small values.

   </details>

2. Encode `STS r8, 64(r11)` and `JMP top`, where the `JMP` is at address `0x08` and `top` is at `0x00`.
   <details><summary>Answer</summary>

   `STS` is opcode `0x33`, S format: `0x33 << 26 = 0xCC000000`; the data register r8 goes in [25:21]: `8 << 21 = 0x01000000`; the base r11 in [20:16]: `0x000B0000`; the offset 64 = `0x0040`. The word is `0xCD0B0040`. For the `JMP`, the offset is (0x00 − (0x08 + 4)) / 4 = −3 words; as a 26-bit field that is `0x3FFFFFD`. `0x38 << 26 = 0xE0000000`, so the word is `0xE3FFFFFD`.

   </details>

3. The simulator computes `FADD` in double precision and rounds to single, but computes `FFMA` with exact fractions. Why the difference?
   <details><summary>Answer</summary>

   For addition, subtraction and multiplication, rounding first to 53 bits and then to 24 bits always gives the correctly rounded single-precision result, because 53 ≥ 2 × 24 + 2 (and the product of two 24-bit significands is exact in a double anyway). For a fused multiply-add the exact value `a × b + c` can need far more than 53 bits, and rounding it to a double first can push it onto a single-precision tie or across one, so the second rounding can go the wrong way. Exact rational arithmetic followed by one rounding avoids this.

   </details>

4. A warp of 8 lanes runs a `while` loop in which lane `k` iterates `k` times (lane 0 not at all). How many SIMT stack entries does Ember-C's pattern use at most? How many does the spec's bottom-tested `BNZ` pattern use, when it is wrapped in an `if (k > 0)` so that lane 0 skips it?
   <details><summary>Answer</summary>

   Ember-C's top-tested pattern uses at most 2: its SYNC entry plus one DIV entry, which exists only between a divergent `BZ` and the leaving lanes' `SYNC`. For the bottom-tested version, the guarding `if` pushes its SYNC entry; its `BZ` diverges (lane 0 takes it), but the taken side (lane 0) runs first and its `SYNC` pops the DIV entry before lanes 1 to 7 reach the loop, so the `if` holds 1 entry during the loop. The loop pushes its own SYNC entry, and then a DIV entry each time some lanes leave while others continue: lanes 1 to 6 leave divergently (6 entries) and lane 7 leaves alone (uniform). Total: 1 + 1 + 6 = 8 entries, four times as many. Running both versions on `ember_sim` reports exactly these maximum depths.

   </details>

5. In the N = 32 matrix multiply, the simple kernel takes 7,744 issue cycles and makes 8,832 global requests. Assuming every request moves a 64-byte line from DRAM at 1.3 GB/s and the clock is 100 MHz, is the kernel issue-bound or memory-bound, and by roughly how much?
   <details><summary>Answer</summary>

   8,832 × 64 B = 565,248 bytes. At 1.3 GB/s that takes about 435 µs, or about 43,500 cycles at 100 MHz, against 7,744 issue cycles. Under these assumptions the kernel is memory-bound by more than a factor of 5. L1 hits would reduce the DRAM traffic, so the true factor is smaller; measuring `CYCLES` on the board settles it.

   </details>

6. Why must the reduction kernel's `BAR` come after the `SYNC`s of the `if (tid < s)` block rather than inside it?
   <details><summary>Answer</summary>

   Ember requires `BAR` to be executed with all lanes of the warp active and by every warp of the workgroup. Inside the `if`, only the lanes with `tid < s` are active, and warps with no such lanes never enter the body at all, so those warps would never arrive and the others would wait forever (the simulator stops with `ERROR_CODE` 2 when it sees a diverged `BAR`). After the `if` has reconverged, every lane of every warp reaches the same `BAR`.

   </details>

## Further Reading

- Alfred V. Aho, Monica S. Lam, Ravi Sethi and Jeffrey D. Ullman, *Compilers: Principles, Techniques, and Tools*, 2nd edition, Addison-Wesley, 2006. Lexing, parsing, code generation and the optimizations Ember-C leaves out.
- Keith D. Cooper and Linda Torczon, *Engineering a Compiler*, 2nd edition, Morgan Kaufmann, 2011. Register allocation and instruction scheduling in depth.
- Robert Nystrom, *Crafting Interpreters*, Genever Benning, 2021. A very readable guide to recursive-descent parsing and precedence.
- Wilson W. L. Fung, Ivan Sham, George Yuan and Tor M. Aamodt, "Dynamic Warp Formation and Scheduling for Efficient GPU Control Flow", MICRO 2007. Describes the stack-based reconvergence mechanism that Ember's SSY/SYNC stack is modelled on.
- David Goldberg, "What Every Computer Scientist Should Know About Floating-Point Arithmetic", *ACM Computing Surveys*, 1991. Rounding, double rounding and why exactness matters in a reference model.

---

[← Previous: Assembling the Chip](30-assembling-the-chip.md) · [Index](README.md) · [Next: Verification and FPGA Prototyping →](32-verification-and-fpga.md)
