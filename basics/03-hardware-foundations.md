# Chapter 3: Hardware Foundations Refresher

> **Part I: Foundations** · [← Previous: Parallel Computing Fundamentals](02-parallel-computing-fundamentals.md) · [Index](README.md) · [Next: GPU Programming Models →](04-gpu-programming-models.md)

A GPU is built from the same parts as every other digital chip: transistors that form logic gates, gates that form adders and multiplexers, flip-flops that hold state, and a clock that keeps it all in step. Designing a GPU means reasoning about these parts constantly: how much area a lane costs, how long a signal takes to cross a stage, how much power a register-file read burns. This chapter is a compact refresher for programmers. It builds from gates up to a simple pipelined CPU, the baseline that GPU designs depart from, and ends with what a GPU removes from that CPU and what it spends the area on instead.

**What you'll learn**
- How transistors form logic gates, and gates form adders, multiplexers and an ALU
- The difference between combinational and sequential logic, and the role of flip-flops, SRAM and state machines
- What limits the clock frequency: the critical path, clock-to-Q delay, setup and hold time
- How a simple CPU executes instructions, how pipelining speeds it up, and what hazards are
- Where area and power go, including P ≈ αCV²f, leakage, and the cost of moving data
- Which CPU features a GPU drops, and what it builds instead

---

## 3.1 Transistors and logic gates

Inside a chip, a bit is a voltage on a wire: close to 0 V means 0, close to the supply voltage (called V_DD, around 1 V or less in modern processes) means 1.

The basic component is the **MOSFET** transistor, a voltage-controlled switch: its gate terminal decides whether current can flow between its other two terminals. An **nMOS** transistor conducts when its gate is 1; a **pMOS** transistor conducts when its gate is 0.

**CMOS** (complementary MOS) logic uses both kinds in pairs. In the simplest gate, the inverter, a pMOS transistor connects the output to V_DD and an nMOS transistor connects it to ground. Input 1 turns on the nMOS and pulls the output to 0; input 0 turns on the pMOS and pulls it to 1. Exactly one path conducts at a time, so a CMOS gate draws almost no current while it sits still and uses energy mainly when it switches. That property is a large part of why CMOS displaced earlier logic families, and it is the root of the power formula in Section 3.7.

The same pattern builds other gates. A 2-input NAND gate takes 4 transistors, a 2-input NOR also 4. CMOS gates are naturally inverting, so an AND gate is a NAND followed by an inverter (6 transistors).

| A | B | NOT A | AND | OR | XOR | NAND |
|---|---|---|---|---|---|---|
| 0 | 0 | 1 | 0 | 0 | 0 | 1 |
| 0 | 1 | 1 | 0 | 1 | 1 | 1 |
| 1 | 0 | 0 | 0 | 1 | 1 | 1 |
| 1 | 1 | 0 | 1 | 1 | 0 | 0 |

NAND is **universal**: any logic function can be built from NAND gates alone, so chip designers measure logic size in **gate equivalents** (GE), the area of one 2-input NAND gate.

FPGAs, the reconfigurable chips we use to prototype Ember, implement logic in **lookup tables** (LUTs), small memories that can compute any function of a few inputs (6 on AMD/Xilinx 7-series parts), alongside flip-flops, block RAMs and DSP slices with hard multipliers. FPGA designs are measured in those units ([Chapter 26](26-hardware-design-methodology.md)).

## 3.2 Combinational logic: adders, multiplexers and an ALU

A **combinational** circuit has no memory. Its outputs depend only on its current inputs, and they settle to the right value after a short **propagation delay**, the time for changes to ripple through the gates.

### Adders

Adding two 1-bit numbers A and B gives a sum bit and a carry bit: sum = A XOR B, carry = A AND B. That is a **half adder**. To add multi-bit numbers, each column also has to add the carry from the column to its right, so it needs a **full adder** with three inputs:

$$S = A \oplus B \oplus C_{in} \qquad C_{out} = A \cdot B + C_{in} \cdot (A \oplus B)$$

where ⊕ is XOR, · is AND and + is OR (panel A of Figure 3.1). Chain n full adders, each carry-out feeding the next carry-in, and you have an n-bit **ripple-carry adder** (panel B). It is small, but bit 31 cannot know its carry-in until bit 30 has settled, which waits on bit 29, and so on: the delay grows linearly with the width.

![Figure 3.1: A full adder built from gates, and a 4-bit ripple-carry adder](images/ch03-full-adder.svg)

*Figure 3.1: (A) A full adder from two XOR, two AND and one OR gate. (B) Four full adders make a 4-bit ripple-carry adder. The carry chain, highlighted, is the critical path: its delay grows with the number of bits.*

Here is the same adder in Python, one full adder per bit, with subtraction done the way hardware does it: invert B and set the carry-in to 1, because in two's complement −B = NOT B + 1.

```python
def full_adder(a, b, cin):
    s = a ^ b ^ cin                      # sum bit
    cout = (a & b) | (cin & (a ^ b))     # carry out
    return s, cout

def ripple_add(x, y, width=8, cin=0):
    """Add two unsigned integers one bit at a time, like a ripple-carry adder."""
    carry, result = cin, 0
    for i in range(width):               # bit 0 first: the carry ripples upward
        a = (x >> i) & 1
        b = (y >> i) & 1
        s, carry = full_adder(a, b, carry)
        result |= s << i
    return result, carry                 # final carry = carry out of the top bit

def ripple_sub(x, y, width=8):
    """x - y = x + (NOT y) + 1, reusing the same adder."""
    mask = (1 << width) - 1
    return ripple_add(x, ~y & mask, width, cin=1)[0]

print(ripple_add(100, 27))    # (127, 0)
print(ripple_add(200, 100))   # (44, 1): 300 does not fit in 8 bits
print(ripple_sub(100, 27))    # 73
print(ripple_sub(27, 100))    # 183, which is -73 in 8-bit two's complement
```

The loop runs bit by bit because the carry forces it to. **Carry-lookahead** and **parallel-prefix** adders (such as Kogge–Stone and Brent–Kung) break the chain, computing all carries in about log₂ n gate levels (5 for 32 bits) at the cost of more gates and wiring. This is the first of many trade-offs in this book between **area** (how much silicon) and **delay** (how fast).

### Multiplexers and decoders

A **multiplexer** (mux) selects one of several inputs according to a select signal: a 2-to-1 mux computes `y = s ? b : a`, and wider muxes are trees of them. Muxes are everywhere in a datapath, for example choosing between an ALU result and a loaded value. A **decoder** turns an n-bit number into 2ⁿ wires, exactly one of which is 1; decoders select register-file rows and turn opcodes into control signals.

### An ALU

An **arithmetic logic unit** (ALU) performs one of several operations on two inputs, chosen by an operation code. The simplest design computes every operation at once and uses a mux to keep the one that was asked for, as in Figure 3.2.

![Figure 3.2: A simple ALU](images/ch03-alu-datapath.svg)

*Figure 3.2: A simple 32-bit ALU. Every function unit sees A and B each cycle; the ALU-op signal from the decoder drives the mux that picks the result.*

Subtraction reuses the adder (A − B = A + NOT B + 1), comparisons come from the sign of a subtraction, and shifts use a **barrel shifter**: 5 levels of muxes that shift by 16, 8, 4, 2 and 1 positions under control of the 5-bit shift amount.

### Multipliers are big

A 32 × 32-bit multiplier forms 1,024 partial-product bits and adds them with on the order of a thousand full adders, roughly 30 times the adders of a 32-bit ripple adder. Floating-point units are larger again: an FP32 adder aligns exponents with a shifter, adds, normalizes and rounds, and a fused multiply-add (FMA) unit combines a multiplier and an adder with a single rounding ([Chapter 9](09-execution-units-and-number-formats.md)). A GPU contains thousands of these units, so the area of one FMA lane times the number of lanes is a large share of the chip. On FPGAs, multipliers map to DSP slices; the DSP48E1 slice in 7-series parts has a 25 × 18-bit multiplier, so a 32-bit multiply uses several slices.

## 3.3 Sequential logic: storing state

A **sequential** circuit has memory: its outputs depend on stored state as well as current inputs. All state in a synchronous design is updated by a **clock**, a signal that alternates between 0 and 1 at a fixed frequency.

### Flip-flops and registers

The **D flip-flop** is the basic storage element. At each rising clock edge (the clock going from 0 to 1) it copies its input D to its output Q and holds that value until the next rising edge, whatever D does in between. It takes on the order of 20 transistors. A **register** is a row of flip-flops sharing a clock; a **write enable** adds a mux that either loads a new value or feeds back the old one.

### SRAM

Flip-flops are too large to use for kilobytes of storage. **SRAM** (static RAM) stores a bit in a 6-transistor cell, two cross-coupled inverters plus two access transistors, laid out in a dense grid. A row decoder drives one **word line** to select a row; the cells of that row put their values on the **bit lines**, and **sense amplifiers** detect the small voltage difference. Caches, shared memories and the large register files of GPUs are all SRAM arrays.

Each **port** (an independent access per cycle) needs its own word line through every row and bit lines through every column, so a multi-ported cell grows in both directions; a common rule of thumb is that area grows roughly with the square of the number of ports. That is why GPU register files are split into banks instead of being given many ports ([Chapter 10](10-register-file-design.md)). FPGA **block RAMs** have at most two ports and **synchronous** reads (the address is captured at one clock edge and the data appears after it). More read ports are built by **replication**: several copies written together, each serving one read port. **DRAM**, one transistor and one capacitor per bit, is denser but slower and needs refresh ([Chapter 14](14-off-chip-memory.md)).

### Finite state machines

Control logic is usually a **finite state machine** (FSM): a state register, combinational logic that computes the next state from the current state and inputs, and logic that computes outputs. Here is the controller of a simple **blocking** cache, one that handles a single miss at a time, as a state diagram:

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Lookup: load request
    Lookup --> Respond: hit
    Lookup --> Request: miss
    Request --> Wait: send line address to memory
    Wait --> Wait: data not back yet
    Wait --> Fill: line arrives
    Fill --> Respond: write line into cache
    Respond --> Idle: return data
```

*Figure 3.3: A finite state machine for a blocking cache controller. Each state is a value of the state register; each arrow is a condition evaluated once per clock cycle.*

In hardware this becomes a 3-bit state register (six states) and a block of combinational logic implementing the arrows. Ember's L1 data cache is blocking in exactly this sense.

## 3.4 Clocking and timing

Almost every digital chip is a **synchronous design**: registers, combinational logic between them, and a clock edge at which every register captures what the logic in front of it computed during the previous cycle. The clock speed is set by one question: is a cycle long enough for every signal to get from one register to the next?

### The timing constraint

Figure 3.4 follows one register-to-register path. After the clock edge, register R1's output changes after a short delay called **clock-to-Q** (t_clk→Q). The new value then travels through the combinational logic, taking t_logic. It must arrive at register R2 at least a **setup time** (t_setup) before the next clock edge, so R2 can capture it reliably. So the clock period T must satisfy

$$T \ge t_{clk \to Q} + t_{logic,max} + t_{setup}$$

(plus a margin for **clock skew**, the difference in when the clock edge reaches different registers). The slowest register-to-register path in the whole design is the **critical path**, and it alone sets the maximum frequency f_max = 1 / T. The spare time on a path is its **slack**; negative slack means the path is too slow.

![Figure 3.4: Register-to-register timing](images/ch03-timing.svg)

*Figure 3.4: One clock cycle at 100 MHz. R1's output changes 0.5 ns after the edge, the logic settles 8.0 ns later, and R2 needs the value stable 0.3 ns before the next edge, leaving 1.2 ns of slack. Illustrative numbers.*

### Worked example

Use the numbers of Figure 3.4 (t_clk→Q = 0.5 ns, t_setup = 0.3 ns) and suppose the logic is a 32-bit ripple-carry adder whose carry takes 0.3 ns per bit:

- t_logic ≈ 32 × 0.3 = 9.6 ns, so T ≥ 0.5 + 9.6 + 0.3 = 10.4 ns. At a 10 ns clock (100 MHz) the slack is −0.4 ns: the design fails timing.
- Replace it with a prefix adder whose carries take, say, 2 ns: T ≥ 2.8 ns, and the path now has 7.2 ns of slack at 100 MHz.

When a path fails, a designer has three choices: make the logic faster (a better adder), slow the clock, or split the logic across more than one cycle.

### Hold time

A flip-flop also needs its input to stay stable for a short **hold time** after the edge. If a path is *too fast*, the next value can race through and corrupt the capture; slowing the clock does not help, so tools add delay to the short path. Tools check both constraints on every path with **static timing analysis** ([Chapter 26](26-hardware-design-methodology.md), [Chapter 33](33-toward-silicon.md)).

### Pipelining a long path

Splitting logic across cycles with extra registers is **pipelining**. Take a block with 9 ns of logic:

| | One stage | Three stages of 3 ns |
|---|---|---|
| Clock period | 0.5 + 9 + 0.3 = 9.8 ns | 0.5 + 3 + 0.3 = 3.8 ns |
| Frequency | 102 MHz | 263 MHz |
| Results per second | 102 million | 263 million (2.6× more) |
| Latency of one result | 9.8 ns | 3 × 3.8 = 11.4 ns (16% longer) |

Pipelining trades a little latency for a lot of throughput, the same trade as in [Chapter 1](01-why-gpus-exist.md). It has diminishing returns: each stage adds the fixed register overhead (0.8 ns here), and stages are never perfectly balanced.

### Clock domains and FPGAs

Large chips often have several **clock domains** (for example a core clock and a memory-controller clock); signals crossing between them need synchronizers or asynchronous FIFOs. On an FPGA, programmable routing often adds more delay than the logic itself, so FPGA designs typically run at one to a few hundred MHz, where the same design as a custom chip (ASIC) could reach gigahertz rates.

## 3.5 Datapath and control: how a simple CPU runs an instruction

A processor splits into the **datapath**, which moves and transforms data (program counter or PC, instruction memory, register file, ALU, data memory and the muxes between them), and the **control**, a decoder that turns each instruction's opcode into mux selects, ALU operations and write enables.

```mermaid
flowchart LR
    PC["PC"] --> IM["Instruction<br/>memory"]
    IM --> DEC["Decode and<br/>register read"]
    DEC --> ALU["ALU"]
    ALU --> DM["Data<br/>memory"]
    DM --> WB["Write back<br/>to register file"]
    ALU -->|skip memory| WB
    PC --> P4["PC + 4"]
    P4 --> NPC["Next-PC mux"]
    ALU -->|branch target and condition| NPC
    NPC --> PC
```

*Figure 3.5: The datapath of a simple processor. Control signals from the decoder set every mux and write enable; they are not drawn.*

In a small RISC-style instruction set with 32-bit instructions (neutral assembly here), `ADD r3, r1, r2` executes in five steps:

1. **Fetch** the instruction at address PC; compute PC + 4.
2. **Decode** it: extract register numbers 1, 2 and 3, set the ALU to add, and read r1 and r2 from the register file.
3. **Execute**: the ALU adds the two values.
4. **Memory**: nothing to do for an ADD.
5. **Write back** the result into r3; the PC becomes PC + 4.

A load, `LW r4, 8(r2)` (r4 = memory[r2 + 8]), uses every step: the ALU computes the address, data memory is read, and the value is written into r4. A branch uses the ALU to compare, and the next-PC mux picks PC + 4 or the target.

A **single-cycle** processor does all five steps in one long clock cycle, which must fit the slowest instruction, the load. If the steps take 2, 1, 2, 2 and 1 ns, the period is 8 ns (125 MHz), and even an ADD that skips the memory step takes the full 8 ns.

## 3.6 Pipelining a CPU, and hazards

Pipelining the single-cycle processor gives the classic **5-stage pipeline**: IF (instruction fetch), ID (decode and register read), EX (execute), MEM (memory access) and WB (write back), with pipeline registers between the stages. Each stage takes one cycle, and a new instruction enters every cycle, so in the ideal case one instruction finishes per cycle at a clock about five times faster than the single-cycle design (minus register overhead and imbalance).

![Figure 3.6: The classic 5-stage pipeline](images/ch03-five-stage-pipeline.svg)

*Figure 3.6: (A) Independent instructions overlap perfectly. (B) A load followed by an instruction that uses its result: the ADD must stall one cycle, then receives r1 through a forwarding path.*

The ideal case breaks down whenever one instruction interferes with another. These situations are called **hazards**, and there are three kinds.

### Structural hazards

Two instructions need the same hardware in the same cycle; for example, IF and MEM would collide on a single shared memory port. The fix is to duplicate the resource (separate instruction and data caches) or to schedule around it.

### Data hazards

An instruction needs a result that an earlier instruction has not produced yet. In

```text
ADD r1, r2, r3
SUB r4, r1, r5
```

the SUB wants r1 in its ID stage (cycle 3), but the ADD writes r1 in its WB stage (cycle 5). This is a **read-after-write** (RAW) hazard. The possible fixes:

- **Stall.** Hold the SUB in ID until r1 is written. With a write-first, read-second register file that costs 2 bubbles (empty cycles) here.
- **Forward (bypass).** The ADD's result exists at the end of its EX stage, in cycle 3. Wires from the EX/MEM and MEM/WB pipeline registers back to the ALU inputs, plus muxes to choose them, let the SUB use the value in cycle 4 with no stall.
- **Load-use.** A load's data exists only at the end of MEM, so an instruction that uses it immediately must stall one cycle even with forwarding (Figure 3.6B). Compilers try to place an independent instruction in that slot.

Two other kinds of data hazard, **write-after-write** (WAW) and **write-after-read** (WAR), cannot happen in this simple pipeline, because every instruction writes in the same stage, in order. They appear as soon as different instructions take different numbers of cycles: a slow floating-point operation followed by a fast integer operation to the same register could write in the wrong order.

### Control hazards

A branch decides the next PC, but here the decision is made in EX, after two more instructions have been fetched. The pipeline can stall fetch after every branch; **predict not taken** and **flush** (discard) the two wrong instructions when the branch is taken; use **branch prediction** from history, which modern CPUs often get right more than 95% of the time; or, as early MIPS did, define a **delay slot** after each branch that always executes.

### Scoreboards

A **scoreboard** is a table that records, for each register, whether an instruction in flight is going to write it. An instruction is allowed to issue only when none of its source registers (and, to prevent WAW hazards, not its destination either) has a pending write. When the result is written back, the pending bit is cleared. Scoreboarding dates back to the CDC 6600 of 1964, and it is the main dependency-tracking mechanism in GPUs ([Chapter 6](06-latency-hiding-and-scheduling.md)).

### Beyond the 5-stage pipeline

High-performance CPUs issue several instructions per cycle (**superscalar**), execute them **out of order** as soon as inputs are ready, **rename** registers to remove false WAR and WAW dependencies, track hundreds of in-flight instructions in a **reorder buffer** so they still commit in order, and **speculate** past branches. These structures compare every new result against every waiting instruction, so their size and power grow quickly with the instructions in flight. They are the "control" block of Figure 1.2.

## 3.7 Area and power

### Area

Chip cost rises faster than linearly with area: a larger die means fewer dies per wafer and a higher chance of a manufacturing defect on each. Every feature has a price in area, and area saved in one place can be spent in another. On an FPGA the budget is fixed instead (LUTs, flip-flops, block RAMs, DSP slices), and a design either fits or does not.

### Dynamic power

Every time a CMOS gate's output switches, it charges or discharges the capacitance of the wires and transistors it drives. The resulting **dynamic power** is

$$P_{dyn} \approx \alpha \, C \, V^2 \, f$$

- **α** (activity factor): the fraction of the capacitance that switches in an average cycle.
- **C**: the total switched capacitance, which grows with the amount of logic and wire.
- **V**: the supply voltage.
- **f**: the clock frequency.

(Some textbooks write ½αCV²f; the factor depends on how α is defined.)

The V² term is the important one. The maximum clock frequency a circuit can reach falls as its voltage is lowered, so frequency and voltage are usually reduced together. Lowering both by 10% gives 0.9² × 0.9 = 0.73 of the power, a 27% saving for 10% less speed.

That leads to the energy argument for parallel hardware. Compare one core at frequency f and voltage V with two cores at f/2 that can run at, say, 0.7 V (illustrative numbers, with V normalized to 1):

$$P_{two} = 2 \times (0.7)^2 \times 0.5 \times P_{one} \approx 0.49\,P_{one}$$

Two slow cores deliver the same throughput as one fast core for about half the power, provided the work splits between them and the voltage really can be lowered that far. GPUs push this to the extreme: thousands of lanes at moderate clocks. For decades, shrinking transistors also let voltage fall in proportion (**Dennard scaling**); when that slowed sharply in the mid-2000s, power became the main limit on chip design, and parallelism became the main way to turn more transistors into more performance.

### Static power

Transistors are not perfect switches. A small **leakage** current flows even when nothing switches, and it grows with temperature and with lower transistor threshold voltages. Leakage power is proportional to the number of transistors that are powered on, which is why large chips turn off unused blocks completely (**power gating**) as well as stopping their clocks (**clock gating**, which removes dynamic power). [Chapter 24](24-power-clocks-thermals.md) covers both.

### Moving data costs more than computing

The energy of an operation depends strongly on how far its data travels. In widely cited estimates for a 45 nm process, Mark Horowitz (ISSCC 2014) put a 32-bit floating-point add at about 1 pJ and a 32-bit floating-point multiply at about 4 pJ, a 64-bit read from a small 8 KB SRAM at about 10 pJ, and a 64-bit read from off-chip DRAM at more than 1 nJ. Fetching an operand from DRAM costs on the order of a thousand times more energy than the arithmetic done on it. Newer processes change the numbers but not the ordering. Arithmetic intensity ([Chapter 2](02-parallel-computing-fundamentals.md)) is therefore an energy measure as well as a speed measure, and GPUs spend area on registers, shared memory and caches precisely to keep data close to the lanes.

## 3.8 From CPU to GPU: what is dropped and what is added

A GPU compute unit starts from a simple in-order pipeline like the one in Section 3.6 and makes a different set of choices, because it can rely on having many warps to switch between.

| CPU feature | What it buys a CPU | GPU choice | Why the GPU can do without it |
|---|---|---|---|
| Out-of-order execution, renaming, reorder buffer | Finds independent work within one thread | In-order issue per warp | Independent work comes from other warps |
| Branch prediction and speculation | Keeps fetching past unresolved branches | None or very simple | Other warps issue while a branch resolves; divergence is handled with masks |
| Forwarding network per thread | Back-to-back dependent instructions without stalls | Often little or none | Interleaving warps spaces out a warp's dependent instructions |
| Large private caches | Short latency for one thread's loads | Small caches plus software-managed shared memory | Latency is hidden by switching; caches mainly save bandwidth |
| Wide superscalar decode for one thread | Several instructions per cycle from one thread | One decode drives a whole warp of lanes | The control cost is shared by 8 to 64 lanes |
| Precise exceptions on every instruction, full virtual-memory support | General-purpose operating systems | Simpler versions in large GPUs ([Chapter 15](15-virtual-memory.md)); often absent in small ones | Kernels are restricted programs launched and managed by a driver |

Figure 3.7 shows the result for the pipeline we will build: no branch predictor, no forwarding paths, but per-warp instruction buffers, a warp scheduler and a scoreboard. Because consecutive issue slots go to different warps, a warp's next instruction usually issues several cycles after its previous one, by which time the result has been written back.

![Figure 3.7: From a CPU pipeline to a GPU pipeline](images/ch03-cpu-vs-ember-pipeline.svg)

*Figure 3.7: (A) A classic CPU pipeline needs a branch predictor, hazard detection and forwarding paths to keep one thread moving. (B) Ember's six-stage pipeline drops them; eight warps take turns, the scoreboard holds back an instruction whose inputs are not ready, and writeback clears the pending bits.*

The area saved goes into the things that make a throughput machine work:

- **Lanes.** Many ALU and FPU lanes per compute unit, each a copy of the units in Section 3.2.
- **Register files.** All resident warps keep their registers on chip. The NVIDIA A100's SM and the compute unit of AMD's GCN-family GPUs both have 256 KB of vector registers, several times the 32 to 48 KB first-level data cache of a typical CPU core. [Chapter 10](10-register-file-design.md) explains how such register files are banked.
- **Warp schedulers and scoreboards** that pick a ready warp every cycle ([Chapter 6](06-latency-hiding-and-scheduling.md)).
- **Shared memory**, a software-managed SRAM that lets threads of a workgroup reuse data, which is what makes tiled matrix multiply possible ([Chapter 12](12-shared-memory-and-caches.md)).
- **Wide load/store paths and memory interfaces** that combine the accesses of a whole warp ([Chapter 13](13-load-store-path.md), [Chapter 14](14-off-chip-memory.md)).
- **Special units**: texture and rasterization hardware for graphics (Part V), and matrix units for AI ([Chapter 9](09-execution-units-and-number-formats.md)).

## 3.9 Design Notes for Ember

Ember is built from exactly the parts in this chapter, and its pipeline follows from them.

- **Clock and critical path.** Ember targets **100 MHz** on an AMD/Xilinx Artix-7 FPGA (XC7A100T on the Arty A7-100T board), which gives every pipeline stage a budget of 10 ns, including routing. That is a comfortable target for an Artix-7, chosen so a first design closes timing without heroic effort. Anything that cannot fit in 10 ns is pipelined: the FP32 unit, which needs exponent alignment, a multiplier, normalization and rounding, is split into **4 stages**.
- **Six in-order stages: F, D, I, R, X, W.** Fetch, decode, issue, register read, execute, write back. Register read gets a stage of its own partly because FPGA block RAM reads are synchronous: the address is presented at one clock edge and the data comes out after it.
- **Three read ports by replication.** `FFMA` and `MAD` read three source registers. Block RAMs have at most two ports, so each of the 8 lane slices of the register file keeps **3 replicated copies**, one per read port (rs1, rs2, rs3), all written together through one shared write port.
- **No forwarding, no prediction.** Ember drops the CPU machinery of Section 3.6. Its **scoreboard**, one pending bit per register per warp (8 × 32 bits), holds back any instruction whose source *or destination* register has a write in flight. Checking the destination matters because the ALU (1 cycle), FPU (4 stages) and load/store unit (variable) finish at different times, which would otherwise allow write-after-write hazards. Writeback clears the bit. While one warp waits, the scheduler issues from another of the 8 warps.
- **FPGA budget.** The XC7A100T offers about 63,400 LUTs, 126,800 flip-flops, 135 block RAMs of 36 Kb and 240 DSP slices. Multipliers map naturally onto the DSP slices, and register files, caches and shared memory onto the block RAMs; everything Part VII builds has to fit in this budget.

## Key Takeaways

- CMOS transistors act as switches; gates built from complementary pairs draw almost no current when idle and spend energy mainly when they switch.
- Combinational logic (adders, muxes, decoders, ALUs) computes outputs from inputs after a propagation delay; faster structures such as prefix adders cost more area. Multipliers and FP units are much larger than adders.
- Sequential logic stores state in flip-flops and SRAM. SRAM area grows quickly with the number of ports, so register files use banking or, on FPGAs, replication.
- The clock period must cover clock-to-Q, the critical path's logic delay and setup time. Pipelining splits long paths to raise throughput at a small cost in latency.
- A 5-stage pipeline faces structural, data and control hazards, handled by duplication, stalls, forwarding, prediction and scoreboards.
- Dynamic power is about αCV²f, so many slower, lower-voltage lanes beat a few fast ones for parallel work. Leakage adds static power. Moving data costs far more energy than computing on it.
- GPUs drop out-of-order execution, speculation, branch prediction and most per-thread forwarding, and spend the area on lanes, huge register files, warp schedulers, shared memory and wide memory paths.

## Check Your Understanding

1. A path has t_clk→Q = 0.4 ns, t_setup = 0.2 ns and 6.4 ns of logic. What is the highest clock frequency it allows? If you split the logic into two balanced stages, what is the new maximum frequency and the new latency?
   <details><summary>Answer</summary>

   One stage: T = 0.4 + 6.4 + 0.2 = 7.0 ns, so f_max ≈ 143 MHz. Two stages of 3.2 ns: T = 0.4 + 3.2 + 0.2 = 3.8 ns, f_max ≈ 263 MHz. Throughput rises by 7.0 / 3.8 ≈ 1.84×, while the latency grows from 7.0 ns to 2 × 3.8 = 7.6 ns.

   </details>

2. In the classic 5-stage pipeline with forwarding, how many stall cycles does each of these sequences need? (a) `ADD r1, r2, r3` then `SUB r4, r1, r5`; (b) `LW r1, 0(r2)` then `ADD r3, r1, r4`.
   <details><summary>Answer</summary>

   (a) None: the ADD's result is forwarded from the EX/MEM pipeline register to the SUB's EX stage in the next cycle. (b) One: the load's data is available only at the end of MEM, so the ADD waits one cycle and then receives r1 from the MEM/WB register.

   </details>

3. A chip runs at 1.0 V and 2 GHz. A low-power mode uses 0.8 V and 1.4 GHz. Using P ≈ αCV²f, what fraction of the dynamic power does the low-power mode use, and what fraction of the performance does it keep?
   <details><summary>Answer</summary>

   Power ratio = 0.8² × (1.4 / 2.0) = 0.64 × 0.7 = 0.448, so about 45% of the dynamic power. Performance, for work that scales with the clock, is 1.4 / 2.0 = 70%. Energy per operation falls to 0.448 / 0.7 = 0.64 of the original.

   </details>

4. Ember's register file needs three read ports, but an FPGA block RAM has at most two. How does Ember get three, and what does it cost?
   <details><summary>Answer</summary>

   Each lane slice stores three identical copies of its registers in separate block RAMs. Every write goes to all three copies through the shared write port, and each copy serves one read port (rs1, rs2 or rs3). The cost is three times the block-RAM storage for the register file, 3 × 8 KiB = 24 KiB per core instead of 8 KiB.

   </details>

5. Why can Ember's pipeline work without forwarding paths, when a single-threaded CPU pipeline needs them to perform well?
   <details><summary>Answer</summary>

   A CPU runs one thread, so its next instruction often depends on the one just issued; without forwarding it would stall for several cycles on almost every dependency. Ember issues from 8 warps in turn. When several warps are ready, a given warp's next instruction issues several cycles after its previous one, by which time the result has been written back and the scoreboard bit cleared. The other warps fill the cycles in between, so the missing forwarding network costs little throughput.

   </details>

## Further Reading

- Sarah L. Harris and David Money Harris, *Digital Design and Computer Architecture: RISC-V Edition*, Morgan Kaufmann, 2021. Gates to a pipelined processor, in the same order as this chapter.
- David A. Patterson and John L. Hennessy, *Computer Organization and Design: The Hardware/Software Interface, RISC-V Edition*, Morgan Kaufmann, 2017. The classic treatment of the 5-stage pipeline and its hazards.
- Neil H. E. Weste and David Money Harris, *CMOS VLSI Design: A Circuits and Systems Perspective*, 4th ed., Addison-Wesley, 2010. Transistors, adders, SRAM, timing and power in depth.
- Mark Horowitz, "Computing's Energy Problem (and What We Can Do About It)," IEEE International Solid-State Circuits Conference (ISSCC), 2014.
- Robert H. Dennard et al., "Design of Ion-Implanted MOSFET's with Very Small Physical Dimensions," *IEEE Journal of Solid-State Circuits* 9(5), 1974. The scaling rules whose end reshaped processor design.

---

[← Previous: Parallel Computing Fundamentals](02-parallel-computing-fundamentals.md) · [Index](README.md) · [Next: GPU Programming Models →](04-gpu-programming-models.md)
