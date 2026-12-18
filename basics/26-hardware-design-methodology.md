# Chapter 26: Hardware Design Methodology

> **Part VII: Designing Our Own GPU** · [← Previous: Performance Analysis](25-performance-analysis.md) · [Index](README.md) · [Next: Specifying Our GPU →](27-specifying-our-gpu.md)

Parts I to VI explained how GPUs work. Part VII builds one. Before we write a line of hardware description, we need to know how hardware gets built: which steps a design goes through, what each step produces, and which tools do the work. Hardware is unforgiving in ways software is not. A bug that escapes into a manufactured chip cannot be patched with an update; it costs a new set of masks and months of delay. So hardware teams work in a disciplined flow in which every step is checked against the one before it. This chapter walks through that flow, shows what "RTL" really means, explains the difference between an FPGA and a custom chip, surveys the tools, and looks at four open-source GPUs we can learn from.

**What you'll learn**
- The stages a chip passes through from idea to silicon, and why each one exists
- What register-transfer level (RTL) code is, which SystemVerilog constructs become hardware, and what synthesis builds from them
- How an FPGA implements a design with LUTs, flip-flops, block RAM, DSP slices and programmable routing, and how that differs from an ASIC
- The open-source and commercial tools used at each stage, and the ones Part VII uses
- What Vortex, tiny-gpu, MIAOW and Nyuzi each teach about building a GPU
- How the rest of Part VII is organized

---

## 26.1 Why hardware needs a methodology

Writing software and designing hardware look similar on the screen: both are text files in a programming-like language. The similarity ends there.

- **Everything happens at once.** A line of C runs after the line above it. A line of hardware description describes a circuit that exists all the time and reacts to its inputs in parallel with every other circuit on the chip. A GPU core has thousands of such circuits switching on every clock edge.
- **Time is part of correctness.** A circuit can compute the right answer and still be wrong because the answer arrives a fraction of a nanosecond too late for the clock edge that should capture it.
- **Mistakes are expensive.** Manufacturing a chip requires a set of photomasks. At advanced process nodes a mask set can cost millions of dollars, and fabricating, packaging and testing a new revision takes months. There is no "hotfix".
- **The designs are huge.** A modern GPU has tens of billions of transistors. No one person understands all of it. Large teams work for several years on one generation.

The industry's answer is a **design flow**: a fixed sequence of steps, each producing an artifact (a document, a model, code, a netlist, a layout) that is checked against the previous one. Three ideas run through the whole flow:

1. **Work at the right level of abstraction.** Decide features with a spreadsheet and a software model, not with transistors. Go down a level only when the level above is settled.
2. **Always have a reference to compare against.** The specification defines correct behavior, a software model executes it, and the hardware is tested by checking that it produces the same results as the model.
3. **Find problems early.** The cost of fixing a bug grows steeply with every step it survives. Most of the methodology exists to catch bugs on the left side of the flow, where they are cheap.

Ember is a small design built by one person or a small group, but we follow the same flow, scaled down.

## 26.2 The design flow

![Figure 26.1: The hardware design flow from specification to bring-up, with the most common feedback loops](images/ch26-design-flow.svg)

*Figure 26.1: The hardware design flow. The top row (front end) decides what to build and describes it; the bottom row (back end) turns the description into a physical chip. Dashed arrows are the common reasons to go back.*

Here is each step, what it produces, and where Ember does it.

1. **Specification.** A written document that says what the chip does: features, instruction set, parameters, interfaces, and performance, power and area targets. It also lists **non-goals**, the things the chip deliberately will not do. A good specification is precise enough that two engineers who never talk would build compatible parts. Ember's specification is [Chapter 27](27-specifying-our-gpu.md), and every other chapter in Part VII is written from it.

2. **Architectural model.** A program, usually in C++ or Python, that models the chip. A **functional model** computes *what* the chip produces (the final contents of memory after a kernel runs) without caring about cycles. A **performance model** estimates *how long* it takes, cycle by cycle or approximately, so architects can try ideas ("what if we had 16 warps per core?") in minutes instead of months. The academic simulators of [Chapter 25](25-performance-analysis.md) are performance models. Ember's functional model is the reference simulator `ember_sim.py` from [Chapter 31](31-software-for-our-gpu.md). It becomes the "golden" reference that the hardware is checked against.

3. **RTL design.** Engineers describe the hardware at the register-transfer level (Section 26.3) in a hardware description language. This is where the microarchitecture becomes concrete: pipeline stages, state machines, memories, handshakes between modules. Ember's RTL is written in [Chapter 28](28-compute-core-rtl.md) (the compute core), [Chapter 29](29-memory-subsystem-rtl.md) (memories and caches) and [Chapter 30](30-assembling-the-chip.md) (the chip).

4. **Functional verification.** Proving, as far as practical, that the RTL does what the specification says. Engineers write **testbenches** that drive inputs and check outputs, run directed tests and large numbers of random tests, compare results against the reference model, measure **coverage** (which situations the tests actually exercised), and use **formal verification** tools that mathematically prove properties such as "the arbiter never grants two requesters at once". In industry, verification commonly takes as much engineering effort as design, or more. Ember's verification is in [Chapter 32](32-verification-and-fpga.md).

5. **FPGA prototype.** The RTL is compiled onto a field-programmable gate array (Section 26.5) and runs real software at millions of cycles per second. Simulation of RTL in software is orders of magnitude slower, so some bugs only appear on the FPGA, after billions of cycles, or when real software does something no test writer thought of. GPU companies use large FPGA-based prototyping and emulation systems so that driver and compiler teams can start work long before silicon exists. Ember's FPGA bring-up is also in [Chapter 32](32-verification-and-fpga.md).

6. **Physical design.** The RTL is synthesized into a netlist of standard cells from a foundry's library, the cells are placed and wired up, and engineers iterate until every path meets timing. [Chapter 33](33-toward-silicon.md) covers this.

7. **Tapeout.** The final layout (a GDSII or OASIS file) is checked one last time and sent to the foundry, which makes masks and fabricates wafers. The name comes from the days when the layout was shipped on magnetic tape.

8. **Bring-up.** The first chips come back and are tested in the lab: does it power on, does the clock lock, does the first kernel run? Problems found here are recorded as **errata** and worked around in software where possible.

The table below summarizes the flow.

| Step | Input | Output | Typical tools | Ember |
|---|---|---|---|---|
| Specification | requirements, ideas | spec document | text, spreadsheets | Ch. 27 |
| Architectural model | spec | functional and performance models | C++, Python | `ember_sim.py`, Ch. 31 |
| RTL design | spec, model | synthesizable HDL | SystemVerilog, Chisel | Ch. 28–30 |
| Functional verification | RTL, model | passing tests, coverage, proofs | simulators, cocotb, UVM, formal tools | Ch. 32 |
| FPGA prototype | RTL | bitstream, running system | Vivado, Quartus, Yosys + nextpnr | Ch. 32 |
| Physical design | RTL, PDK | placed and routed layout | Yosys, OpenROAD; Genus, Innovus | Ch. 33 |
| Tapeout and bring-up | layout | chips, errata | sign-off tools, lab equipment | Ch. 33 |

The flow is drawn as a line, but real projects loop. A performance model that misses its target sends you back to the specification. A failing test sends you back to the RTL. A path that misses timing during physical design may mean adding a pipeline stage, which changes the RTL, which means re-running verification. Good teams make each loop as short and as automated as possible: a change to one module should trigger its unit tests within minutes.

## 26.3 RTL: describing hardware one clock edge at a time

### 26.3.1 The register-transfer model

Almost every digital chip is **synchronous**: a clock signal ticks at a fixed rate, and all state lives in **registers** (banks of flip-flops) that update only on the clock's rising edge. Between registers sits **combinational logic**, gates whose outputs depend only on their current inputs ([Chapter 3](03-hardware-foundations.md) reviews both kinds).

So a synchronous design is a function applied once per cycle:

$$\text{state}_{t+1} = f(\text{state}_t, \text{inputs}_t)$$

**Register-transfer level** (RTL) code describes exactly that: which registers exist, and how the value each register takes at the next clock edge is computed from the current values of registers and inputs. It does not describe individual transistors or gates; a synthesis tool chooses those. It does describe every register, so the designer decides exactly what happens in each cycle.

This is the most important mental shift for a programmer. RTL code is not a list of steps executed one after another. It is a description of a circuit. A `for` loop in RTL does not take more time; it makes more hardware.

### 26.3.2 A combinational example: a 2:1 multiplexer

A multiplexer (mux) selects one of its inputs. Here it is in SystemVerilog, the hardware description language Ember uses:

```systemverilog
module mux2 #(
    parameter int WIDTH = 32
) (
    input  logic [WIDTH-1:0] a,
    input  logic [WIDTH-1:0] b,
    input  logic             sel,
    output logic [WIDTH-1:0] y
);
    assign y = sel ? b : a;   // y follows a when sel = 0, b when sel = 1
endmodule
```

`logic [WIDTH-1:0]` declares a bundle of `WIDTH` wires. `assign` creates a permanent connection: whenever `a`, `b` or `sel` change, `y` changes after a small gate delay. There is no clock and no state. Synthesis turns this into `WIDTH` one-bit multiplexers (on an FPGA, one small lookup table per bit).

### 26.3.3 A sequential example: a counter

Now add state. This 8-bit counter counts up on every clock edge where `en` is 1 and returns to zero when `rst` is 1:

```systemverilog
module counter #(
    parameter int WIDTH = 8
) (
    input  logic             clk,
    input  logic             rst,    // synchronous, active high
    input  logic             en,
    output logic [WIDTH-1:0] count
);
    always_ff @(posedge clk) begin
        if (rst)
            count <= '0;
        else if (en)
            count <= count + 1'b1;
    end
endmodule
```

- `always_ff @(posedge clk)` says: the statements inside describe flip-flops that update on the rising edge of `clk`.
- `<=` is the **nonblocking assignment**. All right-hand sides in the block are evaluated with the values from *before* the edge, and all registers update together. This matches how real flip-flops behave. Use `<=` in `always_ff` blocks and `=` in `always_comb` blocks; mixing them is a classic source of simulation results that do not match the synthesized hardware.
- `'0` means "all bits zero, whatever the width". `1'b1` is a one-bit constant 1.

![Figure 26.2: The counter's RTL and the netlist synthesis builds from it](images/ch26-rtl-to-gates.svg)

*Figure 26.2: What synthesis makes of the counter: eight flip-flops, an incrementer, and multiplexers for the enable and reset. On an AMD 7-series FPGA the enable and reset map onto the flip-flop's own clock-enable and reset pins, so only the +1 needs logic.*

Figure 26.2 shows what a synthesis tool builds. The `if (rst)` becomes a multiplexer that chooses zero; the `else if (en)` becomes a multiplexer that chooses between `count + 1` and the old `count`; the register is eight D flip-flops. Synthesis tools then optimize for the target. AMD 7-series FPGAs have a flip-flop primitive (FDRE) with a clock-enable pin and a synchronous reset pin, so both multiplexers disappear into the flip-flop, and only the incrementer uses lookup tables and the dedicated carry chain (CARRY4). An ASIC library has its own flip-flop and gate cells, and the synthesis tool picks whichever combination meets timing with the least area.

You can try this with the open-source synthesis tool Yosys:

```bash
# Generic synthesis: prints a table of the cells used
yosys -p "read_verilog -sv counter.sv; synth -top counter; stat"

# Synthesis for AMD/Xilinx 7-series FPGAs: shows FDRE, CARRY4 and LUT cells
yosys -p "read_verilog -sv counter.sv; synth_xilinx -top counter; stat"
```

### 26.3.4 Loops make hardware, not time

Suppose a GPU lane-reduction unit must add eight 32-bit values:

```systemverilog
logic [31:0] lane_val [8];
logic [31:0] sum;

always_comb begin
    sum = '0;
    for (int i = 0; i < 8; i++)
        sum = sum + lane_val[i];
end
```

A programmer reads this as eight additions done one after another. Synthesis reads it as a circuit: the loop is **unrolled** into a chain of adders (the first addition of zero is optimized away, leaving seven), all working at the same time within one clock cycle. If those seven adders in series are too slow for the clock, the designer must split the work across cycles by adding registers, which is called **pipelining**. That decision is always the designer's; the tool will not move work across a register boundary on its own unless explicitly asked (a feature called *retiming*).

### 26.3.5 The synthesizable subset

SystemVerilog serves two purposes: describing hardware, and writing testbenches that drive simulations. Only part of the language, the **synthesizable subset**, can become hardware.

| Construct | Synthesizable? | Notes |
|---|---|---|
| `module`, ports, `parameter`, `localparam` | Yes | the structure of the design |
| `assign`, `always_comb`, `always_ff` | Yes | combinational and sequential logic |
| `if`, `case`, `unique case`, `?:` | Yes | become multiplexers and decoders |
| `for` loops with constant bounds, `generate` | Yes | unrolled into copies of hardware |
| `function` (without delays) | Yes | inlined as logic |
| packed arrays, `struct packed`, `enum`, `package` | Yes | used heavily for opcodes and bundles |
| arrays used as memories | Yes, with care | the tool infers RAM blocks only when the read and write style matches what the target supports |
| `initial` blocks | Simulation; partly on FPGAs | FPGA tools can use them to set power-up values and memory contents; ASIC flows ignore them |
| `#10` delays | No | ignored or rejected by synthesis; real delays come from the gates |
| `$display`, `$monitor`, `$fopen`, `$readmemh` | Simulation (mostly) | `$readmemh` is accepted by FPGA tools to initialize memories |
| `fork`/`join`, `wait`, events | No | testbench only |
| classes, randomization, assertions with `property` | No | verification only (formal tools can use assertions) |
| `real` (floating-point) variables | No | floating-point hardware must be built from bits ([Chapter 9](09-execution-units-and-number-formats.md)) |

Three mistakes catch almost every beginner:

1. **Inferred latches.** In an `always_comb` block, if some path through the code does not assign a signal (`if (sel) y = a;` with no `else`), the signal must "remember" its old value, and synthesis builds a level-sensitive latch. Latches cause timing trouble and are almost never intended. Assign every output on every path, often by giving it a default value at the top of the block. `always_comb` makes most tools warn about this.
2. **Multiple drivers.** Assigning the same signal from two `always` blocks describes two circuits fighting over one wire. Simulators may pick one; synthesis reports an error or builds something wrong.
3. **Combinational loops.** If a signal depends on itself through combinational logic only (no register in the loop), the circuit may oscillate. Every loop in a synchronous design must pass through a register.

### 26.3.6 How modules talk: the valid/ready handshake

A GPU is built from dozens of modules passing requests to each other: the scheduler hands instructions to the register file, the load/store unit sends requests to the cache, the cache sends misses to the memory arbiter. Each link needs a rule for when a transfer happens, because the receiver may be busy. The most common rule, used by the AMBA AXI buses and by most of Ember's internal links, is the **valid/ready handshake**:

- The sender drives `valid` high when `data` holds something to send.
- The receiver drives `ready` high when it can accept data in this cycle.
- A transfer happens on every rising clock edge where both are high.
- Once the sender raises `valid`, it must keep `valid` high and `data` unchanged until the transfer happens. The sender must not wait for `ready` before raising `valid` (otherwise two cautious modules can wait for each other forever).

| Cycle | valid | ready | data | Transfer? |
|---|---|---|---|---|
| 1 | 0 | 1 | (don't care) | no: nothing to send |
| 2 | 1 | 0 | A | no: receiver busy, A is held |
| 3 | 1 | 1 | A | **yes: A transferred** |
| 4 | 1 | 1 | B | **yes: B transferred** (back to back) |
| 5 | 0 | 1 | (don't care) | no |

This one convention makes **backpressure** automatic: when the memory system is busy, `ready` goes low, and every upstream stage stalls in turn without any global coordination. It also lets modules be tested in isolation: a testbench only needs to play the sender or the receiver.

## 26.4 Two ways to make hardware: FPGAs and ASICs

The same RTL can become two very different physical things.

An **ASIC** (application-specific integrated circuit) is a custom chip. The design is turned into a layout of transistors and wires, and a foundry manufactures it. Every GPU you can buy is an ASIC.

An **FPGA** (field-programmable gate array) is a chip that already exists, full of generic, configurable logic. Loading a configuration file called a **bitstream** sets millions of small configuration memory cells, which decide what each logic block computes and how the blocks are wired together. The FPGA then behaves like your circuit. Load a different bitstream and it becomes a different circuit.

### 26.4.1 What is inside an FPGA

![Figure 26.3: FPGA fabric: logic blocks, block RAM and DSP columns, programmable routing and I/O](images/ch26-fpga-fabric.svg)

*Figure 26.3: An FPGA is a grid of configurable tiles connected by programmable routing. The right side shows the tiles of the AMD 7-series family, which includes the Artix-7 chip on Ember's reference board.*

- **Lookup tables (LUTs).** A 6-input LUT is a tiny 64-entry, 1-bit memory whose address is the six inputs. Filling the 64 entries with the truth table of any 6-input Boolean function makes the LUT compute that function. Bigger functions use several LUTs. Some LUTs can also be used as small RAMs (**distributed RAM** or LUTRAM), which is handy for small tables such as cache tags.
- **Flip-flops.** Each LUT is paired with flip-flops to hold state. In the 7-series family a **slice** has four 6-input LUTs and eight flip-flops, and a configurable logic block (CLB) has two slices.
- **Carry chains.** Dedicated fast wiring for the carry signal of adders and comparators (CARRY4 in 7-series), because building carries out of LUTs and general routing would be slow.
- **Block RAM (BRAM).** Dedicated SRAM blocks: in the 7-series, 36 Kb each, usable as one 36 Kb RAM or two 18 Kb RAMs, with two independent ports and a configurable shape (for example 1K × 36 bits or 512 × 72 bits). The Artix-7 XC7A100T has 135 of them. Reads are synchronous: you present an address in one cycle and get data after the next clock edge, which shapes the pipeline of anything built on them.
- **DSP slices.** Hard multiply-accumulate blocks: the DSP48E1 of the 7-series has a 25 × 18-bit multiplier followed by a 48-bit adder/accumulator, with optional internal pipeline registers. Building a multiplier out of LUTs works but is much larger and slower. The XC7A100T has 240 DSP slices.
- **Programmable routing.** Wires of different lengths joined by programmable switches. On FPGAs, routing usually accounts for more of a path's delay than the logic does.
- **I/O and clocking.** I/O blocks for the pins, including support for memory interfaces such as DDR3, and clock management tiles (PLL/MMCM) that generate the clocks the design needs from a board oscillator.

Two FPGA facts shape Ember directly. First, block RAMs have two ports, but a GPU register file needs more read ports than that; [Chapter 27](27-specifying-our-gpu.md) solves this by keeping three copies of each register-file slice. Second, DSP slices are the scarce resource for floating-point multipliers, so they limit how many FP32 lanes fit.

Other vendors use different names for similar parts: Intel/Altera FPGAs are built from adaptive logic modules (ALMs) and use M20K memory blocks in recent families. The ideas are the same.

### 26.4.2 FPGA or ASIC?

| | FPGA | ASIC |
|---|---|---|
| What you make | a bitstream for an existing chip | a new chip |
| Clock speed for the same design | lower (Ember targets 100 MHz) | several times higher, depending on the process |
| Area and power | large: configurability costs transistors | small and efficient |
| Up-front cost | a board | masks, tools and IP; can reach millions of dollars at advanced nodes |
| Cost per unit | high | low in volume |
| Time to change the design | minutes to hours (recompile) | months (new masks) |
| Used for | prototypes, low-volume products, learning | every shipping GPU |

The comparison explains the flow in Figure 26.1: teams prototype on FPGAs because they are cheap to change, then pay once for an ASIC because it is cheap to make in volume and much faster.

For Ember, the FPGA is the destination of v1. It lets us run real kernels on real hardware for the cost of a development board. [Chapter 33](33-toward-silicon.md) discusses what changes on the road to an ASIC.

### 26.4.3 What an FPGA compile does

An FPGA tool runs a flow that mirrors the ASIC back end:

1. **Synthesis:** RTL to a netlist of LUTs, flip-flops, carry chains, BRAMs and DSPs.
2. **Placement:** choose a physical tile for every primitive.
3. **Routing:** choose wires and switches for every connection.
4. **Timing analysis:** check that every register-to-register path fits in the clock period (the same setup and hold checks as an ASIC; see [Chapter 33](33-toward-silicon.md)).
5. **Bitstream generation.**

With AMD's Vivado the whole flow can be scripted in Tcl. A minimal batch script for a design on the Arty A7-100T looks like this (the file names are illustrative; [Chapter 32](32-verification-and-fpga.md) has the real build):

```tcl
# build.tcl: run with  vivado -mode batch -source build.tcl
read_verilog -sv [glob rtl/*.sv]
read_xdc constraints/arty_a7.xdc          ;# pins and the clock: create_clock -period 10.000 ...
synth_design -top ember_top -part xc7a100tcsg324-1
opt_design
place_design
route_design
report_timing_summary -file timing.rpt   ;# did every path meet 10 ns (100 MHz)?
report_utilization    -file util.rpt     ;# LUTs, flip-flops, BRAMs, DSPs used
write_bitstream -force ember.bit
```

The two reports are the ones you will read most: **timing** (is there negative slack anywhere?) and **utilization** (how much of the chip did we use?).

## 26.5 The toolbox

### 26.5.1 Hardware languages

- **Verilog** (IEEE 1364) is the original C-like hardware description language. **SystemVerilog** (IEEE 1800) extends it with types such as `logic`, `enum` and `struct`, packages, `always_comb`/`always_ff`, interfaces, and a large set of verification features; it absorbed Verilog into one standard in 2009. **VHDL** (IEEE 1076) is the other traditional language, more verbose and strongly typed, common in Europe, aerospace and defense.
- **Hardware construction languages** embed hardware description in a general-purpose language and generate Verilog. **Chisel**, from UC Berkeley, is embedded in Scala; its strength is generators, programs that produce parameterized hardware such as a cache with any size and associativity. Berkeley's Rocket Chip and BOOM RISC-V processors are written in it. Amaranth (Python) and SpinalHDL (Scala) follow the same idea.
- **High-level synthesis (HLS)** compiles C or C++ into RTL. It is productive for data-processing pipelines but gives less control over the cycle-by-cycle structure a GPU core needs.

Ember uses **SystemVerilog**, restricted to the synthesizable subset, because every simulator, FPGA tool and ASIC tool accepts it, because what you write maps clearly onto what you get, and because it is what industry GPU teams use.

### 26.5.2 Simulation and testbenches

- **Icarus Verilog** is an open-source event-driven simulator. It is easy to install and use, supports much of Verilog and a growing part of SystemVerilog, and is fast enough for unit tests.
- **Verilator** translates synthesizable Verilog/SystemVerilog into a C++ model that is compiled and run. It is much faster than event-driven simulators, which makes it the open-source choice for running whole programs on a whole design. It treats signals as two-state (0 and 1, no X), which hides some reset bugs that a four-state simulator would show. Its `--lint-only` mode is also a good linter.
- Commercial simulators, such as Synopsys VCS, Cadence Xcelium and Siemens Questa, support the full language, including the verification features.
- **cocotb** lets you write testbenches in Python. The testbench is a set of coroutines that drive and read the design's signals through the simulator's interface; it works with Icarus, Verilator and the commercial simulators. Python makes it easy to compare against a Python reference model, which is exactly what Ember does with `ember_sim.py`.
- **UVM** (the Universal Verification Methodology, IEEE 1800.2) is the industry's SystemVerilog class library for large constrained-random testbenches.
- **Waveform viewers** such as GTKWave display the value of every signal over time from a dump file (VCD or FST). Debugging hardware is mostly reading waveforms.
- **Formal tools** prove properties for all possible inputs instead of testing some of them. SymbiYosys is the open-source front end built on Yosys; Cadence Jasper is a widely used commercial tool.

Here is a cocotb test for the counter of Section 26.3.3. Each `await` waits for simulated time to pass; the clock runs in the background.

```python
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge


@cocotb.test()
async def counter_counts_when_enabled(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())   # 100 MHz clock
    dut.rst.value = 1
    dut.en.value = 0
    await ClockCycles(dut.clk, 2)        # hold reset for two rising edges
    await FallingEdge(dut.clk)           # sample in the middle of a cycle
    assert int(dut.count.value) == 0

    dut.rst.value = 0
    dut.en.value = 1
    for expected in range(1, 6):
        await FallingEdge(dut.clk)       # exactly one more rising edge has passed
        assert int(dut.count.value) == expected
```

Sampling and driving on the falling edge, half a cycle away from the rising edge where the flip-flops update, avoids races between the testbench and the design. [Chapter 32](32-verification-and-fpga.md) builds Ember's full test environment on this pattern.

### 26.5.3 Synthesis, place and route

- **Yosys** is the open-source synthesis suite. It targets FPGAs (with `synth_xilinx`, `synth_ice40`, `synth_ecp5` and others) and ASIC standard-cell libraries. It is also the front end of most open-source flows.
- **nextpnr** is an open-source FPGA place-and-route tool. Its mature targets are Lattice iCE40 and ECP5 parts, with support for other families at various stages. Open-source flows for AMD 7-series devices exist but are less complete, so Ember uses Vivado for the Arty board.
- **Vendor FPGA tools**: AMD Vivado for AMD (formerly Xilinx) FPGAs and Quartus Prime for Intel/Altera FPGAs. Both include synthesis, place and route, timing analysis, IP generators (including DDR memory controllers) and an on-chip logic analyzer for debugging inside the running FPGA. Their entry-level editions are free for the smaller devices, including the Artix-7 on Ember's board.
- **OpenROAD** is an open-source RTL-to-layout toolchain for ASICs: floorplanning, placement, clock tree synthesis, routing and timing analysis (with the OpenSTA timing engine). **OpenLane** wraps Yosys, OpenROAD, Magic, KLayout and Netgen into a push-button flow for the open process design kits described in [Chapter 33](33-toward-silicon.md).
- **Commercial ASIC tools**: Synopsys (Design Compiler and Fusion Compiler for synthesis, IC Compiler II for place and route, PrimeTime for timing sign-off) and Cadence (Genus for synthesis, Innovus for place and route, Tempus for timing). Siemens Calibre is widely used for physical verification.

| Stage | Open source | Commercial | Ember's choice |
|---|---|---|---|
| Language | Verilog, SystemVerilog, Chisel, Amaranth | the same, plus HLS tools | SystemVerilog |
| Lint | Verilator `--lint-only`, Verible | Spyglass and others | Verilator |
| Simulation | Icarus Verilog, Verilator | VCS, Xcelium, Questa | Verilator or Icarus |
| Testbench | cocotb | UVM | cocotb + `ember_sim.py` |
| Formal | SymbiYosys | Jasper, VC Formal | optional |
| FPGA synthesis and P&R | Yosys + nextpnr | Vivado, Quartus Prime | Vivado (Arty A7-100T) |
| ASIC flow | Yosys, OpenROAD, OpenLane | Synopsys, Cadence, Siemens | OpenLane experiments (Ch. 33) |

Putting Ember's tools together:

```mermaid
flowchart LR
    SPEC["Spec (Ch. 27)"] --> RTL["SystemVerilog RTL<br/>(Ch. 28-30)"]
    SPEC --> SIM["ember_sim.py<br/>reference model"]
    ASM["ember_as.py / emberc.py"] --> PROG["kernel binaries"]
    RTL --> LINT["Verilator lint"]
    RTL --> TB["cocotb tests on<br/>Verilator or Icarus"]
    PROG --> TB
    PROG --> SIM
    SIM -->|expected results| TB
    TB -->|all pass| VIV["Vivado: synth, place,<br/>route, timing"]
    VIV --> BIT["bitstream"]
    BIT --> BOARD["Arty A7-100T"]
    RT["ember_rt.py on the host"] --> BOARD
```

*Figure 26.4: Ember's toolchain. The same kernel binaries run on the reference model, in RTL simulation and on the FPGA, and the results must match.*

## 26.6 Open-source GPUs: what each one teaches

Several open-source GPU designs are worth studying before and after building Ember. They make very different choices, and each choice teaches something. The descriptions below stay at the level of each project's published design; the projects keep evolving, so read their current documentation for details.

### Vortex

Vortex is a GPGPU from Georgia Tech built on the **RISC-V** instruction set. Instead of inventing a new ISA, it takes RISC-V and adds a small number of custom instructions for the things a SIMT machine needs that a CPU does not: spawning warps, setting the active thread mask, splitting and rejoining a warp at divergent branches, and barriers. Everything else (integer and floating-point arithmetic, loads and stores) is ordinary RISC-V, so standard RISC-V compilers do most of the work. Vortex is configurable (numbers of cores, warps and threads per warp, cache sizes), has a cache hierarchy, supports OpenCL through the POCL open-source OpenCL implementation, and runs on FPGAs. It also comes with a fast software simulator.

**What it teaches:** how far you can get by reusing an existing ISA and toolchain; what a complete software stack (compiler, runtime, driver) for a GPU looks like; how to make a design configurable at every level.

### tiny-gpu

tiny-gpu is a deliberately minimal GPU written in SystemVerilog for learning. It has a handful of modules (a dispatcher, compute cores with per-thread ALUs and load/store units, a scheduler, memory controllers), a very small custom ISA, and example kernels such as matrix addition and multiplication, with simulation through cocotb and execution traces. To stay short, it leaves out most of what makes real GPUs fast, such as caches, warp scheduling for latency hiding, and divergence handling.

**What it teaches:** the minimum skeleton of a GPU. It is short enough to read in one sitting, which makes it the best first look at how a dispatcher, cores and memory fit together. Ember can be seen as tiny-gpu's skeleton with the missing features added: SIMT divergence, scoreboarding, multithreading, caches, coalescing, shared memory, atomics and barriers.

### MIAOW

MIAOW (from the University of Wisconsin–Madison) is an open RTL implementation of a GPU compute unit that executes a large subset of AMD's **Southern Islands** ISA, the first generation of AMD's Graphics Core Next (GCN) architecture. Because it implements a real commercial ISA, it can run kernels compiled by a real compiler for that architecture. Its compute unit follows the GCN organization described in [Chapter 7](07-anatomy-of-a-compute-unit.md): a scalar unit beside vector SIMD units, with 64-thread wavefronts.

**What it teaches:** what a commercial-grade compute unit looks like inside, including the scalar/vector split that our simpler design does without. It also shows the price of compatibility: a real ISA has many instructions and corner cases, and implementing them is a large share of the work.

### Nyuzi

Nyuzi is an open-source GPGPU-style processor by Jeff Bush. It takes a different path from SIMT: its cores are multithreaded in-order processors with wide (16-lane) vector units whose instructions can take a per-lane mask, so divergence is handled explicitly by the compiler with masks rather than by a hardware reconvergence stack ([Chapter 5](05-simt-execution.md) compares the two). It has its own ISA, an LLVM-based C/C++ compiler, a cache hierarchy, and it runs on FPGAs. A notable demonstration is 3D rendering done entirely in software on the vector cores, with no fixed-function graphics hardware.

**What it teaches:** that a GPU can be built as a vector processor instead of a SIMT machine, and what that changes for the compiler; and that a software renderer is a practical first step toward graphics, which is exactly the path [Chapter 33](33-toward-silicon.md) proposes for Ember.

### Summary

| Project | ISA | Execution model | Strength to study | How Ember differs |
|---|---|---|---|---|
| Vortex | RISC-V + a few SIMT instructions | SIMT | reusing a toolchain; full OpenCL stack; configurability | own small ISA; minimal software |
| tiny-gpu | tiny custom ISA | simple lockstep threads | the minimal skeleton; readability | adds divergence, scheduling, caches |
| MIAOW | AMD Southern Islands (subset) | SIMT, 64-wide wavefronts, scalar unit | a real commercial compute unit | far smaller ISA; no scalar unit |
| Nyuzi | own vector ISA | multithreaded vector cores with masks | compiler-managed divergence; software rendering | hardware SIMT stack |

## 26.7 How the rest of Part VII is organized

Part VII follows the flow of Figure 26.1, scaled to one small GPU.

```mermaid
flowchart TD
    C26["26 Methodology"] --> C27["27 Specification:<br/>parameters, ISA, registers"]
    C27 --> C28["28 Compute core RTL"]
    C27 --> C29["29 Memory subsystem RTL"]
    C27 --> C31["31 Software: assembler, simulator,<br/>runtime, compiler"]
    C28 --> C30["30 Assembling the chip"]
    C29 --> C30
    C30 --> C32["32 Verification and FPGA"]
    C31 --> C32
    C32 --> C33["33 Toward silicon and beyond"]
```

*Figure 26.5: Dependencies between the chapters of Part VII. Everything flows from the specification in Chapter 27.*

- **[Chapter 27: Specifying Our GPU](27-specifying-our-gpu.md)** is the contract. It fixes every parameter, the pipeline, the memory system, the control registers and the complete instruction set, with the reasoning behind each choice. When any later chapter and your own design disagree, Chapter 27 wins.
- **[Chapter 28: Building the Compute Core in RTL](28-compute-core-rtl.md)** builds one core: fetch and decode, the warp scheduler and scoreboard, the SIMT stack, the replicated register file, the ALU and FPU, and the load/store unit with its coalescer.
- **[Chapter 29: Building the Memory Subsystem in RTL](29-memory-subsystem-rtl.md)** builds the memories behind the core: banked shared memory, the caches, the memory arbiter, the atomic unit and the wrapper around the FPGA's DDR3 controller.
- **[Chapter 30: Assembling the Chip](30-assembling-the-chip.md)** connects four cores, the dispatcher and the host interface into `ember_top`.
- **[Chapter 31: Software for Our GPU](31-software-for-our-gpu.md)** writes the assembler, the reference simulator, the host runtime and a tiny compiler, and runs the first kernels.
- **[Chapter 32: Verification and FPGA Prototyping](32-verification-and-fpga.md)** checks the RTL against the reference simulator and brings Ember up on the Arty A7-100T.
- **[Chapter 33: Toward Silicon and Beyond](33-toward-silicon.md)** covers the ASIC back end and the roadmap for Ember v2 and later.

If you are building along, a practical order is: read Chapter 27 closely, then write the reference simulator from Chapter 31 early. Every RTL unit test in Chapters 28 to 30 becomes "run the same program on the RTL and on the simulator, and compare", and that comparison is the single most effective bug finder you will have.

## Key Takeaways

- Hardware is built through a flow (specification, architectural model, RTL, verification, FPGA prototype, physical design, tapeout, bring-up) in which each step is checked against the one before, because bugs get dramatically more expensive at every step.
- RTL describes registers and the combinational logic between them, one clock edge at a time. A loop in RTL makes more hardware, not more time.
- Only the synthesizable subset of SystemVerilog becomes hardware; delays, printing, file I/O and most testbench features are simulation-only. Avoid inferred latches, multiple drivers and combinational loops.
- The valid/ready handshake is the standard way for modules to pass data with backpressure, and Ember uses it on most internal links.
- An FPGA implements a design with LUTs, flip-flops, carry chains, block RAM and DSP slices joined by programmable routing. It is slower and less efficient than an ASIC but can be changed in minutes, which makes it ideal for prototypes and for Ember v1.
- The open-source toolbox (Verilator, Icarus, cocotb, Yosys, nextpnr, OpenROAD, OpenLane) covers the whole flow; Ember uses SystemVerilog, cocotb with Verilator or Icarus, and Vivado for its FPGA board.
- Vortex, tiny-gpu, MIAOW and Nyuzi each make different design choices (reused ISA, minimal skeleton, commercial ISA, vector cores); studying them shows the trade-offs Ember makes.

## Check Your Understanding

1. Why do hardware teams build a software model of the chip before writing RTL, and what role does it play after the RTL exists?
   <details><summary>Answer</summary>

   Before RTL, a performance model lets architects try many design options cheaply (minutes per experiment instead of months of RTL work) and confirm that the design can meet its targets. After the RTL exists, the functional model becomes the golden reference: tests run the same program on the model and on the RTL and compare results, so any mismatch points to a bug. For Ember this is `ember_sim.py`.

   </details>

2. A designer writes `always_comb if (sel) y = a;` with no `else`. What hardware does synthesis build, and how should the code be fixed?
   <details><summary>Answer</summary>

   When `sel` is 0 the code does not assign `y`, so `y` must keep its previous value. Synthesis builds a level-sensitive latch to remember it. Latches are hard to time and almost never intended. The fix is to assign `y` on every path, for example `y = '0;` at the top of the block, or an explicit `else y = b;`.

   </details>

3. The 8-bit counter of Section 26.3.3 has both an enable and a synchronous reset. Why do these cost no lookup tables on an AMD 7-series FPGA?
   <details><summary>Answer</summary>

   The 7-series flip-flop primitive (FDRE) has a clock-enable (CE) pin and a synchronous reset (R) pin built in. Synthesis connects `en` to CE and `rst` to R, so the two multiplexers of the generic netlist disappear into the flip-flops. Only the incrementer needs LUTs and the CARRY4 carry chain.

   </details>

4. A test kernel runs for 10 million cycles. How long does it take on the FPGA at 100 MHz, and how long in an RTL simulator that runs 100,000 cycles per second (an illustrative speed)?
   <details><summary>Answer</summary>

   On the FPGA: $10^7 / 10^8 = 0.1$ s. In simulation: $10^7 / 10^5 = 100$ s, a thousand times longer. This is why long-running software tests move to the FPGA, while simulation is kept for short tests where full visibility of every signal is worth the slowdown.

   </details>

5. In a valid/ready link, why must the sender not wait for `ready` before raising `valid`?
   <details><summary>Answer</summary>

   If the sender waits for `ready` and the receiver waits for `valid` before raising `ready`, neither moves first and the link deadlocks. The rule that `valid` never depends on `ready` guarantees that a sender with data always announces it, so the transfer happens as soon as the receiver can accept it.

   </details>

6. You want to understand how a production compute unit organizes scalar and vector execution. Which open-source project should you read, and which one shows the smallest complete GPU?
   <details><summary>Answer</summary>

   MIAOW, because it implements a compute unit for AMD's Southern Islands ISA, including the scalar unit beside the vector SIMD units. tiny-gpu is the smallest complete design: a dispatcher, cores and memory controllers in a few readable modules, without caches, warp scheduling or divergence handling.

   </details>

## Further Reading

- Sarah L. Harris and David Money Harris, *Digital Design and Computer Architecture, RISC-V Edition*, Morgan Kaufmann, 2021. Digital logic, SystemVerilog and processor design from the ground up.
- Stuart Sutherland, Simon Davidmann and Peter Flake, *SystemVerilog for Design*, 2nd ed., Springer, 2006. The synthesizable side of SystemVerilog in depth.
- Jonathan Bachrach et al., "Chisel: Constructing Hardware in a Scala Embedded Language," Design Automation Conference (DAC), 2012.
- Blaise Tine et al., "Vortex: Extending the RISC-V ISA for GPGPU and 3D-Graphics," IEEE/ACM International Symposium on Microarchitecture (MICRO), 2021.
- Raghuraman Balasubramanian et al., "Enabling GPGPU Low-Level Hardware Explorations with MIAOW: An Open-Source RTL Implementation of a GPGPU," ACM Transactions on Architecture and Code Optimization (TACO), 2015.

---

[← Previous: Performance Analysis](25-performance-analysis.md) · [Index](README.md) · [Next: Specifying Our GPU →](27-specifying-our-gpu.md)
