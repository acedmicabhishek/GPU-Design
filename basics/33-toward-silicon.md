# Chapter 33: Toward Silicon and Beyond

> **Part VII: Designing Our Own GPU** · [← Previous: Verification and FPGA Prototyping](32-verification-and-fpga.md) · [Index](README.md) · [Next: Appendix A: Glossary and Vendor Terminology Map →](appendix-a-glossary.md)

At the end of [Chapter 32](32-verification-and-fpga.md), Ember runs kernels on an FPGA board. From here there are two directions. One leads down, toward a real chip: the FPGA borrowed its logic, memories and wires from a chip someone else designed, and an ASIC has to create all of them. The other leads outward, toward the features Ember v1 left out on purpose: an L2 cache, faster memory handling, special functions, virtual memory, matrix units and graphics. This chapter covers both. The first half walks through the ASIC back end, the steps that turn RTL into a layout a foundry can manufacture, and what changes when Ember makes that move. The second half is a roadmap for Ember v2 and beyond, with what each extension needs and which earlier chapter explains it.

**What you'll learn**
- The ASIC back-end flow: synthesis to standard cells, floorplanning, placement, clock tree synthesis, routing, timing closure, physical verification and sign-off
- How static timing analysis checks setup and hold across process, voltage and temperature corners, and how violations get fixed
- What open process design kits (SKY130, GF180MCU, IHP SG13G2) and shuttle programs such as Tiny Tapeout offer
- What changes when Ember moves from an FPGA to an ASIC: SRAM macros, multi-port register files, clocking, reset, memory interfaces, test
- A roadmap of Ember extensions, from performance counters to graphics, with the hardware and software each one needs

---

## 33.1 From bitstream to chip

On an FPGA, every lookup table, flip-flop, block RAM and wire already exists; the tools only choose which ones to use and how to configure them ([Chapter 26](26-hardware-design-methodology.md)). An ASIC starts from nothing. The tools must choose every gate, decide where it sits on the die, draw every wire on the metal layers, and prove that the result is both manufacturable and fast enough.

![Figure 33.1: The ASIC back-end flow from RTL to a manufactured chip](images/ch33-asic-flow.svg)

*Figure 33.1: The ASIC back end. Each step refines the previous one; timing is checked throughout and fixed by going back a step or two. The tool names are the open-source ones used by the OpenLane flow.*

The input to the back end is three things:

1. **The RTL**, the same SystemVerilog that ran on the FPGA, after removing FPGA-specific parts (vendor IP, clock primitives).
2. **Constraints**, usually in SDC (Synopsys Design Constraints, a Tcl-based format every tool reads): the clock period, the timing of inputs and outputs, and exceptions.
3. **A process design kit (PDK)** from the foundry. It contains the rules of the manufacturing process (minimum widths and spacings for every layer), the layer stack (how many metal layers, how thick), transistor models for circuit simulation, and, most important for digital design, one or more **standard-cell libraries** and I/O cell libraries.

The output is a layout file (GDSII or OASIS) that describes every shape on every mask layer.

## 33.2 Synthesis to a standard-cell library

A **standard cell** is a small, pre-designed and pre-characterized circuit: an inverter, a 2-input NAND, an AND-OR-invert gate, a multiplexer, a full adder, a D flip-flop, a clock-gating cell, a buffer. All cells in a library have the same height, so they can be lined up in rows like books on a shelf, sharing power and ground rails along the top and bottom. Each function usually comes in several **drive strengths**: a ×1 inverter is small and slow to charge a long wire; a ×8 inverter is larger and drives heavy loads quickly.

The library ships with:

- **Timing and power models** (Liberty `.lib` files): for each cell, the delay and output transition time as a function of input transition time and output load, at several operating conditions.
- **Abstract layouts** (LEF): the cell's size and where its pins are, which is all placement and routing need.
- **Full layouts** (GDS) and **netlists** for the final checks.

Synthesis then works in stages. It reads and elaborates the RTL into generic logic, optimizes it (constant propagation, removing unused logic, sharing common subexpressions), maps it onto the library's cells (**technology mapping**), and sizes cells to meet the clock period. The result is a **gate-level netlist**: a Verilog file that instantiates thousands to millions of cells and the nets between them. Area is often quoted in "NAND2 equivalents", the design's area divided by the area of a 2-input NAND.

The clock constraint drives everything. A minimal SDC file for an ASIC build of Ember might start like this (illustrative numbers):

```tcl
# ember.sdc
create_clock -name clk -period 4.0 [get_ports clk]   ;# 250 MHz target
set_clock_uncertainty 0.2 [get_clocks clk]          ;# margin for jitter and skew
# ... plus set_input_delay / set_output_delay for every I/O port
```

Large memories are **not** synthesized. A 16 KiB shared memory built from flip-flops would be enormous; instead it is a **hard macro** produced by a **memory compiler**, a tool that generates an SRAM block of the requested size, width and port configuration, with its own layout and timing model. Synthesis treats each macro as a black box with known pins and timing. Small arrays (cache tags, the scoreboard, SIMT stacks) are usually fine as flip-flops or latch arrays.

## 33.3 Floorplan, placement, clock tree and routing

![Figure 33.2: An illustrative floorplan for an ASIC version of Ember](images/ch33-floorplan.svg)

*Figure 33.2: A possible floorplan for Ember as an ASIC (not to scale). SRAM macros line the edges of each core, standard-cell logic fills the middle, shared blocks sit in a central band, and the DRAM interface and pads line the die edge.*

1. **Floorplanning** decides the die size and shape, where the I/O pads go, where each SRAM macro sits, and how power is delivered. Macros are usually placed at the edges of their block, with a keep-out margin (a *halo*) so that wires can reach their pins. The **power grid** is planned here too: rings around the core, wide straps on the upper metal layers, and thin rails along every standard-cell row. Designers leave the placement area well below full, because buffers will be added later and routing needs room. For Ember, a sensible floorplan keeps each core's register-file and shared-memory macros next to the lanes that use them, and puts the arbiter and atomic unit in the middle, close to all four cores, as in Figure 33.2.

2. **Placement** puts every standard cell into a legal spot in a row. A global placer spreads cells to minimize total wire length while avoiding crowded areas; legalization snaps them into rows without overlaps; detailed placement swaps neighbors to improve timing. Modern placers are timing-driven: cells on critical paths are pulled closer together.

3. **Clock tree synthesis (CTS)** builds the network that delivers the clock to every flip-flop. A single clock net driving tens of thousands of flip-flops would be hopelessly slow, so CTS builds a tree of buffers, balancing it so that the clock arrives at all flip-flops at nearly the same time. The difference in arrival times is **skew**, and it appears directly in the timing equations below. The clock tree toggles every cycle, so it is a large part of dynamic power ([Chapter 24](24-power-clocks-thermals.md)); clock-gating cells inserted here turn off the clock to idle blocks, such as an Ember core with no workgroup.

4. **Routing** draws the actual wires. Global routing assigns each net to coarse regions; detailed routing chooses exact tracks on each metal layer and the vias between layers, obeying every spacing rule. Lower metal layers are thin and dense, good for short local wires; upper layers are thick, good for long wires, clocks and power.

5. **Parasitic extraction** computes the resistance and capacitance of every routed wire, so that timing analysis can use real wire delays instead of estimates.

## 33.4 Timing closure

### Setup and hold

**Static timing analysis** (STA) checks timing without simulating any input values. It considers every path from a flip-flop's clock pin, through combinational logic, to another flip-flop's data pin, and computes the earliest and latest time the data can arrive. Two checks apply to every such path.

![Figure 33.3: Setup and hold checks on a flip-flop-to-flip-flop path](images/ch33-setup-hold.svg)

*Figure 33.3: Data launched by FF1 on one clock edge must arrive at FF2 before FF2's setup window on the next edge (setup check), and the data launched on that next edge must not arrive before FF2's hold window has passed (hold check).*

- **Setup:** the data launched at one clock edge must arrive at the capturing flip-flop at least $t_{setup}$ before the next edge:

$$t_{clk \to q} + t_{logic,max} + t_{setup} \le T + t_{skew}$$

- **Hold:** the new data launched at an edge must not reach the capturing flip-flop until $t_{hold}$ after that same edge, so the flip-flop does not capture it one cycle early:

$$t_{clk \to q} + t_{logic,min} \ge t_{hold} + t_{skew}$$

Here $T$ is the clock period and $t_{skew}$ is how much later the clock reaches the capturing flip-flop than the launching one. The margin on each side is the **slack**; negative slack is a violation. Tools report the **worst negative slack** (WNS, the single worst path) and **total negative slack** (TNS, the sum over all failing endpoints).

A worked example with illustrative numbers. Suppose an ASIC version of Ember targets 250 MHz, so $T$ = 4.0 ns, with $t_{clk \to q}$ = 0.15 ns, $t_{setup}$ = 0.10 ns and 0.2 ns of clock uncertainty. The logic between two pipeline registers then has 4.0 − 0.15 − 0.10 − 0.2 = 3.55 ns. If the FP adder's alignment, addition and normalization take 4.6 ns in one stage, that stage misses by 1.05 ns. The fix is to split it with another pipeline register, making the FPU 5 stages instead of 4. The ISA does not change, because a unit's latency is a property of the microarchitecture, not of the instruction set; only the issue stage's writeback reservation and the scoreboard timing in [Chapter 28](28-compute-core-rtl.md) see the difference, and the extra warp-level parallelism Ember already has hides the extra cycle.

Hold violations are a different kind of problem. Look at the hold equation: $T$ does not appear. A path that violates hold fails at **every** clock frequency, so you cannot fix it by slowing the clock. Hold problems appear on very short paths, such as a flip-flop feeding another flip-flop directly, when clock skew is large. Example: $t_{clk \to q}$ = 0.15 ns, $t_{logic,min}$ = 0.02 ns, $t_{hold}$ = 0.05 ns and 0.2 ns of skew gives 0.17 < 0.25, a 0.08 ns violation. The tools fix it by inserting delay buffers on the short path, which is safe as long as the same path still meets setup.

### Corners

Transistor speed varies with **process** (each wafer comes out a little faster or slower), **voltage** (the supply droops under load) and **temperature**. A design must work across all combinations the product will see, so STA runs at several **PVT corners**. Setup is hardest at the slow corner (slow transistors, low voltage, and the temperature at which this process is slowest), hold at the fast corner. Tools also apply on-chip variation margins, because two cells on the same die are not identical either. A modern sign-off may check dozens of corner and mode combinations at once.

### Fixing setup violations

In rough order of preference:

1. Let the tools work harder: upsize cells on the critical path, buffer long wires, restructure logic, move cells closer together.
2. Use faster cells (for example low-threshold-voltage variants) on the critical path, at the cost of leakage power.
3. **Retiming**: let the tool move registers across logic to balance stages.
4. Change the RTL: add a pipeline stage, precompute a value a cycle earlier, or simplify the logic.
5. Lower the clock target.

Steps 4 and 5 send you back through the flow of [Chapter 26](26-hardware-design-methodology.md), which is why architects try to leave timing margin in the microarchitecture from the start.

One kind of path STA cannot check is a signal crossing between **clock domains** that have no fixed relationship, such as Ember's core clock and a DRAM interface clock. Such crossings need synchronizer flip-flops or asynchronous FIFOs, and dedicated clock-domain-crossing (CDC) checks.

## 33.5 Physical verification and sign-off

Before a layout goes to the foundry it must pass a set of checks, collectively called **sign-off**:

- **Design rule checking (DRC)**: every shape obeys the process rules (minimum width, spacing, enclosure, metal density).
- **Layout versus schematic (LVS)**: the circuit extracted from the drawn layout is exactly the netlist that was intended, with no missing or extra connections.
- **Antenna checks**: long wires connected to transistor gates can collect charge during manufacturing and damage the gates; the tools add protection diodes or reroute.
- **Sign-off timing**: STA with extracted parasitics at every corner.
- **Power integrity**: **IR drop** (the supply voltage sags across the power grid when many cells switch at once, slowing them down) and **electromigration** (wires carrying too much current for too long wear out).
- **Logical equivalence checking (LEC)**: a formal proof that the final netlist, after all optimizations and buffer insertions, computes the same function as the RTL.

A chip also needs **design for test (DFT)**, added before or during synthesis. Every manufactured die must be tested, and the tester cannot run kernels on millions of dies. So the flip-flops are stitched into **scan chains** that let a tester shift patterns in and results out, memories get **built-in self-test** (BIST) engines, and a JTAG port provides access. On an FPGA none of this is needed, because the silicon was already tested by its vendor.

When everything passes, the layout is streamed out as GDSII and sent to the foundry: this is **tapeout**. Masks are made, wafers are processed over weeks to months, dies are cut, packaged and tested, and the first parts arrive for **bring-up** in the lab.

## 33.6 Open PDKs and shuttle programs

For most of the history of chip design, PDKs were confidential, available only under non-disclosure agreements to companies that paid for wafers. That changed when foundries began publishing open-source PDKs:

| PDK | Foundry | Process | Notes |
|---|---|---|---|
| SKY130 | SkyWater Technology | 130 nm CMOS | the first widely used open PDK, released in 2020 in a collaboration with Google; the most mature open flow support |
| GF180MCU | GlobalFoundries | 180 nm CMOS | aimed at microcontroller-class designs; also released with Google's support |
| IHP SG13G2 | IHP (Germany) | 130 nm SiGe BiCMOS | includes high-speed bipolar transistors for RF and analog work alongside CMOS logic |

Each provides standard-cell libraries, I/O cells and the rule decks needed by the open tools. Open flows such as **OpenLane** and the OpenROAD flow scripts take RTL to GDSII for these processes with no commercial license. SRAM is the weak spot: macros generated with the open-source **OpenRAM** memory compiler exist for some of these processes, but the choice of sizes and port configurations is far narrower than a commercial memory compiler offers.

A full mask set is expensive even at 130 nm, so small projects share one. On a **multi-project wafer (MPW) shuttle**, many designs are placed side by side on the same reticle, the mask and wafer costs are split, and each project receives a handful of packaged dies. Over the years there have been sponsored free shuttles for open-source designs and paid shuttles run by foundries and research organizations.

**Tiny Tapeout** is an educational program that takes this idea further: many small designs share a single chip, each in a small tile with a few inputs and outputs, selected at runtime through on-chip multiplexers. Participants write Verilog (or use other front ends), and an automated flow hardens it into a tile. It is the cheapest and simplest way to see your own logic come back as silicon.

Program availability, schedules, prices and supported processes change from year to year, and some past programs have ended. Check the current status of any program before planning a tapeout around it.

What is realistic for Ember? The whole of Ember v1 does not fit into an educational tile, or even comfortably into a typical shuttle slot. Its roughly 128 KiB of on-chip memory (4 × (8 KiB of registers + 16 KiB of shared memory + 8 KiB of caches), before any replication) and 32 FP32 units would make it a chip of at least several square millimetres at 130 nm (an illustrative estimate; real numbers depend on the SRAM macros available). Sensible first silicon steps are smaller:

1. One piece of Ember in a Tiny Tapeout tile: for example a single lane's integer ALU, or a warp's SIMT stack controller with its branch logic, driven from the tile's pins.
2. A single Ember core with reduced parameters (fewer warps, smaller register file and caches) on a larger shuttle slot, connected to an external memory through a simple interface.
3. The full chip, once the reduced core has worked in silicon.

## 33.7 What changes when Ember moves from FPGA to ASIC

The RTL of Chapters 28 to 30 is mostly portable, which is the point of writing RTL rather than drawing FPGA primitives. The parts that change are the ones that leaned on what the FPGA provided for free.

| Area | FPGA (Ember v1) | ASIC |
|---|---|---|
| Memories | block RAMs, 2 ports each, preloaded by the bitstream | SRAM macros from a memory compiler (1RW, 1R1W or 2RW ports), with their own timing and placement; small arrays in flip-flops |
| Register file | 3 replicated copies of each lane slice for 3 read ports | a true multi-port register file, or banking with an operand collector |
| Multipliers | DSP48E1 slices | synthesized multipliers (Booth encoding, adder trees), deeper FPU pipelines if the clock is faster |
| Clock | board oscillator and an MMCM/PLL primitive | an on-chip PLL (analog IP, not always available in open PDKs; an external clock pin is the fallback), clock tree synthesis, clock gating |
| Reset and power-up | flip-flops and BRAMs start at known values from the bitstream | flip-flops power up random: every control state must be reset, and cache valid bits cleared by a reset sequence |
| DRAM | vendor DDR3 controller and PHY using FPGA I/O | a DDR PHY is mixed-signal hard IP, usually licensed; an educational chip would use a much simpler, slower external memory interface |
| Host link | UART-to-AXI bridge | UART still works (it is tiny); a product would use PCIe hard IP ([Chapter 22](22-host-interface-and-software-stack.md)) |
| I/O | FPGA pins | pad cells with ESD protection; pin count limited by the package |
| Test and debug | reprogram, probe internal signals with an on-chip logic analyzer | scan chains, memory BIST and JTAG for manufacturing test; debug registers and performance counters must be designed in before tapeout |
| Verification bar | fix and rebuild in hours | gate-level simulation, equivalence checking and far more coverage, because there is no second chance |
| Clock speed | 100 MHz | depends on the process: an older open 130 nm or 180 nm process may not beat a modern FPGA, while a modern commercial node could run several times faster |

Three of these deserve a closer look.

**The register file.** Ember v1 stores each register-file slice three times because block RAMs have only two ports. On an ASIC that would triple the area of one of the largest structures for no benefit. There are three better options ([Chapter 10](10-register-file-design.md)):

- A true **3-read, 1-write register file** built from flip-flops, latches or a custom multi-port SRAM cell. Each extra port adds wires to every bit cell, so area grows quickly with port count, but for a 1 KiB slice this can be acceptable.
- **Banking with an operand collector**, which is what large GPUs do: split each slice into banks of single-ported or 2-ported SRAM, let the operands of an instruction come from different banks over one or more cycles, and add a small buffer that collects operands before dispatch. Bank conflicts cost an occasional cycle, which other warps hide.
- **Read the third operand a cycle later.** Only `FFMA` and `MAD` use rs3. With 2-port macros, those two instructions could spend an extra cycle in R, a simple change in the issue logic.

**Reset and initialization.** The FPGA hides an assumption: when the bitstream loads, every flip-flop and block RAM holds a known value. On an ASIC, nothing does. Every warp-valid bit, scoreboard bit, SIMT-stack pointer, state machine and cache valid bit must be explicitly reset. Cache tags are usually invalidated by a short state machine that walks through all 64 lines after reset, which is exactly the invalidation Ember already performs at each kernel launch.

**The memory interface.** On the FPGA, the DDR3 controller and its physical layer (PHY) come as vendor IP that uses the FPGA's special I/O circuits. A DDR PHY is delicate mixed-signal design, normally licensed. For an educational ASIC, Ember's `ember_mem_ctrl_wrapper` would instead talk to a simple external memory over a narrow interface; bandwidth would drop, but the roofline analysis of [Chapter 27](27-specifying-our-gpu.md) already tells us which kernels will suffer.

## 33.8 The roadmap: Ember v2 and beyond

Ember v1 left out a list of features on purpose ([Chapter 27](27-specifying-our-gpu.md)). Each is a well-defined project that builds on what exists, and each is explained by an earlier chapter. The roadmap below groups them into steps. The order is a suggestion, not part of the specification.

![Figure 33.4: A suggested roadmap for Ember after v1](images/ch33-roadmap.svg)

*Figure 33.4: Where Ember can go after v1. Step 1 makes the existing design measurable and keeps its cores fed; Step 2 makes it easier to program; Step 3 adds new kinds of work; Step 4 scales it up. Arrows inside a column mark dependencies.*

Two rules apply to every extension. First, new instructions take opcodes from the 16 reserved in v1 (0x19–0x1F, 0x2A–0x2F, 0x35–0x37), and the CONFIG register's version field is raised so that software can tell which features exist. Second, every extension is added to the reference simulator first and to the RTL second, and the two are compared exactly as in [Chapter 32](32-verification-and-fpga.md).

### Step 1: measure, then feed the cores

**Performance counters** come first because every later change needs measurement ([Chapter 25](25-performance-analysis.md)). A few dozen 32-bit counters per core are enough: cycles busy, warp-instructions issued, cycles in which no warp could issue (split by reason: scoreboard, unit busy, barrier, empty instruction buffer), instruction- and data-cache hits and misses, coalesced requests per memory instruction, shared-memory bank-conflict passes, DRAM bytes and atomics. The host reads them through new control registers after a kernel; kernels could read some through new special-register numbers for `S2R`. The hardware cost is small: counters and a read multiplexer.

**A non-blocking L1 with MSHRs** removes v1's biggest bottleneck: one miss outstanding per core ([Chapter 13](13-load-store-path.md)). Miss-status holding registers record each outstanding line and which warp, registers and lanes are waiting for it; further misses to other lines proceed; when a line returns, the waiting loads complete and their scoreboard bits clear. The arbiter and memory controller must then handle several outstanding requests and match responses to requests (AXI provides transaction IDs for this). The payoff is memory-level parallelism: more bytes in flight, closer to the 1.3 GB/s roof.

**An L2 cache** between the arbiter and the DRAM controller cuts DRAM traffic when cores share data ([Chapter 11](11-memory-hierarchy-overview.md), [Chapter 12](12-shared-memory-and-caches.md), [Chapter 21](21-chip-level-organization.md)). It is banked by address so several requests can proceed at once, and the atomic unit naturally moves into the L2 banks, where the data lives ([Chapter 16](16-synchronization-and-consistency.md)). Because the L1s remain write-through, the L2 is the single point of coherence and Ember's software rules do not change. It needs block RAM that the replicated register files currently use, so on the Arty board it pairs well with a banked register file, or with a larger FPGA. A non-blocking L1 should come first: a blocking L1 cannot send the L2 enough requests to benefit.

**Multiple workgroups per core** raise occupancy when workgroups are small ([Chapter 6](06-latency-hiding-and-scheduling.md), [Chapter 21](21-chip-level-organization.md)). Each warp needs its workgroup's ID and thread offset; shared memory is partitioned with a base and size per workgroup (added to every `LDS`/`STS` address and checked); each workgroup gets its own barrier counter; and the dispatcher tracks free warp slots and free shared memory, which means the launch must say how much shared memory a workgroup needs (a new control register).

### Step 2: easier to program

**Byte and halfword loads and stores** ([Chapter 8](08-instruction-set-architecture.md), [Chapter 13](13-load-store-path.md)) are needed for images, text and compact data. They need new opcodes (signed and unsigned loads of 8 and 16 bits, and the matching stores), extraction and sign- or zero-extension in the LSU, alignment rules (halfwords on even addresses), and **byte enables** carried through the caches, the arbiter and the DRAM controller so that a store changes only its bytes.

**Integer divide** ([Chapter 9](09-execution-units-and-number-formats.md)) can be a shared iterative divider that produces one quotient bit per cycle, so about 32 cycles per lane, a variable-latency unit like the LSU; or it can be done in software with a reciprocal estimate from the special function unit plus a correction step. Many GPUs take the software route for 32-bit integer division.

**A special function unit** ([Chapter 9](09-execution-units-and-number-formats.md)) adds approximate transcendental operations: reciprocal (RCP), reciprocal square root (RSQRT), sine (SIN) and exponential (EXP), typically with matching cosine and logarithm. The usual design is a table lookup followed by a short polynomial, shared by the lanes (for example 2 SFU lanes per core, so a warp takes 4 cycles), with accuracy specified in units in the last place. Sine needs argument range reduction. With RCP, floating-point division becomes a reciprocal, a multiply and an optional Newton-Raphson refinement.

**Function calls** ([Chapter 8](08-instruction-set-architecture.md)) need a call instruction that saves a return address and a jump-to-register instruction to return; a calling convention that says which registers carry arguments and which a callee must preserve; and a per-thread stack in memory for spills, which is the "local memory" of CUDA's terminology. An indirect jump can send different lanes to different targets, so the SIMT stack rules must be extended to handle divergent returns. Until then, the compiler of [Chapter 31](31-software-for-our-gpu.md) can keep inlining every function.

**Virtual memory** ([Chapter 15](15-virtual-memory.md)) adds a TLB to each core's memory path, a shared page-table walker, a page-table format, and a fault path: at first a fault can simply stop the kernel with a new error code; later, faulting warps could wait while the host fixes the page table. The host driver builds the page tables. The reward is protection between programs and the ability to share pointers between host and GPU.

### Step 3: new workloads

**A matrix (tensor) unit** ([Chapter 9](09-execution-units-and-number-formats.md)) performs a small matrix multiply-accumulate across the whole warp in one instruction, typically with low-precision inputs (FP16 or BF16) and FP32 accumulation. It needs new data types and conversion instructions, a new instruction that reads tiles spread across the lanes' registers, and much more register-file bandwidth per instruction than the scalar FPU, which makes the register-file organization (Section 33.7) the main design problem. DSP slices are the main FPGA cost.

**Graphics**, in four stages ([Chapter 17](17-graphics-pipeline.md), [Chapter 18](18-fixed-function-graphics-hardware.md), [Chapter 19](19-rendering-architectures.md)):

1. **A software rasterizer** first, written entirely as Ember kernels: transform vertices, set up and bin triangles into screen tiles, rasterize each tile in shared memory with edge functions, test depth, shade, and write the framebuffer to DRAM for the host to display. This is the path Nyuzi demonstrated ([Chapter 26](26-hardware-design-methodology.md)). It needs no new hardware, although byte stores and an RCP instruction (for perspective division) help a lot, and the performance counters show exactly which stage deserves hardware first.
2. **A texture unit**: address calculation with wrapping and clamping, bilinear filtering, mipmap selection and a small texture cache, next to the LSU, with a new texture-sample instruction.
3. **A hardware rasterizer**: triangle setup and edge-function evaluation that produces covered pixels in 2×2 quads and launches fragment warps, replacing the rasterization kernel.
4. **A render output unit (ROP)**: depth and stencil testing and blending at the memory side, so that fragment shaders no longer need atomics to update the framebuffer.

### Step 4: scale up and out

**More cores and a network-on-chip** ([Chapter 21](21-chip-level-organization.md), [Chapter 23](23-scaling-out.md)). `NUM_CORES` is already a parameter, but a single round-robin arbiter into one DRAM channel stops scaling after a few cores. A larger Ember replaces the arbiter with a crossbar or a mesh network-on-chip connecting cores to L2 banks and to several memory channels, needs a dispatcher that can feed many cores quickly, and needs a larger FPGA, several FPGAs, or silicon.

### Summary table

| Extension | What it adds | What it needs | Read first |
|---|---|---|---|
| Performance counters | visibility into stalls, misses, traffic | counters per core, control registers to read them | Ch. 25 |
| Non-blocking L1 with MSHRs | several outstanding misses per core | MSHR table, out-of-order fills, request IDs in the memory path | Ch. 13 |
| L2 cache | less DRAM traffic, a home for atomics | banked SRAM, atomic unit moved into L2 banks, block RAM budget | Ch. 11, 12, 21 |
| Multiple workgroups per core | higher occupancy with small workgroups | per-warp workgroup state, shared-memory partitioning, per-workgroup barriers, smarter dispatcher | Ch. 6, 21 |
| Byte/halfword loads and stores | 8- and 16-bit data | new opcodes, sign/zero extension, byte enables to DRAM | Ch. 8, 13 |
| Integer divide | `/` and `%` on integers | iterative divider or SFU-based software sequence | Ch. 9 |
| Special function unit | RCP, RSQRT, SIN, EXP | table + polynomial unit shared by lanes, new opcodes, accuracy spec | Ch. 9 |
| Function calls | real subroutines, recursion | call/return instructions, calling convention, per-thread stack, divergent-return handling | Ch. 8 |
| Virtual memory (MMU) | protection, shared pointers with the host | TLBs, page-table walker, fault handling, driver support | Ch. 15 |
| Matrix (tensor) unit | dense matrix math at high throughput | MMA instruction, FP16/BF16 types, register-file bandwidth, DSP slices | Ch. 9, 10 |
| Graphics: software rasterizer | rendering with no new hardware | kernels; helped by byte stores and RCP | Ch. 17, 19 |
| Graphics: texture unit | filtered texture sampling | addressing, filtering, texture cache, sample instruction | Ch. 18 |
| Graphics: rasterizer and ROP | hardware triangle coverage, depth and blending | setup and edge-function hardware, fragment warp launch, ROP at memory | Ch. 18, 19 |
| More cores and a NoC | more throughput | crossbar or mesh, more memory channels, faster dispatcher, bigger device | Ch. 21, 23 |

## 33.9 Where to go from here

You now have the whole path: what GPUs are for, how they execute SIMT code and hide latency, how their cores, register files and memory systems are built, how graphics and the whole chip fit together, and how to specify, build, verify and extend one. The best next step is to build something and measure it. Take Ember, add performance counters, run a tiled matrix multiply, and compare what the counters say with what the roofline predicts. Then pick the extension that the measurements point to. That loop, measure, understand, change, measure again, is how every real GPU generation is designed.

## Key Takeaways

- The ASIC back end turns RTL into a layout: synthesis to standard cells, floorplanning, placement, clock tree synthesis, routing and extraction, followed by timing closure, physical verification and sign-off before tapeout.
- Static timing analysis checks setup ($t_{clk \to q} + t_{logic,max} + t_{setup} \le T + t_{skew}$) and hold ($t_{clk \to q} + t_{logic,min} \ge t_{hold} + t_{skew}$) on every path at every PVT corner. Setup violations can be fixed by slowing the clock or re-pipelining; hold violations cannot, and are fixed with delay buffers.
- Sign-off adds DRC, LVS, antenna, IR-drop, electromigration and equivalence checks, and a manufacturable chip also needs design-for-test logic.
- Open PDKs (SKY130, GF180MCU, IHP SG13G2) and open flows (OpenLane, OpenROAD) make real tapeouts possible without commercial tools; shuttles and programs such as Tiny Tapeout share mask costs, but their availability changes over time.
- Moving Ember to an ASIC changes the parts that leaned on the FPGA: block RAMs become SRAM macros, the replicated register file becomes a multi-port or banked one, DSPs become synthesized multipliers, and clocking, reset, the DRAM interface and test must be designed explicitly.
- Ember's roadmap starts with performance counters and memory-system upgrades (MSHRs, L2, multiple workgroups per core), adds programmability (byte loads, divide, SFU, calls, virtual memory), then new workloads (matrix unit, graphics from a software rasterizer up to a ROP), then scale (more cores, a NoC).

## Check Your Understanding

1. Why can a hold violation not be fixed by lowering the clock frequency, while a setup violation can?
   <details><summary>Answer</summary>

   The setup inequality contains the clock period $T$ on the right-hand side: a longer period gives slow data more time, so lowering the frequency eventually fixes any setup violation. The hold inequality compares the earliest arrival of new data with the hold requirement at the same clock edge, and $T$ does not appear in it at all. The chip would fail at any frequency; the fix is to add delay to the short path.

   </details>

2. A path has $t_{clk \to q}$ = 0.12 ns, $t_{setup}$ = 0.08 ns, zero skew, and a longest logic delay of 2.9 ns. What is the highest clock frequency it supports? If the target is 400 MHz, what is the slack?
   <details><summary>Answer</summary>

   The minimum period is 0.12 + 2.9 + 0.08 = 3.1 ns, so the maximum frequency is 1 / 3.1 ns ≈ 323 MHz. At 400 MHz, $T$ = 2.5 ns, and the slack is 2.5 − 3.1 = −0.6 ns: a violation that needs about 0.6 ns of logic removed, for example by splitting the path across two pipeline stages.

   </details>

3. Ember v1 keeps three copies of every register-file slice. Why is that a reasonable choice on the FPGA but a poor one on an ASIC, and what would you do instead?
   <details><summary>Answer</summary>

   On the FPGA, block RAMs have only two ports, so three copies are the simplest way to get three read ports, and the block RAMs are already on the chip whether or not they are used. On an ASIC every bit of SRAM costs area and power, so tripling the register file wastes silicon. Better options are a true 3-read, 1-write register file, a banked register file with an operand collector (as large GPUs use), or reading rs3 in an extra cycle for the rare `FFMA` and `MAD` instructions.

   </details>

4. What does LVS check that DRC does not?
   <details><summary>Answer</summary>

   DRC checks geometry against the process rules: widths, spacings, enclosures, densities. A layout can be perfectly manufacturable and still wrong. LVS extracts the circuit that the layout actually forms (transistors and connections) and compares it with the intended netlist, catching missing connections, shorts between nets and wrong devices.

   </details>

5. Why does the roadmap put performance counters before the L2 cache, and the non-blocking L1 before the L2?
   <details><summary>Answer</summary>

   Performance counters cost little and make every later change measurable: without them you cannot tell whether an L2 helps or which stall dominates. A blocking L1 allows only one miss per core in flight, so an L2 would see at most four requests at a time and could not deliver much benefit; MSHRs first raise the number of outstanding requests, which is what lets an L2 (and DRAM) be used well.

   </details>

6. Ember's software rasterizer kernel writes pixels as 32-bit words. Which two roadmap extensions would help it most before any graphics hardware is added, and why?
   <details><summary>Answer</summary>

   Byte and halfword stores, because framebuffers and depth buffers often use 8- and 16-bit components, and writing them as whole words wastes bandwidth or requires read-modify-write sequences. And the special function unit's RCP, because perspective-correct rasterization divides by w for every vertex and interpolates 1/w per pixel, which is slow without a reciprocal instruction. (Performance counters are a good answer too, because they show which stage of the rasterizer to accelerate first.)

   </details>

## Further Reading

- Neil H. E. Weste and David Money Harris, *CMOS VLSI Design: A Circuits and Systems Perspective*, 4th ed., Addison-Wesley, 2010. Standard cells, timing, power and the physical design of digital chips.
- Andrew B. Kahng, Jens Lienig, Igor L. Markov and Jin Hu, *VLSI Physical Design: From Graph Partitioning to Timing Closure*, Springer, 2011. The algorithms inside floorplanning, placement, clock tree synthesis, routing and timing closure.
- Jan M. Rabaey, Anantha Chandrakasan and Borivoje Nikolić, *Digital Integrated Circuits: A Design Perspective*, 2nd ed., Prentice Hall, 2003. Circuit-level background for timing, interconnect and memories.
- Tutu Ajayi et al., "Toward an Open-Source Digital Flow: First Learnings from the OpenROAD Project," Design Automation Conference (DAC), 2019.
- Matthew R. Guthaus et al., "OpenRAM: An Open-Source Memory Compiler," International Conference on Computer-Aided Design (ICCAD), 2016.

---

[← Previous: Verification and FPGA Prototyping](32-verification-and-fpga.md) · [Index](README.md) · [Next: Appendix A: Glossary and Vendor Terminology Map →](appendix-a-glossary.md)
