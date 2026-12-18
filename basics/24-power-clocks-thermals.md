# Chapter 24: Power, Clocks and Thermals

> **Part VI: The Whole Chip and System** · [← Previous: Scaling Out](23-scaling-out.md) · [Index](README.md) · [Next: Performance Analysis →](25-performance-analysis.md)

Every modern GPU is limited by power before it is limited by transistors. A phone GPU has a few watts to spend and a data-center board several hundred, and in both cases the chip could switch far more transistors than its power supply and cooling can handle. So the question a designer asks is not "how fast can this go?" but "how much work can this do per joule, and how do we spend the watts we have?" This chapter explains where the power goes, why voltage is the strongest lever, how chips turn parts of themselves off, how clocks are raised and lowered at run time, and how heat leaves the die. These ideas decide how wide a GPU is, how fast it is clocked and how its memory system is built.

**What you'll learn**
- The two kinds of power, dynamic ($\alpha C V^2 f$) and static (leakage), and how to estimate each with real numbers
- Why voltage matters more than anything else, and why GPUs choose many slow lanes over a few fast ones
- How clock gating and power gating work and what each one costs
- How DVFS, boost clocks and power, current and thermal limits interact at run time
- Why moving data costs far more energy than computing on it, and what "dark silicon" means
- Why performance per watt is the real design target, and how this applies to Ember on an FPGA

---

## 24.1 Power is the budget

A chip turns electrical energy into heat. Every joule that goes in must come out through the package, the heatsink and the air. Two numbers bound what a GPU can do:

- **The power budget.** How many watts the board, the battery or the power supply can deliver. Examples: a few watts for a phone GPU, tens of watts for a laptop GPU, several hundred watts for a desktop or data-center card (for example, NVIDIA lists up to 700 W for the H100 in its SXM form factor).
- **The cooling budget.** How many watts the cooler can remove while keeping the silicon below its maximum temperature.

Within those limits, performance is simply:

$$\text{performance (ops/s)} = \underbrace{\text{efficiency (ops/J)}}_{\text{design}} \times \underbrace{\text{power (J/s)}}_{\text{budget}}$$

The power side is fixed by the product (you cannot put a 300 W GPU in a phone). The only free variable is efficiency. That is why the rest of this chapter, and many choices elsewhere in the book, are about operations per joule.

## 24.2 Dynamic power: the cost of switching

A digital circuit stores 0s and 1s as voltages on tiny capacitors: the gates of transistors and the wires between them. Changing a node from 0 to 1 means charging its capacitance $C$ from 0 V to the supply voltage $V$, which draws energy $CV^2$ from the supply. Half of that is stored on the capacitor and half is lost as heat in the transistor that did the charging. When the node goes back to 0, the stored half is dumped to ground as heat. Either way, a full 0→1→0 cycle turns $CV^2$ into heat.

Now scale that to a whole chip running at clock frequency $f$:

$$P_{\text{dynamic}} = \alpha \, C \, V^2 \, f$$

- $C$ is the total switchable capacitance: every gate input and every wire on the chip.
- $\alpha$ (the **activity factor**) is the fraction of that capacitance that makes a 0→1 transition in an average clock cycle. A clock wire has $\alpha = 1$. Datapath logic is often around 0.1 or lower, and an idle block whose inputs do not change has $\alpha \approx 0$.
- $V$ is the supply voltage, $f$ the clock frequency.

(Some textbooks write $\frac{1}{2}\alpha C V^2 f$ and define $\alpha$ per transition instead of per full cycle. The physics is the same.)

### A worked example

Take an illustrative GPU with $C = 1\ \mu\text{F}$ of switchable capacitance (the sum over billions of nodes), $\alpha = 0.1$, $V = 1.0$ V and $f = 2.0$ GHz:

$$P_{\text{dynamic}} = 0.1 \times 1 \times 10^{-6}\ \text{F} \times (1.0\ \text{V})^2 \times 2 \times 10^{9}\ \text{Hz} = 200\ \text{W}$$

Each factor is a design lever:

| Factor | How designers reduce it |
|---|---|
| $\alpha$ | Clock gating (24.5), avoiding useless toggles, keeping inputs of idle units stable |
| $C$ | Smaller transistors, shorter wires, keeping data close to where it is used (24.8) |
| $V$ | Run at the lowest voltage that meets the clock target (24.4) |
| $f$ | Use more units at a lower clock instead of fewer at a higher clock (24.4) |

Wires matter a lot in $C$. A long bus or the **clock tree** (the network of buffers that delivers the clock to every flip-flop) has large capacitance, and the clock tree switches every cycle. Clock distribution is often a significant share of a chip's dynamic power, which is why stopping the clock to idle logic pays off so well.

## 24.3 Static power: the cost of being on

A transistor that is "off" still lets a small current through. This **leakage current** flows whether or not anything switches, so it costs power even in an idle chip:

$$P_{\text{static}} = V \times I_{\text{leak}}$$

Leakage has several sources; the largest is usually **subthreshold leakage**, current that flows through an "off" transistor because its gate voltage is only a little below its **threshold voltage** $V_{th}$ (the gate voltage at which the transistor starts to conduct strongly). Three facts matter to a designer:

1. **Lower $V_{th}$ means faster transistors but exponentially more leakage.** Cell libraries offer several threshold "flavours" (low-, standard- and high-$V_{th}$). Tools use fast, leaky cells only on the critical timing paths and slow, low-leakage cells everywhere else.
2. **Leakage rises steeply (roughly exponentially) with temperature.** A hot chip leaks more, which heats it more. Good cooling saves leakage power as well as preventing damage.
3. **Leakage rises with supply voltage**, faster than linearly, so lowering $V$ cuts static power too.

**Worked example.** Suppose our 200 W-dynamic GPU leaks 35 A at 1.0 V and its operating temperature. Then $P_{\text{static}} = 1.0 \times 35 = 35$ W, and the total is $200 + 35 = 235$ W, with leakage about 15% of the total. Lower the supply to 0.65 V and, in the model used for Figure 24.1, leakage current falls to about 11 A, so static power drops to about 7 W. These numbers are illustrative; real leakage depends strongly on process, temperature and design.

Static power is why "turn it off" (power gating, 24.5) is different from "stop switching it" (clock gating): only the first one stops leakage.

## 24.4 Why voltage matters most

Voltage appears squared in dynamic power, and it also decides how fast transistors switch. A transistor driven with a higher gate voltage delivers more current, charges the next gate sooner, and so the logic settles faster. A widely used approximation (the "alpha-power law" of Sakurai and Newton) is:

$$f_{\max} \propto \frac{(V - V_{th})^{a}}{V}, \quad a \approx 1.2\text{–}2$$

So to run faster you must raise the voltage, and raising the voltage raises power through $V^2$ as well as through $f$. In the steep part of the curve, $f$ is roughly proportional to $V$, so

$$P_{\text{dynamic}} \propto V^2 f \approx f^3$$

This "cube law" is only an approximation, but it captures the key fact: **the last 10% of clock speed is very expensive.** Lower both $V$ and $f$ by 10% and dynamic power falls to $0.9^2 \times 0.9 = 0.73$ of what it was: 27% less power for 10% less speed.

![Figure 24.1: Illustrative voltage-frequency curve, power versus clock, and energy per operation versus clock](images/ch24-vf-curve.svg)

*Figure 24.1: One illustrative chip at many operating points. (a) The voltage needed for each clock: flat at a minimum voltage, then rising steeply. (b) Power: 48 W at the knee, 235 W at a 2.0 GHz base clock, 326 W at a 2.25 GHz boost clock. (c) Energy per operation is lowest near the knee and 2.4–2.9× higher at base and boost clocks.*

Figure 24.1 shows three features that every real voltage–frequency curve has, even though these particular numbers come from a simple model:

- **A voltage floor ($V_{\min}$).** Below some voltage, memories (SRAM cells) and some circuits stop working reliably. Under the knee, lowering the clock saves power only linearly, because the voltage cannot drop further.
- **A steep region.** Above the knee, each extra 100 MHz needs more voltage than the last. In the figure, going from the 2.0 GHz base clock to a 2.25 GHz boost (+13% clock) costs +39% power.
- **An energy sweet spot.** Energy per operation is power divided by operations per second. Far below the knee, leakage is paid for longer per operation, so energy rises. Above the knee, $V^2$ pushes it up. The most efficient point is near the knee.

### Wide and slow beats narrow and fast

This is the central reason GPUs look the way they do. Suppose you need some throughput: one execution unit at 2.0 GHz and 1.0 V, or two units at 1.0 GHz. From the model in Figure 24.1, 1.0 GHz needs only about 0.66 V. Compare dynamic power:

$$\frac{P_{\text{two slow}}}{P_{\text{one fast}}} = \frac{2 \times (0.66^2 \times 1.0)}{1 \times (1.0^2 \times 2.0)} = \frac{0.87}{2.0} \approx 0.44$$

Same work per second, 56% less dynamic power. The price is twice the area (and twice the leakage of that area), and the work must be parallel enough to keep both units busy. CPUs, which must run one thread as fast as possible, choose the high clock. GPUs, whose workloads have thousands of independent threads ([Chapter 1](01-why-gpus-exist.md), [Chapter 2](02-parallel-computing-fundamentals.md)), choose many lanes at moderate clocks. This is also why GPU clocks are usually lower than CPU clocks built on the same process.

## 24.5 Clock gating and power gating

Most of a GPU is idle most of the time at a fine grain: a texture unit waiting on a compute-only kernel, a floating-point unit during an integer loop, the lanes of a warp masked off by divergence ([Chapter 5](05-simt-execution.md)). Two techniques stop idle hardware from burning power.

![Figure 24.2: Clock gating stops the clock to idle logic; power gating disconnects its supply](images/ch24-gating.svg)

*Figure 24.2: Clock gating (left) stops clock edges to a group of flip-flops while the unit has no work; state is kept. Power gating (right) disconnects a block from its supply through a sleep switch; it also stops leakage, but the state is lost unless saved, and wake-up is slow.*

### Clock gating

A **clock gating cell** sits between the clock tree and a group of flip-flops. When its enable input is low, the flip-flops receive no clock edges: they hold their values and nothing downstream switches. The cell is a latch plus an AND gate. The latch only lets the enable change while the clock is low, so the gated clock never produces a short, partial pulse (a "glitch") that could corrupt state.

Synthesis tools insert clock gating automatically wherever a register loads only under some condition (`if (en) q <= d;`). Designers add coarser gating by hand: the whole floating-point pipeline when no FP instruction is in flight, a whole compute unit when it has no workgroup. Clock gating is cheap, takes effect within a cycle, and saves the switching power of both the clock tree and the logic. It does nothing about leakage.

A related trick is **operand isolation**: hold the inputs of an unused unit constant, so that changing values on a shared bus do not ripple through its logic.

### Power gating

**Power gating** disconnects a block from its supply through large "sleep" transistors (a *header* switch to the supply or a *footer* switch to ground). The block's internal supply (a "virtual VDD") collapses and both switching and leakage power go to nearly zero. It needs extra pieces:

- **Isolation cells** on the block's outputs, which hold them at a known value while it is off, so powered-on neighbours do not see floating signals.
- **Retention flip-flops** (optional), with a small always-on storage element that keeps important state while the block is off.
- **A power controller** that sequences shutdown and wake-up. Waking a block means recharging all its capacitance. If done too fast, the in-rush current makes the supply dip for neighbouring logic, so switches are turned on gradually. Wake-up takes many cycles, often microseconds.

Power gating has a **break-even time**. Turning off and on costs energy: saving state, recharging the block, the controller's work. It pays only if the block stays off long enough for the leakage saved to exceed that cost. Example: if a gate–wake cycle costs 1 µJ and the block leaks 0.5 W, the break-even time is $1\ \mu\text{J} / 0.5\ \text{W} = 2\ \mu\text{s}$. Shorter idle periods should use clock gating only.

| | Clock gating | Power gating |
|---|---|---|
| Saves | Switching power of clock tree and logic | Switching and leakage |
| State | Kept | Lost unless retained |
| Wake-up | About a cycle | Many cycles (often µs) |
| Area cost | Very small | Switches, isolation, retention, control |
| Typical granularity | Register groups, pipelines, units | Compute units, engines (video, display), whole GPU when idle |

## 24.6 DVFS, boost clocks and power limits

Because power depends so strongly on voltage and frequency, GPUs change both at run time. This is **dynamic voltage and frequency scaling (DVFS)**.

### The pieces

- **Operating points.** A table of (frequency, voltage) pairs. Because of manufacturing variation, no two chips have exactly the same curve. Each chip is tested after manufacture and its own voltage–frequency points are stored on chip (for example in fuses). This is part of **binning**: sorting chips by how fast and how efficient they turned out.
- **Clock generators.** A **PLL** (phase-locked loop) multiplies a reference crystal clock up to the target frequency. Changing a PLL's frequency requires it to re-lock, which takes time, so designs often use clock dividers or switch between clock sources for quick changes.
- **Voltage regulators.** Usually on the board, converting 12 V (desktop) or battery voltage to the roughly 1 V the core needs. Note the current: 300 W at 0.9 V is about 330 A. Delivering that with little voltage loss needs many power pins and wide metal on the chip. Changing the voltage takes microseconds or more.
- **Sensors.** On-die temperature sensors spread across the chip; current and power measurements from the regulators; and often a power estimate computed from activity counters, which reacts faster than the external sensors.
- **A power-management controller.** A small embedded processor running firmware that reads the sensors and picks the operating point many times per second (the exact rate varies by product and is rarely published).

### Limits

The controller juggles several limits at once:

| Limit | What it protects |
|---|---|
| Board power limit | The power supply and the board's power connectors |
| Current limits | The voltage regulators and on-chip power delivery |
| Junction temperature limit | The silicon (reliability, leakage runaway) |
| Maximum voltage | Long-term transistor reliability |
| Fan speed / acoustics | The user's ears |

### Base and boost

The **base clock** is the frequency the vendor guarantees under a worst-case workload with the specified cooling. A **boost clock** is opportunistic: when every limit still has headroom (a light workload, a cool room, a chip that came out efficient), the controller raises voltage and frequency until some limit is reached. Vendors give this behaviour product names (for example NVIDIA's GPU Boost and AMD's PowerTune), but the idea is the same everywhere.

Because heat takes time to build up (24.7), many controllers enforce power limits as averages over a time window. A short burst above the sustained limit is allowed if the average stays within it.

```mermaid
flowchart TD
    S["Read sensors:<br/>power, current, temperature"] --> C{"Any limit<br/>exceeded?"}
    C -- yes --> D["Step down:<br/>lower clock first,<br/>then lower voltage"]
    C -- no --> H{"Headroom on every limit<br/>and work waiting?"}
    H -- yes --> U["Step up:<br/>raise voltage first,<br/>then raise clock"]
    H -- no --> K["Hold the current<br/>operating point"]
    D --> W["Wait for the next<br/>control period"]
    U --> W
    K --> W
    W --> S
```

*Figure 24.3: A generic power-budget control loop, as run by the power-management firmware. The order of steps matters: voltage must be raised before frequency and lowered after it, so the logic always has enough voltage for its current clock.*

Firmware is too slow for some events. When a large part of the chip starts switching at once, the sudden current draw makes the supply voltage dip for a few nanoseconds (a **voltage droop**). Without protection, the designer must add a voltage guardband for the worst droop, which wastes power all the time. Some designs instead detect droops in hardware and briefly stretch the clock period until the voltage recovers, and can then run with a smaller guardband.

### Consequences for software

- **The clock depends on the workload.** A kernel that keeps every FMA unit busy hits the power limit and runs at a lower clock than a memory-bound kernel on the same GPU. A benchmark that runs for one second may see a different average clock from one that runs for ten minutes, because the cooler heats up. For repeatable measurements, profilers and vendor tools can lock clocks ([Chapter 25](25-performance-analysis.md)).
- **Race to idle vs. run slow.** If the GPU can power-gate itself when finished, it can be cheaper to run fast and then turn off. If it cannot, running near the efficient knee is cheaper. Graphics drivers use the second idea when a game is capped at a fixed frame rate: lower clocks still meet the frame deadline, at lower energy per frame.

## 24.7 Thermals: getting the heat out

Heat flows from the hot transistors through layers of material to the air, and each layer resists that flow. **Thermal resistance** $\theta$, in °C per watt, works like electrical resistance: temperature difference = power × thermal resistance.

$$T_{\text{junction}} = T_{\text{ambient}} + P \times (\theta_{\text{die-to-lid}} + \theta_{\text{lid-to-sink}} + \theta_{\text{sink-to-air}})$$

![Figure 24.4: Heat path from the GPU die to the air, with a worked temperature budget](images/ch24-thermal-path.svg)

*Figure 24.4: The heat path of an illustrative 300 W GPU. Each layer adds thermal resistance; together, 0.20 °C/W lift the die 60 °C above the air inside the case.*

**Worked example.** At 300 W with the resistances in Figure 24.4 and 35 °C air, the junction ("junction" is the conventional name for the transistor layer) reaches $35 + 300 \times 0.20 = 95$ °C. Suppose the fan slows down for noise and the sink-to-air resistance rises from 0.12 to 0.16 °C/W. The total becomes 0.24 °C/W, and at 300 W the die would reach $35 + 72 = 107$ °C. If the limit is 95 °C, the controller must cut power to $(95 - 35) / 0.24 = 250$ W by lowering clocks. That is **thermal throttling**. Maximum junction temperatures for GPUs are typically in the region of 90–105 °C; the exact value is product-specific.

Three more thermal facts shape a design:

- **Time constants.** The die itself heats up in milliseconds; a heatsink takes seconds to minutes. This is what allows short boosts above the sustained power.
- **Hot spots.** Power is not spread evenly. A 600 mm² die at 300 W averages 0.5 W/mm², but a block of dense, busy arithmetic can be several times hotter than the average. Temperature sensors are placed near expected hot spots, and floorplans spread the hottest units apart.
- **Feedback with leakage.** Higher temperature means more leakage, which means more heat. A good cooler therefore reduces power, not just temperature.

## 24.8 Moving data costs more than computing

So far we have treated power as a property of the chip. Now look at it per operation. Figure 24.5 compares the energy of a few 32-bit arithmetic operations with the energy of fetching a 32-bit operand from different places.

![Figure 24.5: Order-of-magnitude energy per 32-bit operation: arithmetic versus moving data](images/ch24-energy-per-op.svg)

*Figure 24.5: Energy to compute versus energy to fetch, order of magnitude only. A floating-point multiply costs a few picojoules; reading its operand from off-chip DRAM costs hundreds of times more.*

The numbers are rounded from a well-known set of 45 nm estimates (Horowitz, 2014). Modern processes are several times better on every bar, but the lesson has only become stronger: the arithmetic is cheap and the wires are expensive. Reading from a large SRAM costs more than from a small one mainly because the signals travel along longer wires. Off-chip DRAM adds the I/O pins, the board traces and the DRAM's own internal operations. Stacked memory (HBM, [Chapter 14](14-off-chip-memory.md)) is cheaper per bit than a board-level interface, but still far more expensive per word than any arithmetic.

**Worked example: vector add.** `C[i] = A[i] + B[i]` in FP32 reads two words and writes one, all from DRAM if nothing is reused. Using Figure 24.5: about $3 \times 1000 = 3000$ pJ of data movement for about 1 pJ of arithmetic. More than 99.9% of the energy is spent moving data.

This is why so many GPU features are really energy features:

| Feature | Energy reason | Chapter |
|---|---|---|
| Large register file next to the lanes | Operands come from a small, close SRAM | [10](10-register-file-design.md) |
| Operand reuse caches | Skip even the register-file read | [10](10-register-file-design.md) |
| Shared memory and tiling | Load from DRAM once, reuse many times on chip | [12](12-shared-memory-and-caches.md) |
| Coalescing | Fewer, fuller DRAM transfers | [13](13-load-store-path.md) |
| Memory compression | Fewer bits cross the chip boundary | [14](14-off-chip-memory.md) |
| FP16, BF16, FP8, INT8 | Smaller multipliers and fewer bits moved per value | [9](09-execution-units-and-number-formats.md) |
| Matrix units | Each loaded value is used in many multiply-adds | [9](09-execution-units-and-number-formats.md) |
| SIMT itself | One instruction fetch, decode and schedule shared by a whole warp | [5](05-simt-execution.md) |

The last row deserves emphasis. A CPU core spends a large part of its energy on fetching, decoding, renaming and scheduling each instruction. A GPU pays those costs once per warp instruction and spreads them across 32 or 64 lanes (8 in Ember). That amortization is a big part of why GPUs deliver more operations per joule on parallel work.

## 24.9 Dark silicon

For about three decades, chips followed **Dennard scaling** (after a 1974 paper by Robert Dennard and colleagues): when transistors shrank by a factor $k$, their voltage and capacitance shrank too, so each transistor used less power and power per unit area stayed roughly constant. Every new process generation gave more transistors, faster, at the same power density.

That stopped in the mid-2000s. Supply voltage could not keep falling, because lowering $V$ means lowering $V_{th}$ to keep speed, and lower $V_{th}$ means exponentially more leakage. Transistors kept shrinking, but the energy per switch fell more slowly than the transistor count rose. The result: **a modern chip cannot switch all of its transistors at full speed at once without exceeding its power budget.** At any moment, a fraction of the chip must be idle ("dark") or running slowly ("dim"). This is called **dark silicon** (a term popularized by research such as Esmaeilzadeh et al., 2011, and Taylor, 2012).

Dark silicon changes how area should be spent. If you cannot power everything at once anyway, it is worth adding **specialized units** that are idle much of the time but very efficient when used: matrix units, ray-tracing units, video encoders and decoders, display engines ([Chapter 9](09-execution-units-and-number-formats.md), [Chapter 20](20-modern-graphics-features.md), [Chapter 21](21-chip-level-organization.md)). A matrix unit that does a multiply-accumulate at a fraction of the energy of a general lane pays for its area even if it is dark during a graphics workload. The trend toward many specialized blocks on a GPU is largely a response to dark silicon.

## 24.10 Performance per watt as the design target

Putting it together: with a fixed power budget, the only way to more performance is more operations per joule.

**Units.** Efficiency is quoted as FLOP/s per watt, which is the same as FLOP per joule. A handy conversion:

$$1\ \text{GFLOP/s per W} = 1\ \text{FLOP per nJ} \;\Rightarrow\; 50\ \text{GFLOP/s per W} = 20\ \text{pJ per FLOP}$$

Compare 20 pJ per FLOP "all-in" (instruction overhead, register reads, data movement, leakage, clock tree, memory) with the 1–4 pJ of the arithmetic itself in Figure 24.5. Most of the energy is overhead. Good GPU design reduces the overhead.

**The design levers, in one table:**

| Lever | What it buys | What it costs |
|---|---|---|
| More lanes at a lower clock and voltage | Large drop in energy per operation | Area, leakage of that area, needs parallel work |
| Clock gating everywhere | Removes switching in idle logic | Small area, verification effort |
| Power gating of large blocks | Removes leakage of idle blocks | Area, wake-up latency, design complexity |
| Keeping data close (registers, shared memory, caches) | Avoids the most expensive bars in Figure 24.5 | SRAM area |
| Narrow number formats | Smaller multipliers, fewer bits moved | Accuracy; software must cope |
| Specialized units | Large efficiency gain on target workloads | Area that is dark on other workloads |
| DVFS and boost | Uses headroom when available, saves energy when not | Regulators, sensors, firmware, guardbands |

A useful habit for every design decision in Part VII is to ask: *how many picojoules does this cost per useful operation, and where do they go?* Some designers also track the **energy–delay product** (energy × time), which penalizes designs that save energy only by becoming very slow.

## 24.11 Design Notes for Ember

Ember runs at one fixed 100 MHz clock on the Artix-7 FPGA of the reference board. The FPGA's core supply is fixed (1.0 V nominal on standard Artix-7 parts), so Ember v1 has no DVFS, no boost and no power gating. Power gating regions of user logic is not something an FPGA offers; it is an ASIC technique, discussed with the path to silicon in [Chapter 33](33-toward-silicon.md).

**Estimating Ember's power.** Use the FPGA vendor's tools in two steps. Before writing RTL, AMD's Xilinx Power Estimator (XPE) spreadsheet gives a rough number from resource counts, clock rate and guessed toggle rates. After implementation, Vivado's `report_power` estimates power from the actual netlist. By default it guesses switching activity ("vectorless" estimation); for a better number, simulate a real kernel, save its switching activity to a SAIF file and load it with `read_saif` before running `report_power`. The report breaks power down by category; the DDR3 interface, the clocking resources and the device's static power can be a substantial share of the total, so look at what Ember's own logic adds rather than only at the headline number. To turn power into energy per kernel, multiply by the run time from the CYCLES register: $E = P \times \text{CYCLES} / 100\ \text{MHz}$.

**What clock gating means on an FPGA.** Do not put logic gates on a clock line: FPGA clocks travel on dedicated global networks, and a gate built from a lookup table adds skew and can glitch. Use **clock enables** instead. Every FPGA flip-flop has an enable pin, so `if (en) q <= d;` costs nothing and stops the register from switching. Two places where this matters in Ember:

- **Block RAM enables.** Each register-file lane slice keeps three block-RAM copies, one per read port. Drive each copy's enable only when its operand is needed: an `ADDI` reads rs1 only, so copies 2 and 3 can stay idle. Do the same for the caches and shared memory. Vivado's `power_opt_design` can add some of these enables automatically.
- **Whole-core gating.** A core with no workgroup could be stopped with a global clock buffer that has an enable (`BUFGCE` on 7-series parts). These buffers are a limited resource, so this is an optional v2 refinement, not part of v1.

## Key Takeaways

- Total power is dynamic ($\alpha C V^2 f$) plus static ($V \times I_{\text{leak}}$). Dynamic power is reduced by switching less, less capacitance, lower voltage and lower clocks; static power only by lower voltage, cooler silicon, slower transistors or turning blocks off.
- Voltage is the strongest lever: it is squared in dynamic power, and higher clocks need higher voltage. Near the top of the curve, power grows roughly with the cube of frequency.
- GPUs use many lanes at moderate clocks because two units at half speed can do the same work for about half the dynamic power.
- Clock gating stops switching in idle logic within a cycle and keeps state; power gating also stops leakage but loses state and wakes slowly, so it pays only beyond a break-even idle time.
- DVFS and boost let a GPU run as fast as its power, current, temperature and voltage limits allow at each moment, so the clock depends on the workload.
- Moving an operand from DRAM costs hundreds of times more energy than computing on it; registers, shared memory, tiling, compression, narrow formats and matrix units are energy features as much as speed features.
- Since Dennard scaling ended, chips cannot power all their transistors at once (dark silicon), which favours specialized units.
- With a fixed power budget, performance per watt is performance. Count picojoules per useful operation.

## Check Your Understanding

1. A block has $C = 2$ nF of switchable capacitance, $\alpha = 0.15$, and runs at 0.9 V and 1.5 GHz. What is its dynamic power? What happens if the voltage drops to 0.8 V and the clock to 1.3 GHz?
   <details><summary>Answer</summary>

   $P = 0.15 \times 2\times10^{-9} \times 0.81 \times 1.5\times10^{9} = 0.3645$ W, about 0.36 W. At 0.8 V and 1.3 GHz: $0.15 \times 2\times10^{-9} \times 0.64 \times 1.3\times10^{9} = 0.2496$ W, about 0.25 W. A 13% lower clock gives 32% less dynamic power, because voltage enters squared.

   </details>

2. Why does clock gating not reduce leakage, and when is power gating worth its cost?
   <details><summary>Answer</summary>

   Clock gating only stops transistors from switching; they stay connected to the supply and keep leaking. Power gating disconnects the supply, so leakage stops too. It costs energy and time to turn off and back on (recharging the block, saving and restoring state), so it is worth it only if the block stays idle longer than the break-even time, which is the gate–wake energy divided by the leakage power saved. For 1 µJ and 0.5 W that is 2 µs.

   </details>

3. Using the model in Figure 24.1, the chip uses 235 W at 2.0 GHz and 326 W at 2.25 GHz. How much faster and how much less efficient is the boost point?
   <details><summary>Answer</summary>

   Clock: 2.25 / 2.0 = 1.125, about 13% faster (at best, for a compute-bound kernel). Power: 326 / 235 = 1.39, 39% more. Energy per operation is power divided by rate: $1.39 / 1.125 \approx 1.23$, so each operation costs about 23% more energy at boost.

   </details>

4. A GPU has thermal resistances of 0.04 °C/W (die to lid), 0.03 °C/W (lid to heatsink) and 0.10 °C/W (heatsink to air). The air in the case is 40 °C and the junction limit is 95 °C. What is the highest sustained power?
   <details><summary>Answer</summary>

   Total resistance is 0.17 °C/W. The allowed rise is $95 - 40 = 55$ °C, so $P_{\max} = 55 / 0.17 \approx 324$ W. Above that, the controller must throttle.

   </details>

5. Why does the most energy-efficient operating point usually sit near the knee of the voltage–frequency curve rather than at the lowest possible clock?
   <details><summary>Answer</summary>

   Below the knee the voltage cannot drop any further (the $V_{\min}$ floor), so dynamic energy per operation stays constant while leakage keeps flowing for longer per operation as the clock drops. Energy per operation therefore rises at very low clocks. Above the knee, each step in frequency needs more voltage and the $V^2$ term raises energy per operation. The minimum sits between the two, near the knee.

   </details>

6. A kernel does 1 FP32 add for every 12 bytes it moves to or from DRAM. Using the order-of-magnitude numbers in Figure 24.5, roughly what fraction of its energy goes to arithmetic?
   <details><summary>Answer</summary>

   12 bytes is three 32-bit words, about $3 \times 1000 = 3000$ pJ of DRAM traffic, versus about 1 pJ for the add. The arithmetic is roughly 1/3000 of the energy, about 0.03%. Making such a kernel more efficient means moving fewer bytes (fusing it with neighbouring kernels, compressing, using narrower types), not faster arithmetic.

   </details>

## Further Reading

- Mark Horowitz, "Computing's Energy Problem (and what we can do about it)", ISSCC 2014. The source of the energy-per-operation numbers used in this chapter.
- Robert H. Dennard et al., "Design of Ion-Implanted MOSFET's with Very Small Physical Dimensions", IEEE Journal of Solid-State Circuits, 1974. The original scaling paper.
- Hadi Esmaeilzadeh, Emily Blem, Renée St. Amant, Karthikeyan Sankaralingam and Doug Burger, "Dark Silicon and the End of Multicore Scaling", ISCA 2011.
- Takayasu Sakurai and A. Richard Newton, "Alpha-Power Law MOSFET Model and its Applications to CMOS Inverter Delay and Other Formulas", IEEE Journal of Solid-State Circuits, 1990.
- Neil H. E. Weste and David Money Harris, *CMOS VLSI Design: A Circuits and Systems Perspective*, 4th edition. Chapters on power, clocking and power delivery.

---

[← Previous: Scaling Out](23-scaling-out.md) · [Index](README.md) · [Next: Performance Analysis →](25-performance-analysis.md)
