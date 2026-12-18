# Chapter 14: Off-Chip Memory

> **Part IV: The Memory System** · [← Previous: The Load/Store Path and Access Patterns](13-load-store-path.md) · [Index](README.md) · [Next: Virtual Memory and Address Translation →](15-virtual-memory.md)

Almost every kernel starts and ends in off-chip memory: the DRAM chips next to the GPU die that hold the gigabytes of arrays, textures and weights no on-chip SRAM could store. [Chapter 11](11-memory-hierarchy-overview.md) showed that bandwidth to this memory is the scarcest resource on a GPU. This chapter looks inside the DRAM. We will see how a DRAM chip stores a bit, why every access is a short exchange of commands with strict timing rules, how wide buses and fast pins add up to hundreds of gigabytes per second, and how the memory controller schedules thousands of requests to keep those pins busy. For most real workloads, the DRAM interface limits what a GPU can do, so a designer needs to understand it as well as the ALUs.

**What you'll learn**
- How a DRAM cell, a row buffer and a bank work, and why DRAM needs refresh
- The DRAM commands (ACTIVATE, READ, WRITE, PRECHARGE, REFRESH) and the timing rules between them
- Why row hits are fast, row conflicts are slow, and how much the difference costs
- How to compute peak bandwidth from bus width and data rate, and how GDDR, HBM and LPDDR trade width against speed
- What a memory controller does: request queues, FR-FCFS scheduling, address interleaving and read/write turnaround
- How ECC and memory compression protect the data and stretch the bandwidth you have

---

## 14.1 The Problem: Feeding Thousands of Lanes

Start with numbers. Take an illustrative GPU with 8,192 FP32 lanes running at 2 GHz. Each lane can do one fused multiply-add (FMA, two floating-point operations) per cycle, so the chip peaks at 8,192 × 2 × 2 GHz ≈ 32.8 TFLOP/s. Suppose every FMA needed just one new 4-byte operand from DRAM. The chip would then need 8,192 × 2 × 10⁹ × 4 B ≈ 65.5 TB/s of memory bandwidth. GPUs in this class have somewhere between 0.5 and 1 TB/s. DRAM can supply only about one operand in every 60 to 130; registers, shared memory and caches ([Chapter 12](12-shared-memory-and-caches.md)) must provide the rest.

A useful way to state this is **machine balance**: peak FLOP/s divided by peak bytes/s, the number of operations a kernel must do per byte it fetches from DRAM to keep the ALUs busy. Two real products:

| GPU | Peak FP32 (non-tensor) | DRAM bandwidth | FLOP per byte |
|---|---|---|---|
| NVIDIA GeForce RTX 4090 | 82.6 TFLOP/s | 1,008 GB/s (GDDR6X) | ≈ 82 |
| NVIDIA A100 40 GB | 19.5 TFLOP/s | 1,555 GB/s (HBM2) | ≈ 12.5 |

A vector add does one FLOP per 12 bytes (two 4-byte loads and one 4-byte store), or 0.083 FLOP/B. On either GPU it runs at well under 1% of peak arithmetic (about 0.1% on the RTX 4090, 0.7% on the A100), and nothing in the compute core can change that. Only the memory system can. [Chapter 25](25-performance-analysis.md) turns this into the roofline model.

Two properties of DRAM matter:

- **Bandwidth**: bytes per second when the interface is kept busy.
- **Latency**: time for one access. Inside the DRAM chip it is tens of nanoseconds. Seen from a GPU thread, after the L2, the on-chip network and the controller's queues, it is typically several hundred nanoseconds.

GPUs hide latency with many warps ([Chapter 6](06-latency-hiding-and-scheduling.md)), but nothing hides a lack of bandwidth. The memory system's job is to turn a flood of parallel requests into the access pattern DRAM handles best. To see what that pattern is, we need to look inside a DRAM chip.

## 14.2 Inside a DRAM Chip

### 14.2.1 The one-transistor cell

A **DRAM** (dynamic random-access memory) cell stores one bit as charge on a tiny capacitor, with one transistor acting as a switch between the capacitor and a wire. This "1T1C" cell is much smaller than the six-transistor SRAM cell used in caches and register files, and DRAM is built on a manufacturing process tuned for dense capacitors rather than fast logic. That is why DRAM gives you gigabytes per chip while on-chip SRAM gives you megabytes.

The cell has two weaknesses that shape everything else:

1. **It leaks.** The charge drains away within milliseconds, so every cell must be read and rewritten on a schedule. This is **refresh**, and it is why the memory is called *dynamic*. Standard DDR parts require every cell to be refreshed at least every 64 ms at normal temperatures, and more often when hot.
2. **Reading destroys it.** To read a cell, the transistor connects the capacitor to a long wire called a **bitline**. The bitline's capacitance is much larger than the cell's, so the cell's charge only nudges the bitline voltage by a small amount, and the cell is left drained. A **sense amplifier** at the end of the bitline detects the small nudge, drives the bitline to a full 0 or 1, and in doing so writes the value back into the cell.

### 14.2.2 Rows, columns and the row buffer

Cells are arranged in a two-dimensional array (Figure 14.1). Each horizontal **wordline** connects the transistor gates of every cell in one **row**. Each vertical bitline connects one cell in every row to a sense amplifier at the bottom of the array. Reading works in three steps:

1. **Precharge.** All bitlines are held at half the supply voltage, so a small push up or down can be detected.
2. **Activate.** The row decoder raises one wordline. Every cell in that row dumps its charge onto its bitline at the same moment, and every sense amplifier resolves and latches its bit. The whole row, typically 1 to 2 KiB per chip, now sits in the sense amplifiers and has also been restored into the cells.
3. **Column access.** The column decoder selects a small slice of the latched row (for example 16 bytes) and sends it to the chip's data pins.

The row of sense amplifiers is called the **row buffer**, and the row held in it is the **open row** (also called the open page; this "page" has nothing to do with the virtual-memory pages of [Chapter 15](15-virtual-memory.md)). Activation moves thousands of bits to deliver a few bytes, so it is the slow and energy-hungry part. Once a row is open, more column accesses to the same row are cheap. An access to the open row is a **row hit**.

![Figure 14.1: Inside one DRAM bank](images/ch14-dram-bank.svg)

*Figure 14.1: Inside one DRAM bank. ACTIVATE copies one row into the sense amplifiers (the row buffer); READ and WRITE then move small slices of that row through the column multiplexer. The inset shows the one-transistor, one-capacitor cell.*

### 14.2.3 Banks, bank groups, channels

One array would serve one row at a time, which is too slow. A DRAM chip therefore contains several independent arrays called **banks**, each with its own row buffer. While one bank is busy opening a row, another can be sending data. The banks share the chip's command pins and data pins, so only one bank can use the data pins at a time. Typical counts: DDR3 has 8 banks per chip; DDR4 has 16, organized into 4 **bank groups**. Back-to-back column accesses to banks in *different* groups can be issued closer together than accesses within one group, because each group has its own internal data path.

Going up the hierarchy:

- A **channel** is an independent command bus plus data bus with its own controller. Channels work completely in parallel.
- A **rank** is a set of chips that share a channel and respond together to form the full bus width. A 64-bit PC memory module (DIMM) built from eight 8-bit-wide chips is one rank. GPUs usually connect each chip, or each half of a chip, point to point as its own channel.

Every DRAM address therefore names a channel, a rank, a bank, a row and a column. Section 14.6 shows how the controller chooses which address bits do which job.

## 14.3 DRAM Commands and Timing

A DRAM chip has almost no intelligence of its own. It executes commands sent over its command/address pins, and it is the **memory controller's** job to send them in a legal order with legal gaps between them. The main commands:

| Command | What it does | Key timing rule after it |
|---|---|---|
| ACTIVATE (ACT) *bank, row* | Opens a row: copies it into the bank's row buffer | Wait **tRCD** before READ/WRITE to that bank; keep the row open at least **tRAS** |
| READ (RD) *bank, column* | Sends a burst from the row buffer to the data pins | Data appears **CL** (CAS latency) later |
| WRITE (WR) *bank, column* | Takes a burst from the data pins into the row buffer | Wait the write recovery time **tWR** before PRECHARGE |
| PRECHARGE (PRE) *bank* | Closes the open row and resets the bitlines | Wait **tRP** before the next ACT to that bank |
| REFRESH (REF) | Refreshes a batch of rows (all banks must be closed first) | Chip is busy for **tRFC** |

The four timings you will meet everywhere:

- **tRCD** (RAS-to-CAS delay): from ACTIVATE until a column command may be sent.
- **CL** or **tCL** (CAS latency): from READ until the first data appears on the pins.
- **tRP** (row precharge time): from PRECHARGE until the bank may be activated again.
- **tRAS** (row active time): the minimum time a row must stay open, so the sense amplifiers can finish restoring the cells. Two activations of the same bank are therefore at least **tRC = tRAS + tRP** apart.

RAS and CAS stand for row and column address strobe, names inherited from older DRAM interfaces. There are many more rules: minimum gaps between activations to different banks, at most four activations in a rolling window (tFAW, which limits peak current), gaps between column commands, and the write-to-read delay discussed in Section 14.6. A real controller tracks dozens of them.

Concrete numbers help. A DDR3-1600 part with "11-11-11" timings has a 1.25 ns clock, and CL = tRCD = tRP = 11 clocks = 13.75 ns, with tRAS = 35 ns, so tRC = 48.75 ns. These core timings, around 13 to 15 ns, have changed little across DRAM generations, while data rates have grown many times. A read burst of 8 transfers (burst length 8, written BL8) takes 4 clocks, or 5 ns.

![Figure 14.2: DRAM command timing for a row hit, a closed bank, a row conflict and the minimum row cycle](images/ch14-dram-timing.svg)

*Figure 14.2: DRAM command timing, using DDR3-1600 11-11-11 values. A row hit pays only CL; a closed bank adds tRCD; a row conflict adds tRP as well. The bottom row shows why one bank cannot open rows faster than once per tRC.*

Figure 14.2 shows the three situations a read can find its bank in:

| Bank state when the read arrives | Commands needed | Time to first data (DDR3-1600) |
|---|---|---|
| **Row hit**: the needed row is open | RD | CL = 13.75 ns |
| **Closed bank** (row empty) | ACT, RD | tRCD + CL = 27.5 ns |
| **Row conflict**: a different row is open | PRE, ACT, RD | tRP + tRCD + CL = 41.25 ns |

Latency is only part of the cost. The bigger cost is throughput. Suppose a 64-bit DDR3-1600 channel (one burst = 8 transfers × 8 bytes = 64 bytes, conveniently one CPU cache line) receives requests that all go to different rows of the same bank. The bank can open a new row only once every tRC = 48.75 ns, so it delivers 64 B per 48.75 ns ≈ 1.3 GB/s. The channel's peak is 64 bits × 1600 MT/s ÷ 8 = 12.8 GB/s. Row conflicts in one bank waste 90% of the bus.

There are two ways out, and real controllers use both:

- **Row hits.** If successive requests hit the open row, a READ can be issued every 5 ns and the bus stays full.
- **Bank-level parallelism.** If requests spread across banks, each bank can pay its own activate and precharge while the others transfer data. To hide a 48.75 ns row cycle behind 5 ns bursts you need about 10 banks working at once, which is one reason newer DRAM generations added banks.

**Refresh** also takes time. A DDR3 or DDR4 chip receives 8,192 REFRESH commands every 64 ms, one every 7.8 µs on average (the interval tREFI). Each one blocks the chip for tRFC, which is 160 ns for a 2 Gb DDR3 chip and several hundred nanoseconds for larger chips. For the 2 Gb part the overhead is 160 / 7,800 ≈ 2% of the time. Refresh cost grows with density, so newer standards add refresh modes that refresh one bank while the others keep working.

## 14.4 Peak Bandwidth: Width Times Rate

Peak bandwidth is a product of two numbers:

$$\text{peak bandwidth (bytes/s)} = \frac{\text{bus width (bits)} \times \text{data rate (transfers per second per pin)}}{8}$$

"DDR" means *double data rate*: data moves on both the rising and falling edge of the clock, so DDR3-1600 runs an 800 MHz clock at 1600 MT/s (mega-transfers per second). Graphics memory quotes the per-pin rate in Gb/s instead, which is the same thing: 16 Gb/s per pin is 16,000 MT/s.

| Interface | Bus width | Rate per pin | Peak bandwidth |
|---|---|---|---|
| Arty A7 board DDR3L (Ember) | 16 bits | ≈ 0.667 Gb/s | 16 × 0.667 / 8 ≈ 1.33 GB/s |
| DDR4-3200, one 64-bit channel | 64 bits | 3.2 Gb/s | 25.6 GB/s |
| LPDDR5-6400, 128 bits total | 128 bits | 6.4 Gb/s | 102.4 GB/s |
| One GDDR6 chip at 16 Gb/s | 32 bits | 16 Gb/s | 64 GB/s |
| GDDR6, eight chips (256-bit bus) | 256 bits | 16 Gb/s | 512 GB/s |
| RTX 4090 (GDDR6X, 12 chips) | 384 bits | 21 Gb/s | 1,008 GB/s |
| One HBM2 stack at 2.0 Gb/s | 1,024 bits | 2.0 Gb/s | 256 GB/s |
| One HBM3 stack at 6.4 Gb/s | 1,024 bits | 6.4 Gb/s | 819.2 GB/s |
| A100 40 GB (five HBM2 stacks) | 5,120 bits | ≈ 2.43 Gb/s | ≈ 1,555 GB/s |

Peak is a ceiling. Refresh, row conflicts, read/write turnarounds and imperfect scheduling mean a well-tuned streaming kernel typically reaches somewhere around 70 to 90% of it, and irregular access patterns reach far less.

Both factors in the formula are expensive. Each bit of width is a pin on the GPU package, a wire on the board or interposer, and a slice of **PHY** (the analog circuit that drives and receives the signal) on the die. PHYs must sit at the edge of the die, and the die's perimeter is limited. Each increase in per-pin rate makes signalling harder: more power per bit, tighter board design, error detection and retry. The three DRAM families below are three different answers to this trade-off.

## 14.5 GDDR, HBM and LPDDR

![Figure 14.3: GDDR, HBM and LPDDR packaging compared](images/ch14-memory-types.svg)

*Figure 14.3: Three ways to attach DRAM. GDDR puts discrete chips on the board around the GPU (narrow and fast). HBM stacks DRAM dies beside the GPU on a silicon interposer (wide and slow). LPDDR sits close to a system-on-chip and is shared with the CPU (low power).*

**GDDR (graphics DDR): narrow and fast.** Individual DRAM packages sit on the circuit board around the GPU, each with its own point-to-point connection. A GDDR6 chip is 32 data bits wide, split into two independent 16-bit channels, and runs at roughly 14 to 20+ Gb/s per pin. Reaching those rates over centimetres of board trace takes careful signal design: GDDR6 uses ordinary two-level (NRZ) signalling, GDDR6X uses four voltage levels (PAM4, two bits per symbol), and GDDR7 uses three levels (PAM3). GDDR interfaces also check each transfer with a CRC so errors can be retried. A 256-bit or 384-bit GDDR bus means 8 or 12 chips around the die. GDDR is the usual choice for consumer and workstation graphics cards: good bandwidth per dollar, but high energy per bit and a limited number of chips you can fit around one GPU.

**HBM (High Bandwidth Memory): wide and slow.** Several DRAM dies are stacked on top of a base die and connected vertically by thousands of **through-silicon vias** (TSVs), copper pillars that pass through the thinned dies. The stack sits beside the GPU inside the same package, on a silicon **interposer** (or a silicon bridge) that can carry far more, far finer wires than a circuit board. Each stack has a 1,024-bit data interface, split into many independent channels (8 × 128-bit in HBM2, 16 × 64-bit in HBM3). Because the interface is so wide, each pin can run slowly: HBM2 runs at about 2 Gb/s per pin for 256 GB/s per stack, and HBM3 at 6.4 Gb/s for 819 GB/s per stack. HBM4 doubles the interface to 2,048 bits. Short wires and slow pins give the lowest energy per bit of the three families, but the stacking, the interposer and the packaging make HBM expensive and limit capacity per stack. HBM is the standard memory for data-centre GPUs and AI accelerators.

**LPDDR (low-power DDR): power first.** LPDDR was designed for phones and laptops. It uses narrow 16-bit channels, low voltages and aggressive power-down modes, and it sits very close to the processor (soldered next to it or stacked on top of its package). In a system-on-chip the GPU shares LPDDR with the CPU, so the GPU's bandwidth is part of a shared budget. LPDDR5 runs at up to 6,400 MT/s and LPDDR5X at up to 8,533 MT/s in its original specification. Designers get bandwidth by going wide: the Apple M1 Max laptop chip uses a 512-bit LPDDR5 interface for about 400 GB/s.

| | GDDR6 / GDDR7 | HBM2 / HBM3 | LPDDR5 / 5X |
|---|---|---|---|
| Where it sits | Discrete chips on the board | Stacks beside the GPU, on an interposer in the same package | Close to an SoC, often shared with the CPU |
| Data bits per device | 32 per chip | 1,024 per stack (2,048 in HBM4) | 16 per channel, several channels per package |
| Per-pin rate | Very high (≈ 14 to 20+ Gb/s for GDDR6, higher for GDDR7) | Low to moderate (2 to 6.4 Gb/s for HBM2 to HBM3) | Moderate (6.4 to 8.5 Gb/s) |
| Energy per bit | Highest of the three | Lowest | Low (and very low when idle) |
| Cost | Moderate | High (stacking, interposer, packaging) | Low to moderate |
| Typical use | Consumer and workstation GPUs | Data-centre GPUs, AI accelerators | Phones, laptops, integrated GPUs |

## 14.6 The Memory Controller

Between the GPU's L2 cache and the DRAM pins sits the **memory controller**. On a GPU, the L2 is split into slices, and each slice is usually paired with one controller and its PHY. This group is often called a **memory partition**. A 384-bit GDDR GPU, for example, typically has twelve 32-bit controllers. All the requests that miss in L2, and all the dirty lines the L2 writes back, arrive at these controllers.

![Figure 14.4: Inside a memory controller](images/ch14-memory-controller.svg)

*Figure 14.4: A memory controller. Requests are decoded into bank, row and column, queued, and picked by a scheduler that knows each bank's open row and every timing rule. Writes wait in their own queue and are drained in batches.*

The controller's jobs, in the order a request meets them:

1. **Decode** the physical address into channel, bank, row and column (Section 14.6.3).
2. **Queue** the request. Reads and writes usually go to separate queues. GPU controllers keep deep queues, often dozens of entries per channel, because a deep queue gives the scheduler more choices.
3. **Track bank state**: for each bank, whether a row is open, which one, and when each timing rule will next allow a command.
4. **Schedule**: every DRAM clock, pick one legal command (ACT, RD, WR, PRE) that best serves the queue.
5. **Housekeeping**: send refreshes on time, put idle chips into power-down, run periodic signal calibration.
6. **Return data** to the L2, after checking ECC (Section 14.7) and decompressing if needed (Section 14.8).

### 14.6.1 Scheduling: FR-FCFS

The simplest policy is first-come, first-served (FCFS): serve requests in arrival order. It is fair but wastes row hits. The policy almost every real controller starts from is **FR-FCFS** (first-ready, first-come, first-served), described by Rixner and colleagues in 2000:

1. Among queued requests, prefer those that are **ready**: their row is already open, so a column command can be sent right now (row hits).
2. Among equally ready requests, prefer the **oldest**.

A worked example. Bank 0 has row 5 open. Four reads arrive in the order A (row 7), B (row 5), C (row 5), D (row 7).

- **FCFS** serves A, B, C, D: A conflicts (close 5, open 7), B conflicts (close 7, open 5), C hits, D conflicts (close 5, open 7). Three row switches.
- **FR-FCFS** serves B and C first (both hit row 5), then A (one switch to row 7), then D (hits row 7). One row switch.

Each row switch costs about tRP + tRCD = 27.5 ns of DDR3-1600 time beyond a hit, so FR-FCFS saves about 55 ns over four requests here. The danger is **starvation**: a steady stream of hits to one row can keep an old request to another row waiting indefinitely. Real controllers cap the number of consecutive hits served or give requests above an age limit top priority.

GPUs make scheduling both easier and harder. A coalesced warp access ([Chapter 13](13-load-store-path.md)) often asks for several neighbouring 32- or 64-byte pieces of the same row, which is ideal. But thousands of warps interleave their streams, and by the time requests reach a controller, the row locality of each stream is mixed with everyone else's. Deep queues and FR-FCFS recover much of it.

### 14.6.2 Read/write turnaround

The DRAM data bus is bidirectional: the same wires carry read data out and write data in. Changing direction costs idle time. After a write, the chip needs a write-to-read delay (tWTR, 7.5 ns in DDR3) before it can accept a read, and turning the bus from reads to writes needs a gap too. A controller that alternated reads and writes would spend much of its time switching.

So controllers **batch writes**. Writes are parked in the write queue, which also lets the controller merge writes to the same location. Reads are served first, because a warp is waiting for each read, while nothing is usually waiting for a write. When the write queue passes a high-water mark, the controller switches to writing and drains writes until the queue falls below a low-water mark, then switches back. ([Chapter 16](16-synchronization-and-consistency.md) shows that some instructions, such as memory fences, do wait for writes to complete, which is one reason fences are expensive.)

### 14.6.3 Address mapping and interleaving

The controller, or the logic in front of a set of controllers, decides which physical address bits select the channel, the bank, the row and the column. This **address mapping** has a large effect on performance. Here is an illustrative mapping for a GPU with 8 channels, 16 banks per channel, 2 KiB rows and 64-byte accesses:

```
bit:   31 ............ 18 | 17 .. 14 | 13 ... 9 | 8 .. 6  | 5 ... 0
field:        row         |   bank   |  column  | channel | byte in 64 B
```

The choices behind this layout:

- **Channel bits just above the access size.** Consecutive 64-byte lines go to channels 0, 1, 2, ... 7, then wrap around. A warp streaming through an array keeps every channel busy. This spreading is **interleaving**.
- **Column bits next.** Within one channel, the next lines of a stream fall in the same row, so they are row hits.
- **Row bits at the top.** Rows change only when a stream moves far, so row conflicts are rare for streaming code.

The weak spot is regular strides. A kernel that reads one 4-byte value every 512 bytes, for example a column of a matrix whose rows are 512 bytes long, produces addresses whose bits 8 to 6 never change. Every access goes to channel 0 and the other seven channels sit idle, a slowdown of 8×. (Early CUDA documentation called this *partition camping*.) The standard fix is to **hash**: XOR some higher address bits into the channel and bank numbers. XOR with other address bits keeps the mapping one-to-one, so no two addresses collide, but regular strides now land on different channels and banks. Zhang, Zhu and Zhang described this kind of permutation-based interleaving for banks in 2000; GPU vendors use their own hash functions and do not publish them.

```python
def decode(addr):
    """Simple mapping: 8 channels, 16 banks, 2 KiB rows, 64 B accesses."""
    offset  =  addr        & 0x3F    # bits [5:0]   byte within a 64 B access
    channel = (addr >> 6)  & 0x7     # bits [8:6]   8 channels
    column  = (addr >> 9)  & 0x1F    # bits [13:9]  32 x 64 B = 2 KiB per row
    bank    = (addr >> 14) & 0xF     # bits [17:14] 16 banks
    row     =  addr >> 18            # bits [31:18]
    return channel, bank, row, column, offset

def decode_hashed(addr):
    """Same fields, but XOR higher bits into the channel and bank numbers."""
    channel, bank, row, column, offset = decode(addr)
    channel ^= (addr >> 9) & 0x7     # fold address bits [11:9] into the channel
    bank    ^= row & 0xF             # fold the low row bits into the bank
    return channel, bank, row, column, offset

for stride in (64, 512):
    plain  = [decode(k * stride)[0] for k in range(8)]
    hashed = [decode_hashed(k * stride)[0] for k in range(8)]
    print(f"stride {stride:4d} B: channels {plain}  hashed {hashed}")
```

Output:

```
stride   64 B: channels [0, 1, 2, 3, 4, 5, 6, 7]  hashed [0, 1, 2, 3, 4, 5, 6, 7]
stride  512 B: channels [0, 0, 0, 0, 0, 0, 0, 0]  hashed [0, 1, 2, 3, 4, 5, 6, 7]
```

![Figure 14.5: Address mapping and channel interleaving](images/ch14-address-mapping.svg)

*Figure 14.5: Address mapping. Top: how the physical address bits are split. Middle: consecutive 64-byte lines rotate across the 8 channels. Bottom: a 512-byte stride hits only channel 0 with the plain mapping, and all 8 channels once bits 11 to 9 are XORed into the channel number.*

Real GPUs choose interleaving granularities from a few hundred bytes up to a few kilobytes. Finer interleaving balances load better; coarser interleaving keeps more consecutive bytes in one row of one bank.

## 14.7 Reliability: ECC

DRAM bits occasionally flip. Causes include particle strikes, weak cells, and *RowHammer*, where activating one row many times in quick succession disturbs the cells of neighbouring rows. A GPU running a week-long training job, or a physics simulation whose result someone will trust, needs those errors caught.

The standard tool is an **error-correcting code** (ECC). The classic one is **SECDED** (single-error correct, double-error detect): 8 check bits stored with every 64 data bits, a 72-bit code word. It corrects any single flipped bit and detects, without correcting, any two. The storage overhead is 8/64 = 12.5%.

Where the check bits live depends on the memory type:

- **Side-band ECC**: extra chips or extra bits in the interface carry the check bits alongside the data. Server DIMMs are 72 bits wide for this reason, and HBM stacks commonly provide extra bits for ECC.
- **Inline ECC**: GDDR has no spare data pins, so a GPU that wants ECC on GDDR stores the check bits in ordinary DRAM locations. This costs a slice of capacity and of bandwidth (extra accesses for check bits), which is why it is often optional on GDDR cards and switched off on consumer ones.
- **On-die ECC**: DDR5, LPDDR5 and HBM3 chips correct some errors internally before data leaves the chip. This is invisible to the controller and complements, rather than replaces, system ECC.
- **Link protection**: GDDR transfers carry a CRC so that errors on the board wires are detected and the transfer is retried. This protects the wires, not the stored bits.

Data-centre GPUs also count corrected errors, periodically read memory in the background to correct single-bit errors before a second one accumulates (**scrubbing**), and let the driver stop using locations that keep failing.

## 14.8 Memory Compression

If bandwidth is the bottleneck, one way to get more is to move fewer bytes. GPUs compress some data on its way to and from DRAM. The compression here is different from file compression in three ways:

- **It saves bandwidth, not capacity.** Each block keeps its full-size slot in memory, so addresses do not change. Only the number of bytes transferred shrinks.
- **It is lossless.** The data read back is exactly what was written.
- **It works in whole bursts.** DRAM moves data in fixed-size pieces (32 or 64 bytes on GPUs), so compression helps only if it removes whole pieces.

The usual mechanism works on blocks, say 256 bytes, which is eight 32-byte sectors. For every block, a few bits of **metadata** record how many sectors the compressed block occupies. The metadata lives in a separate region of DRAM and is cached on chip next to the L2 or the controller. On a read, the hardware looks up the metadata, fetches only the occupied sectors and decompresses them. On a write of a full block, it compresses, writes the sectors and updates the metadata.

A common algorithm for images is **delta compression**: store one base value and, for every other pixel, a small difference from it. Take an 8 × 8 tile of 32-bit RGBA pixels, which is 256 bytes:

| Tile content | Compressed form | Sectors transferred | Saving |
|---|---|---|---|
| One solid colour (sky, cleared buffer) | base pixel only | 1 of 8 | 8× |
| Smooth gradient | base (4 B) + 63 pixels × 4 channels × 4-bit deltas (126 B) = 130 B | 5 of 8 | 1.6× |
| Noise | incompressible, stored raw | 8 of 8 | none |

Many GPUs also have a "fast clear" state in the metadata: clearing a whole render target just marks every block as "cleared to colour X" without writing the pixels at all.

Compression is most common for render targets and depth buffers ([Chapter 18](18-fixed-function-graphics-hardware.md)), whose tiles are often smooth or uniform. Some GPUs extend it to general compute buffers, for example data full of zeros. The costs are the compressor and decompressor logic, the metadata cache (a metadata miss adds an extra DRAM access), and compatibility: any agent that reads the buffer directly, such as the CPU or a video engine, must either understand the format or have the buffer decompressed first.

## 14.9 Design Notes for Ember

Ember's off-chip memory is the Arty A7-100T board's 256 MiB of DDR3L, a single 16-bit channel. We do not design a DRAM controller ourselves: v1 uses the FPGA vendor's DDR3 controller IP, which already handles the command protocol, timing rules, refresh and calibration described in this chapter. Ember wraps it in `ember_mem_ctrl_wrapper` ([Chapter 29](29-memory-subsystem-rtl.md)). Like most such IP, it lets you choose the order of row, bank and column bits in the address, and its user interface typically runs on a clock derived from the DRAM clock, which the wrapper has to account for.

```mermaid
flowchart LR
    C0["Core 0<br/>I-cache + D-cache"] --> ARB["Round-robin<br/>memory arbiter"]
    C1["Core 1"] --> ARB
    C2["Core 2"] --> ARB
    C3["Core 3"] --> ARB
    ARB --> AU["Atomic unit<br/>(ATOMADD)"]
    AU --> MC["Vendor DDR3 IP<br/>(ember_mem_ctrl_wrapper)"]
    MC --> DRAM["DDR3L, 16-bit<br/>≈ 1.3 GB/s peak"]
```

*Figure 14.6: Ember v1's path to DRAM. All instruction and data traffic from the four cores shares one arbiter, one atomic unit and one 16-bit DDR3L channel.*

The bus runs at roughly 667 MT/s, so peak bandwidth is 16 bits × 0.667 GT/s ÷ 8 ≈ 1.33 GB/s. One DDR3 burst of 8 transfers moves 16 bytes, so one 64-byte Ember cache line is four bursts.

This channel is Ember's bandwidth wall. Peak compute is 6.4 GFLOP/s, so Ember's machine balance is 6.4 / 1.33 ≈ **4.8 FLOP per byte**. A kernel must do about five floating-point operations per byte it brings from DRAM to keep the FPUs busy. Per clock, 1.33 GB/s at 100 MHz is about 13 bytes per cycle for the whole chip, while one coalesced warp load wants 32 bytes. Ember's vector-add kernel ([Chapter 31](31-software-for-our-gpu.md)) moves 12 bytes per FLOP, so it is limited to 1.33 GB/s ÷ 12 B ≈ 111 million elements per second, about 0.11 GFLOP/s, under 2% of peak. In practice, refresh, row switches and turnarounds cut the peak further.

Ember's balance is in fact lower than the big GPUs' in Section 14.1, because a small FPGA design has little compute to feed. The lesson is the same at every scale: reuse data from shared memory and the L1 cache, coalesce accesses so each 64-byte line is fetched once, and treat every DRAM byte as precious. The round-robin arbiter keeps the four cores from starving one another, but it cannot create bandwidth.

## Key Takeaways

- A DRAM cell is one transistor and one capacitor. It leaks, so it needs refresh, and reading it is destructive, so the sense amplifiers must restore it.
- ACTIVATE copies a whole row (1 to 2 KiB per chip) into the row buffer; READ and WRITE move small bursts from it; PRECHARGE closes it. tRCD, CL, tRP and tRAS govern the gaps.
- A row hit costs about CL; a row conflict costs tRP + tRCD + CL, about three times as long. Repeated conflicts in one bank can waste about 90% of the bus.
- Peak bandwidth = bus width × per-pin data rate ÷ 8. GDDR is narrow and fast, HBM is wide and slow (1,024+ bits per stack, lowest energy per bit), LPDDR is low-power and shared with the CPU.
- Memory controllers use deep queues and FR-FCFS scheduling to find row hits, batch writes to avoid bus turnarounds, and interleave and hash addresses across channels and banks so strided access patterns do not pile onto one channel.
- ECC (SECDED: 8 check bits per 64) protects stored data; compression with per-block metadata saves bandwidth, not capacity.
- Ember's 16-bit DDR3L channel gives about 1.3 GB/s against 6.4 GFLOP/s: about 4.8 FLOP per byte are needed to be compute-bound.

## Check Your Understanding

1. Why does reading a DRAM cell destroy its contents, and what puts the value back?
   <details><summary>Answer</summary>

   The cell's capacitor is connected to a bitline whose capacitance is much larger, so its charge spreads out and only moves the bitline voltage slightly. The cell is left drained. The sense amplifier detects the small change, drives the bitline to a full 0 or 1, and because the cell is still connected to the bitline, that full voltage recharges the cell. This restore is why a row must stay open for at least tRAS.

   </details>

2. Using DDR3-1600 11-11-11 timings (tCK = 1.25 ns), how long until the first data arrives for a row hit, a closed bank and a row conflict? How much longer is a conflict than a hit?
   <details><summary>Answer</summary>

   CL = tRCD = tRP = 11 × 1.25 ns = 13.75 ns. Row hit: CL = 13.75 ns. Closed bank: tRCD + CL = 27.5 ns. Row conflict: tRP + tRCD + CL = 41.25 ns, three times a row hit (plus the 5 ns burst in every case).

   </details>

3. A GPU has a 256-bit GDDR6 interface running at 18 Gb/s per pin. Another has four HBM3 stacks at 6.4 Gb/s per pin. What is the peak bandwidth of each?
   <details><summary>Answer</summary>

   GDDR6: 256 × 18 / 8 = 576 GB/s. HBM3: 4 stacks × 1,024 bits = 4,096 bits; 4,096 × 6.4 / 8 = 3,276.8 GB/s, about 3.3 TB/s. HBM wins by using 16 times as many data wires at about a third of the per-pin rate.

   </details>

4. Bank 3 has row 12 open. Reads arrive in this order: P (row 4), Q (row 12), R (row 4), S (row 12). In what order does FR-FCFS serve them, and how many row switches does it need compared with FCFS?
   <details><summary>Answer</summary>

   FR-FCFS first serves the ready row hits in age order: Q, then S (both row 12). Then it serves P, which needs a switch to row 4, and R, now a hit. Order: Q, S, P, R, with one row switch. FCFS serves P, Q, R, S: switch to 4, switch to 12, switch to 4, switch to 12, four switches.

   </details>

5. With the plain mapping in Section 14.6.3 (channel = bits 8 to 6), which channels does a stream of addresses 0, 128, 256, 384, ... use? What fraction of peak bandwidth can it reach if each channel delivers an equal share?
   <details><summary>Answer</summary>

   Address 128k has bits 8 to 6 equal to 2k mod 8, so the stream uses only channels 0, 2, 4 and 6. Half the channels sit idle, so the stream can reach at most 50% of peak. XOR hashing of higher bits into the channel number spreads it over all eight.

   </details>

6. An Ember kernel computes `y[i] = a * x[i] + y[i]` (SAXPY) on FP32 data. Is it compute-bound or bandwidth-bound on Ember, and what is its best possible speed?
   <details><summary>Answer</summary>

   Each element does one FMA (2 FLOP) and moves 12 bytes (load x, load y, store y), so 2/12 ≈ 0.17 FLOP per byte, far below Ember's balance of 4.8. It is bandwidth-bound: 1.33 GB/s ÷ 12 B ≈ 111 million elements per second, about 0.22 GFLOP/s, roughly 3.5% of the 6.4 GFLOP/s peak.

   </details>

## Further Reading

- Bruce Jacob, Spencer W. Ng and David T. Wang, *Memory Systems: Cache, DRAM, Disk*, Morgan Kaufmann, 2007. The standard reference on DRAM organization and controllers.
- Ulrich Drepper, "What Every Programmer Should Know About Memory", 2007. A programmer-oriented tour of DRAM and caches.
- Scott Rixner, William J. Dally, Ujval J. Kapasi, Peter Mattson and John D. Owens, "Memory Access Scheduling", ISCA 2000. The FR-FCFS paper.
- Zhao Zhang, Zhichun Zhu and Xiaodong Zhang, "A Permutation-based Page Interleaving Scheme to Reduce Row-buffer Conflicts and Exploit Data Locality", MICRO 2000.
- Yoongu Kim et al., "Flipping Bits in Memory Without Accessing Them: An Experimental Study of DRAM Disturbance Errors", ISCA 2014. The RowHammer paper.

---

[← Previous: The Load/Store Path and Access Patterns](13-load-store-path.md) · [Index](README.md) · [Next: Virtual Memory and Address Translation →](15-virtual-memory.md)
