# Chapter 21: Chip-Level Organization

> **Part VI: The Whole Chip and System** · [← Previous: Modern Graphics Features](20-modern-graphics-features.md) · [Index](README.md) · [Next: Host Interface and Software Stack →](22-host-interface-and-software-stack.md)

Parts III and IV looked inside a single compute unit and its memory path. A real GPU has dozens or more than a hundred compute units on one die, and they need to be fed with work, connected to memory, and kept from tripping over each other. That takes a layer of organization above the compute unit: clusters that share hardware, an on-chip network that moves requests and data, an L2 cache split into slices, memory controllers along the edge of the die, and a command processor that turns the driver's commands into thousands of workgroups. This chapter is about that layer. It is where a GPU designer decides how the parts are arranged, which numbers grow when the chip gets bigger, and how one design becomes a whole family of products.

**What you'll learn**
- The main blocks of a GPU die and what each one does
- Why compute units are grouped into clusters, and what vendors call those clusters
- Crossbars, rings and meshes as on-chip networks, and their costs
- How the L2 cache is sliced per memory channel and how addresses are hashed across slices
- How the command processor and work distributor hand workgroups to compute units
- How one architecture is scaled up and down into product tiers

---

## 21.1 The whole die at a glance

Start with the question "what has to be on the chip besides the compute units?" Follow one kernel launch and one memory load and the list writes itself:

1. Commands arrive from the CPU over a bus. Something has to terminate that bus: the **host interface**.
2. Commands are not workgroups yet. Something has to read them, keep track of state, and start the kernel: the **command processor**.
3. A kernel launch is one command that means "run 10,000 workgroups" (a workgroup is a thread block in CUDA, a threadgroup in Metal). Something has to split it and decide which compute unit runs which workgroup: the **work distributor**.
4. Compute units (SMs on NVIDIA, CUs on AMD, Xe-cores on Intel) execute the workgroups. Graphics work also needs rasterizers and geometry hardware near them (Chapters 17 and 18).
5. A load that misses in a compute unit's L1 cache has to travel to the shared **L2 cache**. The wires and switches that carry it form the **on-chip network**.
6. An L2 miss goes to a **memory controller**, which drives the off-chip DRAM (Chapter 14).
7. Around all this sit engines that are not part of the compute path: **copy engines** that move bulk data, **video** encode/decode blocks, the **display engine** that sends finished images to the monitor, and a small controller for **power and clocks** (Chapter 24).

Figure 21.1 puts these blocks on one die.

![Figure 21.1: Block diagram of a generic GPU chip](images/ch21-full-chip.svg)

*Figure 21.1: A generic GPU chip. Work flows from the top (host interface, command processor, work distributor) into clusters of compute units; memory traffic flows down through the crossbar to L2 slices, memory controllers and DRAM. Sizes are illustrative: real chips have 2 to 12 or more clusters and dozens of L2 slices.*

Keep two flows apart. **Control flow** runs across the top and down into the clusters: a launch packet is tens of bytes, but every microsecond spent starting a kernel leaves the compute units idle. **Data flow** runs from the clusters down to L2 and DRAM and back, at several terabytes per second on a large GPU. Data flow dominates area, wiring and power, so most of this chapter is about it.

## 21.2 Clusters: grouping compute units

### 21.2.1 Why not connect every compute unit directly?

Suppose a chip has 128 compute units (CUs). We could connect each CU directly to the on-chip network and give each its own rasterizer, its own path to the work distributor, and so on. Three problems appear:

- **Fixed-function hardware is expensive and does not need to be per-CU.** A rasterizer that turns triangles into pixels (Chapter 18) can feed several CUs. One per CU wastes area; one per chip is a bottleneck. One per group of CUs is the sweet spot.
- **Wires are expensive.** A network with 128 ports is much bigger than a network with 8 ports, each of which serves 16 CUs through a small local network (Section 21.3).
- **Replication and repair need a unit.** Designers lay out one group of CUs and copy it. Manufacturing defects can then be handled by switching off a whole group (Section 21.7).

So GPUs are built hierarchically. A **cluster** is a group of compute units that share fixed-function hardware, a connection to the global network, and often some local caches. Clusters are the unit the chip is built from and the unit that is scaled when a bigger chip is needed.

### 21.2.2 What the vendors call them

| Level | Generic term (this book) | NVIDIA | AMD (RDNA) | Intel (Xe graphics) |
|---|---|---|---|---|
| Top-level group | cluster | GPC (Graphics Processing Cluster) | Shader Engine | Render slice |
| Middle group | (sub-cluster) | TPC (Texture Processing Cluster), 2 SMs | Shader Array; WGP (Workgroup Processor) = 2 CUs | none at this level |
| Core | compute unit | SM (Streaming Multiprocessor) | CU (Compute Unit) | Xe-core |
| Shared fixed-function per top-level group | raster, geometry, pixel output | raster engine and related units per GPC | rasterizer, primitive unit, render backends per Shader Engine or Array | geometry, rasterizer and pixel back end per slice |

The exact split of fixed-function work between levels changes from generation to generation, so treat the last row as a rough guide. Some concrete counts, all for full dies:

- NVIDIA GA102 (used in the GeForce RTX 3090 Ti): 7 GPCs × 6 TPCs × 2 SMs = 84 SMs.
- NVIDIA AD102 (RTX 4090 family): 12 GPCs × 6 TPCs × 2 SMs = 144 SMs.
- AMD Navi 21 (Radeon RX 6900 XT): 80 CUs, paired into 40 WGPs.
- Intel ACM-G10 (Arc A770): 8 render slices × 4 Xe-cores = 32 Xe-cores.

Apple and Arm publish less about their cluster structure, so this book does not state it. The idea is the same everywhere: a two- or three-level tree of compute units.

### 21.2.3 What a cluster contains

A cluster typically holds a handful of compute units (4 to 20 is common), the graphics hardware they share (geometry handling, a rasterizer, often pixel output units; Chapters 17 and 18), a local network that merges the CUs' memory traffic into one or a few global network ports, and sometimes a shared cache level. AMD's RDNA, for example, adds an L1 cache shared by each Shader Array, between the per-CU L0 caches and the global L2. Compute-only data-center chips keep clusters too, because the cluster is also the unit of layout, of network ports and of yield repair.

## 21.3 The on-chip network

### 21.3.1 What travels on it

The on-chip network (often called the **NoC**, network-on-chip) carries read requests (small: an address, a size and an ID, roughly 8 to 16 bytes), read responses (large: a cache line or sector of 32 to 128 bytes), writes (large going down, a small acknowledgement coming back), atomics (Chapter 16), and control traffic such as cache invalidations.

Two consequences follow. First, traffic is asymmetric: in a read-heavy kernel the L2-to-CU direction carries several times more bytes, so the response network is often built wider. Second, requests and responses travel on **separate networks** (or separate virtual channels). If they shared buffers, a network full of requests could block the responses that would free those buffers, and the chip would deadlock. This is called protocol deadlock, and separating message classes is the standard cure.

### 21.3.2 Three topologies

A **topology** is the shape of the network: which nodes have direct links to which. Figure 21.2 compares the three you will meet most often.

![Figure 21.2: Crossbar, ring and 2D mesh on-chip networks](images/ch21-noc-topologies.svg)

*Figure 21.2: Three ways to connect clusters (C) to L2 slices (L2). A crossbar has a switch at every crossing; a ring passes messages from stop to stop; a mesh routes them across a grid.*

**Crossbar.** Every input has a path to every output, with a switch at each crossing. Any cluster reaches any L2 slice in one step, and many pairs talk at once as long as no two inputs want the same output in the same cycle; when they do, an **arbiter** at that output picks one and the others wait. Wires and switches grow as inputs × outputs: 8 clusters to 16 slices needs 128 crosspoints, but 128 CUs to 64 slices would need 8,192, each as wide as a data path. That is why the crossbar's ports are clusters, not individual CUs.

**Ring.** Each stop connects only to its two neighbours, and a message hops from stop to stop. Rings are cheap and easy to lay out, but every message shares the same links, and with N stops and traffic in both directions the average trip is about N/4 hops. Intel's client CPUs since Sandy Bridge have used a ring to join CPU cores, last-level-cache slices and the integrated GPU.

**2D mesh.** Stops sit on a grid, each with a small **router** that links to up to four neighbours. Distance grows only as about $\sqrt{N}$, and total bandwidth grows with the number of links, so meshes scale to many stops. The price is a router at every stop (buffers, arbitration, routing logic) and a few cycles of latency per hop. Many-core CPUs use meshes; Intel's Xeon Scalable processors have used one since the Skylake-SP generation.

| | Crossbar | Ring | 2D mesh |
|---|---|---|---|
| Hops between any two nodes | 1 | up to N/2 (about N/4 average, bidirectional) | up to about 2$\sqrt{N}$ |
| Cost growth | inputs × outputs | linear in N | linear in N, but each router is sizeable |
| Bandwidth under all-to-all traffic | very high | limited by shared links | good, grows with N |
| Latency | lowest | grows with N | grows with $\sqrt{N}$ |
| Typical use | GPU clusters to L2 slices | CPU core/cache rings, small SoCs | many-core CPUs, large SoCs |

### 21.3.3 What GPUs actually do

GPUs have a few dozen high-bandwidth endpoints at the top level and traffic that is close to all-to-all (any CU may touch any address, and addresses are spread over all slices on purpose). That favours crossbars. In practice large GPUs build a **hierarchy**: a small local crossbar or bus inside each cluster, and a large crossbar between clusters and L2 slices. Very large dies may split the L2 into two halves, each wired to the clusters nearest to it, with a link between the halves. NVIDIA's A100, for example, divides its L2 into two partitions, each caching data for the GPCs directly connected to it, with hardware coherence keeping the two partitions consistent. The result is a non-uniform L2: data in the near half is reached faster than data in the far half.

Some numbers give a feel for the scale. Suppose a chip has 64 CUs at 2 GHz and each CU can accept 64 bytes per cycle from L2 (illustrative but typical in order of magnitude). The peak demand is

$$64 \times 64\ \text{B} \times 2 \times 10^9\ \text{/s} \approx 8\ \text{TB/s},$$

about ten times what an 800 GB/s GDDR memory system can deliver. That gap is the point: the L2 and the network must supply many times DRAM bandwidth, because a good kernel gets most of its data from L2 hits (Chapter 11). The network is one of the largest and most power-hungry structures on the die.

## 21.4 The L2: one cache, many slices

### 21.4.1 Why slice the L2?

A single monolithic L2 of 32 MB with one port would be useless: it could serve one request per cycle for a chip that issues dozens per cycle. So the L2 is split into **slices** (also called banks or partitions), each with its own tags, data arrays, miss handling and port on the network. Each slice serves a fixed part of the address space.

Three good things follow from slicing by address:

1. **Bandwidth adds up.** 32 slices each serving 64 bytes per cycle give 2 KB per cycle in total.
2. **Each slice sits in front of one memory channel.** If slice addresses are chosen to match channel addresses, an L2 miss goes straight down to the controller below it. No second network is needed between L2 and DRAM. Figure 21.1 shows two slices per memory controller.
3. **No coherence between slices.** Every address has exactly one home slice, so there is never more than one L2 copy of a line. Slices never need to talk to each other to stay consistent. (Split-L2 designs such as the A100's, where both halves may cache a line, are the exception and need coherence between the halves. Coherence between the many L1s is a separate story; see Chapter 12.)

### 21.4.2 Picking the slice: interleaving and hashing

The function from address to slice is called the **interleaving** or **slice hash**. The simplest choice uses a few address bits directly. With 8 slices and a 256-byte interleave granularity, bits [7:0] pick a byte inside a 256-byte chunk and bits [10:8] pick the slice. Consecutive 256-byte chunks go to slices 0, 1, 2, ... 7, 0, 1, ... and a large linear array is spread evenly.

The trouble is strides. Many programs access memory with a fixed stride that is a power of two: one column of a 512 × 512 matrix of floats has a stride of 2,048 bytes. With the simple mapping, address $k \times 2048$ always has bits [10:8] = 0, so every access lands in slice 0. One slice does all the work while seven sit idle, and L2 bandwidth drops to one eighth. On older GPUs this effect had a name, **partition camping**, and programmers had to pad their arrays to avoid it.

The fix is to mix higher address bits into the slice choice, usually with XOR:

$$\text{slice} = a[10{:}8] \oplus a[13{:}11] \oplus a[16{:}14]$$

Now a change in any of the higher bits also changes the slice. Figure 21.3 shows the effect on the strided pattern.

![Figure 21.3: Simple versus XOR-hashed slice selection for a 2,048-byte stride](images/ch21-l2-hashing.svg)

*Figure 21.3: Sixteen accesses with a 2,048-byte stride. Simple bit selection sends all of them to slice 0. XOR hashing spreads them two per slice. Field positions and widths are illustrative.*

Work through two of them by hand. Request 1 is at address 0x0800: bits [10:8] = 0, bits [13:11] = 1, bits [16:14] = 0, so slice = 0 ⊕ 1 ⊕ 0 = 1. Request 9 is at 0x4800: bits [10:8] = 0, bits [13:11] = 1, bits [16:14] = 1, so slice = 0 ⊕ 1 ⊕ 1 = 0.

The hash is cheap (a few XOR gates per slice bit) and it keeps an important property: every address still has exactly one home slice. Real hashes are more elaborate, are usually not published, and are tuned against common access patterns. The same idea applies one level down, where address bits are hashed across DRAM banks (Chapter 14).

### 21.4.3 Granularity trade-offs

Small interleave chunks (say 256 bytes) spread even small arrays over all slices. Large chunks (say 4 KB) keep a DRAM page in one channel, which helps the memory controller keep rows open (Chapter 14) and makes partitioning the chip easier (Chapter 22). Designs often use a moderate granularity and hash the bits above it. A subtle case appears when the number of slices is not a power of two, for example 12 memory channels, or 10 after two are disabled (Section 21.7). Then the mapping needs a modulo-like function rather than a few bits, which is more expensive to compute and harder to make uniform.

## 21.5 The command processor and workgroup dispatch

### 21.5.1 The command processor

The **command processor** (CP) is the front door for work. It reads a stream of **command packets** that the driver has written into memory (Chapter 22 describes how they get there). Typical packets say: set this register state, wait until this memory location reaches this value, copy this buffer, launch this kernel with this grid size, write this value to this address when everything before is done.

The CP is usually a small programmable processor running vendor firmware (sometimes called microcode), not pure hardwired logic. Firmware lets the vendor fix bugs, add packet types and change scheduling policy after the chip is built. Modern GPUs have several command processors or several hardware queues, so independent streams of work (graphics, compute, copies) can proceed at the same time. AMD calls its compute queue front ends Asynchronous Compute Engines (ACEs); NVIDIA's whitepapers call its global work-distribution block the GigaThread engine. Chapter 22 covers queues and their scheduling.

### 21.5.2 The work distributor

When the CP meets a dispatch packet, it hands the grid to the **work distributor** (also called the workgroup dispatcher). The distributor walks through workgroup IDs 0, 1, 2, ... and for each one finds a compute unit with enough free resources to hold it:

- enough free **registers** (threads × registers per thread),
- enough free **shared memory** (bytes per workgroup),
- enough free **warp slots** (warps per workgroup),
- and, on some designs, a free workgroup slot or barrier unit.

A worked example with illustrative numbers. Each CU has 65,536 32-bit registers, 64 KiB of shared memory and 32 warp slots of 32 threads. A kernel uses 256 threads per workgroup (8 warps), 40 registers per thread and 12 KiB of shared memory per workgroup.

| Resource | Per workgroup | Per CU | Workgroups that fit |
|---|---|---|---|
| Registers | 256 × 40 = 10,240 | 65,536 | 6 |
| Shared memory | 12 KiB | 64 KiB | 5 |
| Warp slots | 8 | 32 | 4 |

The smallest wins: 4 workgroups per CU. A 40-CU chip holds 160 workgroups at once. A grid of 1,000 workgroups therefore runs in $1000 / 160 = 6.25$ "waves", and the last wave fills only a quarter of the machine. This **tail effect** is one reason the same kernel can run faster with a slightly different grid size. The per-CU limits are exactly the occupancy limits from Chapter 6, enforced in hardware by the distributor.

When a CU accepts a workgroup, it allocates the registers and shared memory, creates the warps with their starting PC, and sets the special registers that hold the workgroup ID and thread IDs. When the last warp of a workgroup exits, the CU frees those resources and tells the distributor, which can now place another workgroup there.

```mermaid
sequenceDiagram
    participant Q as Queue in memory
    participant CP as Command processor
    participant WD as Work distributor
    participant CU as Compute unit
    participant M as L2 and memory
    CP->>Q: fetch next packet (doorbell said there is work)
    Q-->>CP: DISPATCH: kernel address, grid size, workgroup size, resources
    CP->>WD: start grid of N workgroups
    loop until all N workgroups are placed
        WD->>WD: find a CU with free registers, shared memory, warp slots
        WD->>CU: workgroup ID and launch state
        CU->>CU: allocate resources, create warps
        CU-->>WD: workgroup finished, resources freed
    end
    WD-->>CP: grid complete
    CP->>M: write back caches if required, then write fence value
    CP-->>Q: advance read pointer, raise interrupt if requested
```

*Figure 21.4: One kernel dispatch inside the chip. In reality many workgroups are in flight at once; the loop shows the life of one placement.*

### 21.5.3 Rules that fall out of dispatch

Several programming-model rules exist because of how distribution works:

- **Workgroups may run in any order and on any CU.** The distributor places them wherever space appears. A kernel that assumes workgroup 5 runs after workgroup 4 is wrong.
- **Workgroups must not wait for each other.** If workgroup 0 spins waiting for a flag set by workgroup 999, and workgroup 999 cannot start until workgroup 0 finishes and frees its slot, the GPU hangs. APIs that allow grid-wide synchronization (for example CUDA's cooperative launch) first check that the whole grid fits on the machine at once.
- **Dispatch rate matters for tiny workgroups.** The distributor places only so many workgroups per cycle, so millions of short 32-thread workgroups can be limited by dispatch rather than by math or memory.

For graphics, the front end does more: it distributes draw calls, vertices and primitives, and it splits the screen into tiles assigned to different clusters' rasterizers, so that each pixel is owned by exactly one cluster's pixel hardware (Chapters 17 to 19). The principle is the same: split the work so every cluster stays busy.

## 21.6 The rest of the die

A GPU die also carries blocks that are easy to forget:

- **Copy engines** (DMA engines) move data between host and GPU memory without using compute units, so uploads, downloads and kernels can overlap (Chapter 22).
- **Video engines** decode and encode formats such as H.264, HEVC and AV1 in fixed-function hardware, far more efficiently than shaders could.
- The **display engine** reads finished frames and sends them over HDMI or DisplayPort. It must never miss a deadline, so it gets high priority in the memory system.
- **Power, clock and security controllers** are small embedded processors that manage voltage and frequency (Chapter 24), boot the chip and check firmware signatures.

One physical constraint shapes the floor plan: the physical drivers (PHYs) for memory and PCIe are usually placed along the **edge of the die**. A wide GDDR interface can use up most of that edge (the "shoreline" or "beachfront" problem); a 384-bit bus needs room for twelve 32-bit channels. This is one reason big GPUs are big, and one reason the largest chips use HBM, whose much denser connections run through a silicon interposer (Chapters 14 and 23).

## 21.7 Scaling a design up and down

### 21.7.1 A parameterized architecture

Vendors do not design each product from scratch. They design an architecture whose key numbers are parameters: clusters per chip, CUs per cluster, L2 slices and capacity, memory channels and bus width, and copies of each engine.

The parameters are not independent. The ratio of compute to memory bandwidth should stay roughly constant across a product family; otherwise the big chips spend their time waiting on memory while the small ones leave bandwidth unused (the roofline model in Chapter 25 makes this precise). If you double the clusters, you need roughly twice the L2 bandwidth (more slices), more network ports, and more DRAM bandwidth.

NVIDIA's Ada generation shows the pattern: the same architecture was built as several different dies (AD102, AD103, AD104, AD106, AD107), each with a different number of GPCs and a different memory bus width.

### 21.7.2 Fusing off clusters

The second tool is to sell one die as several products by switching parts of it off. Each chip is tested after manufacture. If a defect lands in one cluster, that cluster can be disabled with on-chip **fuses** (one-time programmable bits, burned at test time) and the chip sold as a lower model instead of being thrown away. This is called **harvesting** or salvage. The same mechanism lets a vendor deliberately disable working clusters or memory channels to make a cheaper product from the same die.

![Figure 21.5: One die design sold in several configurations](images/ch21-product-tiers.svg)

*Figure 21.5: Product tiers. Die A is sold full, with a defective cluster fused off, or cut down further for a lower price point. Die B is a separate, smaller design from the same architecture.*

Real examples:

- GA102 has 84 SMs. The RTX 3090 Ti uses all 84, the RTX 3090 enables 82, and the RTX 3080 enables 68 SMs and 10 of the 12 32-bit memory controllers (a 320-bit bus instead of 384-bit). The RTX 3080 also has 5 MB of L2 instead of 6 MB, because L2 slices are attached to the memory controllers.
- AD102 has 144 SMs and 96 MB of L2. The RTX 4090 enables 128 SMs and 72 MB of L2.
- NVIDIA's A100 enables 108 of the 128 SMs on its GA100 die, and the H100 SXM5 enables 132 of the 144 SMs on GH100.

Data-center parts are often cut down even when the die is perfect, because the price of a large die makes yield so important (Chapter 23 works through the numbers).

Fusing has to be designed in from the start. The work distributor must skip disabled clusters; the slice hash must handle a reduced, possibly non-power-of-two, number of slices and channels; each cluster must be isolatable so a defective one cannot disturb the rest; and drivers must discover the enabled units from read-only configuration registers rather than from the product name. That last habit is worth copying in any design.

## 21.8 Design Notes for Ember

Ember v1 (Part VII) is a deliberately flat chip. Its four cores (`NUM_CORES` in `ember_pkg`) are not grouped into clusters, and there is no fixed-function graphics hardware to share. The role of the command processor and work distributor is played by one small block, `ember_dispatcher`. There are no command packets: the host writes the launch parameters into control registers and sets START, and the dispatcher hands workgroups 0 to NUM_WG − 1 to idle cores, one workgroup per core at a time. Its resource check is trivial. Every legal workgroup (8 to 64 threads) fits in one core's 8 warp slots, registers are a fixed 32 per thread, and the whole 16 KiB of shared memory belongs to the single resident workgroup. The tail effect from Section 21.5 still applies: a grid of 5 workgroups on 4 cores runs in two rounds, and the second round uses one core.

Ember's "network" is the simplest possible one: `ember_mem_arbiter`, a round-robin arbiter that merges eight requesters (each core's instruction cache and data cache) into one stream. That stream passes through `ember_atomic_unit` and then to the single DRAM controller (`ember_mem_ctrl_wrapper`). There is no L2 in v1, so there are no slices and no hash. With one 16-bit DDR3 channel of roughly 1.3 GB/s, a slice hash would have nothing to spread across.

The balance argument from Section 21.7 applies directly. Ember's peak is 6.4 GFLOP/s against about 1.3 GB/s, so a kernel needs about 5 FLOPs per byte of DRAM traffic to be compute-bound. Raising `NUM_CORES` to 8 on a bigger FPGA doubles the compute but not the bandwidth. The CONFIG register (offset 0x20) reports the core count, warp size and warps per core, so software already adapts to the parameters as Section 21.7.2 recommends. Clusters, a sliced L2 with a crossbar, and multiple memory channels are v2+ extensions discussed in [Chapter 33](33-toward-silicon.md).

## Key Takeaways

- A GPU die is a hierarchy: compute units are grouped into clusters (GPC, Shader Engine, render slice), clusters connect through an on-chip network to L2 slices, and L2 slices sit in front of memory controllers.
- Clusters exist to share fixed-function hardware, reduce network ports, and give a unit for layout and for disabling defects.
- Crossbars give one-hop, high-bandwidth connections but cost grows as inputs × outputs; rings are cheap but share links; meshes scale to many nodes at the cost of routers. GPUs mostly use hierarchical crossbars.
- The L2 is sliced by address. Each address has one home slice, so bandwidth adds up, misses go straight to the channel below, and slices need no coherence among themselves.
- XOR-based address hashing spreads power-of-two strides across slices and channels, avoiding hot spots such as partition camping.
- The command processor parses packets; the work distributor places workgroups on CUs that have free registers, shared memory and warp slots, which is where occupancy limits are enforced.
- One architecture becomes a product family through different die sizes and by fusing off clusters and memory channels, which also recovers dies with defects.

## Check Your Understanding

1. Why do GPUs put the rasterizer in each cluster rather than one per compute unit or one per chip?
   <details><summary>Answer</summary>

   One per compute unit would waste area, because one rasterizer can generate pixels faster than a single CU can shade them. One per chip would be a bottleneck and would need long wires to every CU. One per cluster matches rasterizer throughput to the shading capacity of a group of CUs and keeps the traffic between them local.

   </details>

2. A design connects 16 clusters to 32 L2 slices with a crossbar. How many crosspoints does it need? If it used a bidirectional ring of 48 stops instead, about how many hops would an average message travel?
   <details><summary>Answer</summary>

   The crossbar needs 16 × 32 = 512 crosspoints, each as wide as the data path. A bidirectional ring with 48 stops has an average trip of about 48 / 4 = 12 hops. Each hop adds latency, and all messages share the ring's links, so the ring is far cheaper but much slower under heavy all-to-all traffic.

   </details>

3. A chip has 16 L2 slices with a 256-byte interleave, and the slice is chosen as `addr[11:8]` with no hashing. A kernel reads one float from each row of a large matrix whose rows are 4,096 bytes long. What happens, and how does an XOR hash help?
   <details><summary>Answer</summary>

   The stride is 4,096 = 16 × 256 bytes, so every access has the same bits [11:8] and hits the same slice. One slice serves all requests and the other 15 are idle, a 16× loss of L2 bandwidth. XORing higher bits (for example `addr[15:12]`) into the slice number makes consecutive rows land in different slices, spreading the load across all 16.

   </details>

4. A compute unit has 65,536 registers, 96 KiB of shared memory and 48 warp slots (warp size 32). A kernel uses 128 threads per workgroup, 64 registers per thread and 20 KiB of shared memory per workgroup. How many workgroups fit on one CU, and which resource limits it?
   <details><summary>Answer</summary>

   Registers: 128 × 64 = 8,192 per workgroup, so 65,536 / 8,192 = 8. Shared memory: 96 / 20 = 4.8, so 4. Warp slots: 4 warps per workgroup, so 48 / 4 = 12. The limit is 4 workgroups per CU, set by shared memory.

   </details>

5. The RTX 3080 enables 10 of GA102's 12 32-bit memory controllers and has 5 MB of L2 instead of 6 MB. Explain why both numbers drop together, and estimate the bandwidth loss in percent at the same memory speed.
   <details><summary>Answer</summary>

   The L2 is sliced per memory channel, and each controller has its slices attached. Disabling two controllers also removes their slices, so L2 capacity drops by 2/12 (6 MB to 5 MB). At the same data rate per pin, bandwidth drops by the same fraction, 2/12 ≈ 17% (a 320-bit bus instead of 384-bit).

   </details>

6. Why do L2 slices not need a coherence protocol among themselves, when the L1 caches in different CUs do have a coherence problem?
   <details><summary>Answer</summary>

   In a sliced L2, every address maps to exactly one slice, its home slice, so there is at most one L2 copy of any line. The L1s are private to each CU, and any number of them can hold copies of the same line, which is why L1 copies can become stale and need invalidation rules (Chapter 12).

   </details>

## Further Reading

- Tor M. Aamodt, Wilson Wai Lun Fung and Timothy G. Rogers, *General-Purpose Graphics Processor Architectures*, Synthesis Lectures on Computer Architecture, Morgan & Claypool, 2018.
- William J. Dally and Brian Towles, *Principles and Practices of Interconnection Networks*, Morgan Kaufmann, 2004. The standard text on topologies, routing and flow control.
- NVIDIA, *NVIDIA A100 Tensor Core GPU Architecture* whitepaper, 2020, and *NVIDIA Ampere GA102 GPU Architecture* whitepaper, 2020. Full-chip block diagrams with GPCs, TPCs and L2 organization.
- AMD, *Introducing RDNA Architecture* whitepaper, 2019. Shader Engines, Shader Arrays, WGPs and the cache hierarchy.
- Greg Ruetsch and Paulius Micikevicius, *Optimizing Matrix Transpose in CUDA*, NVIDIA, 2009. A practical account of partition camping.

---

[← Previous: Modern Graphics Features](20-modern-graphics-features.md) · [Index](README.md) · [Next: Host Interface and Software Stack →](22-host-interface-and-software-stack.md)
