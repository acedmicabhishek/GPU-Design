# Chapter 23: Scaling Out

> **Part VI: The Whole Chip and System** · [← Previous: Host Interface and Software Stack](22-host-interface-and-software-stack.md) · [Index](README.md) · [Next: Power, Clocks and Thermals →](24-power-clocks-thermals.md)

There is a limit to how big one GPU die can be, and a limit to how much memory can sit next to it. The largest workloads, above all training large neural networks, blow past both. The answer has two halves. Outside the package, connect many GPUs with fast links and switches, and give software efficient ways to combine their results. Inside the package, build one "GPU" out of several smaller dies joined by advanced packaging. This chapter covers both: GPU-to-GPU links and topologies, collective operations such as all-reduce and what they cost, CXL, and chiplets, including the yield arithmetic that makes them attractive.

**What you'll learn**
- Why workloads outgrow one GPU, and the difference between scale-up and scale-out
- PCIe peer-to-peer versus dedicated GPU links (NVLink, Infinity Fabric) and switched GPU fabrics
- Collective operations, and how ring all-reduce achieves near-optimal bandwidth
- What CXL is and what it is used for
- 2.5D interposers, silicon bridges, 3D stacking and HBM, and how real GPUs use them
- Why chiplets improve yield and cost, worked through with a defect-density example

---

## 23.1 Why one GPU is not enough

### 23.1.1 Three limits

**Memory capacity.** A model with 70 billion parameters stored in 16-bit format needs 140 GB just for its weights, more than the 80 GB on an NVIDIA H100. Training needs far more. With mixed-precision training and the Adam optimizer, a commonly used estimate is 16 bytes per parameter (weights, gradients and optimizer state), so the same model needs about 1.1 TB before counting activations.

**Compute time.** Suppose a training run needs $10^{24}$ floating-point operations and one GPU sustains $4 \times 10^{14}$ FLOP/s (40% of a $10^{15}$ FLOP/s peak; illustrative numbers). One GPU would take $2.5 \times 10^9$ s, about 79 years. Ten thousand GPUs, if they scaled perfectly, would take about 2.9 days.

**Die size.** A chip is printed by exposing a mask through a lithography **reticle**, whose maximum field is about 26 mm × 33 mm, roughly 858 mm². The biggest GPUs are already close: NVIDIA's GA100 is about 826 mm² and GH100 about 814 mm². A bigger single die is not an option, and yield falls steeply with die size well before that limit (Section 23.6).

Graphics has used multiple GPUs too: NVIDIA SLI and AMD CrossFire split frames between cards, typically by rendering alternate frames on alternate GPUs. These schemes have largely disappeared from consumer products, because frame pacing and synchronization were hard to get right. Today multi-GPU systems are mostly a compute story.

### 23.1.2 Scale-up and scale-out

Systems use two levels of connection:

- **Scale-up:** a group of GPUs joined by very fast links, usually within one server or one rack. GPUs in this domain can often read and write each other's memory with ordinary loads, stores and atomics.
- **Scale-out:** many such groups joined by a data-center network such as InfiniBand or Ethernet with RDMA (remote direct memory access). Bandwidth per GPU is several times lower and latency higher, and communication goes through explicit network messages.

How work is split decides how much traffic each level carries:

| Strategy | What is split | Communication | Usually placed on |
|---|---|---|---|
| Data parallel | the batch of inputs; each GPU holds a full model copy | all-reduce of gradients once per step | scale-out (it tolerates lower bandwidth) |
| Tensor (model) parallel | each layer's matrices across GPUs | all-reduce or all-gather inside every layer | scale-up (needs the highest bandwidth) |
| Pipeline parallel | consecutive layers on different GPUs | activations passed GPU to GPU | either |
| Expert parallel | the "experts" of a mixture-of-experts model | all-to-all exchange of tokens | scale-up when possible |

## 23.2 Connecting GPUs

### 23.2.1 PCIe and peer-to-peer

The simplest multi-GPU system plugs several cards into PCIe slots. By default, data moving from GPU 0 to GPU 1 is copied into host memory and then out again, crossing PCIe twice and using CPU memory bandwidth. **Peer-to-peer** (P2P) transfers remove the detour: GPU 0's copy engine writes directly into GPU 1's VRAM BAR window (Chapter 22). When both GPUs sit under the same **PCIe switch**, the traffic never reaches the CPU. When it has to pass through the CPU's root complex, P2P may be slower or unsupported, depending on the platform.

The same idea connects GPUs to the network. A network card that can read and write GPU memory directly avoids staging data in host memory; NVIDIA calls this GPUDirect RDMA, and AMD's ROCm supports the equivalent.

P2P over PCIe is limited by PCIe itself, about 63 GB/s per direction for PCIe 5.0 x16, and the GPUs below one switch share its upstream bandwidth.

### 23.2.2 Dedicated GPU-to-GPU links

Vendors therefore add links designed only for GPU-to-GPU traffic. They use many high-speed serial lanes, carry the GPU's own memory transactions (reads, writes, atomics) so a GPU can access a peer's memory through its virtual address space, and are tuned for bandwidth over reach.

**NVLink** (NVIDIA) is the best-documented example. Total bandwidth per GPU, counting both directions, over the generations:

| GPU | NVLink generation | Links per GPU | Total bandwidth per GPU |
|---|---|---|---|
| P100 | 1 | 4 | 160 GB/s |
| V100 | 2 | 6 | 300 GB/s |
| A100 | 3 | 12 | 600 GB/s |
| H100 | 4 | 18 | 900 GB/s |
| B200 | 5 | 18 | 1.8 TB/s |

For comparison, PCIe 5.0 x16 gives about 128 GB/s counting both directions. That gap is why tensor parallelism stays inside an NVLink domain.

**Infinity Fabric** is AMD's family of coherent interconnects, used both between dies inside a package and between packages. AMD's MI250X joins its two compute dies with Infinity Fabric, and MI300X-based servers connect eight GPUs all-to-all with Infinity Fabric links. Other designs take different routes: Intel's Gaudi accelerators integrate standard Ethernet ports (with RDMA over Converged Ethernet) on the chip and use them for both scale-up and scale-out, and an industry consortium is standardizing an open accelerator link called **UALink** (Ultra Accelerator Link).

### 23.2.3 Topologies and switches

With a few GPUs, each can have a direct link to every other. With more, the links run out: a GPU with 18 links cannot connect directly to 71 peers. The answer is a **switch**, a chip whose only job is to forward link traffic. NVIDIA's NVSwitch connects every GPU in a server (and, in the GB200 NVL72 system, 72 GPUs across a rack) so any GPU reaches any other at full link bandwidth.

![Figure 23.1: Three multi-GPU topologies](images/ch23-multi-gpu-topologies.svg)

*Figure 23.1: A PCIe tree with peer-to-peer through a switch; direct GPU-to-GPU links; and a switched GPU fabric in which every GPU connects to every switch.*

| | PCIe peer-to-peer | Direct GPU links | Switched GPU fabric | Data-center network |
|---|---|---|---|---|
| Per-GPU bandwidth | tens of GB/s | hundreds of GB/s | hundreds of GB/s to TB/s | tens of GB/s |
| Access style | DMA copies; loads/stores through BARs | loads, stores, atomics, DMA | loads, stores, atomics, DMA | messages (RDMA) |
| Reach | one server | one server | one server to one rack | whole data center |
| Scales to | a few GPUs | about 8 GPUs (fully connected) | tens of GPUs | many thousands of GPUs |

The idea is the same as the on-chip networks of Chapter 21, one level up. A fully connected set of GPUs is like a crossbar of point-to-point wires; a switched fabric adds a hop but lets the port count grow; and large clusters use multi-tier switch networks.

## 23.3 Collective operations

### 23.3.1 The vocabulary

Multi-GPU programs communicate mostly through a handful of **collective operations**, in which all GPUs in a group take part:

| Collective | Before | After |
|---|---|---|
| Broadcast | one GPU has data X | every GPU has X |
| Reduce | GPU $i$ has $X_i$ | one GPU has $\sum_i X_i$ |
| All-reduce | GPU $i$ has $X_i$ | every GPU has $\sum_i X_i$ |
| Reduce-scatter | GPU $i$ has $X_i$, split into N chunks | GPU $i$ has chunk $i$ of $\sum X$ |
| All-gather | GPU $i$ has chunk $i$ | every GPU has all chunks |
| All-to-all | GPU $i$ has a piece for every GPU $j$ | each GPU $j$ has the pieces addressed to it |

The libraries that implement them are NCCL (NVIDIA), RCCL (AMD's counterpart), oneCCL (Intel) and, for general HPC, MPI. They pick algorithms based on message size and topology.

Data-parallel training is the classic case. Every GPU computes gradients on its own part of the batch; before the weight update, the gradients must be summed across all GPUs and the sum given back to every GPU. That is one all-reduce of the whole gradient, every step.

### 23.3.2 The naive way and its cost

Let each of N GPUs hold S bytes, and let each GPU's link carry B bytes per second in each direction. The obvious method is to send everything to GPU 0, add, and broadcast the result. GPU 0 must receive $(N-1)S$ bytes and then send $(N-1)S$ bytes. With S = 1 GB, N = 8 and B = 100 GB/s, that is 70 ms in and 70 ms out: 140 ms, while seven links sit mostly idle. The cost grows linearly with N.

### 23.3.3 Ring all-reduce

Arrange the GPUs in a logical ring, where each sends only to its right-hand neighbour and receives only from its left. Split each GPU's data into N chunks of S/N bytes.

1. **Reduce-scatter (N − 1 steps).** In each step, every GPU sends one chunk to its neighbour, which adds it to its own copy of that chunk. The chunk index each GPU sends rotates by one each step. After N − 1 steps, every GPU holds one chunk that contains the full sum from all GPUs.
2. **All-gather (N − 1 steps).** The finished chunks travel around the ring, each GPU copying instead of adding, until every GPU has all N finished chunks.

![Figure 23.2: Ring all-reduce on four GPUs](images/ch23-ring-allreduce.svg)

*Figure 23.2: Ring all-reduce with N = 4. After reduce-scatter, GPU 0 owns the full sum of chunk 1, GPU 1 of chunk 2, and so on; after all-gather, every GPU has every sum.*

In every step all N links are busy at once, each carrying S/N bytes. Each GPU sends $2(N-1)$ chunks in total:

$$\text{bytes sent per GPU} = 2\,\frac{N-1}{N}\,S, \qquad T_{\text{ring}} \approx 2\,\frac{N-1}{N}\,\frac{S}{B} + 2(N-1)\,\alpha$$

where $\alpha$ is the fixed latency of one step (software overhead, link and switch latency).

Worked example: S = 1 GB, N = 8, B = 100 GB/s. The bandwidth term is $2 \times \tfrac{7}{8} \times 1\ \text{GB} / 100\ \text{GB/s} = 17.5$ ms, eight times faster than the naive 140 ms. With $\alpha$ = 5 µs, the latency term is $14 \times 5$ µs = 70 µs, negligible here.

Two properties make ring all-reduce important:

- **The bandwidth term barely depends on N.** As N grows, $2(N-1)/N$ approaches 2, so at 100 GB/s all-reducing 1 GB costs about 20 ms whether there are 8 GPUs or 800. When the GPUs do the additions themselves, no algorithm can send less than $2(N-1)S/N$ bytes per GPU, so the ring is bandwidth-optimal.
- **The latency term grows linearly with N.** For small messages, $2(N-1)\alpha$ dominates, and tree-based algorithms that take about $\log_2 N$ steps are better. Libraries switch algorithms by message size.

Further tricks build on this. **Hierarchical all-reduce** reduces over fast links inside each server first, then across servers over the slower network, then broadcasts back inside each server. **In-network reduction** performs the additions inside the switches, so each GPU sends its data once instead of twice. NVIDIA supports this in NVSwitch (NVLink SHARP) and in InfiniBand switches (SHARP). Finally, training frameworks **overlap** communication with computation: they start all-reducing the gradients of the last layers while the backward pass is still computing earlier layers.

## 23.4 CXL and coherent host links

**Compute Express Link** (CXL) is an open standard that reuses the PCIe physical layer (CXL 1.1 and 2.0 run over PCIe 5.0 signalling, CXL 3.0 over PCIe 6.0) but adds protocols for **cache-coherent** sharing of memory between a CPU and devices. Coherent means that if the CPU writes a location that a device has cached, the device's copy is updated or invalidated automatically, the same guarantee CPU cores give each other. CXL has three protocols:

- **CXL.io:** essentially PCIe, used for discovery, configuration and DMA.
- **CXL.cache:** lets a device cache host memory coherently.
- **CXL.mem:** lets the host access memory attached to a device with ordinary loads and stores.

Devices combine them into three types:

| Type | Protocols | Example use |
|---|---|---|
| Type 1 | io + cache | a smart network card that caches host data structures |
| Type 2 | io + cache + mem | an accelerator with its own memory that the host can also address |
| Type 3 | io + mem | a memory expander: extra DRAM for the CPU on a card |

CXL 2.0 added switching and memory pooling, and CXL 3.0 extends this into larger fabrics. As of this writing, memory expansion (Type 3) is CXL's most common deployment. Mainstream GPUs still talk to the host over PCIe and to each other over the vendor links of Section 23.2.

Coherent CPU-GPU connections exist in other forms. NVIDIA's Grace Hopper joins a CPU and a GPU with NVLink-C2C, a 900 GB/s coherent chip-to-chip link. AMD's MI300A goes further and puts CPU and GPU chiplets in one package sharing the same HBM, so there is no separate host link to cross at all.

## 23.5 Chiplets and advanced packaging

### 23.5.1 Why split a GPU into pieces

A **chiplet** is a die designed to be combined with other dies in one package so that together they act as one chip. Four reasons drive GPUs toward chiplets:

1. **The reticle limit.** Beyond about 858 mm², a single die cannot be printed at all.
2. **Yield.** Small dies are far more likely to be defect-free (Section 23.6).
3. **Mixing process nodes.** Compute logic gains the most from the newest, most expensive process. Memory PHYs, analog circuits and, recently, SRAM have shrunk much less, so they can be built on an older, cheaper node.
4. **Reuse.** One compute die design can be combined in different numbers to make different products.

### 23.5.2 Packaging technologies

Chiplets only work if the connections between them are dense, short and low-energy. An ordinary package substrate has solder bumps on a pitch of the order of 100 µm or more, far too coarse to carry the thousands of signals that flow between parts of a GPU. Advanced packaging provides finer connections.

![Figure 23.3: 2.5D interposer, embedded bridge and 3D stacking](images/ch23-packaging.svg)

*Figure 23.3: Three advanced packaging styles in cross-section. Not to scale: real microbumps are tens of micrometres apart, and hybrid bonds are finer still.*

- **2.5D silicon interposer.** The dies sit side by side on a large slab of silicon that carries fine wiring between them and **through-silicon vias** (TSVs, vertical connections through the silicon) down to the package. This is how **HBM** is attached (Chapter 14). Each HBM stack is several DRAM dies stacked on a base die and connected with TSVs, with an interface 1,024 bits wide (HBM through HBM3E). A thousand-wire bus per stack is only practical over an interposer. TSMC's CoWoS is the most widely used interposer technology for large GPUs.
- **Embedded silicon bridge.** Instead of a whole slab of silicon, small bridges are placed only under the facing edges of neighbouring dies. This gives interposer-class wiring density where it is needed at lower cost. Examples are Intel's EMIB and TSMC's CoWoS-L.
- **3D stacking.** One die is bonded directly on top of another. With **hybrid bonding**, copper pads on the two dies are fused without solder bumps, at a pitch around 10 µm or below, which gives very high bandwidth at low energy. Intel's Foveros and TSMC's SoIC are 3D technologies. Stacking makes heat harder to remove, because the bottom die must conduct the top die's heat (Chapter 24).

### 23.5.3 Chiplet GPUs in practice

- **AMD Instinct MI250X:** two compute dies in one package, joined by Infinity Fabric. Software sees two GPUs.
- **AMD Radeon RX 7900 XTX (Navi 31):** one graphics compute die built on a 5 nm-class process, surrounded by six memory cache dies on a 6 nm-class process. The cache dies hold the Infinity Cache (AMD's large last-level cache) and the GDDR6 memory controllers. This is the process-mixing argument in action: cache and memory PHYs did not need the newest node.
- **AMD Instinct MI300X:** eight compute dies stacked on four I/O dies (3D, hybrid bonding), all on an interposer with eight HBM3 stacks.
- **NVIDIA B200:** two reticle-sized dies joined by a 10 TB/s chip-to-chip link, presented to software as one GPU.
- **Intel Data Center GPU Max (Ponte Vecchio):** more than 40 tiles combined with both EMIB bridges and Foveros stacking.
- **Apple M1 Ultra:** two M1 Max dies joined by Apple's UltraFusion connection at 2.5 TB/s, presented as one chip with one GPU.

### 23.5.4 What chiplets cost

Chiplets are not free:

- **Interface area and power.** Every die-to-die connection needs drivers, receivers and protocol logic on both sides. Moving a bit across a package costs noticeably more energy than moving it across a die, and much less than sending it over an off-package link.
- **Latency and non-uniformity.** A request that crosses a die boundary takes longer. If the L2 is split across dies, some hits are slower than others, which looks to software like a NUMA (non-uniform memory access) system.
- **Bandwidth requirements.** Chapter 21 showed that a GPU moves several TB/s between compute units and L2. If the cut between chiplets passes through that traffic, the die-to-die link must carry it. That is why B200's link runs at 10 TB/s, and why many designs cut where traffic is lighter, for example between compute and the memory-side cache.
- **Packaging cost and yield.** Advanced packaging is expensive and has limited capacity. Assembly can fail, and one bad bond can scrap several good dies, so every die is tested before assembly to make sure only **known-good dies** are packaged.
- **One GPU or several?** If the dies are presented as separate GPUs (MI250X), software must be multi-GPU-aware. If they are presented as one (B200, M1 Ultra), the hardware must hide the boundary, which requires very high die-to-die bandwidth.

Open standards for die-to-die links, such as UCIe (Universal Chiplet Interconnect Express), aim to let chiplets from different designs and vendors be combined in one package.

## 23.6 Yield and cost: a worked example

### 23.6.1 The yield model

Manufacturing defects (particles, pattern flaws) land on a wafer more or less at random. If defects occur with an average density $D_0$ per unit area, the chance that a die of area A has none is given by the Poisson model:

$$Y = e^{-A\,D_0}$$

Real fabs use refined models, but this one captures the key fact: yield falls **exponentially** with die area.

### 23.6.2 The numbers

All numbers here are illustrative. Take $D_0$ = 0.1 defects per cm² and a 300 mm wafer, and compare:

- a monolithic GPU of 600 mm² (6 cm²), and
- the same GPU built from four chiplets of 150 mm² (1.5 cm²) each, ignoring interface overhead for now.

| | Monolithic | Chiplets |
|---|---|---|
| Die area | 600 mm² | 150 mm² |
| Yield $e^{-A D_0}$ | $e^{-0.6}$ = 54.9% | $e^{-0.15}$ = 86.1% |
| Whole dies per wafer (3 mm edge excluded) | 92 | 404 |
| Expected good dies | 92 × 0.549 ≈ 50 | 404 × 0.861 ≈ 348 |
| GPUs per wafer | ≈ 50 | 348 / 4 ≈ 87 |

![Figure 23.4: The same defects on a wafer of big dies and a wafer of chiplets](images/ch23-chiplet-yield.svg)

*Figure 23.4: One random sample of 71 defects (0.1 per cm²) applied to both layouts. A defect kills a whole 600 mm² die but only one 150 mm² chiplet. This sample gives 52 good big dies and 351 good chiplets, close to the expected 50 and 348.*

The chiplet version gives about 87 / 50 ≈ 1.7 times as many GPUs per wafer. Two further effects work in the same direction: small rectangles waste less of the round wafer's edge, and testing chiplets before assembly means a defect costs 150 mm² of silicon instead of 600 mm².

### 23.6.3 Adding the costs back

Now add the overheads. Suppose each chiplet needs 10% more area for its die-to-die interface: 165 mm² instead of 150. Yield drops to $e^{-0.165}$ = 84.8%, 364 dies fit, and the wafer gives about 309 good chiplets, or 77 GPUs. That is still about 1.5 times the monolithic figure. The extra cost of advanced packaging, the energy spent crossing dies, and the risk of losing good chiplets during assembly then eat into that advantage, and the balance depends on real prices that vendors do not publish.

One more factor narrows the gap: **harvesting** (Chapter 21). A monolithic die with one defect in one cluster need not be thrown away. It can be sold with that cluster fused off. This is why large monolithic GPUs remain viable, and why products like the A100 ship with some of their units disabled.

The general rule: the larger the die and the higher the defect density (typical of a new process), the stronger the case for chiplets. For small dies on a mature process, a single die is usually cheaper.

## 23.7 Design Notes for Ember

Ember v1 is a single chip in the simplest sense: one FPGA, one DRAM channel, no GPU-to-GPU links, no peer-to-peer and no collectives. Still, the ideas in this chapter can be tried with it.

**Two Embers on one FPGA.** A larger FPGA (or two instances with `NUM_CORES` = 2 each) could hold two copies of the core array, each with its own `ember_host_if` register block at a different AXI address and its own `ember_dispatcher`. The host splits the grid the way a multi-GPU runtime does. Because `%wgid` starts at 0 in each instance, the host gives each instance its own argument block. For `vadd` with n = 1000, instance 0 gets [A, B, C, 512] and instance 1 gets [A + 2048, B + 2048, C + 2048, 488]. Both are started, and the host polls both STATUS registers. The unmodified `vadd` kernel works on both. If both instances share one memory path, it should pass through a single `ember_atomic_unit` in front of the DRAM controller, so `ATOMADD` stays atomic across instances. This is the on-chip analogue of a coherent multi-GPU link. Within one instance, `ATOMADD` is atomic because all cores share the unit.

**Several boards.** Each Arty board has its own DRAM, so boards cannot share memory. Data must move through the host, as with PCIe GPUs without peer-to-peer. A custom link over the boards' Pmod headers, or the 10/100 Ethernet port, could play the role of a GPU link. A sum reduction shows when this pays off. Each board reduces its part of the array to one partial sum, and the host adds the partial sums, a tiny all-reduce through the host. Only one word per board crosses the slow link, so the arithmetic dominates. A kernel that must exchange whole arrays would be limited by the link.

Multi-chip support and coherent links are v2+ topics for [Chapter 33](33-toward-silicon.md).

## Key Takeaways

- Workloads outgrow one GPU in memory capacity, compute time and die size. The reticle limit is about 858 mm², and the largest GPUs are near it.
- Scale-up domains use fast GPU links with load/store semantics; scale-out uses data-center networks with RDMA. Tensor parallelism needs scale-up bandwidth; data parallelism tolerates scale-out.
- PCIe peer-to-peer avoids host-memory copies but is limited to PCIe bandwidth. Dedicated links (NVLink, Infinity Fabric) and switches (NVSwitch) offer several times more.
- Ring all-reduce sends $2(N-1)S/N$ bytes per GPU, the optimum, so its bandwidth cost hardly grows with N. Its latency term grows linearly, so small messages use trees. In-network reduction and hierarchy improve it further.
- CXL adds coherent cache and memory protocols on top of the PCIe physical layer. Its main use today is memory expansion.
- Chiplets get around the reticle limit, improve yield and allow mixing process nodes. They pay for this with interface area, energy, latency and packaging cost. Interposers, bridges and 3D stacking supply the needed connection density.
- With Poisson yield $Y = e^{-AD_0}$, splitting a 600 mm² die into four chiplets raised GPUs per wafer by about 1.7× before overheads in the illustrative example.

## Check Your Understanding

1. Why does data-parallel training need an all-reduce every step, and why can it tolerate slower links better than tensor parallelism?
   <details><summary>Answer</summary>

   Each GPU computes gradients from different inputs, but all copies of the model must apply the same update, so the gradients must be summed across GPUs and the sum given to all of them. That is an all-reduce. It happens once per step and can overlap with the backward pass, so its cost is spread over a lot of computation. Tensor parallelism splits each layer, so GPUs must exchange partial results inside every layer, on the critical path, which needs much higher bandwidth.

   </details>

2. Sixteen GPUs each hold 2 GB of gradients. Links give 50 GB/s per direction, and each ring step has 10 µs of fixed latency. How long does a ring all-reduce take?
   <details><summary>Answer</summary>

   Bandwidth term: 2 × (15/16) × 2 GB / 50 GB/s = 3.75 GB / 50 GB/s = 75 ms. Latency term: 2 × 15 × 10 µs = 0.3 ms. Total ≈ 75.3 ms, almost all bandwidth.

   </details>

3. The same 64 GPUs must all-reduce a 64 KB value with links of 100 GB/s and $\alpha$ = 5 µs per step. Compare the two terms of the ring's cost. What would you use instead?
   <details><summary>Answer</summary>

   Bandwidth term: 2 × (63/64) × 64 KB / 100 GB/s ≈ 1.3 µs. Latency term: 2 × 63 × 5 µs = 630 µs. Latency dominates by a factor of about 500. A tree-based algorithm needs about $\log_2 64$ = 6 steps in each direction, about 60 µs of latency, so it is much faster for small messages.

   </details>

4. With $D_0$ = 0.2 defects/cm², compare the yield of an 800 mm² monolithic die with that of 200 mm² chiplets. Why might a vendor still build the big die?
   <details><summary>Answer</summary>

   Monolithic: $e^{-8 \times 0.2} = e^{-1.6}$ ≈ 20%. Chiplet: $e^{-2 \times 0.2} = e^{-0.4}$ ≈ 67%. The chiplets are far better on yield. A vendor might still build the big die because it avoids die-to-die interfaces, extra latency and the bandwidth limits of crossing dies. Defect density falls as a process matures, and harvesting lets many defective big dies be sold with some units disabled.

   </details>

5. Which CXL device type fits (a) a card that adds 512 GB of DRAM to a server, and (b) an accelerator with its own memory that should both cache host memory and expose its own memory to the host?
   <details><summary>Answer</summary>

   (a) Type 3 (CXL.io + CXL.mem): the host uses the card's memory with loads and stores, and the card does not need to cache host memory. (b) Type 2 (CXL.io + CXL.cache + CXL.mem): the device caches host memory coherently and the host can address device memory.

   </details>

6. Why not split a large GPU into sixteen tiny chiplets to maximize yield?
   <details><summary>Answer</summary>

   Every cut needs die-to-die interfaces, which cost area (raising each die's size and lowering the yield gain), energy per bit and latency. A GPU moves several TB/s between compute units and L2, so cutting through that traffic many times would need enormous die-to-die bandwidth. More dies also mean more assembly steps that can fail and more expensive packaging. Past a few dies, these costs outweigh the shrinking yield gains.

   </details>

## Further Reading

- Pitch Patarasuk and Xin Yuan, "Bandwidth optimal all-reduce algorithms for clusters of workstations", *Journal of Parallel and Distributed Computing*, 2009. The proof that ring all-reduce is bandwidth-optimal.
- Rajeev Thakur, Rolf Rabenseifner and William Gropp, "Optimization of Collective Communication Operations in MPICH", *International Journal of High Performance Computing Applications*, 2005.
- Samyam Rajbhandari, Jeff Rasley, Olatunji Ruwase and Yuxiong He, "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models", SC 2020. The source of the 16-bytes-per-parameter accounting.
- Akhil Arunkumar et al., "MCM-GPU: Multi-Chip-Module GPUs for Continued Performance Scalability", ISCA 2017. An early study of building one GPU from several dies.
- Compute Express Link Consortium, *Compute Express Link Specification*.

---

[← Previous: Host Interface and Software Stack](22-host-interface-and-software-stack.md) · [Index](README.md) · [Next: Power, Clocks and Thermals →](24-power-clocks-thermals.md)
