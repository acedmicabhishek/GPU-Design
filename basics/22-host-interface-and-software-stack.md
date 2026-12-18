# Chapter 22: Host Interface and Software Stack

> **Part VI: The Whole Chip and System** · [← Previous: Chip-Level Organization](21-chip-level-organization.md) · [Index](README.md) · [Next: Scaling Out →](23-scaling-out.md)

A GPU never decides on its own what to run. A program on the CPU (the **host**) allocates memory, copies data, compiles kernels and asks for them to be launched. Between that request and the first warp starting there is a long chain: an API runtime, two layers of driver, a compiler, a bus, a queue in memory and the command processor from Chapter 21. Each link adds latency and each was designed around a specific problem: protecting one program from another, keeping the CPU and GPU busy at the same time, or running the same program on GPUs that do not exist yet. A GPU designer has to understand this chain, because the hardware's registers, queues and interrupts are the contract the whole software stack is built on.

**What you'll learn**
- How a GPU appears to the CPU over PCIe: BARs, memory-mapped registers, DMA and interrupts
- How work is submitted through command buffers, ring buffers and doorbells, and how completion comes back through fences
- What the API runtime, user-mode driver and kernel-mode driver each do
- Where shader and kernel compilers sit: front ends, portable IRs (SPIR-V, PTX, DXIL) and back ends, JIT versus offline
- How GPUs switch contexts and preempt work, and how multiple queues are scheduled
- How one GPU is shared: time slicing, spatial sharing, hard partitioning and virtualization

---

## 22.1 The GPU as a PCIe device

### 22.1.1 The link

A discrete GPU plugs into the host through **PCI Express** (PCIe), a point-to-point serial link. A link is made of **lanes**; each lane is a pair of differential wire pairs, one in each direction, so traffic flows both ways at once (full duplex). Most graphics cards use 16 lanes, written x16.

| PCIe generation | Transfer rate per lane | Usable bandwidth per lane, each direction | x16, each direction |
|---|---|---|---|
| 3.0 | 8 GT/s | ≈ 0.985 GB/s | ≈ 15.8 GB/s |
| 4.0 | 16 GT/s | ≈ 1.97 GB/s | ≈ 31.5 GB/s |
| 5.0 | 32 GT/s | ≈ 3.94 GB/s | ≈ 63 GB/s |
| 6.0 | 64 GT/s (PAM4 signalling, flit mode) | ≈ 8 GB/s raw | ≈ 128 GB/s raw |

GT/s means giga-transfers per second, one bit per lane per transfer. Generations 3.0 to 5.0 use 128b/130b encoding, so about 98.5% of raw bits carry data. Packet headers take a further share, so real copies reach perhaps 80 to 90% of these figures.

Compare the x16 numbers with a GPU's own memory, which delivers roughly 500 GB/s to over 3 TB/s depending on the product. The bus is 10 to 100 times slower than VRAM. This single fact shapes GPU programming: move data to the GPU once, keep it there, and do as much work on it as possible before bringing results back.

### 22.1.2 BARs and memory-mapped I/O

How does the CPU talk to registers on a card at the end of a serial link? It uses ordinary load and store instructions. Every PCIe device has a small **configuration space** that lists, among other things, its **Base Address Registers** (BARs). Each BAR describes a window the device wants in the system's physical address space: "I need 16 MiB for registers", "I need 256 MiB for a view of my memory". At boot, firmware and the operating system read these sizes and assign each window an address range.

From then on, a CPU store to an address inside a BAR window is turned by the **root complex** (the PCIe controller on the CPU side) into a write packet sent over the link, and a load becomes a read request whose reply comes back over the link. This is **memory-mapped I/O** (MMIO). A GPU typically exposes:

- a **register BAR** (control and status registers, mapped uncached so every access reaches the device),
- a **VRAM BAR**, a window through which the CPU can read and write device memory directly. It was traditionally 256 MiB. With **Resizable BAR**, a PCIe feature that AMD markets as Smart Access Memory, the window can cover all of VRAM,
- on many designs, a **doorbell** region (Section 22.2).

MMIO writes are **posted**: the CPU sends them and moves on. MMIO reads are **non-posted**: the CPU core stalls until the reply crosses the link and back, typically somewhere from several hundred nanoseconds to a few microseconds. Drivers therefore avoid MMIO reads on hot paths. Instead of reading a GPU status register, they read a value that the GPU wrote into system memory.

### 22.1.3 DMA: the GPU reaches into host memory

The reverse direction matters even more. A PCIe device can initiate its own reads and writes to system memory; this is **bus mastering**, and the transfers are **direct memory access** (DMA). The GPU's **copy engines** use DMA to move large buffers without involving the CPU or the compute units, and the command processor uses DMA to fetch command packets from system memory.

Two details matter for software:

- **Pinned memory.** The OS normally moves and swaps pages as it likes. A page that a device is reading by DMA must not move, so DMA buffers are **page-locked** (pinned). Copies from ordinary pageable memory are staged through a pinned buffer by the driver, which costs an extra CPU copy.
- **IOMMU.** On most systems the addresses the device uses pass through an **IOMMU**, a page table for devices in the root complex. It confines each device to the memory the OS gave it.

A worked example: copying 1 GiB over PCIe 4.0 x16 at an effective 25 GB/s takes about $1.07 \times 10^9 / 25 \times 10^9 \approx 43$ ms. Reading the same 1 GiB from VRAM at 900 GB/s takes about 1.2 ms. If a kernel touches its data only once, the copy costs 35 times more than the kernel's memory traffic, which is why copy engines that overlap transfers with computation are worth their area.

### 22.1.4 Interrupts

When the GPU needs the CPU's attention (work finished, a page fault, an error), it sends an interrupt. Modern PCIe devices use **MSI-X** (message-signalled interrupts): the interrupt is simply a memory write of a specific value to a specific address that the OS has set up, which the root complex turns into a CPU interrupt. Interrupts are expensive for the CPU (a context switch into the kernel), so drivers request them only when someone is actually waiting, and rely on polling memory otherwise.

![Figure 22.1: Host interface traffic over PCIe](images/ch22-host-interface.svg)

*Figure 22.1: The three kinds of traffic on the host link: MMIO from the CPU into the GPU's BAR windows, DMA from the GPU into system memory, and MSI-X interrupts, which are themselves memory writes.*

## 22.2 Submitting work: command buffers, rings and doorbells

### 22.2.1 Why not just write registers?

The simplest possible interface would let the driver write "kernel address", "grid size" and "go" into registers for every launch. Ember does exactly that (Section 22.8). Real GPUs do not, for three reasons:

1. **The CPU and GPU should run in parallel.** The CPU should be able to queue a thousand launches and go back to its own work while the GPU drains them.
2. **Many programs share the GPU.** Each needs its own stream of work, and none may touch another's registers.
3. **MMIO is slow.** A launch needs dozens of state values; writing each one over the bus costs time.

So the interface is a **producer-consumer queue in memory**. The driver (producer) writes **command packets** into a buffer; the command processor (consumer) reads and executes them.

### 22.2.2 The ring buffer and the doorbell

The usual structure is a **ring buffer**: a fixed-size array of packet slots with a **write pointer** (where the producer puts the next packet) and a **read pointer** (where the consumer will read next). Both pointers wrap around to slot 0 after the last slot. The packets between read and write pointer are pending work.

![Figure 22.2: A command ring buffer with read and write pointers](images/ch22-ring-buffer.svg)

*Figure 22.2: The driver has written five packets (slots 3 to 7) and rung the doorbell with write pointer 8. The command processor will execute them in order; the last one writes 42 to a fence location in memory.*

The consumer needs to learn that the write pointer moved. Polling a memory location would waste power and bus bandwidth, so the GPU provides a **doorbell**: a special MMIO address. After writing packets, the driver stores the new write pointer to the doorbell, one posted write, and the hardware wakes the right queue. Because a doorbell is just an address in a BAR, the kernel driver can map one doorbell page into one process's address space, so that process can ring its own queue's doorbell and nobody else's.

Real systems add one level of indirection. The ring holds small packets that say "execute the command buffer at address X with length L", and the large command buffers live elsewhere. AMD calls these **indirect buffers** and documents its packet format, PM4; NVIDIA's command streams are called **pushbuffers**, fed through a ring called the GPFIFO. A command buffer can then be built once and submitted many times.

### 22.2.3 What a dispatch packet contains

The HSA Foundation's standard (used by AMD's ROCm) defines a 64-byte **AQL** (Architected Queuing Language) packet for kernel dispatch. It shows exactly what the hardware needs to start a grid:

```c
/* HSA kernel dispatch packet (64 bytes; 64-bit build, simplified from hsa.h) */
typedef struct hsa_kernel_dispatch_packet_s {
    uint16_t header;                /* packet type, barrier bit, fence scopes  */
    uint16_t setup;                 /* number of grid dimensions (1 to 3)       */
    uint16_t workgroup_size_x;      /* threads per workgroup in each dimension  */
    uint16_t workgroup_size_y;
    uint16_t workgroup_size_z;
    uint16_t reserved0;
    uint32_t grid_size_x;           /* total threads (not workgroups) per dim   */
    uint32_t grid_size_y;
    uint32_t grid_size_z;
    uint32_t private_segment_size;  /* per-thread scratch (spill) bytes         */
    uint32_t group_segment_size;    /* shared memory bytes per workgroup        */
    uint64_t kernel_object;         /* address of the kernel's code descriptor  */
    void    *kernarg_address;       /* address of the argument block            */
    uint64_t reserved2;
    hsa_signal_t completion_signal; /* decremented when the kernel finishes     */
} hsa_kernel_dispatch_packet_t;
```

Compare this with Chapter 21's work distributor: the packet carries precisely the numbers it needs (grid and workgroup size, shared memory and scratch per workgroup, where the code and arguments are). A workgroup here is what CUDA calls a thread block and Metal a threadgroup. HSA calls shared memory the *group segment* and per-thread spill memory the *private segment* (CUDA's "local memory"; not to be confused with OpenCL's "local memory", which means shared memory). The **barrier bit** in the header tells the command processor not to start this packet until all earlier ones have finished; without it, consecutive dispatches may overlap.

### 22.2.4 Completion: fences

The CPU learns that work finished through a **fence**: a packet that tells the command processor "once everything before me is done, write value N to address A" (and optionally raise an interrupt). Fence values increase monotonically, so one 64-bit location answers "has the work up to N finished?" with a single comparison. APIs expose this as Vulkan fences and timeline semaphores, D3D12 fences, CUDA and HIP events, OpenCL events, Metal shared events and HSA signals. The same mechanism works GPU-side: a "wait until address A holds a value ≥ N" packet lets one queue wait for another without involving the CPU.

## 22.3 The driver stack

Figure 22.3 shows the layers a launch passes through and the path completion takes back.

![Figure 22.3: The command submission path from application to command processor and back](images/ch22-submission-path.svg)

*Figure 22.3: The submission path. The dashed arrow on the left is user-mode submission, where the user-mode driver writes the ring and rings the doorbell itself. The dashed arrow on the right is polling, where the application checks the fence value without waiting for an interrupt.*

### 22.3.1 API runtime

The application calls an API: Vulkan, Direct3D 12, Metal, OpenCL, CUDA, HIP, SYCL or WebGPU. The **runtime** is the API's library. It validates arguments, tracks objects (buffers, kernels, queues), and loads the right vendor driver. In Vulkan the loader dispatches to an installable driver; in OpenCL an ICD (installable client driver) loader does the same. Chapter 4 covers the programming side.

### 22.3.2 User-mode driver

The **user-mode driver** (UMD) is a library loaded into the application's process. It does most of the work and has no special privileges:

- translates API state and calls into the hardware's packet format,
- builds command buffers in memory that the GPU can read,
- compiles shaders and kernels to the GPU's native ISA, or fetches them from a cache (Section 22.4),
- lays out kernel arguments and descriptors (the records that describe buffers and textures to the hardware).

Because it runs in the application's process, a bug in the UMD crashes only that application. On Linux most open-source UMDs live in the Mesa project (for example RADV and radeonsi for AMD, ANV and iris for Intel); on Windows the vendor ships the UMD as part of a WDDM (Windows Display Driver Model) driver package.

### 22.3.3 Kernel-mode driver

The **kernel-mode driver** (KMD) runs with operating-system privileges and owns everything that must be protected or shared:

- **Memory management.** It allocates VRAM, builds the GPU page tables that give each process its own GPU address space (Chapter 15), keeps buffers resident, and evicts them to system memory when VRAM runs out.
- **Scheduling and submission.** It decides which process's work goes to which hardware queue and when, and writes the rings.
- **Interrupts and fences.** It handles GPU interrupts and wakes threads waiting on fences.
- **Recovery.** If the GPU stops making progress, it resets it. Windows calls this Timeout Detection and Recovery (TDR); the default timeout is 2 seconds.
- **Power, display and firmware.** It loads the command processor's firmware, sets clocks, and configures display outputs.

On Linux, GPU kernel drivers belong to the DRM (Direct Rendering Manager) subsystem, for example `amdgpu`, `i915` and `xe` for Intel, and `nouveau` for NVIDIA. On Windows the KMD works with the DirectX graphics kernel, which itself handles much of the scheduling and memory management across vendors.

### 22.3.4 User-mode submission

A system call per submission costs a few microseconds, which is significant when launches are small. Many modern stacks therefore let the user-mode driver submit directly: at setup time, the KMD allocates a hardware queue for the process and maps the queue's ring and its doorbell page into the process. From then on the UMD writes packets and rings the doorbell without entering the kernel. AMD's ROCm works this way through HSA user-mode queues. The KMD keeps control because it decides which queues exist, which memory the GPU page tables expose, and which doorbell pages each process can see. Windows 10 added a related feature, hardware-accelerated GPU scheduling, that moves the scheduling of queues from the CPU to a scheduling processor on the GPU.

### 22.3.5 One launch, end to end

```mermaid
sequenceDiagram
    participant App as Application
    participant RT as API runtime
    participant UMD as User-mode driver
    participant KMD as Kernel-mode driver
    participant Q as Ring + doorbell
    participant CP as Command processor
    participant CU as Compute units
    App->>RT: launch(kernel, grid, args)
    RT->>UMD: validated launch
    UMD->>UMD: compile kernel if not cached, write argument block
    UMD->>UMD: append DISPATCH and FENCE packets to command buffer
    UMD->>KMD: submit command buffer (system call)
    KMD->>Q: write packet pointing at the command buffer
    KMD->>CP: write new write pointer to doorbell (MMIO)
    CP->>Q: fetch packets by DMA
    CP->>CU: dispatch workgroups
    CU-->>CP: all workgroups finished
    CP->>Q: write fence value, raise MSI-X interrupt
    KMD-->>RT: interrupt handler wakes waiting thread
    RT-->>App: synchronize() returns
```

*Figure 22.4: One kernel launch from API call to completion. With user-mode submission, the UMD itself performs the two KMD steps that touch the ring and the doorbell.*

The latency of this path, measured from the API call to the first warp running, is typically several microseconds even when everything is fast. That is why small kernels are batched, why APIs offer ways to record a sequence of launches once and replay it (Vulkan and D3D12 command buffers, CUDA Graphs, HIP graphs, Metal indirect command buffers), and why some GPUs let a running kernel enqueue further work itself.

## 22.4 Compilers in the stack

### 22.4.1 Two stages

A GPU's native instruction set changes from one generation to the next, and differs between vendors. If applications shipped native machine code, a game released today would not run on next year's GPU. So GPU compilation is usually split in two:

1. A **front end** compiles the source language to an **intermediate representation** (IR) that is portable and stable.
2. A **back end**, often inside the driver, compiles that IR to the native ISA of the exact GPU in the machine (Chapter 8).

| Source language | Front end | Portable form shipped | Back end |
|---|---|---|---|
| CUDA C++ | nvcc or Clang | PTX (NVIDIA's virtual ISA), often alongside native SASS | `ptxas` offline, or the driver's JIT |
| HIP, OpenCL C, SYCL | Clang/LLVM-based compilers | native code objects per target, or SPIR-V | LLVM AMDGPU back end or the vendor driver |
| GLSL or HLSL for Vulkan | glslang, DXC | SPIR-V | driver back end |
| HLSL for Direct3D 12 | DXC | DXIL (LLVM-based bitcode) | driver back end |
| Metal Shading Language | Apple's Metal compiler | AIR in a `.metallib` library | driver back end |
| WGSL (WebGPU) | browser engine (Tint, Naga) | translated to SPIR-V, MSL or HLSL | the platform's driver |

```mermaid
flowchart LR
    A["CUDA C++"] --> P["PTX"]
    B["GLSL / HLSL"] --> S["SPIR-V"]
    C["HLSL (D3D12)"] --> D["DXIL"]
    M["Metal Shading Language"] --> AIR["AIR"]
    H["HIP / OpenCL C / SYCL"] --> L["LLVM IR"]
    P --> BE["Back end: register allocation,<br/>scheduling, divergence handling"]
    S --> BE
    D --> BE
    AIR --> BE
    L --> BE
    BE --> ISA["Native ISA for one GPU model"]
```

*Figure 22.5: Many front ends, a handful of portable IRs, and one back end per GPU that produces native code.*

The back end does the GPU-specific work from Chapters 8 and 10: register allocation (where using fewer registers raises occupancy), instruction scheduling to hide latency, and turning structured control flow into masks and reconvergence points for SIMT execution (Chapter 5). On Linux, Mesa drivers share an IR called NIR, and the RADV Vulkan driver uses a back end called ACO for AMD GPUs.

### 22.4.2 JIT versus offline

**Just-in-time** (JIT) compilation happens at run time, on the user's machine. It works on GPUs that did not exist when the program shipped, and it can specialize code to the exact chip and to values known only at run time (Vulkan specialization constants, for example). Its cost is time: a large game can have thousands of shader variants, and compiling one on first use causes a visible hitch, often called shader-compilation stutter. Drivers and APIs answer with caches: on-disk shader caches, Vulkan pipeline caches, and precompiled pipeline libraries.

**Offline** (ahead-of-time) compilation happens on the developer's machine. It costs nothing at run time, but the program must carry native code for every GPU it supports. CUDA's fat binaries hold native SASS for several architectures plus PTX for the driver to JIT on newer GPUs; HIP code objects are built for each target GPU. Compute stacks lean toward offline compilation with a JIT fallback; graphics stacks lean toward JIT with heavy caching.

## 22.5 Context switching and preemption

### 22.5.1 What a context is

A **context** is everything the GPU holds for one program: its GPU page tables, its queues and their pointers, its graphics and compute state, and, while kernels are running, the registers and shared memory of every resident warp. Switching from one context to another means saving whatever of that state is live and loading the next.

Why switch at all? Because one program must not monopolize the GPU. The desktop compositor must draw a frame every 16.7 ms at 60 Hz; a VR runtime has hard deadlines; and a stuck or very long kernel must not freeze the screen.

### 22.5.2 Granularity

The key design choice is **where** the GPU can stop. Stopping at a coarse boundary is cheap but slow to take effect; stopping anywhere is fast to take effect but must save a lot.

| Preemption point | What must be saved | How long until the switch happens |
|---|---|---|
| Between command buffers | almost nothing | until the current command buffer ends: could be seconds |
| Between draws or dispatches | small pipeline state | until the current kernel ends |
| Between workgroups (stop issuing, drain running ones) | small | until the longest running workgroup ends |
| At any instruction | all registers, shared memory and warp state of every resident warp | bounded: the time to save and restore that state |

A worked example of instruction-level cost, with illustrative numbers: 100 CUs, each with 256 KiB of registers and 128 KiB of shared memory in use, hold about $100 \times 384\ \text{KiB} \approx 38$ MiB of live state. Writing it to VRAM at 1 TB/s takes about 40 µs, and restoring the next context about as long again. That is small against a 16.7 ms frame, so fine-grained preemption is affordable, but it is not free, and it requires the hardware to be able to stop each warp mid-flight, save its PC, masks and SIMT state, and later resume it exactly.

GPUs have moved down this table over time. NVIDIA's Pascal generation, for example, introduced instruction-level preemption for compute, while earlier GPUs could be stuck behind a long-running kernel until the operating system's watchdog reset them. The same save-and-resume machinery is what lets a GPU debugger stop a kernel at a breakpoint.

## 22.6 Multiple queues and hardware scheduling

Every modern API exposes more than one queue: Vulkan queue families (graphics, compute, transfer), Direct3D 12's direct, compute and copy queues, CUDA and HIP streams, OpenCL command queues and Metal command queues. Work in one queue runs in order; work in different queues may run concurrently.

The hardware supports this with several hardware queues behind the command processor. Kepler-generation NVIDIA GPUs (GK110) introduced Hyper-Q with 32 hardware work queues; AMD GPUs have several Asynchronous Compute Engines, each serving multiple queues. When a graphics pass leaves compute units idle (for example while the rasterizer or memory is the bottleneck), a kernel from a compute queue can fill them. This is called **async compute**.

There are usually more software queues than hardware queues. Something must map them: the KMD, or increasingly a scheduler running as firmware on the GPU, which assigns software queues to hardware slots, applies priorities and time slices, and swaps queues in and out. Dependencies between queues use the GPU-side fence waits from Section 22.2.4, so a compute queue can wait for a copy queue without a round trip to the CPU.

## 22.7 Sharing one GPU between programs

When several programs, users or virtual machines share a GPU, three approaches are used, often in combination.

![Figure 22.6: Time slicing, spatial sharing and hard partitioning](images/ch22-gpu-sharing.svg)

*Figure 22.6: Three ways to share a GPU. Time slicing gives the whole GPU to each program in turn; spatial sharing splits compute units among programs at the same moment; hard partitioning also splits L2 slices and memory channels.*

**Time slicing.** Each context gets the whole GPU for a slice of time, then the GPU context-switches. This is the default when several processes use one GPU. Each context has its own address space, so programs are protected from each other, but a small program leaves most compute units idle during its slice, and switching has a cost.

**Spatial sharing.** Workgroups from different programs run on different compute units at the same moment. Within one process this happens naturally with multiple queues. Across processes it needs help: NVIDIA's Multi-Process Service (MPS) funnels several processes' work through one GPU context so their kernels can run side by side, and AMD's ROCm can restrict a queue to a subset of compute units with a CU mask. Utilization improves, but programs still share L2 capacity and memory bandwidth, so one program's performance depends on what the others are doing.

**Hard partitioning.** The chip is split into isolated slices, each with its own compute units, L2 slices and memory channels. NVIDIA's Multi-Instance GPU (MIG), introduced with the A100, divides one GPU into up to seven instances; AMD's MI300-series accelerators can likewise be split into several compute and memory partitions. This is where Chapter 21's design pays off: because the L2 is sliced per memory channel and addresses are hashed per channel, the hardware can give a partition its own channels and its own slices, and isolate its performance as well as its data.

**Virtualization** builds on these. **SR-IOV** (single-root I/O virtualization) is a PCIe feature that lets one physical device present several **virtual functions**, each with its own BARs, that a hypervisor can hand to different virtual machines; AMD's MxGPU products use it. Each virtual function is then backed by time slicing, partitioning or both.

| Method | Compute isolation | Memory-bandwidth isolation | Flexibility | Typical use |
|---|---|---|---|---|
| Time slicing | whole GPU per slice | not needed: one program runs at a time | high | desktops, mixed workloads |
| Spatial sharing | CUs split dynamically | no | high | many small jobs, inference servers |
| Hard partitioning | fixed CUs per partition | yes | low (repartitioning needs an idle GPU) | multi-tenant cloud |

## 22.8 Design Notes for Ember

Ember v1 has the simplest host interface that works: no rings, doorbells, DMA engines, interrupts, multiple queues or preemption. The host is either a PC over a UART-to-AXI bridge or a soft CPU on the FPGA, and it drives `ember_host_if`, a set of AXI4-Lite control registers. The host reads and writes Ember's DRAM through the same AXI interconnect, so "copying to the GPU" is just a series of bus writes.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| 0x00 | CTRL | W | bit0 START, bit1 SOFT_RESET |
| 0x04 | STATUS | R | bit0 BUSY, bit1 DONE, bit2 ERROR |
| 0x08 | KERNEL_PC | RW | byte address of the kernel's first instruction |
| 0x0C | ARGS_PTR | RW | address of the argument block (`%args`) |
| 0x10 | NUM_WG | RW | workgroups in the grid |
| 0x14 | WG_SIZE | RW | threads per workgroup: 8 to 64, multiple of 8 |
| 0x18 | CYCLES | R | cycles taken by the last kernel |
| 0x1C | ERROR_CODE | R | 0 none, 1 SIMT stack overflow, 2 illegal instruction, 3 misaligned access, 4 bad launch configuration |
| 0x20 | CONFIG | R | [7:0] cores, [15:8] warp size, [23:16] warps per core, [31:24] version |

To launch `vadd` on n = 1000 elements, the driver (`ember_rt.py`, Chapter 31) does the following. The addresses are the driver's illustrative choices.

1. Read CONFIG and check that the version field is 1. Optionally write SOFT_RESET.
2. Assemble the kernel with `ember_as.py`, an offline compiler path, and write its 23 instructions (92 bytes) to DRAM at 0x0000_1000.
3. Write arrays A and B to 0x0001_0000 and 0x0002_0000, and the argument block [A, B, C = 0x0003_0000, n = 1000] to 0x0000_2000.
4. Write KERNEL_PC = 0x1000, ARGS_PTR = 0x2000, WG_SIZE = 64 and NUM_WG = ⌈1000 / 64⌉ = 16. The last 24 threads fail the `i < n` test.
5. Write CTRL = 1 (START), then poll STATUS until BUSY = 0 and DONE = 1. Polling replaces interrupts.
6. If ERROR is set, read ERROR_CODE. Otherwise read CYCLES and read C back.

Because L1s are invalidated at every launch and are write-through, no cache flush packets are needed. The design must not raise DONE until the last store has been accepted by memory.

The bus dominates. Suppose the UART runs at 115,200 baud and the bridge spends about 9 bytes per 32-bit write (an assumed protocol). Then uploading A and B takes about 1.6 s, while the kernel itself runs in microseconds: Section 22.1's lesson in miniature. DMA engines, command queues and interrupts are v2+ topics for [Chapter 33](33-toward-silicon.md).

## Key Takeaways

- The CPU reaches a PCIe GPU through BAR windows: stores and loads to those addresses become MMIO writes and reads. MMIO reads are slow round trips, so drivers avoid them.
- The GPU reaches host memory through DMA, which requires pinned memory and passes through the IOMMU. PCIe is 10 to 100 times slower than VRAM, so data should stay on the GPU.
- Work is submitted through ring buffers of command packets in memory. A doorbell write tells the GPU the write pointer moved, and fences written by the GPU report completion.
- The user-mode driver translates API calls into packets and compiles shaders; the kernel-mode driver owns memory, scheduling, interrupts and recovery. User-mode submission skips the system call but leaves the KMD in control of what each process can access.
- Front ends compile to portable IRs (PTX, SPIR-V, DXIL, AIR); back ends compile those to native ISA, either at run time (JIT, with caches) or ahead of time (fat binaries).
- Preemption granularity trades switch latency against the amount of state to save; instruction-level preemption must save every resident warp's registers and shared memory.
- GPUs are shared by time slicing, spatial sharing or hard partitioning. Partitioning works because L2 slices and memory channels can be assigned to partitions.

## Check Your Understanding

1. Why do drivers avoid reading GPU registers over MMIO in performance-critical code, and what do they do instead?
   <details><summary>Answer</summary>

   An MMIO read is non-posted: the CPU core stalls until the read request crosses PCIe and the reply comes back, which takes from several hundred nanoseconds to microseconds. Writes are posted and cheap. Instead of reading status registers, drivers have the GPU write status and fence values into system memory, which the CPU can read from its cache at normal memory speed.

   </details>

2. A program copies 2 GB to the GPU over PCIe 4.0 x16 at an effective 25 GB/s, then runs a kernel that reads the data once from VRAM at 1 TB/s. How long does each step take? What does this suggest?
   <details><summary>Answer</summary>

   The copy takes 2 / 25 = 0.08 s = 80 ms. The kernel's memory traffic takes 2 / 1000 = 2 ms. The transfer is 40 times longer than the kernel, so the data should either stay on the GPU for many kernels, or the copy should be overlapped with other work using copy engines and multiple queues.

   </details>

3. A ring buffer holds 64 packet slots. The read pointer is 60 and the write pointer is 10 (it has wrapped). How many packets are pending? Why do many designs never fill the last free slot?
   <details><summary>Answer</summary>

   Pending = (10 − 60 + 64) mod 64 = 14 packets (slots 60 to 63 and 0 to 9). If the producer filled every slot, the write pointer would catch up with the read pointer, and "read = write" would mean both empty and full. Keeping one slot free (or keeping a separate count) removes the ambiguity, so at most 63 packets can be pending.

   </details>

4. Why do Vulkan and CUDA programs usually ship SPIR-V or PTX rather than only native GPU machine code? What is the cost?
   <details><summary>Answer</summary>

   Native ISAs change between GPU generations and vendors, so native-only code would not run on future or different GPUs. A portable IR lets the driver compile for the exact GPU present, even one released after the program. The cost is compile time at run time (hitches, slower first launch), which drivers reduce with shader and pipeline caches. CUDA often ships both: native code for known GPUs and PTX as a fallback.

   </details>

5. A GPU has 60 compute units, each with 256 KiB of registers and 64 KiB of shared memory, all in use. Estimate how long instruction-level preemption takes to save the state at 500 GB/s, and how long a workgroup-boundary preemption could take if one workgroup runs for 30 ms.
   <details><summary>Answer</summary>

   State = 60 × 320 KiB = 19,200 KiB ≈ 19.7 MB. At 500 GB/s that is about 39 µs to save (and a similar time to restore later). Workgroup-boundary preemption must wait for running workgroups to finish, so it could take up to 30 ms, longer than a 60 Hz frame. That is the case for instruction-level preemption.

   </details>

6. A cloud provider wants to rent one large GPU to four customers who each need predictable performance and must not see each other's data. Which sharing method fits, and why not the others?
   <details><summary>Answer</summary>

   Hard partitioning (such as MIG). Each customer gets dedicated compute units, L2 slices and memory channels, so neither data nor performance leaks across. Time slicing protects data but gives each customer only a fraction of the time, with switch overheads and jitter. Spatial sharing gives good utilization but customers still compete for L2 and memory bandwidth, so performance is not predictable.

   </details>

## Further Reading

- PCI-SIG, *PCI Express Base Specification* (the revision matching the generation of interest). The definitive reference for BARs, TLPs, MSI-X and SR-IOV.
- HSA Foundation, *HSA Platform System Architecture Specification* and *HSA Runtime Programmer's Reference Manual*. Define user-mode queues, AQL packets, doorbells and signals.
- The Khronos Group, *SPIR-V Specification*, and NVIDIA, *Parallel Thread Execution ISA* (PTX ISA reference). The two most widely used portable GPU IRs.
- The Linux kernel documentation, *GPU Driver Developer's Guide* (the DRM subsystem). A detailed, open view of a real kernel-mode driver stack.

---

[← Previous: Chip-Level Organization](21-chip-level-organization.md) · [Index](README.md) · [Next: Scaling Out →](23-scaling-out.md)
