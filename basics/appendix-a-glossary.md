# Appendix A: Glossary and Vendor Terminology Map

> **Appendices** · [← Previous: Toward Silicon and Beyond](33-toward-silicon.md) · [Index](README.md) · [Next: Math Refresher →](appendix-b-math-refresher.md)

Every GPU vendor and every programming API names the same ideas differently. This book uses one generic term for each idea. This appendix has two parts: a terminology map that translates between the generic terms and each vendor's or API's names (for execution, memory and hardware units), and an alphabetical glossary of the terms used in the book, each with a pointer to the chapter that explains it.

---

## A.1 The thread hierarchy

![Figure A.1: The thread hierarchy with the name each vendor and API uses for every level](images/appA-thread-hierarchy.svg)

*Figure A.1: Threads are grouped into warps that execute in lockstep, warps into workgroups that share one compute unit, and workgroups into the grid of one launch. Each row gives one vendor's or API's names for the four levels.*

## A.2 Terminology map

### Execution model and programming interface

| Generic term (this book) | NVIDIA CUDA | AMD HIP / ROCm | SYCL / Intel oneAPI | Apple Metal | OpenCL C | Vulkan GLSL | Direct3D HLSL |
|---|---|---|---|---|---|---|---|
| thread | thread | thread (AMD docs: work-item) | work-item | thread | work-item | invocation | thread |
| lane | lane | lane | channel (Intel hardware) | SIMD lane | — | — | lane |
| warp | warp | wavefront (wave) | sub-group | SIMD-group | sub-group | subgroup | wave |
| workgroup | thread block (CTA) | workgroup (block) | work-group | threadgroup | work-group | workgroup | thread group |
| grid | grid | grid | ND-range | grid | NDRange | dispatch | dispatch |
| kernel | `__global__` function | `__global__` function | kernel passed to `parallel_for` | `kernel` function | `__kernel` function | compute shader | compute shader |
| launch | `kernel<<<grid, block>>>()` | `hipLaunchKernelGGL` or `<<<...>>>` | `queue.parallel_for(nd_range, ...)` | `dispatchThreadgroups` on a compute encoder | `clEnqueueNDRangeKernel` | `vkCmdDispatch` | `Dispatch` |
| thread index in workgroup | `threadIdx` | `threadIdx` | `item.get_local_id(d)` | `[[thread_position_in_threadgroup]]` | `get_local_id(d)` | `gl_LocalInvocationID` | `SV_GroupThreadID` |
| workgroup index | `blockIdx` | `blockIdx` | `item.get_group(d)` | `[[threadgroup_position_in_grid]]` | `get_group_id(d)` | `gl_WorkGroupID` | `SV_GroupID` |
| global thread index | `blockIdx * blockDim + threadIdx` | same as CUDA | `item.get_global_id(d)` | `[[thread_position_in_grid]]` | `get_global_id(d)` | `gl_GlobalInvocationID` | `SV_DispatchThreadID` |
| workgroup size | `blockDim` | `blockDim` | `item.get_local_range(d)` | `[[threads_per_threadgroup]]` | `get_local_size(d)` | `gl_WorkGroupSize` | `[numthreads(x, y, z)]` |
| workgroup barrier | `__syncthreads()` | `__syncthreads()` | `group_barrier(item.get_group())` | `threadgroup_barrier(mem_flags::mem_threadgroup)` | `barrier(CLK_LOCAL_MEM_FENCE)` | `barrier()` | `GroupMemoryBarrierWithGroupSync()` |
| warp shuffle | `__shfl_sync()` | `__shfl()` | `select_from_group()` | `simd_shuffle()` | `sub_group_shuffle()` (extension) | `subgroupShuffle()` | `WaveReadLaneAt()` |
| warp vote | `__ballot_sync()`, `__any_sync()` | `__ballot()`, `__any()` | `any_of_group()` | `simd_ballot()` | `sub_group_any()` | `subgroupBallot()` | `WaveActiveBallot()` |

In Ember's assembly the same ideas are `%tid` (thread index), `%wgid` (workgroup index), `%ntid` (workgroup size), `BAR` (workgroup barrier) and the 8-lane warp ([Chapter 27](27-specifying-our-gpu.md)).

### Memory spaces

| Generic term | CUDA / HIP | SYCL | Metal | OpenCL C | Vulkan GLSL | HLSL | WGSL (WebGPU) |
|---|---|---|---|---|---|---|---|
| global memory | device memory (`cudaMalloc` / `hipMalloc` pointers) | USM device pointer or buffer accessor | `device` address space | `__global` | storage buffer (`buffer` block) | `RWStructuredBuffer`, `RWByteAddressBuffer` | `var<storage>` |
| shared memory | `__shared__` | `local_accessor` | `threadgroup` address space | `__local` | `shared` | `groupshared` | `var<workgroup>` |
| constant memory | `__constant__` | read-only accessor or kernel arguments | `constant` address space | `__constant` | uniform buffer (`uniform` block) | `cbuffer` / `ConstantBuffer` | `var<uniform>` |
| private (per-thread) memory | local variables (registers; spills go to "local memory") | private (default for locals) | `thread` address space | `__private` (default) | function-local variables | local variables | `var<private>`, `var<function>` |

**Watch out for "local memory".** In OpenCL, `__local` memory is *shared* memory: fast, on-chip and shared by a work-group. In CUDA, "local memory" is the opposite: *per-thread* memory that lives in DRAM (cached), used when a thread's variables do not fit in registers (register spills, large private arrays). AMD calls the same per-thread spill space "scratch" memory.

### Hardware units

Vendors document their hardware to different degrees. A dash means there is no matching public name.

| Generic term | NVIDIA | AMD | Intel | Apple |
|---|---|---|---|---|
| compute unit | Streaming Multiprocessor (SM) | Compute Unit (CU); RDNA pairs two CUs as a Workgroup Processor (WGP) | Xe-core (older: subslice of EUs) | GPU core |
| SIMD unit inside a compute unit | SM sub-partition (processing block), each with its own warp scheduler | SIMD (4 × SIMD16 per GCN/CDNA CU; 2 × SIMD32 per RDNA CU) | Vector engine (XVE; older: execution unit, EU) | — |
| cluster of compute units | Graphics Processing Cluster (GPC), containing Texture Processing Clusters (TPCs) | Shader Engine, divided into Shader Arrays | Render slice | — |
| register file | register file | vector registers (VGPRs) and scalar registers (SGPRs) | general register file (GRF) | register file |
| scalar (per-warp) datapath | uniform datapath and uniform registers (Turing and later) | scalar unit with SGPRs | — | — |
| execution mask | active mask, predicate registers | EXEC mask (and VCC for compare results) | flag registers, channel enables | — |
| shared memory hardware | shared memory (carved from the L1/shared array) | Local Data Share (LDS) | Shared Local Memory (SLM) | threadgroup memory (tile memory in graphics) |
| first-level data cache | L1 data cache (combined with shared memory) | vector L1 (GCN, CDNA); L0 vector cache (RDNA) | L1 cache (combined with SLM) | — |
| last-level GPU cache | L2 cache | L2, plus Infinity Cache on some products | L2 cache | System Level Cache (SLC), shared with the CPU |
| matrix unit | Tensor Core | Matrix Core (CDNA); AI Accelerator (RDNA 3) | Xe Matrix Extensions (XMX) | Neural Accelerators (in recent GPU cores, M5 generation) |
| special function unit | SFU | transcendental unit (RDNA 3) | extended math (EM) | — |
| ray tracing unit | RT Core | Ray Accelerator | Ray Tracing Unit (RTU) | hardware ray tracing (A17 Pro, M3 and later) |
| texture unit | texture unit (TMU) | texture mapping unit (TMU) | sampler | — |
| render output unit | ROP | Render Backend (RB) | pixel backend | — |
| command processor | front end / host interface | Command Processor (CP) with Asynchronous Compute Engines (ACEs) | command streamer | — |
| GPU-to-GPU link | NVLink (with NVSwitch) | Infinity Fabric links (xGMI) | Xe Link | UltraFusion (die-to-die, within one package) |
| native ISA / virtual ISA | SASS / PTX | GCN, RDNA, CDNA ISAs / LLVM AMDGPU IR | Gen / Xe ISA / vISA | not public / AIR (Apple IR) |

Cross-vendor intermediate representations: **SPIR-V** (Khronos: Vulkan, OpenCL), **DXIL** (Microsoft: Direct3D 12) and **WGSL** source (WebGPU), all translated to native ISAs by drivers ([Chapter 8](08-instruction-set-architecture.md)).

---

## A.3 Glossary

[A](#a) · [B](#b) · [C](#c) · [D](#d) · [E](#e) · [F](#f) · [G](#g) · [H](#h) · [I](#i) · [K](#k) · [L](#l) · [M](#m) · [N](#n) · [O](#o) · [P](#p) · [R](#r) · [S](#s) · [T](#t) · [U](#u) · [V](#v) · [W](#w)

Each entry ends with the chapter where the idea is explained.

### A

- **Achieved occupancy.** The average number of warps resident on a compute unit per cycle, divided by the maximum it can hold. Measured by a profiler; compare with theoretical occupancy. *[Ch. 25](25-performance-analysis.md)*
- **Acquire / release.** Memory-ordering rules: an acquire operation keeps later accesses from moving before it, a release keeps earlier accesses from moving after it. Together they let one thread safely publish data to another. *[Ch. 16](16-synchronization-and-consistency.md)*
- **Active mask (execution mask).** A bit per lane saying which lanes of a warp execute the current instruction. Inactive lanes do nothing and write nothing. AMD calls it the EXEC mask. *[Ch. 5](05-simt-execution.md)*
- **Address interleaving.** Spreading consecutive blocks of addresses across memory channels and banks so that streaming accesses use all of them in parallel. *[Ch. 14](14-off-chip-memory.md)*
- **ALU (arithmetic logic unit).** The circuit that performs integer arithmetic, logic and comparison operations. A GPU has one per lane, or more. *[Ch. 3](03-hardware-foundations.md)*
- **Amdahl's law.** The speedup from parallelizing part of a program is limited by the part that stays serial: $1 / ((1-p) + p/n)$. *[Ch. 2](02-parallel-computing-fundamentals.md)*
- **Analytical model.** A set of equations that predicts performance from a few parameters (peak rates, latency, parallelism), without simulating every cycle. The roofline is one. *[Ch. 25](25-performance-analysis.md)*
- **Arithmetic intensity.** Operations performed per byte moved to or from memory (usually DRAM). Low intensity means memory-bound, high means compute-bound. *[Ch. 2](02-parallel-computing-fundamentals.md)*
- **ASIC (application-specific integrated circuit).** A chip manufactured for one design, as opposed to a reprogrammable FPGA. *[Ch. 26](26-hardware-design-methodology.md)*
- **Atomic operation.** A read-modify-write on memory (add, exchange, compare-and-swap, ...) that completes without interference from other threads. *[Ch. 16](16-synchronization-and-consistency.md)*
- **Atomic unit.** Hardware near the cache or memory controller that executes atomic operations, so the data does not travel to the core and back. Ember executes `ATOMADD` in one. *[Ch. 16](16-synchronization-and-consistency.md)*
- **AXI / AXI4-Lite.** Arm's AMBA bus protocols for connecting blocks on a chip; AXI4-Lite is the simple variant for control registers. Ember's host interface uses it. *[Ch. 30](30-assembling-the-chip.md)*

### B

- **Bandwidth.** The rate at which data can be moved, in bytes per second. On GPUs it is usually the scarcest resource. *[Ch. 11](11-memory-hierarchy-overview.md)*
- **Bank (DRAM).** An independent array inside a DRAM chip, with its own row buffer. Accesses to different banks can overlap. *[Ch. 14](14-off-chip-memory.md)*
- **Bank (shared memory).** One of several independent SRAM slices that shared memory is divided into, each able to serve one word per cycle. *[Ch. 12](12-shared-memory-and-caches.md)*
- **Bank conflict.** Two or more lanes accessing different words in the same bank in one instruction, forcing the accesses to be serialized. *[Ch. 12](12-shared-memory-and-caches.md)*
- **Barrier.** A synchronization point that no thread of a group (usually a workgroup) passes until all have reached it. Ember's `BAR`. *[Ch. 16](16-synchronization-and-consistency.md)*
- **Barycentric coordinates.** Three weights that express a point inside a triangle as a mix of its three vertices; used to interpolate vertex attributes across the triangle. *[Ch. 18](18-fixed-function-graphics-hardware.md)*
- **BF16 (bfloat16).** A 16-bit floating-point format with FP32's 8-bit exponent and a 7-bit fraction: FP32's range at low precision, popular for machine learning. *[Ch. 9](09-execution-units-and-number-formats.md)*
- **Binning (rendering).** Sorting triangles into the screen tiles they touch, the first pass of tile-based rendering. *[Ch. 19](19-rendering-architectures.md)*
- **Blending.** Combining a new fragment's colour with the colour already in the frame buffer (for transparency, for example), done by the render output units. *[Ch. 18](18-fixed-function-graphics-hardware.md)*
- **Block RAM (BRAM).** Dedicated SRAM blocks inside an FPGA. Ember's register file is built from them, and its caches and shared memory naturally map to them too. *[Ch. 26](26-hardware-design-methodology.md)*
- **Boost clock.** A clock frequency above the guaranteed base clock that the GPU uses when power, current and temperature limits allow. *[Ch. 24](24-power-clocks-thermals.md)*
- **Broadcast.** Delivering one memory word to many lanes in a single access, for example when all lanes read the same shared-memory address. *[Ch. 12](12-shared-memory-and-caches.md)*
- **BVH (bounding volume hierarchy).** A tree of nested bounding boxes around scene geometry, used to find ray–triangle intersections without testing every triangle. *[Ch. 20](20-modern-graphics-features.md)*

### C

- **Cache line.** The unit of data a cache stores and transfers, for example 64 or 128 bytes. Ember uses 64-byte lines. *[Ch. 12](12-shared-memory-and-caches.md)*
- **Chiplet.** One of several smaller dies combined in one package to act as a single larger chip. *[Ch. 23](23-scaling-out.md)*
- **Clock gating.** Stopping the clock to a group of flip-flops whose unit is idle, so they and the logic they drive stop switching. *[Ch. 24](24-power-clocks-thermals.md)*
- **Coalescing.** Combining the memory addresses of a warp's lanes into as few memory transactions as possible, ideally one per cache line. *[Ch. 13](13-load-store-path.md)*
- **cocotb.** A Python framework for writing testbenches for hardware designs that run in an HDL simulator. *[Ch. 26](26-hardware-design-methodology.md)*
- **Coherence (cache coherence).** The guarantee that all caches agree on the value of each memory location. GPUs usually provide only weak or software-managed coherence. *[Ch. 12](12-shared-memory-and-caches.md)*
- **Combinational logic.** Logic whose outputs depend only on its current inputs, with no memory (adders, multiplexers, decoders). *[Ch. 3](03-hardware-foundations.md)*
- **Command buffer / command queue.** A list of GPU commands (launches, copies, draws) built by software and consumed by the GPU's command processor. *[Ch. 22](22-host-interface-and-software-stack.md)*
- **Command processor.** The GPU front-end unit that reads commands from memory, parses them and starts work. *[Ch. 21](21-chip-level-organization.md)*
- **Compute-bound.** Limited by arithmetic throughput rather than memory bandwidth or latency. *[Ch. 2](02-parallel-computing-fundamentals.md)*
- **Compute shader.** A graphics-API program that runs general computation on the GPU outside the rendering pipeline; the graphics APIs' version of a kernel. *[Ch. 17](17-graphics-pipeline.md)*
- **Compute unit.** This book's generic name for a GPU core: a block with its own instruction fetch, warp schedulers, register file, execution lanes and shared memory. NVIDIA: SM; AMD: CU; Intel: Xe-core; Apple: GPU core. *[Ch. 7](07-anatomy-of-a-compute-unit.md)*
- **Constant memory.** Read-only memory, cached on chip, for values that all threads read (kernel parameters, uniforms). *[Ch. 11](11-memory-hierarchy-overview.md)*
- **Context switch.** Saving one program's GPU state and loading another's so they can share the GPU. *[Ch. 22](22-host-interface-and-software-stack.md)*
- **Crossbar.** An interconnect that can connect any of N inputs to any of M outputs at the same time, for example compute units to L2 slices. *[Ch. 21](21-chip-level-organization.md)*
- **CXL (Compute Express Link).** An industry interconnect standard built on PCIe signalling that adds cache-coherent and memory-expansion protocols. *[Ch. 23](23-scaling-out.md)*

### D

- **Dark silicon.** The part of a chip that must be idle or slowed at any moment because powering all transistors at full speed would exceed the power budget. *[Ch. 24](24-power-clocks-thermals.md)*
- **Denormal (subnormal) number.** A floating-point value smaller than the smallest normal number, stored with leading zeros in the significand. Many GPUs, and Ember, can flush them to zero. *[Ch. 9](09-execution-units-and-number-formats.md)*
- **Depth buffer (Z-buffer).** A per-pixel buffer holding the depth of the closest surface drawn so far, used to hide surfaces behind others. *[Ch. 18](18-fixed-function-graphics-hardware.md)*
- **Direct-mapped cache.** A cache in which each memory line can go in exactly one place. Simple and fast but prone to conflicts; Ember's L1 and instruction cache are direct-mapped. *[Ch. 12](12-shared-memory-and-caches.md)*
- **Dispatcher (workgroup dispatcher).** Hardware that assigns workgroups of a launch to compute units with free resources. *[Ch. 21](21-chip-level-organization.md)*
- **Divergence (branch divergence).** Lanes of one warp taking different paths at a branch, so the warp must run each path with part of its lanes masked off. *[Ch. 5](05-simt-execution.md)*
- **DMA engine (copy engine).** A unit that copies data between host and GPU memory (or within GPU memory) without using the compute units. *[Ch. 22](22-host-interface-and-software-stack.md)*
- **Doorbell.** A memory-mapped register that software writes to tell the GPU that new commands are waiting in a queue. *[Ch. 22](22-host-interface-and-software-stack.md)*
- **DRAM (dynamic RAM).** Dense memory that stores bits as charge on capacitors and must be refreshed; used for GPU main memory. *[Ch. 14](14-off-chip-memory.md)*
- **Driver.** The software that controls the GPU: a kernel-mode part (memory management, scheduling, interrupts) and a user-mode part (API implementation, shader compiler). *[Ch. 22](22-host-interface-and-software-stack.md)*
- **DVFS (dynamic voltage and frequency scaling).** Changing a chip's supply voltage and clock frequency at run time to trade performance for power. *[Ch. 24](24-power-clocks-thermals.md)*
- **Dynamic power.** Power spent charging and discharging capacitance when signals switch: $\alpha C V^2 f$. *[Ch. 24](24-power-clocks-thermals.md)*

### E

- **Early-Z.** Running the depth test before the fragment shader, so fragments that will be hidden are never shaded. *[Ch. 18](18-fixed-function-graphics-hardware.md)*
- **Edge function.** A linear function of pixel position whose sign tells which side of a triangle edge a pixel lies on; three of them decide whether a pixel is inside a triangle. *[Ch. 18](18-fixed-function-graphics-hardware.md)*
- **Eligible warp.** A resident warp whose next instruction can issue this cycle (operands ready, unit free, not at a barrier). *[Ch. 6](06-latency-hiding-and-scheduling.md)*
- **Ember.** The small SIMT GPU designed and built in Part VII of this book: 4 cores, 8-lane warps, 8 warps per core, running on an FPGA at 100 MHz. *[Ch. 27](27-specifying-our-gpu.md)*

### F

- **Fence (memory fence).** An instruction that orders memory operations: accesses before it become visible before accesses after it, at a given scope. *[Ch. 16](16-synchronization-and-consistency.md)*
- **Fixed-function hardware.** Hardware built for one specific task (rasterization, texture filtering, blending, video decoding) rather than running programs. *[Ch. 18](18-fixed-function-graphics-hardware.md)*
- **Fixed point.** A number format that stores a fraction as an integer with an implied binary point, for example 16 integer bits and 16 fraction bits. *[App. B](appendix-b-math-refresher.md)*
- **Flip-flop.** A one-bit storage element that captures its input on a clock edge; the building block of registers and state machines. *[Ch. 3](03-hardware-foundations.md)*
- **FLOP, FLOP/s.** A floating-point operation, and floating-point operations per second. An FMA counts as two. *[Ch. 2](02-parallel-computing-fundamentals.md)*
- **Flynn's taxonomy.** Classification of computers by instruction and data streams: SISD, SIMD, MISD, MIMD. *[Ch. 2](02-parallel-computing-fundamentals.md)*
- **FMA (fused multiply-add).** Computes $a \times b + c$ with a single rounding at the end. The basic operation of GPU arithmetic; Ember's `FFMA`. *[Ch. 9](09-execution-units-and-number-formats.md)*
- **FP8.** 8-bit floating-point formats (commonly E4M3 and E5M2) used for machine-learning training and inference. *[Ch. 9](09-execution-units-and-number-formats.md)*
- **FP16, FP32, FP64.** IEEE-754 binary16 (half), binary32 (single) and binary64 (double) precision floating-point formats. *[Ch. 9](09-execution-units-and-number-formats.md)*
- **FPGA (field-programmable gate array).** A chip of configurable logic blocks, memories and wiring that can be programmed to implement any digital design; Ember's first home. *[Ch. 26](26-hardware-design-methodology.md)*
- **Fragment / fragment shader (pixel shader).** A fragment is a candidate pixel produced by rasterizing a primitive; the fragment shader computes its colour. *[Ch. 17](17-graphics-pipeline.md)*
- **Frame buffer.** The memory holding the image being rendered (colour, and often depth and stencil). *[Ch. 17](17-graphics-pipeline.md)*
- **Functional simulator.** A program that executes an ISA instruction by instruction, producing correct results without modelling timing. Ember's `ember_sim.py`. *[Ch. 25](25-performance-analysis.md)*

### G

- **GDDR.** Graphics DRAM: high-speed DRAM chips soldered on the board around the GPU, with fast, narrow interfaces. *[Ch. 14](14-off-chip-memory.md)*
- **Geometric mean.** The $n$-th root of the product of $n$ values; the correct average for ratios such as speedups. *[App. B](appendix-b-math-refresher.md)*
- **Global memory.** Memory visible to all threads of all workgroups, backed by DRAM and cached. *[Ch. 11](11-memory-hierarchy-overview.md)*
- **GPGPU.** General-purpose computing on GPUs: using graphics processors for non-graphics work. *[Ch. 1](01-why-gpus-exist.md)*
- **GPGPU-Sim.** An open-source cycle-level simulator of NVIDIA-like GPUs used widely in architecture research; Accel-Sim builds on it. *[Ch. 25](25-performance-analysis.md)*
- **Graphics pipeline.** The sequence of stages that turns 3D geometry into pixels: input assembly, vertex shading, rasterization, fragment shading, output merging. *[Ch. 17](17-graphics-pipeline.md)*
- **Grid.** All workgroups of one kernel launch. OpenCL: NDRange; Vulkan and Direct3D: dispatch. *[Ch. 4](04-gpu-programming-models.md)*
- **Gustafson's law.** With more processors, people solve bigger problems, so the parallel part grows and the achievable speedup is larger than Amdahl's law suggests for a fixed problem size. *[Ch. 2](02-parallel-computing-fundamentals.md)*

### H

- **Hazard.** A situation in a pipeline where the next instruction cannot proceed correctly yet: data hazards (waiting on a result), structural hazards (unit busy) and control hazards (branches). *[Ch. 3](03-hardware-foundations.md)*
- **HBM (high-bandwidth memory).** Stacked DRAM dies placed next to the GPU in the same package, connected by a very wide interface. *[Ch. 14](14-off-chip-memory.md)*
- **HDL (hardware description language).** A language for describing hardware, such as Verilog, SystemVerilog or VHDL. *[Ch. 26](26-hardware-design-methodology.md)*
- **Homogeneous coordinates.** Representing a 3D point as $(x, y, z, w)$ so that translation and perspective can be expressed as $4 \times 4$ matrix multiplications. *[App. B](appendix-b-math-refresher.md)*
- **Host and device.** The host is the CPU and its program, which allocates GPU memory, copies data and launches work; the device is the GPU it controls. *[Ch. 4](04-gpu-programming-models.md)*

### I

- **I-cache (instruction cache).** A cache holding a compute unit's recently fetched instructions. *[Ch. 7](07-anatomy-of-a-compute-unit.md)*
- **IEEE 754.** The standard that defines floating-point formats, rounding and special values (infinities, NaNs). *[Ch. 9](09-execution-units-and-number-formats.md)*
- **Immediate-mode rendering.** Rendering each triangle to the frame buffer in memory as it arrives, as desktop GPUs traditionally do. *[Ch. 19](19-rendering-architectures.md)*
- **Independent thread scheduling.** A SIMT design in which each thread has its own program counter, so threads of a warp can make progress independently (for example, through locks) while still executing together when converged. *[Ch. 5](05-simt-execution.md)*
- **Instruction buffer.** Per-warp storage for decoded instructions waiting to issue. *[Ch. 7](07-anatomy-of-a-compute-unit.md)*
- **Interconnect / network-on-chip (NoC).** The on-chip network that connects compute units, caches and memory controllers. *[Ch. 21](21-chip-level-organization.md)*
- **IR (intermediate representation).** A compiler's internal program form between source code and machine code, such as LLVM IR, SPIR-V or DXIL. *[Ch. 8](08-instruction-set-architecture.md)*
- **ISA (instruction set architecture).** The set of instructions, registers and encodings that a processor's hardware executes. *[Ch. 8](08-instruction-set-architecture.md)*
- **Issue.** Sending an instruction from the scheduler to an execution unit. *[Ch. 6](06-latency-hiding-and-scheduling.md)*
- **Issue-slot utilization.** The fraction of cycles in which a scheduler issued an instruction. *[Ch. 25](25-performance-analysis.md)*

### K

- **Kernel.** A function launched on the GPU and executed by every thread of a grid. In graphics APIs, the equivalent is a (compute) shader. *[Ch. 4](04-gpu-programming-models.md)*

### L

- **L1 cache.** The first-level data cache inside each compute unit. Often shares SRAM with shared memory. *[Ch. 12](12-shared-memory-and-caches.md)*
- **L2 cache.** The second-level cache, shared by all compute units and split into slices near the memory controllers. Ember v1 has none. *[Ch. 12](12-shared-memory-and-caches.md)*
- **Lane.** One SIMD slot of a warp: the hardware datapath that executes one thread's copy of each instruction. *[Ch. 5](05-simt-execution.md)*
- **Latency.** The time from starting an operation to getting its result, for example a few hundred cycles for a DRAM load. *[Ch. 11](11-memory-hierarchy-overview.md)*
- **Latency hiding.** Keeping execution units busy during long operations by switching to other ready warps. *[Ch. 6](06-latency-hiding-and-scheduling.md)*
- **Leakage (static power).** Power drawn by transistors that are not switching, because "off" transistors still conduct a little current: $V \times I_{\text{leak}}$. *[Ch. 24](24-power-clocks-thermals.md)*
- **Little's law.** In a steady system, items in flight = throughput × latency; for memory, bytes in flight = bandwidth × latency. *[Ch. 25](25-performance-analysis.md)*
- **Load/store unit (LSU).** The execution unit that computes addresses and performs memory accesses for a warp. *[Ch. 13](13-load-store-path.md)*
- **Local memory.** An ambiguous term: in OpenCL, memory shared by a work-group (this book's shared memory); in CUDA, per-thread spill memory in DRAM. *[Ch. 11](11-memory-hierarchy-overview.md)*
- **LPDDR.** Low-power DRAM used in phones, laptops and some integrated GPUs. *[Ch. 14](14-off-chip-memory.md)*
- **LUT (lookup table).** The basic logic element of an FPGA: a small memory that implements any Boolean function of its few inputs. *[Ch. 26](26-hardware-design-methodology.md)*

### M

- **Matrix unit (tensor core).** An execution unit that performs a small matrix multiply-accumulate per instruction, giving far more operations per cycle and per joule than scalar FMAs. NVIDIA: Tensor Core; AMD: Matrix Core; Intel: XMX. *[Ch. 9](09-execution-units-and-number-formats.md)*
- **Memory consistency model.** The rules that say in which orders memory operations from different threads may become visible to each other. *[Ch. 16](16-synchronization-and-consistency.md)*
- **Memory controller.** The unit that turns memory requests into DRAM commands and schedules them for efficiency. *[Ch. 14](14-off-chip-memory.md)*
- **Memory-bound.** Limited by memory bandwidth rather than computation. *[Ch. 2](02-parallel-computing-fundamentals.md)*
- **Mesh shader.** A compute-like shader stage that produces small batches of vertices and triangles directly, replacing the fixed vertex-processing front end. *[Ch. 20](20-modern-graphics-features.md)*
- **MIMD.** Multiple instruction streams, multiple data streams: independent processors each running their own program, such as multicore CPUs. *[Ch. 2](02-parallel-computing-fundamentals.md)*
- **Mipmap.** A chain of pre-filtered, successively half-sized copies of a texture, used to avoid aliasing when the texture is shown small. *[Ch. 18](18-fixed-function-graphics-hardware.md)*
- **MMIO (memory-mapped I/O).** Accessing device registers through ordinary load and store addresses, as the host does with Ember's control registers. *[Ch. 22](22-host-interface-and-software-stack.md)*
- **MMU (memory management unit).** Hardware that translates virtual addresses to physical addresses using page tables. *[Ch. 15](15-virtual-memory.md)*
- **MSAA (multisample anti-aliasing).** Anti-aliasing that tests coverage and depth at several sample points per pixel but shades each pixel only once per triangle. *[Ch. 18](18-fixed-function-graphics-hardware.md)*
- **MSHR (miss status holding register).** An entry that tracks one outstanding cache miss, allowing a non-blocking cache to keep serving requests while misses are pending. *[Ch. 13](13-load-store-path.md)*

### N

- **NaN (not a number).** A floating-point value representing an undefined result, such as $0/0$. Ember returns the canonical NaN `0x7FC00000`. *[Ch. 9](09-execution-units-and-number-formats.md)*
- **NVLink.** NVIDIA's high-bandwidth link between GPUs (and between GPUs and some CPUs). *[Ch. 23](23-scaling-out.md)*

### O

- **Occupancy.** How many warps are resident on a compute unit compared with the maximum, limited by registers, shared memory and warp slots. *[Ch. 6](06-latency-hiding-and-scheduling.md)*
- **Operand collector.** Hardware that gathers an instruction's source operands from banked register files over several cycles, hiding bank conflicts. *[Ch. 10](10-register-file-design.md)*
- **Out-of-order execution.** A CPU technique that executes instructions as soon as their inputs are ready rather than in program order. GPUs mostly avoid it, relying on many warps instead. *[Ch. 1](01-why-gpus-exist.md)*

### P

- **Page fault.** An access to a virtual page with no valid translation, which must be handled (by mapping or migrating memory) before the access can complete. *[Ch. 15](15-virtual-memory.md)*
- **Page table.** The in-memory data structure that maps virtual pages to physical pages. *[Ch. 15](15-virtual-memory.md)*
- **PCIe (PCI Express).** The standard serial bus connecting discrete GPUs to the host. *[Ch. 22](22-host-interface-and-software-stack.md)*
- **Performance counter.** A hardware counter that counts events such as instructions issued, cache misses or stall cycles, read by profilers. *[Ch. 25](25-performance-analysis.md)*
- **Performance per watt.** Useful work per second divided by power, equivalently work per joule; the main design target of a power-limited chip. *[Ch. 24](24-power-clocks-thermals.md)*
- **Pipelining.** Splitting work into stages so that several instructions are in progress at once, one per stage. *[Ch. 3](03-hardware-foundations.md)*
- **Power gating.** Disconnecting an idle block from its power supply with switch transistors, removing its leakage at the cost of losing state and slow wake-up. *[Ch. 24](24-power-clocks-thermals.md)*
- **Predication.** Executing an instruction only in lanes whose predicate bit is set, instead of branching. *[Ch. 5](05-simt-execution.md)*
- **Preemption.** Interrupting running GPU work to let other work run, at instruction, warp, workgroup or draw-call granularity. *[Ch. 22](22-host-interface-and-software-stack.md)*
- **Primitive.** A basic shape the graphics pipeline draws: point, line or triangle. *[Ch. 17](17-graphics-pipeline.md)*
- **Profiler.** A tool that measures a program's behaviour using timestamps, performance counters and sampling, such as Nsight Compute, rocprof or Xcode's GPU tools. *[Ch. 25](25-performance-analysis.md)*
- **PTX.** NVIDIA's virtual ISA, translated to the native ISA (SASS) by the driver or an offline compiler. *[Ch. 8](08-instruction-set-architecture.md)*

### R

- **Rasterization.** Determining which pixels (or samples) a primitive covers and producing fragments for them. *[Ch. 18](18-fixed-function-graphics-hardware.md)*
- **Ray tracing unit.** Fixed-function hardware that traverses BVHs and tests ray–box and ray–triangle intersections. NVIDIA: RT Core; AMD: Ray Accelerator. *[Ch. 20](20-modern-graphics-features.md)*
- **Reconvergence.** The point after a divergent branch where the lanes that took different paths run together again. *[Ch. 5](05-simt-execution.md)*
- **Register file.** The fast SRAM holding every resident thread's registers. On GPUs it is often the largest on-chip memory in a compute unit. *[Ch. 10](10-register-file-design.md)*
- **Register spilling.** Storing variables to memory because a thread needs more registers than are available. *[Ch. 10](10-register-file-design.md)*
- **Render output unit (ROP).** Fixed-function hardware at the end of the graphics pipeline that performs depth and stencil tests, blending and writes to the frame buffer. *[Ch. 18](18-fixed-function-graphics-hardware.md)*
- **Ridge point.** On a roofline plot, the arithmetic intensity at which the memory roof meets the compute roof: peak FLOP/s divided by peak bandwidth. *[Ch. 25](25-performance-analysis.md)*
- **Ring buffer.** A circular buffer in memory used as a command queue: the host writes at the tail, the GPU reads from the head. *[Ch. 22](22-host-interface-and-software-stack.md)*
- **Roofline model.** A plot of attainable performance against arithmetic intensity, bounded by peak bandwidth and peak compute. *[Ch. 25](25-performance-analysis.md)*
- **Round-robin scheduling.** Choosing among ready candidates in a rotating order, so each gets a turn. Ember's warp scheduler is loosely round-robin. *[Ch. 6](06-latency-hiding-and-scheduling.md)*
- **Round to nearest even.** The default IEEE-754 rounding mode: round to the nearest representable value, and on an exact tie choose the one with an even last bit. *[App. B](appendix-b-math-refresher.md)*
- **RTL (register-transfer level).** A hardware description in terms of registers and the logic between them, written in an HDL and turned into gates by synthesis. *[Ch. 26](26-hardware-design-methodology.md)*

### S

- **Scalar unit.** An execution unit that computes values shared by a whole warp (addresses, loop counters) once rather than per lane. AMD: SALU. *[Ch. 7](07-anatomy-of-a-compute-unit.md)*
- **Scoreboard.** Hardware that tracks which registers have results still pending, so an instruction issues only when its operands are ready. *[Ch. 6](06-latency-hiding-and-scheduling.md)*
- **Scratchpad memory.** On-chip memory managed explicitly by software rather than automatically like a cache; shared memory is a scratchpad. *[Ch. 12](12-shared-memory-and-caches.md)*
- **Sequential logic.** Logic with state (flip-flops, registers), whose outputs depend on past inputs as well as current ones. *[Ch. 3](03-hardware-foundations.md)*
- **Shader.** A program run by the GPU for a stage of the graphics pipeline (vertex, fragment, mesh, compute and others). *[Ch. 17](17-graphics-pipeline.md)*
- **Shared memory.** Fast on-chip memory shared by the threads of one workgroup. AMD: LDS; Intel: SLM; Apple: threadgroup memory; OpenCL: local memory. *[Ch. 12](12-shared-memory-and-caches.md)*
- **Sign extension.** Widening a two's-complement number by copying its sign bit into the new high bits, so its value is unchanged. *[App. B](appendix-b-math-refresher.md)*
- **SIMD.** Single instruction, multiple data: one instruction operates on a vector of data elements. *[Ch. 2](02-parallel-computing-fundamentals.md)*
- **SIMD efficiency.** The average fraction of a warp's lanes that are active per issued instruction; reduced by divergence and partial warps. *[Ch. 25](25-performance-analysis.md)*
- **SIMT.** Single instruction, multiple threads: a SIMD machine programmed as many scalar threads, with hardware masks handling divergence. *[Ch. 5](05-simt-execution.md)*
- **SIMT stack.** A per-warp stack of program counters and masks used to handle divergent branches and reconvergence. Ember's holds 16 entries. *[Ch. 5](05-simt-execution.md)*
- **Special function unit (SFU).** An execution unit for transcendental and other complex functions such as reciprocal, square root, sine and exponential, usually approximated. *[Ch. 9](09-execution-units-and-number-formats.md)*
- **SPIR-V.** Khronos's binary intermediate language for shaders and kernels, used by Vulkan and OpenCL. *[Ch. 8](08-instruction-set-architecture.md)*
- **SRAM (static RAM).** Fast memory made of flip-flop-like cells that needs no refresh; used for registers, caches and shared memory. *[Ch. 11](11-memory-hierarchy-overview.md)*
- **Stall.** A cycle in which a warp (or a pipeline) cannot proceed, for example because an operand is not ready. Profilers report stall reasons. *[Ch. 6](06-latency-hiding-and-scheduling.md)*
- **Synthesis.** Translating RTL into a netlist of gates (for an ASIC) or LUTs and flip-flops (for an FPGA). *[Ch. 26](26-hardware-design-methodology.md)*

### T

- **Tail effect.** Idle compute units during the last partial wave of workgroups in a launch. *[Ch. 25](25-performance-analysis.md)*
- **Tessellation.** Subdividing patches into many smaller triangles on the GPU, controlled by shaders. *[Ch. 17](17-graphics-pipeline.md)*
- **Texture unit.** Fixed-function hardware that computes texel addresses, fetches texels through a texture cache and filters them. *[Ch. 18](18-fixed-function-graphics-hardware.md)*
- **Thermal throttling.** Lowering clocks and voltage to keep the chip below its temperature limit. *[Ch. 24](24-power-clocks-thermals.md)*
- **Thread.** One instance of a kernel or shader, with its own registers and indices. Executed by one lane. *[Ch. 4](04-gpu-programming-models.md)*
- **Throughput.** Work completed per unit time. GPUs are designed for throughput rather than the latency of any one thread. *[Ch. 1](01-why-gpus-exist.md)*
- **Tile-based rendering.** Rendering the screen one small tile at a time in on-chip memory, after binning the geometry, to save DRAM bandwidth. *[Ch. 19](19-rendering-architectures.md)*
- **Tiling (loop tiling, blocking).** Restructuring a computation to work on blocks of data that fit in fast memory, so each loaded value is reused many times. *[Ch. 12](12-shared-memory-and-caches.md)*
- **Timing closure.** Making a design meet its target clock frequency by fixing paths whose delay is too long. *[Ch. 33](33-toward-silicon.md)*
- **TLB (translation lookaside buffer).** A cache of recent virtual-to-physical address translations. *[Ch. 15](15-virtual-memory.md)*
- **Two's complement.** The standard binary encoding of signed integers, in which the top bit has weight $-2^{n-1}$. *[App. B](appendix-b-math-refresher.md)*

### U

- **ULP (unit in the last place).** The gap between a floating-point number and the next representable one; used to state accuracy. *[App. B](appendix-b-math-refresher.md)*
- **Unified memory.** A single address space shared by CPU and GPU, with data migrated or accessed coherently as needed. *[Ch. 15](15-virtual-memory.md)*
- **Unified shader architecture.** A design in which all shader stages run on the same pool of programmable cores instead of separate vertex and pixel units. *[Ch. 17](17-graphics-pipeline.md)*

### V

- **Variable-rate shading.** Shading some screen regions at a coarser rate (one shade per 2×2 pixels, for example) to save work where detail is not visible. *[Ch. 20](20-modern-graphics-features.md)*
- **Verilator.** An open-source tool that compiles Verilog/SystemVerilog into fast C++ simulation models. *[Ch. 26](26-hardware-design-methodology.md)*
- **Vertex shader.** The shader stage that transforms each vertex, typically from object space to clip space. *[Ch. 17](17-graphics-pipeline.md)*
- **Virtual ISA.** A stable, hardware-independent instruction set (PTX, SPIR-V, DXIL) that drivers translate into each GPU's native ISA. *[Ch. 8](08-instruction-set-architecture.md)*
- **Virtual memory.** Giving each program its own address space, mapped to physical memory through page tables. Not in Ember v1. *[Ch. 15](15-virtual-memory.md)*

### W

- **Warp.** A group of threads executed in lockstep by one SIMD unit, sharing a program counter and an active mask. AMD: wavefront; Vulkan/OpenCL: subgroup; Metal: SIMD-group. Ember's warps have 8 threads. *[Ch. 5](05-simt-execution.md)*
- **Warp scheduler.** The hardware that chooses, each cycle, which ready warp issues next. *[Ch. 6](06-latency-hiding-and-scheduling.md)*
- **Workgroup.** A group of threads that run on one compute unit, share shared memory and can synchronize with barriers. NVIDIA: thread block; Metal: threadgroup. *[Ch. 4](04-gpu-programming-models.md)*
- **Write-allocate / no-write-allocate.** Whether a store that misses in a cache brings the line into the cache (allocate) or goes straight to the next level (no allocate). Ember's L1 is no-write-allocate. *[Ch. 12](12-shared-memory-and-caches.md)*
- **Write-back / write-through.** Whether a cache sends stores to the next level only when a dirty line is evicted (write-back) or immediately (write-through). Ember's L1 is write-through. *[Ch. 12](12-shared-memory-and-caches.md)*

---

[← Previous: Toward Silicon and Beyond](33-toward-silicon.md) · [Index](README.md) · [Next: Math Refresher →](appendix-b-math-refresher.md)
