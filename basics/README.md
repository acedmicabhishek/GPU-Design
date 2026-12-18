# GPU Architecture: From Basics to Building Our Own

This chapter explains how GPUs work, from first principles up to a full chip, and ends with designing our own GPU.

It is vendor-neutral. When vendors use different names for the same idea, the chapters use one generic term and list the vendor names next to it. For example, a group of threads that run in lockstep is a *warp* (NVIDIA), a *wavefront* (AMD), a *subgroup* (Vulkan/OpenCL) or a *SIMD-group* (Metal).

Part VII builds **Ember**, a small compute GPU for an FPGA board (4 cores, 8 threads per warp, its own 32-bit instruction set). Chapters 1–25 each end with design notes for Ember, and [Chapter 27](27-specifying-our-gpu.md) is its full specification. The working assembler, simulator, runtime and compiler are in [code/ember-sw/](code/ember-sw/).

---

## Chapter Index

### Part I: Foundations

**[1. Why GPUs Exist](01-why-gpus-exist.md)**
- Latency-oriented (CPU) vs. throughput-oriented (GPU) design
- History: fixed-function graphics → programmable shaders → unified shaders → GPGPU → AI accelerators
- Where GPUs win and where they lose

**[2. Parallel Computing Fundamentals](02-parallel-computing-fundamentals.md)**
- Data, task and pipeline parallelism
- Flynn's taxonomy (SISD, SIMD, MIMD) and where SIMT fits
- Amdahl's and Gustafson's laws
- Arithmetic intensity: compute-bound vs. bandwidth-bound work

**[3. Hardware Foundations Refresher](03-hardware-foundations.md)**
- Transistors, logic gates, combinational vs. sequential logic
- Datapath and control, pipelining, hazards
- Clocks, timing, area and power (P ≈ αCV²f)
- How a simple CPU runs an instruction: the baseline a GPU departs from

### Part II: The Programming and Execution Model

**[4. GPU Programming Models](04-gpu-programming-models.md)**
- Kernels, host vs. device, kernel launches
- Thread hierarchy: thread → warp → workgroup → grid
- One idea, many APIs: CUDA, HIP, OpenCL, SYCL, Vulkan, Metal, DirectX, WebGPU
- Terminology map across vendors

**[5. SIMT Execution](05-simt-execution.md)**
- Lockstep execution and execution masks
- Branch divergence, reconvergence and predication
- Independent thread scheduling

**[6. Latency Hiding and Scheduling](06-latency-hiding-and-scheduling.md)**
- Why GPUs switch threads instead of relying on big caches and speculation
- Warp schedulers and issue policies (round-robin, greedy-then-oldest)
- Scoreboarding and dependency tracking
- Occupancy and what limits it (registers, shared memory, warp slots)

### Part III: Inside the Compute Core

**[7. Anatomy of a Compute Unit](07-anatomy-of-a-compute-unit.md)**
- SM / CU / Xe-core / shader core: one idea, different names
- Front end: fetch, instruction cache, decode, instruction buffer
- Back end: dispatch, execution lanes, load/store unit, special function units

**[8. Instruction Set Architecture](08-instruction-set-architecture.md)**
- What a GPU ISA must express: vector ops, scalar ops, predicates, barriers
- Instruction encoding, register addressing, immediates
- Virtual ISAs and IRs (PTX, SPIR-V, DXIL) vs. native machine ISAs
- The compiler's job: register allocation, instruction scheduling, divergence handling

**[9. Execution Units and Number Formats](09-execution-units-and-number-formats.md)**
- Integer ALUs, floating-point units, fused multiply-add
- IEEE-754 and where GPUs deviate from it
- Precision formats: FP64, FP32, FP16, BF16, FP8, INT8, INT4
- Special function units (sin, cos, rsqrt, exp)
- Matrix / tensor units

**[10. Register File Design](10-register-file-design.md)**
- Why GPUs have huge register files
- Banking, ports, bank conflicts, operand collectors
- Register reuse caches
- Area and power trade-offs

### Part IV: The Memory System

**[11. Memory Hierarchy Overview](11-memory-hierarchy-overview.md)**
- Registers → shared memory → L1 → L2 → DRAM: size, latency and bandwidth at each level
- Why bandwidth is the scarcest resource on a GPU

**[12. Shared Memory and Caches](12-shared-memory-and-caches.md)**
- Scratchpad memory (shared memory / LDS / threadgroup memory) vs. caches
- Banking and bank conflicts
- L1/L2 organization, write policies, replacement
- Cache coherence on GPUs, and why it is usually weak

**[13. The Load/Store Path and Access Patterns](13-load-store-path.md)**
- Address generation, coalescing, memory transactions
- Strided, scattered and broadcast accesses
- Miss handling: MSHRs and non-blocking caches

**[14. Off-Chip Memory](14-off-chip-memory.md)**
- DRAM basics: banks, rows, columns, refresh
- GDDR vs. HBM vs. LPDDR
- Memory controllers: request scheduling, channels, address interleaving
- Memory compression

**[15. Virtual Memory and Address Translation](15-virtual-memory.md)**
- GPU MMU, page tables, TLB hierarchy
- Page faults and virtual memory shared with the CPU

**[16. Synchronization and Memory Consistency](16-synchronization-and-consistency.md)**
- Barriers and atomics, and where atomics are executed
- Memory models: scopes (workgroup, device, system), acquire/release, fences

### Part V: The Graphics Pipeline

**[17. The Graphics Pipeline End to End](17-graphics-pipeline.md)**
- Input assembly → vertex → tessellation/geometry → rasterization → fragment → output merge
- Mapping logical stages onto unified shader cores

**[18. Fixed-Function Graphics Hardware](18-fixed-function-graphics-hardware.md)**
- Triangle setup and the rasterizer
- Texture units: addressing, filtering, mipmapping, texture caches
- Render output units: depth/stencil test, blending, MSAA, color compression

**[19. Rendering Architectures](19-rendering-architectures.md)**
- Immediate-mode vs. tile-based rendering
- Why mobile GPUs use tiles and on-chip tile memory

**[20. Modern Graphics Features](20-modern-graphics-features.md)**
- Mesh and task shaders
- Ray tracing hardware: BVHs, traversal and intersection units
- Variable-rate shading and bindless resources

### Part VI: The Whole Chip and System

**[21. Chip-Level Organization](21-chip-level-organization.md)**
- Clusters of cores (GPC / Shader Engine / slice)
- On-chip interconnect: crossbars and networks-on-chip
- Command processor and workgroup dispatch

**[22. Host Interface and Software Stack](22-host-interface-and-software-stack.md)**
- Bus interface (PCIe), DMA engines, doorbells, command queues and ring buffers
- Kernel driver, user-mode driver, runtime, shader compiler
- Context switching, preemption, sharing a GPU between programs

**[23. Scaling Out](23-scaling-out.md)**
- Multi-GPU systems and GPU-to-GPU links (NVLink, Infinity Fabric, CXL)
- Chiplets and advanced packaging

**[24. Power, Clocks and Thermals](24-power-clocks-thermals.md)**
- Dynamic and static power; clock gating and power gating
- DVFS and boost clocks
- Performance per watt as the design target

**[25. Performance Analysis](25-performance-analysis.md)**
- The roofline model
- Bottleneck types: compute, memory, latency, occupancy
- Hardware performance counters and profilers
- Architecture simulators (GPGPU-Sim, Accel-Sim, gem5)

### Part VII: Designing Our Own GPU

**[26. Hardware Design Methodology](26-hardware-design-methodology.md)**
- Flow: spec → architectural model → RTL → verification → FPGA → silicon
- Languages and tools: Verilog/SystemVerilog, Chisel, Verilator, cocotb, Yosys, OpenROAD
- Survey of open-source GPUs: Vortex, tiny-gpu, MIAOW, Nyuzi

**[27. Specifying Our GPU](27-specifying-our-gpu.md)**
- Goals and non-goals (compute first, graphics later)
- Key parameters: cores, lanes per warp, warps per core, registers, memory sizes
- Defining our ISA

**[28. Building the Compute Core in RTL](28-compute-core-rtl.md)**
- ALU and FPU, register file, decoder
- Warp scheduler and divergence handling
- Load/store unit

**[29. Building the Memory Subsystem in RTL](29-memory-subsystem-rtl.md)**
- Shared memory, caches, arbitration
- Memory controller

**[30. Assembling the Chip](30-assembling-the-chip.md)**
- Multiple cores and the interconnect
- Workgroup dispatcher and host interface

**[31. Software for Our GPU](31-software-for-our-gpu.md)**
- Assembler and a minimal compiler
- Runtime and driver
- First kernels: vector add, reduction, matrix multiply

**[32. Verification and FPGA Prototyping](32-verification-and-fpga.md)**
- Unit tests and testbenches
- Checking RTL against a reference model
- Running on an FPGA board

**[33. Toward Silicon and Beyond](33-toward-silicon.md)**
- Synthesis, place and route, timing closure
- Open PDKs and shuttle programs (e.g. Tiny Tapeout)
- Next steps: graphics pipeline, tensor units, more cores

### Appendices

- **[A. Glossary and Vendor Terminology Map](appendix-a-glossary.md)**
- **[B. Math Refresher](appendix-b-math-refresher.md)**: number formats, floating point, linear algebra
- **[C. Reading List](appendix-c-reading-list.md)**: books, papers, specifications, open-source projects
