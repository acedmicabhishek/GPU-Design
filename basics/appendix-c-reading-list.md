# Appendix C: Reading List

> **Appendices** · [← Previous: Math Refresher](appendix-b-math-refresher.md) · [Index](README.md) · [Next: Index →](README.md)

This list points to the books, papers, specifications and projects that are most useful after (or alongside) this book. It is grouped by kind of work, and each entry is tagged with the parts of the book it supports: **I** Foundations, **II** Programming and Execution Model, **III** Compute Core, **IV** Memory System, **V** Graphics Pipeline, **VI** Whole Chip and System, **VII** Designing Our Own GPU, **B** the Math Refresher. Each entry has one line on why it is worth your time.

Vendor documents (whitepapers, guides, specifications) are revised often and move between web addresses; search for them by title on the publisher's site.

---

## C.1 Textbooks

### Computer architecture and parallel programming

- **John L. Hennessy and David A. Patterson, *Computer Architecture: A Quantitative Approach*, 6th edition, Morgan Kaufmann, 2017.** [I, III, IV] The standard graduate text; its chapter on data-level parallelism covers vector, SIMD and GPU architectures with the same quantitative style this book uses.
- **David A. Patterson and John L. Hennessy, *Computer Organization and Design: The Hardware/Software Interface, RISC-V Edition*, Morgan Kaufmann, 2017.** [I] The gentler companion: pipelines, hazards and caches from first principles.
- **Sarah L. Harris and David Harris, *Digital Design and Computer Architecture, RISC-V Edition*, Morgan Kaufmann, 2021.** [I, VII] Goes from logic gates to a working processor in SystemVerilog; the best preparation for Part VII.
- **Wen-mei W. Hwu, David B. Kirk and Izzat El Hajj, *Programming Massively Parallel Processors: A Hands-on Approach*, 4th edition, Morgan Kaufmann, 2022.** [II, IV] Uses CUDA, but its patterns (tiling, reduction, scan, histograms, sparse matrices) apply to every GPU API.
- **Tor M. Aamodt, Wilson Wai Lun Fung and Timothy G. Rogers, *General-Purpose Graphics Processor Architectures*, Morgan & Claypool (Synthesis Lectures on Computer Architecture), 2018.** [II, III, IV] A compact survey of SIMT cores, divergence handling and GPU memory systems from the research literature.
- **Vijay Nagarajan, Daniel J. Sorin, Mark D. Hill and David A. Wood, *A Primer on Memory Consistency and Cache Coherence*, 2nd edition, Morgan & Claypool, 2020.** [IV] The clearest treatment of consistency models and coherence, including heterogeneous CPU–GPU systems.
- **Bruce Jacob, Spencer W. Ng and David T. Wang, *Memory Systems: Cache, DRAM, Disk*, Morgan Kaufmann, 2007.** [IV] Deep coverage of DRAM organization, timing and memory controllers.
- **Nicholas Wilt, *The CUDA Handbook: A Comprehensive Guide to GPU Programming*, Addison-Wesley, 2013.** [II, VI] Written by an engineer who worked on the CUDA driver; good on what happens between the API call and the hardware.

### Graphics

- **Tomas Akenine-Möller, Eric Haines, Naty Hoffman, Angelo Pesce, Michał Iwanicki and Sébastien Hillaire, *Real-Time Rendering*, 4th edition, CRC Press, 2018.** [V] The reference for real-time graphics algorithms, with a chapter on graphics hardware.
- **Matt Pharr, Wenzel Jakob and Greg Humphreys, *Physically Based Rendering: From Theory to Implementation*, 4th edition, MIT Press, 2023.** [V] A complete ray tracer explained line by line; the 4th edition covers GPU rendering.
- **Eric Lengyel, *Mathematics for 3D Game Programming and Computer Graphics*, 3rd edition, Course Technology, 2011.** [V, B] Vectors, matrices, transforms and projections at the depth a graphics-hardware designer needs.

### Circuits, chip design and HDLs

- **Neil H. E. Weste and David Money Harris, *CMOS VLSI Design: A Circuits and Systems Perspective*, 4th edition, Addison-Wesley, 2010.** [I, VI, VII] Transistors to chips: delay, power, clocking, memories and design flow.
- **Jan M. Rabaey, Anantha Chandrakasan and Borivoje Nikolić, *Digital Integrated Circuits: A Design Perspective*, 2nd edition, Prentice Hall, 2003.** [VI] Classic treatment of dynamic and static power and of interconnect.
- **Hubert Kaeslin, *Digital Integrated Circuit Design: From VLSI Architectures to CMOS Fabrication*, Cambridge University Press, 2008.** [VII] Strong on architecture-level choices, synchronous design discipline and clocking.
- **Stuart Sutherland, Simon Davidmann and Peter Flake, *SystemVerilog for Design*, 2nd edition, Springer, 2006.** [VII] The synthesizable side of SystemVerilog, written by people who helped define the language.
- **Chris Spear and Greg Tumbush, *SystemVerilog for Verification*, 3rd edition, Springer, 2012.** [VII] Testbench techniques, randomization and coverage.
- **Pong P. Chu, *FPGA Prototyping by SystemVerilog Examples: Xilinx MicroBlaze MCS SoC Edition*, Wiley, 2018.** [VII] Hands-on FPGA design on AMD/Xilinx boards, close to Ember's setup.
- **J. Bhasker and Rakesh Chadha, *Static Timing Analysis for Nanometer Designs: A Practical Approach*, Springer, 2009.** [VII] How timing is checked and closed; useful when Ember first misses 100 MHz.
- **Andrew B. Kahng, Jens Lienig, Igor L. Markov and Jin Hu, *VLSI Physical Design: From Graph Partitioning to Timing Closure*, Springer, 2011.** [VII] What placement, routing and timing closure tools do, for Chapter 33.

### Numbers and arithmetic

- **Henry S. Warren Jr., *Hacker's Delight*, 2nd edition, Addison-Wesley, 2012.** [III, B] Bit manipulation and integer arithmetic tricks, many of which are exactly what ALU and compiler designers implement.
- **Jean-Michel Muller et al., *Handbook of Floating-Point Arithmetic*, 2nd edition, Birkhäuser, 2018.** [III, B] Everything about floating-point formats, rounding and hardware algorithms for FPUs.
- **Nicholas J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd edition, SIAM, 2002.** [B] How rounding errors accumulate, for example in reductions, and how to bound them.

---

## C.2 Classic papers

### Foundations and the GPU computing model (Parts I–II)

- **Gene M. Amdahl, "Validity of the Single Processor Approach to Achieving Large Scale Computing Capabilities", AFIPS Spring Joint Computer Conference, 1967.** [I] The origin of Amdahl's law, in three pages.
- **John L. Gustafson, "Reevaluating Amdahl's Law", Communications of the ACM, 1988.** [I] Why scaled problem sizes make massive parallelism worthwhile.
- **Michael J. Flynn, "Some Computer Organizations and Their Effectiveness", IEEE Transactions on Computers, 1972.** [I] The taxonomy of SISD, SIMD and MIMD machines.
- **Erik Lindholm, John Nickolls, Stuart Oberman and John Montrym, "NVIDIA Tesla: A Unified Graphics and Computing Architecture", IEEE Micro, 2008.** [I, II, III] The first unified-shader GPU designed for compute, and the first public description of SIMT execution.
- **John Nickolls, Ian Buck, Michael Garland and Kevin Skadron, "Scalable Parallel Programming with CUDA", ACM Queue, 2008.** [II] The thinking behind the thread–workgroup–grid model used by every compute API since.
- **Kayvon Fatahalian and Mike Houston, "A Closer Look at GPUs", Communications of the ACM, 2008.** [I, II] A short, vendor-neutral explanation of why GPUs use many simple cores, wide SIMD and many threads.
- **John D. Owens, Mike Houston, David Luebke, Simon Green, John E. Stone and James C. Phillips, "GPU Computing", Proceedings of the IEEE, 2008.** [I, II] A survey of the hardware and the early applications of GPGPU.
- **John L. Hennessy and David A. Patterson, "A New Golden Age for Computer Architecture", Communications of the ACM, 2019.** [I, VI] The case for domain-specific architectures after the end of Dennard scaling.

### Execution, scheduling and the compute core (Parts II–III)

- **Wilson W. L. Fung, Ivan Sham, George Yuan and Tor M. Aamodt, "Dynamic Warp Formation and Scheduling for Efficient GPU Control Flow", MICRO 2007.** [II] Describes the reconvergence stack used as the baseline for SIMT divergence handling (Ember's SIMT stack is a close relative) and how to do better.
- **Veynu Narasiman et al., "Improving GPU Performance via Large Warps and Two-Level Warp Scheduling", MICRO 2011.** [II] Shows how the choice of warp scheduling policy affects latency hiding.
- **Timothy G. Rogers, Mike O'Connor and Tor M. Aamodt, "Cache-Conscious Wavefront Scheduling", MICRO 2012.** [II, IV] Scheduling fewer warps to stop them evicting each other's cache lines.
- **Mark Gebhart et al., "Energy-efficient Mechanisms for Managing Thread Context in Throughput Processors", ISCA 2011.** [III] Register file caching and two-level scheduling to cut register-file energy.
- **Vasily Volkov and James W. Demmel, "Benchmarking GPUs to Tune Dense Linear Algebra", SC 2008.** [III, VI] Microbenchmarks that revealed GPU latencies and a matrix multiply that ran near peak by using registers aggressively.
- **Paulius Micikevicius et al., "Mixed Precision Training", ICLR 2018.** [III] Why FP16 arithmetic with FP32 accumulation works for training neural networks.
- **Norman P. Jouppi et al., "In-Datacenter Performance Analysis of a Tensor Processing Unit", ISCA 2017.** [III, VI] A matrix accelerator built around a systolic array, and a useful contrast to GPU matrix units.

### Memory system (Part IV)

- **Scott Rixner, William J. Dally, Ujval J. Kapasi, Peter Mattson and John D. Owens, "Memory Access Scheduling", ISCA 2000.** [IV] Reordering DRAM requests to exploit row buffers, the basis of modern memory controllers.
- **Jason Power, Mark D. Hill and David A. Wood, "Supporting x86-64 Address Translation for 100s of GPU Lanes", HPCA 2014.** [IV] How to design GPU TLBs and page-table walkers that keep up with many lanes.
- **Bharath Pichai, Lisa Hsu and Abhishek Bhattacharjee, "Architectural Support for Address Translation on GPUs", ASPLOS 2014.** [IV] A complementary study of GPU MMU design.
- **Derek R. Hower et al., "Heterogeneous-race-free Memory Models", ASPLOS 2014.** [IV] Introduces scoped synchronization (workgroup vs. device scope), now standard in GPU memory models.
- **Jade Alglave et al., "GPU Concurrency: Weak Behaviours and Programming Assumptions", ASPLOS 2015.** [IV] Real GPUs exhibiting weak memory behaviours, with litmus tests.
- **Daniel Lustig, Sameer Sahasrabuddhe and Olivier Giroux, "A Formal Analysis of the NVIDIA PTX Memory Consistency Model", ASPLOS 2019.** [IV] A formal model of a production GPU memory model.

### Graphics hardware (Part V)

- **Lance Williams, "Pyramidal Parametrics", SIGGRAPH 1983.** [V] The paper that introduced mipmapping.
- **Juan Pineda, "A Parallel Algorithm for Polygon Rasterization", SIGGRAPH 1988.** [V] Edge functions, the basis of hardware rasterizers to this day.
- **Kurt Akeley, "RealityEngine Graphics", SIGGRAPH 1993.** [V] A classic high-end graphics system described in detail.
- **Steven Molnar, Michael Cox, David Ellsworth and Henry Fuchs, "A Sorting Classification of Parallel Rendering", IEEE Computer Graphics and Applications, 1994.** [V] The sort-first / sort-middle / sort-last framework for parallel rendering, useful for understanding tiled and immediate-mode designs.
- **Ziyad S. Hakura and Anoop Gupta, "The Design and Analysis of a Cache Architecture for Texture Mapping", ISCA 1997.** [V] Why texture caches work and how to size them.
- **John S. Montrym, Daniel R. Baum, David L. Dignam and Christopher J. Migdal, "InfiniteReality: A Real-Time Graphics System", SIGGRAPH 1997.** [V] The architecture of a landmark fixed-function graphics pipeline.
- **Erik Lindholm, Mark J. Kilgard and Henry Moreton, "A User-Programmable Vertex Engine", SIGGRAPH 2001.** [V] The first programmable vertex processor in consumer GPUs.
- **David Blythe, "The Direct3D 10 System", SIGGRAPH 2006.** [V] The API design that led to unified shader hardware.
- **Larry Seiler et al., "Larrabee: A Many-Core x86 Architecture for Visual Computing", SIGGRAPH 2008.** [III, V] An alternative design that did graphics mostly in software on wide-SIMD cores; instructive for its trade-offs.
- **Timo Aila and Samuli Laine, "Understanding the Efficiency of Ray Traversal on GPUs", High-Performance Graphics 2009.** [V] Why ray tracing on SIMT hardware is hard, which motivated dedicated ray-tracing units.
- **Fabian Giesen, "A Trip Through the Graphics Pipeline 2011" (blog series).** [V] A readable walk through what a GPU does with a draw call, stage by stage.

### Power, scaling and performance (Part VI)

- **Robert H. Dennard et al., "Design of Ion-Implanted MOSFET's with Very Small Physical Dimensions", IEEE Journal of Solid-State Circuits, 1974.** [VI] The scaling rules whose end created today's power-limited chips.
- **Takayasu Sakurai and A. Richard Newton, "Alpha-Power Law MOSFET Model and its Applications to CMOS Inverter Delay and Other Formulas", IEEE Journal of Solid-State Circuits, 1990.** [VI] The model behind voltage–frequency curves.
- **Hadi Esmaeilzadeh, Emily Blem, Renée St. Amant, Karthikeyan Sankaralingam and Doug Burger, "Dark Silicon and the End of Multicore Scaling", ISCA 2011.** [VI] Quantifies how much of a chip power limits leave unused.
- **Michael B. Taylor, "Is Dark Silicon Useful? Harnessing the Four Horsemen of the Coming Dark Silicon Apocalypse", DAC 2012.** [VI] Design responses to dark silicon, including specialization.
- **Mark Horowitz, "Computing's Energy Problem (and what we can do about it)", ISSCC 2014.** [VI] The energy-per-operation numbers that show why data movement dominates.
- **Stephen W. Keckler, William J. Dally, Brucek Khailany, Michael Garland and David Glasco, "GPUs and the Future of Parallel Computing", IEEE Micro, 2011.** [VI] Energy as the central constraint on GPU design.
- **Akhil Arunkumar et al., "MCM-GPU: Multi-Chip-Module GPUs for Continued Performance Scalability", ISCA 2017.** [VI] Splitting a GPU into chiplets and the locality problems that follow.
- **Samuel Williams, Andrew Waterman and David Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures", Communications of the ACM, 2009.** [VI] The roofline model.
- **Sunpyo Hong and Hyesoon Kim, "An Analytical Model for a GPU Architecture with Memory-level and Thread-level Parallelism Awareness", ISCA 2009.** [VI] An analytical GPU performance model built on memory and compute parallelism.
- **Vasily Volkov, "Better Performance at Lower Occupancy", GPU Technology Conference, 2010.** [II, VI] Instruction-level parallelism as an alternative to high occupancy.
- **John D. C. Little, "A Proof for the Queuing Formula: L = λW", Operations Research, 1961.** [VI] Little's law, used throughout GPU performance reasoning.
- **Philip J. Fleming and John J. Wallace, "How Not to Lie with Statistics: The Correct Way to Summarize Benchmark Results", Communications of the ACM, 1986.** [VI, B] Why speedups are summarized with the geometric mean.
- **Jingwen Leng et al., "GPUWattch: Enabling Energy Optimizations in GPGPUs", ISCA 2013.** [VI] A GPU power model integrated with a cycle-level simulator.

### Design, FPGAs and open hardware (Part VII)

- **Ian Kuon and Jonathan Rose, "Measuring the Gap Between FPGAs and ASICs", IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems, 2007.** [VII] How much area, speed and power a design gives up on an FPGA compared with an ASIC.
- **Jonathan Bachrach et al., "Chisel: Constructing Hardware in a Scala Embedded Language", DAC 2012.** [VII] A hardware construction language embedded in Scala, an alternative to SystemVerilog.
- **Raghuraman Balasubramanian et al., "Enabling GPGPU Low-Level Hardware Explorations with MIAOW: An Open-Source RTL Implementation of a GPGPU", ACM Transactions on Architecture and Code Optimization, 2015.** [VII] An open RTL GPU compute unit that implements part of a real AMD ISA.
- **Blaise Tine, Krishna Praveen Yalamarthy, Fares Elsabbagh and Hyesoon Kim, "Vortex: Extending the RISC-V ISA for GPGPU and 3D-Graphics Research", MICRO 2021.** [VII] A full open-source GPGPU with a software stack, the most complete open design to study after Ember.

### Floating point (Appendix B)

- **David Goldberg, "What Every Computer Scientist Should Know About Floating-Point Arithmetic", ACM Computing Surveys, 1991.** [III, B] The classic tutorial on rounding, cancellation and IEEE 754.

---

## C.3 Architecture whitepapers and hardware documentation

Vendor whitepapers describe one generation each. Read two or three from different vendors and compare how the same ideas appear under different names (Appendix A).

- **NVIDIA, "NVIDIA's Next Generation CUDA Compute Architecture: Fermi", 2009.** [III, IV] The first NVIDIA design with a real cache hierarchy and ECC; a clear description of an SM.
- **NVIDIA, "NVIDIA Tesla V100 GPU Architecture", 2017.** [II, III] Independent thread scheduling and the first Tensor Cores.
- **NVIDIA, "NVIDIA Turing GPU Architecture", 2018.** [V] RT Cores, mesh shaders and variable-rate shading.
- **NVIDIA, "NVIDIA A100 Tensor Core GPU Architecture", 2020** and **"NVIDIA H100 Tensor Core GPU Architecture", 2022.** [III, IV, VI] Large data-center GPUs: memory hierarchy, partitioning, matrix units and multi-GPU links.
- **AMD, "AMD Graphics Cores Next (GCN) Architecture", 2012.** [III] A detailed public description of a compute unit, including the scalar unit and the four SIMD16 units.
- **AMD, "Introducing RDNA Architecture", 2019.** [III] Why AMD moved to 32-wide wavefronts and dual compute units for graphics.
- **AMD, "AMD CDNA 3 Architecture", 2023.** [III, VI] A chiplet-based data-center GPU (MI300 series).
- **AMD, instruction set architecture reference guides** (one per GCN, RDNA and CDNA generation). [III] Complete, public, native GPU ISAs: the best way to see what real GPU instructions look like.
- **Intel, "The Compute Architecture of Intel Processor Graphics Gen9", 2015.** [III] A clear description of a different compute-unit design built from multithreaded SIMD execution units.
- **Intel, open-source graphics Programmer's Reference Manuals.** [III, V] Register-level documentation published to support open-source drivers.
- **Arm, "Arm Mali GPU Best Practices Developer Guide".** [V] Tile-based rendering from the programmer's side.
- **Digilent, "Arty A7 Reference Manual".** [VII] The board Ember targets: clocks, DDR3L memory and I/O.
- **AMD (Xilinx) 7 Series user guides: UG472 (Clocking Resources), UG473 (Memory Resources), UG474 (Configurable Logic Block), UG479 (DSP48E1 Slice), UG586 (Memory Interface Solutions).** [VII] The FPGA resources Ember is built from: clock buffers, block RAM, LUTs, DSP multipliers and the DDR3 controller IP.
- **AMD (Xilinx) UG907, "Vivado Design Suite User Guide: Power Analysis and Optimization", and UG440, "Xilinx Power Estimator User Guide".** [VI, VII] How to estimate and reduce FPGA power, as described in Chapter 24.

---

## C.4 API and standards specifications

- **NVIDIA, *CUDA C++ Programming Guide* and *PTX ISA* reference.** [II, III] The CUDA execution and memory model, and NVIDIA's virtual ISA.
- **AMD, *HIP* documentation (ROCm).** [II] A CUDA-like API that runs on AMD and NVIDIA GPUs.
- **Khronos Group, *OpenCL 3.0* specification (2020) and *OpenCL C* language specification.** [II, IV] The portable compute API, with a precise memory model.
- **Khronos Group, *SYCL 2020* specification.** [II] Single-source C++ for heterogeneous devices.
- **Khronos Group, *Vulkan* specification and *SPIR-V* specification.** [II, V] The low-level graphics and compute API, and the intermediate language its shaders compile to.
- **Khronos Group, *OpenGL 4.6* specification (2017).** [V] The long-lived graphics API whose pipeline description underlies Chapter 17.
- **Microsoft, *Direct3D 12* functional specification (DirectX-Specs) and the DXIL documentation.** [II, V] How Direct3D defines the pipeline, and its shader intermediate language.
- **Apple, *Metal Shading Language Specification*.** [II, V] Metal's kernel and shader language, including SIMD-group functions.
- **W3C, *WebGPU* and *WebGPU Shading Language (WGSL)* specifications.** [II, V] The portable web API, a clean modern summary of what all GPUs have in common.
- **IEEE 754-2019, *IEEE Standard for Floating-Point Arithmetic*.** [III, B] The floating-point standard itself.
- **Open Compute Project, *OCP Microscaling Formats (MX) Specification* v1.0, 2023.** [III] Block-scaled low-precision formats for machine learning.
- **IEEE 1800-2017, *IEEE Standard for SystemVerilog*.** [VII] The language Ember is written in.
- **Arm, *AMBA AXI Protocol Specification*.** [VII] Includes AXI4-Lite, used for Ember's host interface.
- **JEDEC, JESD79-3 (DDR3), JESD250 (GDDR6) and JESD235 (HBM).** [IV] The DRAM standards behind Chapter 14 and Ember's board memory.
- **PCI-SIG, *PCI Express Base Specification*,** and **CXL Consortium, *Compute Express Link Specification*.** [VI] Host interfaces and coherent links.

---

## C.5 Open-source GPUs, simulators and software

### GPU designs (Part VII)

- **Vortex** (Georgia Tech). [VII] A RISC-V-based GPGPU in SystemVerilog that runs OpenCL programs on FPGAs; compare its choices with Ember's.
- **MIAOW** (University of Wisconsin–Madison). [VII] RTL for a compute unit implementing part of AMD's Southern Islands ISA.
- **Nyuzi** (Jeff Bush). [VII] An experimental GPGPU with its own LLVM-based toolchain, used to study graphics rendered in software.
- **tiny-gpu** (Adam Majmudar, 2024). [VII] A minimal teaching GPU in Verilog; the closest in spirit to Ember and a quick read.

### Simulators (Part VI)

- **GPGPU-Sim** and **Accel-Sim.** [VI] Cycle-level simulators of NVIDIA-like GPUs; see Bakhoda et al., "Analyzing CUDA Workloads Using a Detailed GPU Simulator", ISPASS 2009, and Khairy et al., "Accel-Sim: An Extensible Simulation Framework for Validated GPU Modeling", ISCA 2020.
- **gem5** with its AMD GPU model. [VI] A full-system simulator for CPU–GPU studies; see Binkert et al., "The gem5 Simulator", ACM SIGARCH Computer Architecture News, 2011, and Gutierrez et al., "Lost in Abstraction: Pitfalls of Analyzing GPUs at the Intermediate Language Level", HPCA 2018.
- **MGPUSim.** [VI] A parallel simulator of AMD GCN3-style multi-GPU systems; see Sun et al., "MGPUSim: Enabling Multi-GPU Performance Modeling and Optimization", ISCA 2019.
- **Multi2Sim.** [VI] An earlier CPU–GPU simulation framework; see Ubal et al., "Multi2Sim: A Simulation Framework for CPU-GPU Computing", PACT 2012.

### Drivers, compilers and tools (Parts II, V, VI)

- **Mesa 3D.** [II, V] Open-source OpenGL and Vulkan drivers for many GPU families, with a shared shader compiler infrastructure (NIR); the best place to read real driver and compiler code.
- **Linux kernel GPU drivers** (for example `amdgpu`, `i915` and `xe`, `nouveau`, `panfrost`). [VI] Real kernel-mode drivers: memory management, command submission and power management.
- **RenderDoc.** [V, VI] An open-source graphics frame debugger; capture a frame and inspect every draw call and pipeline state.
- **tinyrenderer** (Dmitry V. Sokolov). [V] A short software rasterizer tutorial that builds the graphics pipeline from scratch.

---

## C.6 HDL, FPGA and chip-design tools and resources (Part VII)

- **Verilator.** Compiles SystemVerilog to fast C++ simulation models; Ember's main simulator.
- **Icarus Verilog.** A simple event-driven Verilog simulator, handy for quick tests.
- **cocotb.** Python testbenches for HDL simulators; used for Ember's unit tests.
- **Yosys** and **nextpnr.** Open-source synthesis and place-and-route; together with Yosys-based formal tools (SymbiYosys) they let you check designs without vendor tools.
- **OpenROAD** and **OpenLane.** Open-source RTL-to-layout flows for ASICs.
- **SkyWater SKY130**, **GlobalFoundries GF180MCU** and **IHP SG13G2** open process design kits. Real manufacturing processes with public design rules and cell libraries.
- **Tiny Tapeout.** A low-cost shared-shuttle program that puts small open designs on real silicon; a realistic first tape-out target for a piece of Ember (Chapter 33).
- **Chisel**, **SpinalHDL** and **Amaranth.** Hardware construction languages embedded in Scala and Python, alternatives to writing SystemVerilog by hand.
- **ZipCPU blog** (Dan Gisselquist). Practical articles on Verilog design, FPGA debugging and formal verification.

---

[← Previous: Math Refresher](appendix-b-math-refresher.md) · [Index](README.md) · [Next: Index →](README.md)
