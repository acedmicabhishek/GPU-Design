# Chapter 15: Virtual Memory and Address Translation

> **Part IV: The Memory System** · [← Previous: Off-Chip Memory](14-off-chip-memory.md) · [Index](README.md) · [Next: Synchronization and Memory Consistency →](16-synchronization-and-consistency.md)

On a modern GPU, the addresses a kernel computes are not DRAM addresses. They are *virtual* addresses, and hardware must translate each one into a *physical* address before the memory system can use it. CPUs have done this for decades, so translation might seem like a solved problem. GPUs make it hard in new ways: tens of thousands of threads, a single warp instruction that can touch 32 different pages, working sets of many gigabytes, and a CPU on the other side of a bus that wants to share the same pointers. This chapter explains why GPUs adopted virtual memory, how page tables and TLBs translate addresses, how a GPU can survive a page fault, and how GPU and CPU share one address space. Address translation sits on the path of every global memory access, so its design decides whether that path stays fast.

**What you'll learn**
- Why GPUs moved from physical addresses to virtual memory
- How a multi-level page table translates an address, step by step
- How a GPU organizes its TLBs and page-table walkers, and why GPUs stress them more than CPUs do
- Why large pages matter even more on GPUs than on CPUs
- How replayable page faults let a GPU migrate data on demand and share a virtual address space with the CPU
- What the IOMMU does when a GPU reaches into system memory

---

## 15.1 Why GPUs Adopted Virtual Memory

Early GPUs used physical addresses, or simple windows (apertures) into memory managed by the driver. A buffer's location was fixed when it was allocated, and the driver patched the real addresses of buffers into each command stream before submitting it. That worked while one graphics application owned the GPU. It stopped working for several reasons:

1. **Protection.** With physical addresses, a buggy or malicious kernel can read or overwrite any memory, including another program's data or the driver's own structures. Virtual memory gives each process its own address space, so a stray pointer either hits its own data or faults.
2. **Many clients.** Desktops run a compositor, a browser and a game on one GPU at once; data centres share GPUs among containers and virtual machines. Each needs its own isolated view of memory.
3. **Fragmentation and relocation.** Virtual memory lets a buffer look contiguous while it is scattered in physical memory, and lets the driver move or evict it without patching any addresses.
4. **Sharing pointers with the CPU.** If a pointer means the same thing on the CPU and the GPU, programs can pass linked lists, trees and structs containing pointers to the GPU without copying and fixing them up (Section 15.6).
5. **Oversubscription.** With page faults and migration, a program can allocate more memory than the GPU has and let pages move in and out on demand.
6. **Sparse resources.** A huge texture or volume can be reserved in virtual space and only the parts actually used backed by physical memory.

The idea is the same as on a CPU. Memory is divided into fixed-size **pages**. A **virtual address** (VA) is split into a **virtual page number** (VPN) and an **offset** within the page. A per-process **page table** maps each VPN to a **physical frame number** (PFN), and the physical address (PA) is the PFN followed by the unchanged offset. The hardware that walks the page table and caches translations is the **memory management unit** (MMU). A GPU has its own MMU, separate from the CPU's.

## 15.2 Page Tables and the Multi-Level Walk

### 15.2.1 Why a flat table does not work

With 4 KiB pages, the offset is the low 12 bits of the address ($2^{12} = 4096$). A 48-bit virtual address leaves 36 bits of VPN, so a flat table would need $2^{36}$ entries. At 8 bytes per entry, that is 512 GiB per process, larger than any GPU's memory. Yet most of the address space is empty; a process uses a few scattered regions.

### 15.2.2 The radix tree

The solution, used by CPUs and GPUs alike, is a **multi-level page table**: a tree in which only the parts covering used regions exist. A common layout, the one x86-64 uses and a good model for GPUs, splits the 36-bit VPN into four 9-bit indices. Each table has $2^9 = 512$ entries of 8 bytes, exactly 4 KiB, so each table fits in one page.

```
 47        39 38        30 29        21 20        12 11           0
+------------+------------+------------+------------+--------------+
|  L4 index  |  L3 index  |  L2 index  |  L1 index  | page offset  |
|   9 bits   |   9 bits   |   9 bits   |   9 bits   |   12 bits    |
+------------+------------+------------+------------+--------------+
```

A **page-table walk** follows the tree from the root:

1. A per-context register, the **page-table base register**, holds the physical address of the root (L4) table.
2. The L4 index selects an entry in the root table. That entry holds the physical address of an L3 table.
3. The L3 index selects an entry there, pointing to an L2 table; the L2 index points to an L1 table.
4. The L1 entry, the **page-table entry** (PTE), holds the physical frame number of the data page.
5. The physical address is the frame address plus the 12-bit offset.

Each entry also carries a **valid** bit and permission bits. A GPU PTE typically also says *where* the page lives (local GPU memory, system memory across the bus, or another GPU's memory), whether it may be cached, and on some GPUs a "kind" field that tells the memory system how the page's data is laid out or compressed ([Chapter 14](14-off-chip-memory.md)). Exact GPU formats vary by vendor and generation and are mostly undocumented; the four-level, 9-bit layout here is a representative model.

### 15.2.3 A worked translation

Translate the virtual address `0x7F12_3456_7ABC` with the tables shown in Figure 15.1. First split the address:

| Field | Bits | Value |
|---|---|---|
| L4 index | 47 to 39 | 0xFE = 254 |
| L3 index | 38 to 30 | 0x48 = 72 |
| L2 index | 29 to 21 | 0x1A2 = 418 |
| L1 index | 20 to 12 | 0x167 = 359 |
| Offset | 11 to 0 | 0xABC |

Then walk. Each entry's address is the table's base plus index × 8:

| Step | Table base | Entry address | Entry says |
|---|---|---|---|
| L4 | 0x10_0000 (from the base register) | 0x10_0000 + 254 × 8 = 0x10_07F0 | next table at 0x23_4000 |
| L3 | 0x23_4000 | 0x23_4000 + 72 × 8 = 0x23_4240 | next table at 0x45_6000 |
| L2 | 0x45_6000 | 0x45_6000 + 418 × 8 = 0x45_6D10 | next table at 0x67_8000 |
| L1 | 0x67_8000 | 0x67_8000 + 359 × 8 = 0x67_8B38 | data page at 0x2_ABCD_E000 |

Physical address = 0x2_ABCD_E000 + 0xABC = **0x2_ABCD_EABC**.

![Figure 15.1: A four-level page-table walk for virtual address 0x7F1234567ABC](images/ch15-page-walk.svg)

*Figure 15.1: A four-level page-table walk. The virtual address is split into four 9-bit indices and a 12-bit offset; each index selects an entry in one 4 KiB table, and each entry points to the next table, until the last one gives the physical page.*

Here is the same walk as a short Python model. The page tables live in a dictionary that stands in for physical memory:

```python
PAGE_BITS = 12                     # 4 KiB pages
LEVEL_BITS = 9                     # 512 entries of 8 bytes = one 4 KiB table
VALID = 1

# Physical memory holding the page tables: {physical address: 64-bit entry}
mem = {}
ptbr = 0x0010_0000                 # root table (from the context's page-table base register)

def split(va):
    idx = [(va >> (PAGE_BITS + LEVEL_BITS * lvl)) & 0x1FF for lvl in (3, 2, 1, 0)]
    return idx, va & 0xFFF

def walk(va):
    idx, offset = split(va)
    table = ptbr
    for level, i in zip((4, 3, 2, 1), idx):
        entry_addr = table + i * 8
        entry = mem.get(entry_addr, 0)
        print(f"  L{level}: index {i:3d} -> read entry at 0x{entry_addr:09X} = 0x{entry:09X}")
        if not entry & VALID:
            raise RuntimeError("page fault")
        table = entry & ~0xFFF     # next table, or the data page at the last level
    return table | offset

va = 0x7F12_3456_7ABC
idx, off = split(va)
# build the tables the walk will touch
mem[ptbr      + idx[0] * 8] = 0x0023_4000 | VALID
mem[0x234000  + idx[1] * 8] = 0x0045_6000 | VALID
mem[0x456000  + idx[2] * 8] = 0x0067_8000 | VALID
mem[0x678000  + idx[3] * 8] = 0x2_ABCD_E000 | VALID
print(f"VA 0x{va:012X}: indices {idx}, offset 0x{off:03X}")
pa = walk(va)
print(f"PA 0x{pa:09X}")
```

Output:

```
VA 0x7F1234567ABC: indices [254, 72, 418, 359], offset 0xABC
  L4: index 254 -> read entry at 0x0001007F0 = 0x000234001
  L3: index  72 -> read entry at 0x000234240 = 0x000456001
  L2: index 418 -> read entry at 0x000456D10 = 0x000678001
  L1: index 359 -> read entry at 0x000678B38 = 0x2ABCDE001
PA 0x2ABCDEABC
```

The cost is plain to see: **four dependent memory reads** before the real access can even start. Each depends on the previous one, so they cannot overlap. If each went to DRAM at several hundred nanoseconds, one translation would cost over a microsecond. Hardware must avoid walks most of the time.

## 15.3 TLBs and Page Walkers

### 15.3.1 The TLB

A **translation lookaside buffer** (TLB) is a small cache of recent translations: VPN in, PFN and permission bits out. On a TLB hit, translation costs a cycle or two. On a miss, a **page-table walker** does the walk of Section 15.2 and fills the TLB.

The key figure for a TLB is its **reach**: entries × page size, the amount of memory it can map at once. A 64-entry TLB with 4 KiB pages reaches 64 × 4 KiB = 256 KiB. Accesses outside that footprint miss.

Walkers have their own caches. The upper levels of the tree are shared by huge regions (one L4 entry covers 512 GiB, one L3 entry 1 GiB), so a small **page-walk cache** holding recent upper-level entries usually turns a four-read walk into one or two reads.

### 15.3.2 The GPU translation hierarchy

![Figure 15.2: The translation hierarchy of a GPU](images/ch15-tlb-hierarchy.svg)

*Figure 15.2: A GPU's translation hierarchy. Each compute unit translates only the distinct pages its coalescer produces, in a small private L1 TLB. Misses go to a large shared L2 TLB, and L2 misses to a pool of page-table walkers with a page-walk cache, shared by the whole chip.*

A typical GPU arrangement (Figure 15.2) has these parts. The sizes are illustrative; vendors rarely publish them.

| Level | Where | Typical size | Notes |
|---|---|---|---|
| L1 TLB | One per compute unit (sometimes separate ones for instruction fetch and for texture units) | Tens of entries | Looked up after the coalescer, once per distinct page per warp instruction |
| L2 TLB | Shared by all compute units, often near the L2 cache | Hundreds to a few thousand entries | Absorbs misses from all L1 TLBs |
| Page-walk cache | Next to the walkers | Small | Holds upper-level page-table entries |
| Walkers | Shared pool | Many walks in flight at once | Walk reads go through the L2 cache like other memory reads |

Two design points matter most:

- **Translate after coalescing.** The coalescer ([Chapter 13](13-load-store-path.md)) first reduces 32 lane addresses to a few distinct cache lines, and those to an even smaller set of distinct pages. Only those need translation. A TLB with 32 ports, one per lane, would be enormous.
- **Many walks in flight.** A CPU core has a few outstanding misses. A GPU can have hundreds of warps missing at once. The walker must be **multi-threaded**: it tracks many independent walks, issues their memory reads in parallel, and merges requests for the same page, much like the MSHRs that track cache misses. Power, Hill and Wood showed in 2014 that a GPU with these features (post-coalescer L1 TLBs, a shared highly threaded walker and a page-walk cache) could support x86-64-style translation with only a small slowdown, where a naive CPU-style design hurt badly.

A related choice is where translation happens relative to the L1 cache. If the L1 is physically tagged, every access must translate first, putting the TLB on the hit path. If the L1 is accessed with virtual addresses, translation is needed only on an L1 miss, which takes it off the critical path but makes it harder to share cached data between address spaces. Shared memory never needs translation: it is a private scratchpad addressed by offset, not part of virtual memory.

### 15.3.3 Why GPUs are hard on TLBs

GPUs stress translation in ways CPUs do not:

1. **Divergent addresses.** One warp instruction can touch a different page in every lane. Take a 1024 × 1024 matrix of 4-byte floats stored row by row. Each row is 4 KiB. A warp in which each lane reads one element of a column touches 32 rows, so with 4 KiB pages it needs **32 translations for one instruction**, and the instruction waits for the slowest of them. With 2 MiB pages, all 32 rows (128 KiB) sit in one page and need one translation (Figure 15.3).
2. **Many threads with their own footprints.** Tens of thousands of resident threads stream through different parts of memory at once. TLB locality that one CPU thread would enjoy is spread across all of them.
3. **Huge working sets.** GPU kernels routinely touch gigabytes. A 2,048-entry L2 TLB with 4 KiB pages reaches only 8 MiB.
4. **Bursty misses.** Many warps often start a new phase at the same moment, such as moving to the next tile, and all miss together, so walks queue up behind one another.

Multithreading hides some translation latency, just as it hides DRAM latency ([Chapter 6](06-latency-hiding-and-scheduling.md)). But a walk can take several dependent memory reads, and a warp with one slow lane waits for it, so the hierarchy must keep the miss rate low.

![Figure 15.3: How many translations one warp instruction needs](images/ch15-tlb-divergence.svg)

*Figure 15.3: Translations needed by one warp instruction. Unit-stride access touches one page. Reading a matrix column with a 4 KiB row pitch touches a different 4 KiB page in every lane; with 2 MiB pages the same access needs one translation.*

## 15.4 Large Pages

The simplest way to make TLBs work for GPUs is to make pages bigger. A 2 MiB page:

- covers 512 times as much memory per TLB entry: a 2,048-entry TLB now reaches 4 GiB instead of 8 MiB;
- shortens the walk: with the layout above, the L2-level entry points directly at the 2 MiB page, so the walk needs three reads instead of four and the offset is 21 bits;
- turns strided and column accesses, like the matrix example, into single translations.

GPU drivers therefore use large pages wherever they can. Common GPU page sizes include 4 KiB, 64 KiB and 2 MiB, and the driver usually picks the largest one that an allocation's size and alignment allow. Some GPUs also let the driver mark a run of physically contiguous small pages so the TLB can cache the whole run as one larger entry.

Large pages have costs:

- **Internal fragmentation.** A 100 KiB buffer rounded up to a 2 MiB page wastes almost all of it.
- **Contiguity.** A 2 MiB page needs 2 MiB of contiguous, aligned physical memory, which gets hard to find as memory fragments.
- **Migration granularity.** If pages move between CPU and GPU on demand (Section 15.6), a fault on a 2 MiB page moves 2 MiB, which takes much longer than 4 KiB even if only one cache line was needed.
- **TLB complexity.** Supporting several page sizes means either separate TLBs per size or a TLB that checks entries of different sizes in one lookup.

## 15.5 Page Faults on a GPU

On a CPU, a **page fault** is a precise exception. The faulting instruction stops, the operating system fixes the mapping, and the instruction runs again as if nothing happened. Doing that on a GPU is much harder:

- Thousands of threads have memory operations in flight. Stopping precisely at one instruction of one thread and saving all the state needed to restart it would cost a great deal of hardware.
- The fault handler is not on the GPU. It is the GPU driver running on the CPU, at the other end of a bus, and servicing a fault, especially one that copies data, takes on the order of tens of microseconds.
- While one warp waits, the other warps should keep running.

For a long time the answer was not to try: a GPU page fault was fatal, the context was killed, and the program saw an "illegal address" error. Every buffer had to be resident and mapped before the kernel launched.

Modern GPUs support **replayable faults** (NVIDIA introduced them in its Pascal generation; AMD's mechanism is called XNACK). Instead of an exception, the faulting *memory access* is held and later retried:

```mermaid
sequenceDiagram
    participant W as Warp (compute unit)
    participant T as TLB and walker
    participant F as Fault buffer
    participant D as Driver (CPU)
    participant C as Copy engine
    W->>T: load from VA
    T->>T: walk finds PTE invalid
    T->>F: record VA, access type, unit
    T-->>W: hold this access (warp stalls)
    Note over W: other warps keep running
    F->>D: interrupt (faults batched)
    D->>C: copy page into GPU memory
    D->>T: write new PTE, invalidate stale TLB entries
    D->>T: replay
    T->>W: access retried, now translates
```

*Figure 15.4: Servicing a replayable page fault. The GPU logs the fault and keeps running other warps; the driver fixes the mapping, often by migrating the page, and tells the GPU to replay the held accesses.*

The steps:

1. A TLB miss triggers a walk, which finds an invalid PTE.
2. The GPU writes a fault record (virtual address, read or write, which unit and context) into a **fault buffer** in memory and interrupts the CPU.
3. The faulting access is held and its warp stalls. Other warps continue, and may add more faults to the buffer.
4. The driver reads faults in batches, removes duplicates and decides what to do: allocate a zero-filled page, migrate the page from CPU memory using a DMA copy engine, or map the CPU's copy for remote access.
5. The driver writes the new page-table entries and invalidates stale TLB entries.
6. The driver tells the GPU to **replay**. The held accesses retry their translation, which now succeeds.

Because servicing is slow, drivers work hard to avoid faults: they migrate a larger block around the faulting address, prefetch ahead of a sequential stream, and let programs give hints. Not every engine can take replayable faults; fixed-function graphics units, for example, may still require memory to be mapped in advance.

## 15.6 Sharing Virtual Memory with the CPU

### 15.6.1 One pointer, two processors

**Shared virtual memory** (SVM), also called unified memory, means a virtual address refers to the same data on the CPU and the GPU. The APIs expose it at different levels:

| API | How to get shared memory |
|---|---|
| CUDA | `cudaMallocManaged` ("managed memory") |
| HIP | `hipMallocManaged` |
| SYCL | `sycl::malloc_shared` (unified shared memory, USM) |
| OpenCL 2.0+ | `clSVMAlloc`, at three levels: coarse-grained buffer SVM (shared addresses, consistency only at synchronization points), fine-grained buffer SVM, and fine-grained system SVM (any CPU allocation, even `malloc`) |

The same program in CUDA and SYCL:

```cuda
#include <cstdio>

__global__ void scale(float *x, int n, float a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= a;
}

int main() {
    const int n = 1 << 20;
    float *x;
    cudaMallocManaged(&x, n * sizeof(float));      // one pointer, valid on CPU and GPU
    for (int i = 0; i < n; i++) x[i] = i;          // CPU writes first: pages start in CPU memory
    scale<<<(n + 255) / 256, 256>>>(x, n, 2.0f);   // GPU touches the pages: they fault and migrate
    cudaDeviceSynchronize();
    printf("%f\n", x[10]);                         // CPU reads: that page migrates back
    cudaFree(x);
}
```

```cpp
#include <sycl/sycl.hpp>
#include <cstdio>

int main() {
    const int n = 1 << 20;
    sycl::queue q;
    float *x = sycl::malloc_shared<float>(n, q);   // shared USM allocation
    for (int i = 0; i < n; i++) x[i] = i;
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { x[i] *= 2.0f; }).wait();
    std::printf("%f\n", x[10]);
    sycl::free(x, q);
}
```

### 15.6.2 How the data gets there

There are three ways to make a shared address work, and real systems mix them:

1. **Migration on fault.** The page lives in one memory at a time. When the GPU touches a page that is in CPU memory, it faults, and the driver moves the page into GPU memory and unmaps it on the CPU side. A later CPU access faults the other way. Migration gives the GPU full local bandwidth after the first touch, but each move costs microseconds. Pages that both sides write in turn **ping-pong** back and forth and perform terribly.
2. **Remote access.** The GPU reads and writes the page where it is, in CPU memory, across PCIe or a faster link, without moving it. This suits data touched once, but bandwidth is a fraction of local GPU memory bandwidth and latency is much higher.
3. **Physically shared memory.** In integrated GPUs (phones, laptops, Apple's M-series chips) and in data-centre APUs such as AMD's MI300A, CPU and GPU sit on the same memory, so nothing needs to move. Systems that connect a CPU and a GPU with a cache-coherent link, such as NVIDIA's Grace Hopper, let either side access the other's memory directly.

Runtimes add policy on top: migrating on first touch, counting accesses to decide which pages to move, and accepting hints such as `cudaMemPrefetchAsync` / `hipMemPrefetchAsync` ("move this range to the GPU now") and `cudaMemAdvise` ("this range is mostly read", "keep this range on the CPU").

### 15.6.3 Keeping two page tables in agreement

The CPU and the GPU each need a page table for the shared address space. There are two ways to provide one:

- **Mirroring.** The GPU has its own page table, in its own format, and the driver keeps it consistent with the process's CPU page table. When the operating system changes a CPU mapping (freeing memory, swapping a page, copy-on-write), it notifies the driver, which updates the GPU table and invalidates GPU TLBs. Linux's Heterogeneous Memory Management (HMM) framework provides this machinery.
- **Sharing.** The GPU walks the CPU's own page tables, through the IOMMU described next. This is the approach of systems built around PCIe's address-translation services.

![Figure 15.5: Shared virtual memory between a CPU and a discrete GPU](images/ch15-shared-virtual-memory.svg)

*Figure 15.5: One virtual address space, two memories. Each page of the shared space lives in CPU memory or GPU memory; the GPU MMU translates the GPU's accesses, the IOMMU checks and translates the GPU's accesses to system memory, and pages can migrate across the bus.*

## 15.7 The IOMMU

A discrete GPU reaches system memory over PCIe. Every such access passes through the **IOMMU** (I/O memory management unit), a translation unit in the CPU's I/O complex that sits between devices and system memory. Intel calls its implementation VT-d, AMD calls its AMD-Vi, and Arm calls its the SMMU. The IOMMU translates the addresses that devices put on the bus (I/O virtual addresses) into host physical addresses, using page tables set up by the operating system. It does three jobs:

- **Protection.** A device, or a buggy driver programming it, can only reach memory the OS has mapped for it. Without an IOMMU, a device can DMA (directly read or write memory) anywhere.
- **Virtualization.** When a GPU is assigned to a virtual machine, the guest's driver programs it with guest-physical addresses. The IOMMU translates those to host-physical addresses, so the VM cannot escape its memory.
- **Sharing a process's address space.** PCIe defines extensions that let a device use a process's virtual addresses directly. A **PASID** (process address space ID) tagged on each request tells the IOMMU which process's page tables to use. **ATS** (address translation services) lets the device ask the IOMMU for translations and cache them in its own TLB. **PRI** (page request interface) lets the device ask the OS to fault in a missing page.

For a discrete GPU touching system memory there can be two layers of translation: the GPU MMU turns the GPU virtual address into a bus address marked "system memory", and the IOMMU turns that into a host physical address. Each layer has its own TLBs, and a miss in both costs two walks. This is one reason remote accesses to CPU memory are slow even when the link has spare bandwidth.

## 15.8 Costs and Design Choices

Translation is not free. A designer weighs:

| Choice | Benefit | Cost |
|---|---|---|
| TLB before the L1 (physically tagged L1) | Simple sharing of cached data, simple coherence | TLB lookup on every access, including hits |
| Virtually addressed L1, translate on miss | TLB off the hit path | Address-space IDs or flushes on context switch; aliasing problems |
| Larger L1 TLBs | Fewer misses | Area and power in every compute unit |
| Large pages | Huge reach, shorter walks | Fragmentation, slow migration, contiguity |
| More walkers | Survives miss bursts | Area; more traffic into L2 |
| Replayable faults | Demand paging, oversubscription, simple programming | Fault buffers, replay logic, very slow fault service |

Two operational costs also deserve mention. First, when the driver changes a mapping, it must **invalidate** (shoot down) stale entries in every TLB on the chip and wait for in-flight accesses using them to drain; drivers batch these. Second, a GPU runs several contexts, so TLB entries are tagged with an **address-space identifier** (AMD calls it a VMID) to let translations from different contexts coexist instead of flushing the TLBs on every switch.

## 15.9 Design Notes for Ember

Ember v1 has **no virtual memory**. Every address a kernel computes is a 32-bit physical byte address in the board's 256 MiB of DRAM. The host runtime (`ember_rt.py`, [Chapter 31](31-software-for-our-gpu.md)) places the kernel code, the argument block and the buffers, and passes their physical addresses to the kernel in the argument block. This keeps the load/store path short: the coalescer's line requests go straight to the D-cache and the memory arbiter with no TLB in between.

The price is everything Section 15.1 listed. There is no protection: a kernel that writes past the end of its buffer silently overwrites whatever lies beyond it, which might be another buffer or the kernel's own code. The only address check is alignment (misaligned word accesses raise ERROR code 3). There is no oversubscription and no sharing of pointers with the host. For a single-user teaching GPU that runs one kernel at a time, this is an acceptable trade.

Adding an MMU is a natural v2 project ([Chapter 33](33-toward-silicon.md)). A minimal design follows this chapter:

- A page-table base register in the control-register block, written by the host before each launch.
- Large pages keep it small. With 64 KiB pages, a 32-bit address has a 16-bit page number, so a flat single-level table has 65,536 entries; at 4 bytes each that is 256 KiB, about 0.1% of the board's DRAM, and a walk is one memory read.
- A small TLB per core (8 to 16 entries, reaching 512 KiB to 1 MiB) placed after the coalescer, so each warp instruction translates at most 8 distinct pages, and another for instruction fetch.
- One shared walker at the memory arbiter, and a new error code for an invalid or write-protected page. Faults would be fatal, not replayable, so the host must map everything before launch.

## Key Takeaways

- GPUs adopted virtual memory for protection, multiple clients, relocation, pointer sharing with the CPU, oversubscription and sparse resources.
- Multi-level page tables (for example four levels of 9 bits plus a 12-bit offset) store only the parts of the address space in use, but a walk costs several dependent memory reads.
- GPUs translate after coalescing, in small per-compute-unit L1 TLBs backed by a large shared L2 TLB and a pool of multi-threaded walkers with a page-walk cache.
- Divergent addresses, huge working sets and bursts of misses make GPUs much harder on TLBs than CPUs; large pages (64 KiB, 2 MiB) are the main remedy.
- Replayable faults hold the faulting access, let the driver fix the mapping (often by migrating the page), and then replay it, which enables demand paging and unified memory.
- Shared virtual memory works by migration, remote access or physically shared memory; the IOMMU protects and translates device accesses to system memory.
- Ember v1 uses physical addresses only; an MMU with large pages and a flat table is a Chapter 33 extension.

## Check Your Understanding

1. How large would a flat (single-level) page table be for a 48-bit virtual address space with 4 KiB pages and 8-byte entries? With 2 MiB pages?
   <details><summary>Answer</summary>

   With 4 KiB pages there are $2^{48-12} = 2^{36}$ pages, so the table needs $2^{36} \times 8$ B = 512 GiB. With 2 MiB pages there are $2^{48-21} = 2^{27}$ pages, so $2^{27} \times 8$ B = 1 GiB. Both are far too large to allocate for every process, which is why page tables are multi-level trees.

   </details>

2. Split the virtual address `0x1234_5678_9ABC` into the four 9-bit indices and the 12-bit offset of Section 15.2.
   <details><summary>Answer</summary>

   L4 (bits 47 to 39) = 0x24 = 36; L3 (bits 38 to 30) = 0xD1 = 209; L2 (bits 29 to 21) = 0xB3 = 179; L1 (bits 20 to 12) = 0x189 = 393; offset = 0xABC.

   </details>

3. A compute unit's L1 TLB has 64 entries. What is its reach with 4 KiB pages and with 2 MiB pages? A kernel streams through a 1 GiB array; roughly how many L1 TLB misses does it cause in each case?
   <details><summary>Answer</summary>

   Reach is 64 × 4 KiB = 256 KiB with small pages and 64 × 2 MiB = 128 MiB with large pages. A stream through 1 GiB touches every page once, so it misses about once per page: 1 GiB / 4 KiB = 262,144 misses with small pages versus 1 GiB / 2 MiB = 512 with large ones (counting one compute unit doing the whole stream).

   </details>

4. A 32-lane warp reads addresses `base + lane × 8192` (an 8 KiB stride), with `base` aligned to 2 MiB. How many distinct pages, and therefore translations, does this one instruction need with 4 KiB, 64 KiB and 2 MiB pages?
   <details><summary>Answer</summary>

   The addresses span 31 × 8 KiB = 248 KiB. With 4 KiB pages every lane is in a different page: 32 translations. With 64 KiB pages, eight lanes share each page (64 / 8 = 8): 4 translations. With 2 MiB pages all lanes are in one page: 1 translation.

   </details>

5. Why do GPUs handle page faults by replaying the memory access rather than by taking a precise exception like a CPU?
   <details><summary>Answer</summary>

   A precise exception would require stopping thousands of in-flight threads at an exact instruction and saving enough state to restart them, which costs a lot of hardware, and the handler runs on the distant CPU and takes tens of microseconds. Replay only needs the memory system to hold or retry the faulting request: the warp stalls, other warps keep running, the driver fixes many faults in a batch, and the held accesses are retried.

   </details>

6. On Ember v1, what happens if a buggy kernel stores past the end of its output buffer? What would change with the MMU sketched in Section 15.9?
   <details><summary>Answer</summary>

   On v1 the store simply writes whatever physical address it computed, silently corrupting another buffer, the argument block or even kernel code; only misaligned accesses are detected (ERROR code 3). With an MMU, the host would map only the buffers the kernel needs, so the stray store would hit an unmapped or read-only page, the walker would report a fault and the kernel would stop with an error code instead of corrupting memory.

   </details>

## Further Reading

- Abhishek Bhattacharjee and Daniel Lustig, *Architectural and Operating System Support for Virtual Memory*, Synthesis Lectures on Computer Architecture, Morgan & Claypool, 2017.
- Jason Power, Mark D. Hill and David A. Wood, "Supporting x86-64 Address Translation for 100s of GPU Lanes", HPCA 2014.
- Bharath Pichai, Lisa Hsu and Abhishek Bhattacharjee, "Architectural Support for Address Translation on GPUs", ASPLOS 2014.
- Rachata Ausavarungnirun et al., "Mosaic: A GPU Memory Manager with Application-Transparent Support for Multiple Page Sizes", MICRO 2017.

---

[← Previous: Off-Chip Memory](14-off-chip-memory.md) · [Index](README.md) · [Next: Synchronization and Memory Consistency →](16-synchronization-and-consistency.md)
