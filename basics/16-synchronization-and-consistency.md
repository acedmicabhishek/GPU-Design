# Chapter 16: Synchronization and Memory Consistency

> **Part IV: The Memory System** · [← Previous: Virtual Memory and Address Translation](15-virtual-memory.md) · [Index](README.md) · [Next: The Graphics Pipeline End to End →](17-graphics-pipeline.md)

Thousands of threads working on one problem sooner or later have to cooperate: combine partial sums, hand data from one thread to another, or take turns updating a shared structure. GPUs give programmers three tools for this: **barriers** (wait until everyone in a group gets here), **atomic operations** (read, modify and write a location as one indivisible step), and **ordering rules** (fences, acquire and release) that say when one thread's writes become visible to another. CPUs offer the same tools, but GPUs offer much weaker default guarantees, because the hardware that makes GPUs fast (non-coherent L1 caches, many memory channels, out-of-order memory controllers) reorders memory operations freely. This chapter explains what each tool guarantees, how the hardware implements it, and what it costs, so that you can design a GPU whose synchronization is both correct and cheap.

**What you'll learn**
- How a workgroup barrier works in hardware, and why it must never sit inside divergent code
- Which atomic operations GPUs provide, where they execute (shared memory, L2, memory side) and what contention costs
- Why GPUs use relaxed memory ordering, shown with a message-passing test that can fail
- How fences, acquire and release restore order, and how scopes (workgroup, device, system) set their cost
- How reductions and locks are built from these pieces, and the traps SIMT hardware adds
- How Ember provides BAR and ATOMADD, and how to count across workgroups with them

---

## 16.1 Why Threads Need to Coordinate

Take a simple job: add up a million numbers. Each thread can sum its own slice, but the partial sums must eventually be combined, and that needs coordination. If two threads simply do `total = total + mine` at the same time, both may read the old `total`, both add, and one update is lost.

Two accesses to the same location by different threads, at least one of them a write, with nothing that orders them, form a **data race**. Every modern GPU programming model says the result of a data race is undefined. The tools that order accesses, and so prevent races, are:

| Tool | Question it answers | Typical use |
|---|---|---|
| **Barrier** | "Has every thread in my group reached this point?" | Phases of a workgroup's computation in shared memory |
| **Atomic operation** | "Can I update this location without anyone else's update getting lost?" | Counters, histograms, queues, combining results |
| **Fence / acquire / release** | "Are my earlier writes visible to the thread that reads this flag?" | Handing data from one thread or workgroup to another |

There is also a fourth, cheaper tool inside a single warp: subgroup (warp) operations such as shuffles and reductions exchange values directly between the lanes' registers, with no memory involved ([Chapter 5](05-simt-execution.md)). This chapter is about coordination through memory.

## 16.2 Barriers

### 16.2.1 What a workgroup barrier guarantees

A **workgroup barrier** makes every thread of a workgroup wait until all of them have reached it. (Recall from [Chapter 4](04-gpu-programming-models.md) that a workgroup is called a thread block in CUDA, a work-group in OpenCL and a threadgroup in Metal.) It provides two guarantees:

1. **Execution**: no thread continues past the barrier until every thread in the workgroup has arrived.
2. **Memory**: writes to shared memory made before the barrier are visible to every thread of the workgroup after it. Depending on the API and the flags given, global memory writes are covered too, at workgroup scope.

| API | Workgroup barrier |
|---|---|
| CUDA / HIP | `__syncthreads()` |
| OpenCL C | `barrier(CLK_LOCAL_MEM_FENCE)` (OpenCL 2.0 also names it `work_group_barrier`) |
| GLSL compute (Vulkan, OpenGL) | `barrier()`, usually paired with `memoryBarrierShared()` |
| HLSL (Direct3D) | `GroupMemoryBarrierWithGroupSync()` |
| Metal | `threadgroup_barrier(mem_flags::mem_threadgroup)` |
| WGSL (WebGPU) | `workgroupBarrier()` |
| SYCL 2020 | `sycl::group_barrier(item.get_group())` |

The classic use is a two-phase kernel: every thread writes one element into shared memory, the barrier waits for all writes, and then each thread reads an element written by a different thread. Here a workgroup of 256 threads reverses its piece of an array, in CUDA and in OpenCL C:

```cuda
__global__ void reverse_block(float *data) {
    __shared__ float tile[256];
    int t = threadIdx.x;
    int base = blockIdx.x * 256;
    tile[t] = data[base + t];
    __syncthreads();                  // every element of tile is now written
    data[base + t] = tile[255 - t];   // read an element another thread wrote
}
```

```c
__kernel void reverse_block(__global float *data) {
    __local float tile[256];          // OpenCL "local" memory = shared memory
    int t = get_local_id(0);
    int base = get_group_id(0) * 256;
    tile[t] = data[base + t];
    barrier(CLK_LOCAL_MEM_FENCE);
    data[base + t] = tile[255 - t];
}
```

Without the barrier, thread 0 could read `tile[255]` before thread 255 has written it.

### 16.2.2 How the hardware does it

A barrier is cheap to build because hardware counts **warps**, not threads. Each workgroup resident on a compute unit gets a small arrival counter, and each warp slot gets a "waiting at barrier" bit in the warp scheduler ([Chapter 6](06-latency-hiding-and-scheduling.md)):

1. When a warp issues the barrier instruction, the counter is incremented and the warp's waiting bit is set. The scheduler stops picking that warp.
2. When the counter equals the number of warps in the workgroup, the counter resets and all the waiting bits clear. Every warp becomes eligible again on the next cycle.
3. Before releasing, the hardware makes sure the memory guarantee holds, for example by waiting until each warp's earlier shared-memory and global stores have been accepted by the compute unit's memory pipeline.

The logic is a few counters and comparators. The real cost is idle time: every warp waits for the slowest one (Figure 16.1). While they wait, other workgroups on the same compute unit can use the issue slots, which is one more reason occupancy matters.

![Figure 16.1: Warps arriving at a workgroup barrier, and a barrier inside divergent code](images/ch16-barrier.svg)

*Figure 16.1: Top: four warps of a workgroup reach the barrier at different times; each waits (red) until the last one arrives, then all continue. Bottom: in a 128-thread workgroup, a barrier inside `if (t < 64)` is reached by only two of the four warps, so the counter never reaches 4 and the workgroup hangs.*

### 16.2.3 Never put a barrier in divergent code

Consider this kernel fragment for a 256-thread workgroup:

```c
if (t < 128) {
    tile[t] = compute(t);
    barrier(CLK_LOCAL_MEM_FENCE);     // WRONG: only threads 0..127 get here
    use(tile[127 - t]);
}
```

Threads 128 to 255 never execute the barrier. On hardware that counts warps, warps 0 to 3 (threads 0 to 127, with 32-thread warps) arrive and wait for 8 arrivals that never come: the workgroup **hangs**. If a single warp is split by the condition, matters can be worse: the warp may count as arrived with only some lanes active, and the other lanes may later meet a *different* barrier, so threads pass mismatched barriers and silently compute wrong results.

Every API states the same rule in its own words: a workgroup barrier must be reached by **all** threads of the workgroup, or by none. That means it must be in **workgroup-uniform control flow**, where the branch conditions around it have the same value for every thread of the workgroup. CUDA, for example, allows `__syncthreads()` inside a conditional only if the condition evaluates identically across the whole thread block. The fix is to move the barrier outside the `if`:

```c
if (t < 128) tile[t] = compute(t);
barrier(CLK_LOCAL_MEM_FENCE);         // every thread reaches it
if (t < 128) use(tile[127 - t]);
```

A common way to break this rule by accident is an early `return` for out-of-range threads at the top of a kernel that uses a barrier later. The returning threads never arrive.

### 16.2.4 Why there is no grid-wide barrier

It is natural to ask for a barrier across *all* workgroups of a grid. In general a kernel cannot have one, because not all workgroups are resident at once. If workgroup 0 waits at a grid barrier for workgroup 5,000, and workgroup 5,000 cannot start until some workgroup finishes and frees a compute unit, nothing ever finishes: deadlock. The standard grid-wide barrier is the **kernel boundary**: launch a second kernel. Some APIs offer a cooperative launch (for example CUDA cooperative groups' `grid.sync()`), which refuses to launch unless every workgroup of the grid can be resident at the same time.

## 16.3 Atomic Operations

### 16.3.1 What they are

An **atomic operation** reads a memory location, computes a new value and writes it back as one indivisible step: no other access to that location can slip in between. It returns the old value. The common set:

| Operation | Effect (`old` = value before) | Typical use |
|---|---|---|
| Add / subtract | `mem = old + v` | Counters, histograms, sums |
| Min / max | `mem = min(old, v)` | Reductions, best-so-far |
| And / or / xor | bitwise | Flags, bit sets |
| Exchange | `mem = v` | Taking ownership, releasing a lock |
| Compare-and-swap (CAS) | `if old == expected then mem = v` | Locks, lock-free structures, building any other operation |

Integer add, min, max, the bitwise operations, exchange and CAS on 32-bit values are nearly universal. 64-bit and floating-point add are common on recent GPUs. The names vary: `atomicAdd` and `atomicCAS` in CUDA and HIP; `atomic_fetch_add_explicit` and `atomic_compare_exchange_strong_explicit` in OpenCL C 2.0; `atomicAdd` and `atomicCompSwap` in GLSL; `InterlockedAdd` and `InterlockedCompareExchange` in HLSL; `atomicAdd` and `atomicCompareExchangeWeak` in WGSL.

**CAS builds everything else.** Any read-modify-write can be built from a CAS loop: read the old value, compute the new one, and try to swap it in; if another thread changed the location in the meantime, the CAS fails and you retry. Here is an atomic floating-point multiply, an operation no GPU provides directly, in CUDA and in OpenCL C 2.0:

```cuda
__device__ float atomicMul(float *addr, float v) {
    unsigned int *p = (unsigned int *)addr;
    unsigned int old = *p, assumed;
    do {
        assumed = old;
        old = atomicCAS(p, assumed, __float_as_uint(__uint_as_float(assumed) * v));
    } while (old != assumed);          // someone else changed it: retry
    return __uint_as_float(old);
}
```

```c
float atomic_mul(volatile __global atomic_uint *p, float v) {
    uint expected = atomic_load_explicit(p, memory_order_relaxed);
    uint desired;
    do {
        desired = as_uint(as_float(expected) * v);
    } while (!atomic_compare_exchange_weak_explicit(p, &expected, desired,
                 memory_order_relaxed, memory_order_relaxed));
    return as_float(expected);         // on failure, expected was refreshed
}
```

Under contention a CAS loop can retry many times, so native atomics are much faster when they exist.

### 16.3.2 Where atomics execute

An atomic must be performed at a place that every thread able to touch the location goes through. That decides where the hardware puts atomic units (Figure 16.2):

1. **Shared-memory atomics run in the compute unit.** Shared memory belongs to one workgroup on one compute unit, so atomics on it are performed at the shared-memory banks, by small ALUs next to the banks. (Some older designs had no such ALUs and the compiler emitted a lock, load, modify, store sequence instead.) They take tens of cycles, and lanes hitting the same bank or the same word are serialized like bank conflicts ([Chapter 12](12-shared-memory-and-caches.md)).
2. **Global atomics run at the L2.** L1 caches are private to each compute unit and not kept coherent ([Chapter 12](12-shared-memory-and-caches.md)). If two compute units each did an atomic add in their own L1, each would update its own copy and one result would be lost. So global atomics bypass the L1 (invalidating any copy there) and travel to the **L2 slice** that owns the address. The L2 is the GPU's point of coherence: every compute unit's access to that address passes through the same slice. Each slice has atomic ALUs; atomics to addresses in different slices proceed in parallel, while atomics to the same address are serialized at one slice.
3. **Memory-side and system atomics run farther out.** A GPU without an L2 can place its atomic unit next to the memory controller, which is what Ember does. Atomics on memory across a bus, such as host memory or another GPU's memory, are carried by the link to the memory's owner: PCIe defines AtomicOp requests (fetch-and-add, swap and compare-and-swap) for this, and GPU-to-GPU links carry atomics too.

![Figure 16.2: Where atomic operations execute](images/ch16-atomic-locations.svg)

*Figure 16.2: Where atomics execute. Shared-memory atomics run at the banks inside the compute unit. Global atomics skip the non-coherent L1 and run in atomic units at the L2 slice that owns the address. Atomics on host memory travel over the bus. Same-address atomics from many compute units queue at one slice.*

CPUs mostly use **near atomics**: the core pulls the cache line into its own cache in an exclusive state, through the coherence protocol, and does the operation locally. GPUs mostly use **far atomics**: they send the operation to where the data lives. With thousands of contending threads, shipping a few bytes of operation to the data beats bouncing a 64- or 128-byte line between caches.

Many GPUs also offer **no-return** atomics, sometimes called reductions (PTX calls the instruction `red`): the thread sends "add 5 to this address" and does not wait for the old value. Nothing returns to the compute unit, and the warp does not stall.

### 16.3.3 The cost of contention

Atomics to *different* addresses are spread over many L2 slices and run in parallel. Atomics to the *same* address are serialized at one atomic unit. Suppose, illustratively, that a slice completes one same-address atomic per clock at 1.5 GHz. A million threads each adding 1 to one global counter then need at least a million serialized updates, about 0.7 ms, during which most of the chip idles. The same million updates spread over thousands of addresses finish in a few microseconds.

The fixes all aggregate before going global:

- **Within a warp**: combine the lanes' values with a subgroup reduction and let one lane do a single atomic. Compilers do this automatically for some patterns, and some hardware merges same-address atomics from one warp instruction in the coalescer.
- **Within a workgroup**: accumulate in shared memory, then do one global atomic per workgroup.
- **Privatization**: give each workgroup its own copy (for example a private histogram in shared memory) and merge the copies at the end.

## 16.4 Memory Consistency: In What Order Do Others See My Writes?

### 16.4.1 The question

**Coherence** ([Chapter 12](12-shared-memory-and-caches.md)) is about one location: do all threads agree on the order of writes to address X? **Consistency** is about several locations: if a thread writes X and then Y, can another thread see the new Y but the old X? The rules that answer this form the **memory consistency model**, or memory model for short.

The most intuitive model is **sequential consistency** (SC), defined by Leslie Lamport in 1979: the result is as if all threads' memory operations were interleaved into one sequence, with each thread's operations in program order. SC is easy to reason about and expensive to build, so almost no processor provides it. x86 CPUs provide TSO (total store order), which lets a store be delayed past later loads; Arm and POWER CPUs are weaker still. GPUs are among the weakest: unless the program asks for order, memory operations to different addresses may become visible in almost any order.

### 16.4.2 Why GPUs relax ordering

Each source of reordering comes from a feature that makes GPUs fast:

1. **Non-coherent L1 caches.** A load can hit an old copy of a line in the local L1 even after another compute unit has written a newer value to the L2.
2. **Many paths to memory.** Two stores from one thread to different addresses go to different L2 slices over the on-chip network ([Chapter 21](21-chip-level-organization.md)), and can arrive in either order.
3. **Reordering memory controllers.** FR-FCFS scheduling and write batching ([Chapter 14](14-off-chip-memory.md)) change the order of DRAM accesses.
4. **Out-of-order completion.** With non-blocking caches ([Chapter 13](13-load-store-path.md)), a later load that hits can return before an earlier load that missed.
5. **The compiler.** For ordinary variables, a compiler may reorder, combine or delete loads and stores, or keep a value in a register instead of re-reading memory.

Enforcing SC would force each thread to wait for every store to be acknowledged before its next memory operation, and would forbid loads from passing one another, which would destroy memory-level parallelism. So the bargain is: **fast and unordered by default, ordered only where the program says so.**

### 16.4.3 The message-passing test

Here is the standard "litmus test" for a memory model. Thread A and thread B are in different workgroups, running on different compute units. Both variables are in global memory and start at 0:

```c
// Thread A (producer)          // Thread B (consumer)
data = 42;                      r1 = flag;
flag = 1;                       r2 = data;

// Question: can thread B end with r1 == 1 and r2 == 0?
```

Under SC the answer is no: if B saw the flag, A's write to `data` came first, so B must see 42. On a GPU with plain loads and stores, **yes**, in at least three ways (Figure 16.3):

1. A's store to `data` waits in a busy queue on its way to L2 slice 0, while the store to `flag` reaches L2 slice 1 and completes first.
2. B's L1 holds an old copy of the line containing `data`. B reads `flag` from the L2 (a miss) and sees 1, then reads `data` from its stale L1 (a hit) and sees 0.
3. B's load of `data` hits in L1 and completes before its load of `flag`, which missed, returns.

Systematic testing on real GPUs has observed this and other weak outcomes (Alglave and colleagues, 2015). The program is simply wrong, even though it looks right.

![Figure 16.3: How the message-passing test fails on a GPU](images/ch16-message-passing.svg)

*Figure 16.3: How message passing fails with plain accesses. The flag store overtakes the data store on its way to the L2, and the consumer reads stale data from its own L1. A release store and an acquire load forbid both.*

### 16.4.4 Fences, release and acquire

To fix the program, A must say "make my earlier writes visible before the flag", and B must say "don't read anything after the flag until I have seen the flag". The tools:

- A **fence** orders the issuing thread's memory operations before it against those after it.
- A **release** store (or a fence followed by a store) guarantees that all the thread's earlier reads and writes are visible before the store itself is.
- An **acquire** load (or a load followed by a fence) guarantees that none of the thread's later reads and writes happen before the load.

When an acquire load reads the value written by a release store, the two **synchronize**: everything A did before the release *happens before* everything B does after the acquire. This happens-before relation is the backbone of the C++11 memory model and of the GPU models derived from it (OpenCL 2.0, the PTX memory model, the Vulkan memory model, HSA). The fixed program, in neutral pseudo-code:

```c
// Thread A                                // Thread B
data = 42;                                 while (load_acquire(&flag, DEVICE) == 0) { }
store_release(&flag, 1, DEVICE);           r2 = data;            // always 42
```

In CUDA, using the `cuda::atomic_ref` type from the CUDA C++ standard library, and in OpenCL C 2.0:

```cuda
#include <cuda/atomic>

__device__ int data;
__device__ int flag;

__device__ void producer() {
    data = 42;
    cuda::atomic_ref<int, cuda::thread_scope_device> f(flag);
    f.store(1, cuda::std::memory_order_release);
}

__device__ int consumer() {
    cuda::atomic_ref<int, cuda::thread_scope_device> f(flag);
    while (f.load(cuda::std::memory_order_acquire) == 0) { }
    return data;                               // sees 42
}
```

```c
void producer(volatile __global atomic_int *flag, __global int *data) {
    *data = 42;
    atomic_store_explicit(flag, 1, memory_order_release, memory_scope_device);
}

int consumer(volatile __global atomic_int *flag, __global int *data) {
    while (atomic_load_explicit(flag, memory_order_acquire, memory_scope_device) == 0)
        ;
    return *data;                              // sees 42
}
```

`data` itself stays an ordinary variable. The release/acquire pair on `flag` is enough to make its value visible. (One caution about the spin loop: it only terminates if the producer actually runs. If the producer's workgroup cannot become resident until the consumer's finishes, this deadlocks for the same reason as a grid barrier.)

Standalone fences are also available: `__threadfence_block()`, `__threadfence()` and `__threadfence_system()` in CUDA; `atomic_work_item_fence(...)` in OpenCL C 2.0; `memoryBarrier()` and its variants in GLSL; `GroupMemoryBarrier()` and `DeviceMemoryBarrier()` in HLSL; `std::atomic_thread_fence` in C++.

**What the hardware does.** For a GPU with write-through L1 caches, a reasonable implementation is:

- **Release at device scope**: wait until every earlier store of the warp has been acknowledged by the L2 (each warp keeps a counter of outstanding stores), writing back any dirty L1 lines first if the L1 is write-back; then send the flag store.
- **Acquire at device scope**: perform the flag load at the L2, bypassing the L1; when it returns, invalidate the L1 (or the relevant lines) so later loads cannot hit stale copies; hold later loads until all this is done.

The Vulkan memory model names these two halves directly: a release makes writes **available** (pushes them to where the other thread can reach them) and an acquire makes them **visible** (makes sure the reader does not look at a stale copy).

### 16.4.5 Scopes

The release above waited for the L2 and the acquire invalidated the L1 because the two threads were on different compute units. If both threads were in the same workgroup, they would share an L1 and a shared memory, and neither step would be needed. If the consumer were a CPU thread, the release would have to push data all the way across the bus. GPU memory models therefore attach a **scope** to every atomic and fence: the set of threads with which it synchronizes. The hardware does only as much work as the scope needs (Figure 16.4).

| Generic scope | Synchronizes with | Hardware level | CUDA / PTX | OpenCL 2.0 | Vulkan / SPIR-V | HIP / HSA | SYCL 2020 |
|---|---|---|---|---|---|---|---|
| Subgroup | Threads in one warp | Inside the compute unit | (warp-level primitives) | (subgroup extensions) | `Subgroup` | wavefront | `sub_group` |
| Workgroup | Threads in one workgroup | Shared memory and L1 of one compute unit | `thread_scope_block` / `.cta` | `memory_scope_work_group` | `Workgroup` | workgroup | `work_group` |
| Device | All threads on the GPU | L2 (the device's point of coherence) | `thread_scope_device` / `.gpu` | `memory_scope_device` | `Device` (or `QueueFamily`) | agent | `device` |
| System | GPU, CPU and other devices | Host-coherent memory, across the bus | `thread_scope_system` / `.sys` | `memory_scope_all_svm_devices` | none (host sync uses API calls) | system | `system` |

![Figure 16.4: Memory scopes and the hardware each one must reach](images/ch16-scopes.svg)

*Figure 16.4: Scopes are nested. A wider scope synchronizes with more threads but must push and pull data through more of the hierarchy, so it costs more.*

Two rules follow:

- **Scopes must cover both threads.** A release and an acquire synchronize only if each one's scope includes the other thread. A workgroup-scope release in workgroup 0 and an acquire in workgroup 1 do not synchronize, even if they use the same flag, and the program has a race. Models of this kind were formalized as **heterogeneous-race-free** (HRF) models by Hower and colleagues in 2014.
- **Narrow is cheap.** As a rough, illustrative ladder: workgroup-scope ordering costs a few cycles (keep the compute unit's memory pipeline in order); device scope costs hundreds of cycles (wait for L2 acknowledgements, invalidate the L1); system scope can cost microseconds (round trips over PCIe, flushing L2 lines that belong to host memory).

## 16.5 Building Blocks: Reductions and Locks

### 16.5.1 Reductions

A sum over a large array uses every tool in this chapter, from the cheapest to the most expensive:

1. **Inside each thread**: a loop sums many elements in a register.
2. **Inside each warp**: a subgroup reduction combines the lanes' values in registers.
3. **Inside each workgroup**: a tree in shared memory, with barriers between levels.
4. **Across workgroups**: one device-scope atomic per workgroup, or a second kernel launch over the partial sums.

```c
// Step 3 in pseudo-code: workgroup of 256 threads, t = thread index
shared float s[256];
s[t] = my_partial;
barrier();
for (int stride = 128; stride > 0; stride /= 2) {
    if (t < stride) s[t] += s[t + stride];
    barrier();                         // outside the if: every thread reaches it
}
if (t == 0) atomic_add(&total, s[0]);  // step 4: one global atomic per workgroup
```

```mermaid
flowchart TD
    A["Each thread: sum its elements<br/>(registers)"] --> B["Each warp: subgroup reduce<br/>(registers, no memory)"]
    B --> C["Each workgroup: tree in shared memory<br/>(barriers between levels)"]
    C --> D["Across workgroups: one atomic per workgroup<br/>or a second kernel"]
```

*Figure 16.5: The levels of a GPU reduction. Each level uses the cheapest synchronization that covers the threads it combines.*

Another common pattern for step 4 avoids both the second kernel and the spin loop. Each workgroup writes its partial sum, does a release, and atomically increments a counter. The workgroup whose increment returns N − 1 knows it is the last one; it does an acquire and adds up all N partial sums. No workgroup ever waits for another, so co-residency does not matter.

A practical warning: floating-point atomic adds complete in an unpredictable order, and floating-point addition is not associative, so the last bits of a sum can change from run to run. Applications that need bit-identical results reduce in a fixed order instead.

### 16.5.2 Locks

A spin lock can be built from CAS and exchange:

```c
// lock == 0: free, lock == 1: taken
while (atomic_cas(&lock, 0, 1) != 0) { }   // spin until we swap 0 -> 1
fence_acquire(DEVICE);
critical_section();
fence_release(DEVICE);
atomic_exchange(&lock, 0);                 // release the lock
```

On SIMT hardware this simple version can **deadlock inside a single warp**. Suppose two lanes of the same warp try to take the lock. Lane 0's CAS succeeds and lane 1's fails. With stack-based reconvergence ([Chapter 5](05-simt-execution.md)), lane 0 has left the loop and waits, masked off, at the loop's reconvergence point, while the warp keeps executing the loop for lane 1. Lane 1 spins forever, because the lock can only be released by lane 0, which will not run again until lane 1 leaves the loop. The usual fix on such hardware is to finish the critical section *inside* the loop body of the winning lane:

```c
bool done = false;
while (!done) {
    if (atomic_cas(&lock, 0, 1) == 0) {    // this lane won the lock
        fence_acquire(DEVICE);
        critical_section();
        fence_release(DEVICE);
        atomic_exchange(&lock, 0);
        done = true;
    }
}
```

GPUs with independent thread scheduling ([Chapter 5](05-simt-execution.md)) guarantee that diverged threads of a warp eventually make progress, which makes the first version work. Even so, locks serialize threads, contend at one L2 slice, and require the lock holder to be resident. On GPUs, prefer atomics and lock-free designs, and use locks only for rare, short updates.

## 16.6 Design Notes for Ember

Ember v1 keeps synchronization minimal, with exactly the two primitives every kernel needs:

- **`BAR`**, a workgroup barrier. It must be executed with all 8 lanes active, and the warp waits until every warp of its workgroup arrives. Because v1 runs one workgroup per core, the barrier is one counter in the core's scheduler compared against WG_SIZE / 8.
- **`ATOMADD rd, rs1, rs2`**, the only atomic. It runs in the **atomic unit next to the memory controller**, as a read-modify-write on DRAM. It bypasses the L1, invalidates the L1 line if present, and processes the active lanes **one at a time in lane order**. Old values are therefore deterministic (Figure 16.6).

The v1 coherence rules map onto scopes:

| Scope | Ember v1 mechanism |
|---|---|
| Workgroup | After `BAR`, a workgroup's stores are visible to loads by its other warps |
| Device | Only `ATOMADD`. Plain stores from one core are not guaranteed visible to plain loads on another core during a kernel |
| System | Kernel boundaries: every L1 is invalidated at each launch, and the host reads results after DONE |

There are no fences and no CAS, so v1 cannot express locks or flag hand-offs between workgroups; adding them is a v2 topic ([Chapter 33](33-toward-silicon.md)). To read a shared counter mid-kernel, use `ATOMADD rd, addr, r0`: adding zero is an atomic load that goes straight to memory.

![Figure 16.6: ATOMADD processes lanes one at a time in lane order](images/ch16-ember-atomadd.svg)

*Figure 16.6: One warp executes `ATOMADD r21, r20, r8` with all lanes pointing at the same counter. The atomic unit applies the lanes in order 0 to 7, so each lane receives the counter value just before its own addition.*

**Worked example: counting across workgroups.** The kernel counts elements with `A[i] > thr` into a global counter (args = [A, n, thr, counter], where thr is an FP32 bit pattern). Each workgroup first combines its threads' flags in shared memory, so it performs a single `ATOMADD`:

```asm
; count_gt: *counter += number of i < n with A[i] > thr
; args = [A, n, thr, counter]          (thr is an FP32 bit pattern)
        S2R   r1, %wgid
        S2R   r2, %ntid
        S2R   r3, %tid
        MAD   r4, r1, r2, r3        ; i = wgid * ntid + tid
        S2R   r5, %args
        LDW   r6, 4(r5)             ; n
        LDW   r7, 8(r5)             ; thr
        MOV   r8, r0                ; flag = 0 (stays 0 for lanes with i >= n)
        SLT   r9, r4, r6            ; r9 = (i < n)
        SSY   merged
        BZ    r9, skip              ; lanes with i >= n skip the load
        LDW   r10, 0(r5)            ; A
        SHLI  r11, r4, 2            ; byte offset = i * 4
        ADD   r12, r10, r11
        LDW   r13, 0(r12)           ; A[i]
        FSLT  r8, r7, r13           ; flag = (thr < A[i]) ? 1 : 0
        SYNC
skip:   SYNC
merged: SHLI  r14, r3, 2            ; shared byte offset = tid * 4
        STS   r8, 0(r14)            ; shared[tid] = flag
        BAR                         ; every flag is now written and visible
        SSY   wgdone
        BNZ   r3, others            ; every thread except tid 0 jumps ahead
        MOV   r15, r0               ; sum = 0          (only tid 0 runs this block)
        MOV   r16, r0               ; k = 0            (byte offset into shared)
        SHLI  r17, r2, 2            ; end = ntid * 4
sum:    LDS   r18, 0(r16)
        ADD   r15, r15, r18         ; sum += shared[k]
        ADDI  r16, r16, 4
        SLT   r19, r16, r17
        BNZ   r19, sum              ; one active lane, so this branch is uniform
        LDW   r20, 12(r5)           ; counter address
        ATOMADD r21, r20, r15       ; *counter += sum; r21 = value before the add
        SYNC
others: SYNC
wgdone: EXIT
```

The `BAR` sits where all lanes are active, after the first if/else has reconverged at `merged`. The `BNZ` on `%tid` diverges only in warp 0, leaving lane 0 active. The final value is valid once the host sees DONE. The naive alternative, ending the kernel at `merged` with `LDW r20, 12(r5)`, `ATOMADD r21, r20, r8` and `EXIT`, gives the same count but sends 8 serialized read-modify-writes per warp to one DRAM word: for $n = 2^{20}$ that is 1,048,576 updates instead of 16,384 with 64-thread workgroups.

## Key Takeaways

- A workgroup barrier stops each warp until all warps of the workgroup arrive, using a per-workgroup counter; it must be reached by every thread (workgroup-uniform control flow) or the workgroup hangs or misbehaves.
- There is no general grid-wide barrier inside a kernel, because not all workgroups are resident; the kernel boundary serves that role.
- Atomics execute where all contenders meet: at shared-memory banks for shared memory, at the L2 slice for global memory (L1s are not coherent), and at the memory's owner for host or peer memory. Same-address atomics serialize, so aggregate per warp or workgroup first.
- GPUs use relaxed ordering because non-coherent L1s, many memory paths and reordering controllers make SC too expensive; plain message passing can fail.
- Release/acquire pairs (or fences) create happens-before; in hardware, release waits for earlier stores to be acknowledged and acquire invalidates stale L1 data.
- Scopes (subgroup, workgroup, device, system) tell the hardware how far ordering must reach; both sides' scopes must include each other, and narrower scopes are much cheaper.
- Ember v1 offers `BAR` for workgroup scope and `ATOMADD` (memory-side, lane order) as its only device-scope operation.

## Check Your Understanding

1. A 256-thread workgroup runs on hardware with 32-thread warps. Threads with `t >= 200` execute `return` at the start of the kernel, and the kernel later calls a workgroup barrier. What happens, and how do you fix it?
   <details><summary>Answer</summary>

   Threads 200 to 255 never reach the barrier. Warps 0 to 5 (threads 0 to 191) arrive fully; warp 6 (threads 192 to 223) arrives with only some lanes active, and warp 7 (threads 224 to 255) never arrives, so the arrival count stays at 7 of 8 and the workgroup hangs (or, on some hardware, misbehaves). The fix is to keep all threads alive until after the barrier and guard only the work: `if (t < 200) { ... }` around the loads and stores, with the barrier outside.

   </details>

2. Why can't a GPU perform a device-wide atomic add in the L1 cache of the compute unit that issued it?
   <details><summary>Answer</summary>

   L1 caches are private and not kept coherent. If compute units 0 and 1 both held the line and each added to its own copy, the two results would never be combined and one update would be lost. The atomic must be performed at a point that all compute units' accesses to that address pass through, which on a GPU is the L2 slice that owns the address (or the memory side, if there is no L2).

   </details>

3. One million threads each do `atomic_add(&counter, 1)` on a single global counter. Assuming the owning L2 slice completes one same-address atomic per cycle at 1.5 GHz, what is the minimum time? What if each 256-thread workgroup first reduces in shared memory and does one atomic?
   <details><summary>Answer</summary>

   10⁶ serialized updates at 1.5 × 10⁹ per second take about 0.67 ms. With one atomic per 256-thread workgroup there are 10⁶ / 256 ≈ 3,906 updates, about 2.6 µs of atomic-unit time, so the atomic is no longer the bottleneck.

   </details>

4. In the message-passing test, thread A uses a release store to `flag`, but thread B reads `flag` with a plain (relaxed) load and then reads `data`. Is B guaranteed to see 42 after it sees `flag == 1`? Why or why not?
   <details><summary>Answer</summary>

   No. Synchronization requires both halves: the release orders A's writes, but B's plain load does not stop B's later load of `data` from being performed early, or from hitting a stale copy in B's L1. B needs an acquire load (or a load followed by an acquire fence) at a scope that includes A.

   </details>

5. Two threads in the *same* workgroup pass a value through a flag using release/acquire at device scope. Is the program correct? Is device scope the best choice?
   <details><summary>Answer</summary>

   It is correct, since device scope includes every thread of the workgroup. But it is more expensive than needed: workgroup scope also includes both threads, and on typical hardware it avoids waiting for L2 acknowledgements and invalidating the L1, because both threads share the same compute unit.

   </details>

6. On Ember, a counter in DRAM holds 100. One warp executes `ATOMADD r21, r20, r8` with all lanes active, every lane's `r20` pointing at the counter and `r8` = 1, 0, 1, 1, 0, 0, 1, 0 for lanes 0 to 7. What does each lane receive in `r21`, and what is the counter's final value?
   <details><summary>Answer</summary>

   The atomic unit applies lanes in order. Lane 0 gets 100 (counter becomes 101); lane 1 gets 101 (stays 101); lane 2 gets 101 (102); lane 3 gets 102 (103); lane 4 gets 103; lane 5 gets 103; lane 6 gets 103 (104); lane 7 gets 104. The final value is 104 = 100 + 4.

   </details>

## Further Reading

- Vijay Nagarajan, Daniel J. Sorin, Mark D. Hill and David A. Wood, *A Primer on Memory Consistency and Cache Coherence*, 2nd edition, Morgan & Claypool, 2020. Includes a chapter on consistency and coherence for heterogeneous systems such as GPUs.
- Leslie Lamport, "How to Make a Multiprocessor Computer That Correctly Executes Multiprocess Programs", *IEEE Transactions on Computers*, 1979. The definition of sequential consistency.
- Derek R. Hower et al., "Heterogeneous-race-free Memory Models", ASPLOS 2014. Scoped synchronization.
- Jade Alglave et al., "GPU Concurrency: Weak Behaviours and Programming Assumptions", ASPLOS 2015. Litmus tests run on real GPUs.
- Daniel Lustig, Sameer Sahasrabuddhe and Olivier Giroux, "A Formal Analysis of the NVIDIA PTX Memory Consistency Model", ASPLOS 2019.

---

[← Previous: Virtual Memory and Address Translation](15-virtual-memory.md) · [Index](README.md) · [Next: The Graphics Pipeline End to End →](17-graphics-pipeline.md)
