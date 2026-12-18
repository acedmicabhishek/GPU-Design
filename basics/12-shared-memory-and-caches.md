# Chapter 12: Shared Memory and Caches

> **Part IV: The Memory System** · [← Previous: Memory Hierarchy Overview](11-memory-hierarchy-overview.md) · [Index](README.md) · [Next: The Load/Store Path and Access Patterns →](13-load-store-path.md)

[Chapter 11](11-memory-hierarchy-overview.md) showed that a GPU lives or dies by how well it reuses data close to the lanes. Two kinds of on-chip SRAM do that job. Shared memory is a scratchpad the program fills by hand; caches are filled by hardware automatically. This chapter explains how each one is built, what it costs, and how to use it well. It covers shared memory's banks and the conflicts they cause, the basic machinery of every cache (sets, ways, tags, replacement and write policies), how GPUs organise their L1 and L2 caches, and why GPU caches keep each other consistent only loosely. These are the structures you will build for Ember in [Chapter 29](29-memory-subsystem-rtl.md).

**What you'll learn**
- The trade-offs between a software-managed scratchpad and a hardware-managed cache
- How shared memory is split into banks, and how to predict and fix bank conflicts
- How a cache finds data: lines, sets, ways, tags and the address split, with worked examples
- Replacement policies and write policies (write-through, write-back, write-allocate)
- How GPU L1 and L2 caches are organised: sectored lines and address-sliced L2
- Why GPU caches are only weakly coherent, and what software must do about it

---

## 12.1 Two ways to keep data close

Think of a desk and an assistant. With a desk, you decide what papers to put on it, and you know exactly where each one is. With an assistant, you just ask for a paper; the assistant keeps copies of whatever you asked for recently and fetches anything else from the archive. The desk is a **scratchpad**. The assistant is a **cache**.

![Figure 12.1: Scratchpad versus cache](images/ch12-scratchpad-vs-cache.svg)

*Figure 12.1: A scratchpad is addressed directly and filled by explicit copies in the program. A cache checks tags on every access and fills itself from the next level on a miss.*

### Scratchpad: shared memory

A scratchpad is a plain block of SRAM with its own small address space. An address is just an offset: the hardware uses it to pick a word, with no lookup and no possibility of a miss. GPUs expose this SRAM as **shared memory**, private to one workgroup and visible to all of that workgroup's threads.

| API | Name for it | Declaring a 32 × 33 float array | Workgroup barrier |
|---|---|---|---|
| CUDA / HIP | shared memory | `__shared__ float tile[32][33];` | `__syncthreads();` |
| OpenCL C | local memory | `__local float tile[32][33];` | `barrier(CLK_LOCAL_MEM_FENCE);` |
| SYCL | local memory | `sycl::local_accessor<float, 2> tile{sycl::range<2>{32, 33}, cgh};` | `sycl::group_barrier(item.get_group());` |
| HLSL (Direct3D) | groupshared memory | `groupshared float tile[32][33];` | `GroupMemoryBarrierWithGroupSync();` |
| GLSL (Vulkan, OpenGL) | shared variables | `shared float tile[32][33];` | `memoryBarrierShared(); barrier();` |
| Metal | threadgroup memory | `threadgroup float tile[32][33];` | `threadgroup_barrier(mem_flags::mem_threadgroup);` |
| WGSL (WebGPU) | workgroup memory | `var<workgroup> tile: array<array<f32, 33>, 32>;` | `workgroupBarrier();` |

*Table 12.1: Shared memory in each API. Hardware vendors use other names: LDS (Local Data Share) at AMD and SLM (shared local memory) at Intel. Beware: OpenCL's "local memory" is shared memory, but CUDA's "local memory" is per-thread spill space in global memory.*

Shared memory is allocated per workgroup when the workgroup starts on a compute unit and released when it finishes. Its contents are undefined at the start, so the kernel must fill it, and they vanish at the end, so the kernel must copy out any results. That lifetime has a cost: shared memory is a per-compute-unit resource, so it limits how many workgroups can be resident at once. A compute unit with 64 KiB of shared memory can hold only three workgroups of a kernel that uses 20 KiB each, however many registers and warp slots are free ([Chapter 6](06-latency-hiding-and-scheduling.md)).

Shared memory is also the main way threads of a workgroup talk to each other. Reductions, prefix sums, histograms and matrix transposes all pass partial results through it, with barriers in between ([Chapter 16](16-synchronization-and-consistency.md)).

### Cache: L1 and L2

A cache holds *copies* of pieces of global memory and is addressed with ordinary global addresses. Because many addresses could be in it, every access must check whether the requested address is present. The cache stores, next to each piece of data, a **tag** saying which address the data came from. A **hit** means the tag matches and the data can be returned; a **miss** means the cache must fetch the data from the next level, return it, and usually keep a copy for next time. Section 12.3 explains the machinery.

### The trade-offs

| | Scratchpad (shared memory) | Cache (L1, L2) |
|---|---|---|
| Who decides what is in it | the program, explicitly | hardware, on each miss |
| Address | small private offset | global address |
| Extra storage | none | tags, valid bits, replacement state |
| Energy per access | one SRAM read | tag read and compare plus data read |
| Latency | fixed (unless banks conflict) | short on a hit, long on a miss |
| Programmer effort | high: copies, barriers, sizing | none |
| Visible to | one workgroup | every warp on the unit (L1), the whole chip (L2) |
| Lifetime of contents | one workgroup | until evicted |
| Good for | known reuse (tiles, stencils), communication between threads | irregular access, register spills, code nobody tuned |

GPUs provide both because they serve different code. Libraries for matrix multiply, convolution and FFT know their reuse pattern exactly and get the most from a scratchpad: no tag energy, no surprise misses. Everything else, from graph algorithms to a first draft of a kernel, benefits from a cache that works without being asked.

Several designs build both from one SRAM array and let software choose the split. NVIDIA's Volta and later architectures do this; on the A100, each Streaming Multiprocessor has 192 KB of combined L1 and shared memory, of which up to 164 KB can be shared memory, chosen per kernel. Others keep them separate: each Compute Unit in AMD's GCN architecture has a 64 KB LDS and a separate 16 KB L1 vector data cache. A combined array saves area when kernels use one heavily and the other lightly; separate arrays can each be tuned for their access pattern.

## 12.2 Inside shared memory: banks

### Why banks

A warp of 32 lanes wants 32 words from shared memory in the same cycle. An SRAM normally has one or two ports, and every extra port adds a word line and a pair of bit lines to every cell, so a cell's area grows roughly with the square of the number of ports. A 32-port SRAM is out of the question.

Instead, shared memory is split into many small single-ported SRAMs called **banks**, each one word wide, and consecutive words go to consecutive banks. With 32 banks of 4 bytes, which is common:

$$\text{bank} = (\text{address} \div 4) \bmod 32, \qquad \text{row} = \text{address} \div 128.$$

Each bank can deliver one word per cycle, so 32 banks deliver 128 bytes per cycle, provided the 32 lanes ask for words in 32 different banks. Two crossbars connect lanes to banks: one routes each lane's address to its bank, the other routes each bank's data back to the lanes that asked for it. Those crossbars are a large part of shared memory's area and latency.

### Bank conflicts

A **bank conflict** happens when two or more lanes in the same access want *different* words that live in the *same* bank. The bank can read only one row per cycle, so the hardware splits the access into **passes**, serving one word per bank per pass. Two rules decide the cost:

1. The access takes as many passes as the largest number of **distinct words** requested from any single bank. If that number is $n$, it is an $n$-way conflict.
2. Lanes that ask for the **same word** do not conflict. The bank reads the word once and the crossbar copies it to every lane that wants it. This is a **broadcast** (or multicast, when several groups of lanes each share a word).

![Figure 12.2: Bank conflict examples with 32 banks](images/ch12-bank-conflicts.svg)

*Figure 12.2: Four access patterns over 32 banks. Each column is a bank, each row holds 32 consecutive words, and the number in a cell is the lane that asked for that word.*

Work through the patterns in Figure 12.2, with lane $i$ (0 to 31) reading 4-byte words:

- **Stride 1** (`a[i]`): lane $i$ reads word $i$, which is in bank $i$. Every bank is used once: **1 pass**.
- **Stride 2** (`a[2*i]`): lane $i$ reads word $2i$. Lanes 0 to 15 hit the even banks in row 0; lanes 16 to 31 hit the same even banks again in row 1 (word 32 is in bank 0, word 34 in bank 2, and so on). Each even bank holds two requested words, the odd banks are idle: a 2-way conflict, **2 passes**, and half the bandwidth.
- **Stride 32** (`a[32*i]`): every word $32i$ is in bank 0. One bank holds 32 requested words: a 32-way conflict, **32 passes**. This is exactly what happens when a warp reads a *column* of a row-major `float a[32][32]`, since each row is 32 words long.
- **Broadcast** (`a[5]` for every lane): one word, read once, copied to all 32 lanes: **1 pass**.

For a stride of $s$ words with 32 banks, the conflict degree is $\gcd(s, 32)$. Odd strides are always conflict-free; strides of 2, 4, 8, 16 and 32 give 2-, 4-, 8-, 16- and 32-way conflicts. A short model makes it easy to check any pattern:

```python
def passes(word_addrs, banks=32):
    """Passes needed for one warp's shared-memory access.
    word_addrs: the word address requested by each active lane."""
    words_in_bank = {}
    for w in set(word_addrs):                # lanes asking for the same word share it
        b = w % banks
        words_in_bank[b] = words_in_bank.get(b, 0) + 1
    return max(words_in_bank.values())

lanes = range(32)
print(passes([i for i in lanes]))            # stride 1         -> 1
print(passes([2 * i for i in lanes]))        # stride 2         -> 2
print(passes([32 * i for i in lanes]))       # stride 32        -> 32
print(passes([3 * i for i in lanes]))        # stride 3         -> 1
print(passes([5 for i in lanes]))            # broadcast        -> 1
print(passes([i // 4 for i in lanes]))       # 4 lanes per word -> 1
print(passes([33 * i + 7 for i in lanes]))   # padded column    -> 1
```

### Fixing conflicts with padding

The column case comes up constantly: transposing a matrix, or any tile that one loop reads by rows and another by columns. The classic fix is to **pad** each row by one word. Declare the tile as `float tile[32][33]` instead of `[32][32]`. Element $(r, c)$ is now word $33r + c$, in bank $(33r + c) \bmod 32 = (r + c) \bmod 32$. Walking down a column ($c$ fixed, $r = 0$ to 31) now visits 32 different banks: 1 pass instead of 32. The cost is one unused word per row, about 3% of the tile.

Figure 12.3 shows the same idea at a size that is easy to draw: 8 banks and an 8 × 8 tile, which is exactly Ember's configuration.

![Figure 12.3: Padding an 8 x 8 tile to 8 x 9 removes column conflicts](images/ch12-padding.svg)

*Figure 12.3: Without padding, column 0 of an 8 × 8 tile sits entirely in bank 0. With one padding word per row, column 0 lies on a diagonal across all eight banks.*

An alternative that wastes no space is **swizzling**: store element $(r, c)$ at column $c \oplus r$ (bitwise XOR) within row $r$. Every row still holds each column exactly once, and a column walk touches every bank once. Swizzled layouts are common in high-performance libraries, at the cost of slightly more address arithmetic.

### Wider accesses

When each lane loads 8 or 16 bytes, a warp asks for more than 32 four-byte banks deliver in one pass, so hardware splits the warp into phases and applies the conflict rules within each phase. Details differ by vendor, but consecutive lanes reading consecutive 8- or 16-byte elements are conflict-free.

## 12.3 Cache basics

Caches are the same idea on every processor, so this section is not GPU-specific. Section 12.4 then covers what GPUs do differently.

### Lines

A cache does not keep single bytes. It keeps **lines** (also called blocks): aligned chunks of memory, typically 32 to 128 bytes. When any byte of a line is needed, the whole line (or, in a sectored cache, part of it; see 12.4) is fetched. Lines exploit spatial locality and keep the tag cost small: one tag covers the whole line.

### Where can a line go? Placement

- **Direct-mapped**: each line of memory can go in exactly one place in the cache. Lookup is simple: read one tag, compare once. But two lines that map to the same place evict each other even when the rest of the cache is empty.
- **Set-associative**: the cache is divided into **sets**, each holding $W$ lines called **ways**. A memory line maps to one set but may occupy any way in it. Lookup reads all $W$ tags of the set and compares them in parallel. Typical $W$ is 4 to 16.
- **Fully associative**: one set; any line anywhere. Used only for small structures such as TLBs ([Chapter 15](15-virtual-memory.md)), because comparing every tag on every access is expensive.

Direct-mapped is just 1-way set-associative, and fully associative is "as many ways as lines".

### Finding a line: the address split

A cache splits each address into three fields:

- **Offset**: which byte inside the line. $\log_2(\text{line size})$ bits.
- **Index**: which set. $\log_2(\text{number of sets})$ bits.
- **Tag**: all the remaining high bits, stored with the line and compared on lookup.

Worked example: a 32 KiB, 4-way set-associative cache with 128-byte lines and 32-bit addresses.

1. Number of lines: $32{,}768 / 128 = 256$.
2. Number of sets: $256 / 4 = 64$.
3. Offset: $\log_2 128 = 7$ bits (bits 6 to 0). Index: $\log_2 64 = 6$ bits (bits 12 to 7). Tag: $32 - 13 = 19$ bits (bits 31 to 13).

Now look up the address `0x1234ABCC`:

```text
0x1234ABCC   = 0001 0010 0011 0100 1010 1011 1100 1100
split 19/6/7 = 0001001000110100101  010111  1001100
               tag                  index   offset
tag    = 0b0001001000110100101 = 0x91A5
index  = 0b010111              = 23
offset = 0b1001100             = 76
```

![Figure 12.4: Looking up an address in a 4-way set-associative cache](images/ch12-cache-lookup.svg)

*Figure 12.4: The index picks set 23; the four stored tags in that set are compared with 0x91A5 in parallel; way 1 matches, so the access hits and returns bytes 76 to 79 of that line.*

The lookup, step by step:

1. Use the index (23) to read set 23: four valid bits and four tags.
2. Compare each stored tag with the address tag (0x91A5), in parallel, and AND each result with that way's valid bit.
3. **Hit**: exactly one way matches. Read that way's data and use the offset to select the requested bytes.
4. **Miss**: no way matches. Choose a **victim** way in set 23 (see Replacement, below), request the line from the next level, and when it arrives, write its data and tag into the victim way and return the requested bytes.

The tag overhead is modest: 19 tag bits plus a valid bit for every 1,024 bits of data, about 2%, plus a few bits of replacement state per set.

### Why accesses miss: the three Cs

- **Compulsory** misses: the first access to a line always misses.
- **Capacity** misses: the program's working set is larger than the cache, so lines are evicted before they are reused.
- **Conflict** misses: too many active lines map to the same set, even though other sets have room. More ways reduce these; a direct-mapped cache suffers them most.

A bigger cache cures capacity misses, more associativity cures conflict misses, and only prefetching (fetching before first use) helps compulsory ones.

### Replacement

On a miss in a full set, which way should go?

- **LRU** (least recently used) evicts the way that has gone longest without an access. It tracks recency exactly, which needs $\log_2(W!)$ bits per set: 5 bits for 4 ways, and many more for 16.
- **Pseudo-LRU** approximates it cheaply. Tree-PLRU uses $W - 1$ bits per set (3 for 4 ways) arranged as a binary tree pointing away from recently used halves.
- **FIFO** evicts the oldest-filled line; **random** picks any way. Both are cheap and, for large associativity, often nearly as good as LRU.

GPU workloads often stream through data that will never be reused, which pollutes an LRU cache with dead lines. Some instruction sets therefore let a load carry a hint. NVIDIA's PTX, for example, has a `.cs` ("cache streaming, likely to be accessed once") qualifier, and evict-first and evict-last priority hints, so streaming data does not push out data that will be reused.

### Writes

A store raises two separate questions.

**On a write hit, when does memory see the new value?**

- **Write-through**: the store updates the cache line (if present) *and* is sent to the next level immediately. Simple, and the next level always has the current data, at the cost of more write traffic.
- **Write-back**: the store updates only the cache line and sets its **dirty** bit. The line is written to the next level only when it is evicted. This saves traffic when the same line is written many times, but the cache must track dirty lines and write them back on eviction.

**On a write miss, is the line brought into the cache?**

- **Write-allocate**: fetch the line, then perform the write in the cache. Natural with write-back.
- **No-write-allocate** (write-around): send the write to the next level and leave the cache unchanged. Natural with write-through, and sensible when written data is not read back soon.

CPU caches are usually write-back with write-allocate at every level. GPU L1 caches are usually write-through, often with no-write-allocate; some designs simply invalidate the L1 copy of a line on a store (write-evict). GPU L2 caches are write-back, so DRAM sees only evicted lines. Because many stores cover only part of a line, a write-back GPU L2 can record which bytes of a line were written (a byte mask), so a partial write does not force it to first read the rest of the line from DRAM.

## 12.4 L1 and L2 on GPUs

### The L1: small per thread, built for throughput

A GPU L1 is about the size of a CPU's L1, but it is shared by vastly more threads. On an A100, 192 KB of combined L1 and shared memory serves up to 2,048 resident threads: 96 bytes per thread *before* any of it is given to shared memory. A CPU core with a 48 KB L1 data cache and two hardware threads gives each 24 KB. So a GPU L1 cannot hold each thread's working set the way a CPU cache does. What it does well is:

- **Spatial locality within a warp**: neighbouring lanes usually read neighbouring addresses, so one line serves a whole warp ([Chapter 13](13-load-store-path.md)).
- **Short-term reuse between warps**: neighbouring warps of a workgroup often read overlapping data, such as the halo of a stencil.
- **Register spills** and small read-only tables.

It is built for throughput: one tag lookup typically serves a whole warp's coalesced request, and it keeps working while many misses are outstanding ([Chapter 13](13-load-store-path.md)).

**Sectored lines.** Fetching a full 128-byte line for a warp that needs only 32 bytes of it wastes bandwidth, but making lines smaller multiplies the tags. GPUs compromise with **sectors**: one tag covers a long line, but the line is split into smaller sectors, each with its own valid bit, and a miss fetches only the sectors actually needed. NVIDIA's GPUs, for example, track 128-byte lines as four 32-byte sectors. Scattered accesses then cost 32 bytes of DRAM traffic each instead of 128.

### The L2: sliced by address

![Figure 12.5: Per-unit L1 caches, a crossbar, address-sliced L2 and a sectored line](images/ch12-l2-slices.svg)

*Figure 12.5: Every compute unit has a private L1. The L2 is split into slices, each paired with a memory controller and owning a fixed share of the address space. Lines are divided into sectors with individual valid bits.*

The L2 is one logical cache shared by the whole chip, but physically it is split into **slices** (also called banks or partitions), each attached to a memory controller and its DRAM channels. Each address has exactly one **home slice**, chosen by a function of the address bits. Consequences:

- **No duplication between slices.** Since a line can live only in its home slice, the L2 needs no coherence protocol internally, and it is the single place where every compute unit sees the latest written value. That makes it the chip's **point of coherence**, and the natural place to execute atomic operations ([Chapter 16](16-synchronization-and-consistency.md)).
- **Bandwidth scales with slices.** Each slice serves its own requests, so total L2 bandwidth is roughly slices × bytes per cycle per slice. With 32 slices delivering 64 bytes per cycle each at 1.5 GHz, that is about 3 TB/s (illustrative numbers).
- **Interleaving and hashing.** Consecutive chunks of the address space, often a few hundred bytes to a few kilobytes each, go to different slices, so a streaming access spreads over all of them. If the slice were chosen by a simple bit field, an unlucky stride could send every request to one slice and leave the rest idle; older GPU literature calls this *partition camping*. Designs therefore usually hash several higher address bits together (for example with XOR) when choosing the slice.

The crossbar or network-on-chip that connects every compute unit to every slice is a major piece of the chip ([Chapter 21](21-chip-level-organization.md)). Each L2 slice also sits in front of the DRAM controller's request queue, so the order in which it sends misses to DRAM matters for DRAM efficiency ([Chapter 14](14-off-chip-memory.md)).

## 12.5 Coherence on GPUs, and why it is weak

### The problem

When two caches hold copies of the same line and one of them is written, the other copy becomes **stale**. A system is **coherent** if every read of an address eventually returns the latest write to it, whichever cache the reader uses.

CPUs enforce this in hardware. Protocols such as MESI track the state of every cached line (Modified, Exclusive, Shared, Invalid), and before a core writes a line, every other copy is invalidated, either by broadcasting (snooping) or via a directory that records which caches hold the line.

### Why GPUs do not do the same

A GPU has on the order of a hundred L1 caches and tens of thousands of resident threads. Full hardware coherence would cost:

- **Traffic**: every store to a shared line would trigger invalidation messages across the chip.
- **Storage**: a directory would need to track sharers for every line in every L1.
- **Latency and complexity**: stores would have to wait for invalidations to be acknowledged.

And it would buy little: two compute units rarely write and read the same line within one kernel, and when they do, the programming model already requires explicit synchronization (atomics, fences or a new kernel launch). So GPUs make a different deal: caches are coherent only at defined synchronization points, which software must ask for.

### What GPUs do instead

1. **L1 caches are write-through (or write-evict).** Every store goes straight to the L2. An L1 never holds the only up-to-date copy of a line, so it never needs to be asked for its data and can be discarded at any time.
2. **The L2 is the point of coherence.** With one home slice per address, everything that reaches the L2 is seen consistently by the whole chip.
3. **L1s may hold stale data.** If compute unit 0 writes `x` while compute unit 1 has `x` in its L1, unit 1 can keep reading the old value.
4. **Software triggers invalidation.** L1 caches are invalidated at kernel boundaries, so a kernel always sees the results of earlier kernels. Within a kernel, a load that must see other units' writes either bypasses the L1 or is preceded by an L1 invalidation. Instruction sets expose this as cache-control bits on loads, such as the GLC ("globally coherent") bit in AMD's GCN instructions or the `.cg` ("cache global", L2 only) operator in NVIDIA's PTX, and compilers emit them for atomics, `volatile` accesses and device-scope acquire operations.

```mermaid
sequenceDiagram
    participant W1 as Warp on unit 1
    participant L1b as L1 of unit 1
    participant L2 as L2 (shared)
    participant L1a as L1 of unit 0
    participant W0 as Warp on unit 0
    W1->>L1b: load x (miss)
    L1b->>L2: fetch line
    L2-->>L1b: x = 0, now cached in unit 1
    W0->>L1a: store x = 1
    L1a->>L2: write-through, L2 holds x = 1
    W1->>L1b: load x again
    L1b-->>W1: hit, returns stale x = 0
    Note over L1b: next kernel launch invalidates every L1
    W1->>L1b: load x in the next kernel (miss)
    L1b->>L2: fetch line
    L2-->>W1: x = 1
```

*Figure 12.6: Weak coherence in action. Within one kernel, unit 1 can read a stale copy from its own L1. After the kernel boundary, its L1 has been invalidated and it sees the new value.*

This is why GPU caches are called **weakly coherent** or **software-managed coherent**. Correct programs are unaffected, because they communicate only through the synchronization the memory model defines; [Chapter 16](16-synchronization-and-consistency.md) covers those rules (scopes, acquire and release, fences). Research has explored cheaper forms of hardware coherence for GPUs, for example the timestamp-based "temporal coherence" of Singh and colleagues (2013). Systems where CPU and GPU share memory may also provide hardware coherence for specially marked memory ([Chapter 15](15-virtual-memory.md)).

## 12.6 Design Notes for Ember

**Shared memory.** Each core has 16 KiB in 8 banks of 32-bit words, with `bank = (addr >> 2) & 7`, so each bank holds 512 words and fits one 18 Kb FPGA block RAM. A byte address splits into bits `[1:0]` (always 0; misaligned accesses raise ERROR code 3), `[4:2]` bank and `[13:5]` row. The rules of Section 12.2 apply at a smaller scale: stride 1 takes 1 pass, stride 2 takes 2 and stride 8 takes 8, one extra pass per extra distinct word in the busiest bank. Lanes reading the same word share a broadcast, and padding an 8 × 8 tile to 8 × 9 (Figure 12.3) fixes column accesses.

**L1 data cache.** Each core has a 4 KiB, direct-mapped L1 with 64-byte lines: 64 lines, so 64 sets of one way each. A 32-bit address splits into a 6-bit offset (bits 5 to 0), a 6-bit index (bits 11 to 6) and a 20-bit tag (bits 31 to 12). For `0x80001234`: offset `0b110100` = 52 (word 13 of the line), index `0b001000` = 8, tag `0x80001`.

![Figure 12.7: Ember's L1 data cache lookup for address 0x80001234](images/ch12-ember-l1.svg)

*Figure 12.7: Ember's direct-mapped L1. The index selects line 8, one comparator checks the tag and valid bit, and offset bits [5:2] select word 13.*

Stores are **write-through, no-write-allocate**: every `STW` goes to memory, a hit also updates the line, and a miss leaves the cache alone. The L1 therefore never holds dirty data, and invalidating it at each kernel launch (Ember's coherence rule) just clears 64 valid bits. Within a kernel, other cores' L1s may hold stale copies, so workgroups that communicate must use `ATOMADD`, which bypasses the L1. It is also **blocking**, with one miss outstanding per core ([Chapter 13](13-load-store-path.md)).

Direct mapping keeps the hardware tiny (64 × 21 bits of tag and valid state, one comparator) but invites conflict misses. Buffers whose start addresses differ by a multiple of 4 KiB map element-for-element onto the same lines: in vector add, loading `B[i]` can evict the line holding `A[i]` just before the next warp wants its other half. Staggering buffer start addresses by more than the span the core's warps touch at once avoids this. An associative L1 and a shared L2 are v2 extensions ([Chapter 33](33-toward-silicon.md)).

## Key Takeaways

- Shared memory is a software-managed scratchpad: no tags, no misses, fixed latency, but the program must fill it, synchronize around it and size it.
- Shared memory is split into word-interleaved banks. An access takes as many passes as the most distinct words requested from one bank; lanes reading the same word get a broadcast.
- For a stride of s words over 32 banks the conflict degree is gcd(s, 32); padding rows by one word or swizzling with XOR fixes column accesses.
- A cache splits an address into tag, index and offset; the index picks a set, the tags of its ways are compared in parallel, and a replacement policy picks a victim on a miss.
- GPU L1 caches are small per thread, write-through and built for throughput; GPU L2 caches are write-back, sliced by address, and act as the chip's point of coherence.
- Sectored lines let one tag cover a long line while misses fetch only the 32-byte pieces actually needed.
- GPU coherence is weak: L1s can hold stale data within a kernel, and software relies on kernel boundaries, atomics, fences and cache-bypass bits for visibility.

## Check Your Understanding

1. A warp of 32 lanes reads `a[4*i]` from shared memory with 32 four-byte banks. How many passes does it take, and what fraction of shared-memory bandwidth is used?
   <details><summary>Answer</summary>

   Word $4i$ is in bank $4i \bmod 32$, so only banks 0, 4, 8, ..., 28 are used, each by $32 / 8 = 4$ lanes asking for different words. That is a 4-way conflict ($\gcd(4, 32) = 4$): 4 passes, so a quarter of the peak bandwidth.

   </details>

2. A kernel declares `float tile[32][32]` in shared memory. Thread `tx` of a 32-lane warp reads `tile[k][tx]` in one loop and `tile[tx][k]` in another. Which read conflicts, and how would you fix it?
   <details><summary>Answer</summary>

   `tile[k][tx]` is word $32k + tx$: consecutive lanes read consecutive words, all in different banks, so it is conflict-free. `tile[tx][k]` is word $32 \cdot tx + k$: every lane hits bank $k$, a 32-way conflict. Declaring `float tile[32][33]` makes it word $33 \cdot tx + k$, in bank $(tx + k) \bmod 32$, so all lanes hit different banks.

   </details>

3. A 64 KiB, 8-way set-associative cache has 64-byte lines and 32-bit addresses. How many bits are in the offset, index and tag? Split the address `0x00401F84`.
   <details><summary>Answer</summary>

   Lines: $65{,}536 / 64 = 1{,}024$; sets: $1{,}024 / 8 = 128$. Offset $\log_2 64 = 6$ bits, index $\log_2 128 = 7$ bits, tag $32 - 13 = 19$ bits. For `0x00401F84`: offset = `0x84 & 0x3F` = 4; index = `(0x00401F84 >> 6) & 0x7F` = 126; tag = `0x00401F84 >> 13` = `0x200`.

   </details>

4. Why does making the L1 write-through allow a GPU to keep L1s consistent across kernels simply by invalidating them at each launch?
   <details><summary>Answer</summary>

   With write-through, every store has already been sent to the L2 by the time the kernel ends, so no L1 holds data that the L2 lacks. Invalidating an L1 therefore never loses a write; it only discards copies that might be stale. A write-back L1 would first have to write back all dirty lines, and other units would still need those writes to arrive before they read.

   </details>

5. On Ember, buffer `A` starts at `0x00100000` and buffer `B` at `0x00101000`. Which L1 line slot do `A[0]` and `B[0]` use, and why can that hurt vector add? Suggest a fix.
   <details><summary>Answer</summary>

   The addresses differ by `0x1000` = 4 KiB, exactly the cache size, so they have the same index bits [11:6] (both 0) and different tags (`0x00100` vs `0x00101`). Both use line slot 0, so loading `B[0..7]` evicts the line holding `A[0..15]`, and the next warp's load of `A[8..15]` misses again. Offset `B` by more than the span the core's warps touch at once. A 64-thread workgroup reads 256 bytes of `A`, four line slots; starting `B` at `0x00101400` (1 KiB further) puts its lines in slots 16 onwards, so `A[i]` and `B[i]` never collide. `C` needs no offset: it is only written, and no-write-allocate keeps its lines out of the L1.

   </details>

6. A graph algorithm reads neighbour lists at unpredictable addresses. Would you stage that data in shared memory or rely on the L1? Why?
   <details><summary>Answer</summary>

   Rely on the L1 (and L2). Shared memory pays off when the program knows in advance what will be reused and can copy it in once. With unpredictable addresses, copying into shared memory costs the same global loads, adds barriers and wastes space, with no guaranteed reuse. A cache captures whatever reuse happens to exist without any code.

   </details>

## Further Reading

- Tor M. Aamodt, Wilson Wai Lun Fung and Timothy G. Rogers, *General-Purpose Graphics Processor Architectures*, Synthesis Lectures on Computer Architecture, Morgan & Claypool, 2018. Chapter 4 covers the GPU memory system.
- Daniel J. Sorin, Mark D. Hill and David A. Wood, *A Primer on Memory Consistency and Cache Coherence*, Morgan & Claypool, 2011 (second edition with Vijay Nagarajan, 2020).
- Inderpreet Singh, Arrvindh Shriraman, Wilson W. L. Fung, Mike O'Connor and Tor M. Aamodt, "Cache Coherence for GPU Architectures", IEEE International Symposium on High Performance Computer Architecture (HPCA), 2013.
- John L. Hennessy and David A. Patterson, *Computer Architecture: A Quantitative Approach*, 6th edition, Morgan Kaufmann, 2017. Appendix B reviews cache basics.

---

[← Previous: Memory Hierarchy Overview](11-memory-hierarchy-overview.md) · [Index](README.md) · [Next: The Load/Store Path and Access Patterns →](13-load-store-path.md)
