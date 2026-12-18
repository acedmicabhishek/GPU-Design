# Chapter 13: The Load/Store Path and Access Patterns

> **Part IV: The Memory System** · [← Previous: Shared Memory and Caches](12-shared-memory-and-caches.md) · [Index](README.md) · [Next: Off-Chip Memory →](14-off-chip-memory.md)

On a GPU with 32-lane warps, a single load instruction is really 32 loads, one per lane, issued together. Whether those 32 addresses turn into one memory transaction or thirty-two decides whether a kernel runs at full bandwidth or at a few percent of it. This chapter follows a load from the moment it is issued to the moment its data lands in the register file: how addresses are generated, how the coalescer merges lanes into as few transactions as possible, how caches keep working while misses are outstanding, and how the result finds its way back to the right warp. Along the way it shows which access patterns are cheap, which are expensive, and how to change a data layout to turn the second kind into the first. The same path, in miniature, is Ember's load/store unit in [Chapter 28](28-compute-core-rtl.md).

**What you'll learn**
- The stages a load passes through, from issue to register writeback, and what each costs
- How per-lane addresses are generated and checked
- How coalescing works, and how many transactions unit-stride, strided, misaligned, random and broadcast accesses need
- Why struct-of-arrays layouts usually beat array-of-structs on a GPU
- How non-blocking caches track many misses with MSHRs, and how many they need
- How Ember's coalescer and blocking L1 work

---

## 13.1 The journey of a load

Figure 13.1 shows the whole path. Before looking at each stage, here is the story in order.

![Figure 13.1: The path of a load from issue to writeback](images/ch13-load-path.svg)

*Figure 13.1: A load flows left to right through the compute unit. Shared-memory loads branch off after address generation. Global loads that miss in L1 go through the MSHRs, the interconnect, the L2 and possibly DRAM, then come back as a fill. Latencies are illustrative.*

1. **Issue.** The warp scheduler picks a warp whose next instruction is a load and whose operands are ready ([Chapter 6](06-latency-hiding-and-scheduling.md)). It marks the destination register as pending in the scoreboard, so later instructions that read it will wait.
2. **Register read.** The base address register (and, for a store, the data register) is read for every active lane.
3. **Address generation.** Each lane adds its base and the instruction's offset to form an address, and the unit checks alignment and which address space the address belongs to.
4. **Shared or global?** A shared-memory access goes to the banked SRAM of [Chapter 12](12-shared-memory-and-caches.md), takes one or more passes depending on bank conflicts, and returns data in a fixed number of cycles per pass.
5. **Coalescing.** A global access goes to the coalescer, which groups the lanes by cache line (or sector) and produces one request per distinct line.
6. **L1 lookup.** Each request checks the L1 tags. On a hit, the data is read and sent to writeback.
7. **Miss handling.** On a miss, the request is recorded in a miss status holding register (MSHR) and sent across the interconnect to the L2 slice that owns the address. If the L2 also misses, the request goes on to the memory controller and DRAM.
8. **Fill.** The line comes back, is written into the L1, and its words are delivered to every lane that was waiting for them.
9. **Writeback.** Once every active lane has its value, the destination register is written and its scoreboard bit is cleared. Instructions that depend on it may now issue.

A shared-memory access completes in roughly 20 to 30 cycles, an L1 hit in 30 to 40, an L2 hit in a few hundred, and a DRAM access in many hundreds (illustrative values for a large GPU around 1.5 GHz). Throughout all of this, the scheduler keeps issuing instructions from *other* warps; only instructions that need the pending register wait.

## 13.2 Address generation

Most GPU loads use a simple addressing mode: a register plus a constant. For lane $i$:

$$\text{address}_i = \text{base}_i + \text{offset}.$$

The base is usually different in every lane (it was computed from the thread index), and the offset is the same for all of them. Address generation therefore needs one adder per lane: 32 adders for a 32-lane warp, 64 bits wide on GPUs with 64-bit addresses. Only active lanes, those whose bit is set in the execution mask ([Chapter 5](05-simt-execution.md)), generate requests; inactive lanes are simply left out.

Several checks happen at this stage:

- **Alignment.** GPUs generally require natural alignment: a 4-byte load from an address that is a multiple of 4, an 8-byte load from a multiple of 8, and so on. A misaligned access either faults or, on some designs, is split into pieces. Natural alignment guarantees that one lane's value never straddles two cache lines.
- **Address space.** Some instruction sets have separate opcodes for shared and global memory (Ember's `LDS` and `LDW`). Others use **generic addressing**, as in CUDA's generic pointers or OpenCL 2.0's generic address space: a window of the address space is mapped onto shared memory, and the hardware compares each address against the window's bounds to decide where the access goes.
- **Width.** A lane may load 1, 2, 4, 8 or 16 bytes. Wide loads (a `float4` per lane, for example) move more data per instruction, which saves issue slots and lets the coalescer see a larger contiguous request.

Some GPUs also recognise **uniform** addresses, where every lane uses the same address, such as a kernel argument or a loop bound. AMD's GCN and later architectures, for example, have scalar load instructions that fetch such values once for the whole warp through a scalar data cache into scalar registers. A constant cache with a broadcast path does the same job on other designs.

## 13.3 Coalescing

### The idea

Memory systems do not move single words. Caches move lines or sectors; DRAM moves bursts of 32 or 64 bytes ([Chapter 14](14-off-chip-memory.md)); every request on the interconnect carries a header and occupies a tag lookup. Thirty-two separate 4-byte requests would pay all of those costs thirty-two times. **Coalescing** merges the lanes of one warp instruction into as few memory transactions as possible: one per distinct line (or sector) touched.

When the 32 lanes of a warp read 32 consecutive 4-byte words starting at a 128-byte boundary, the coalescer sends one request for one 128-byte line, and every byte fetched is used. That is the ideal case, and it is what the GPU programming advice "make consecutive threads access consecutive addresses" is about.

### How the coalescer works

The hardware is simpler than it sounds. One common structure works in passes:

1. Start with a **pending** mask equal to the active lanes.
2. Pick a **leader**: the lowest-numbered pending lane.
3. Compute the leader's line address (the address with the offset bits cleared) and compare it against every pending lane's line address. The lanes that match form this request.
4. Send one request for that line, carrying which lanes it serves and the offset of each lane's word within the line (and, for a sectored cache, which sectors are needed).
5. Remove the matched lanes from the pending mask and repeat until it is empty.

Each pass costs a cycle or so, plus one comparator per lane. More aggressive designs compare all lanes against each other in parallel, or sort the addresses first, to produce several requests per cycle. Early GPUs had strict rules: lanes had to access words in sequence and in an aligned segment, or every lane got its own transaction. Modern coalescers merge any pattern into the minimum set of lines or sectors.

### Worked examples

Take a 32-lane warp loading 4-byte values, with 128-byte cache lines made of four 32-byte sectors, as in Chapter 12. Figure 13.2 shows what each pattern fetches.

![Figure 13.2: Lines and sectors touched by six access patterns](images/ch13-coalescing.svg)

*Figure 13.2: What one 32-lane load of 4-byte words actually moves. Green bytes were requested, white bytes were fetched but not used, gray sectors were not fetched.*

- **Unit stride, aligned** (`a[i]`, `a` 128-byte aligned): addresses 0 to 127 fall in one line. **1 transaction**, 4 sectors, 128 bytes moved, all of it useful.
- **Unit stride, misaligned** (`a[i + 1]`): addresses 4 to 131 cross a line boundary. Lanes 0 to 30 fall in line 0 and lane 31 in line 1. **2 transactions**, 5 sectors (4 in line 0, 1 in line 1), 160 bytes moved for 128 used: 80% efficient. A cache without sectors would move two full lines, 256 bytes, for 50%.
- **Stride 2** (`a[2*i]`): addresses 0, 8, ..., 248 span two lines and use every other word. **2 transactions**, 8 sectors, 256 bytes moved: 50%.
- **Stride 32** (`a[32*i]`, for example reading a column of a row-major matrix with 32 floats per row): every lane is in a different line. **32 transactions**, 32 sectors, 1,024 bytes moved for 128 used: 12.5%. Without sectors it would be 4,096 bytes, 3%.
- **Random** (`a[idx[i]]` with indices spread over a large array): almost certainly 32 different lines, so about **32 transactions** and 12.5% efficiency. If the indices fall in a small table that fits in a few lines, the count drops accordingly, and the L1 will likely hold the table.
- **Broadcast** (every lane reads `a[0]`): **1 transaction**, 1 sector. Only 4 of the 32 bytes moved are used, but those 4 bytes are delivered to all 32 lanes.

| Pattern | Lines (128 B) | Sectors (32 B) | Bytes moved | Bytes requested | Efficiency |
|---|---|---|---|---|---|
| Unit stride, aligned | 1 | 4 | 128 | 128 | 100% |
| Unit stride, off by 4 B | 2 | 5 | 160 | 128 | 80% |
| Stride 2 words | 2 | 8 | 256 | 128 | 50% |
| Stride 4 words (one field of a 16 B struct) | 4 | 16 | 512 | 128 | 25% |
| Stride 32 words | 32 | 32 | 1,024 | 128 | 12.5% |
| Random over a large array | ~32 | ~32 | ~1,024 | 128 | ~12.5% |
| Broadcast | 1 | 1 | 32 | 4 (to all 32 lanes) | n/a |

*Table 13.1: Transactions and efficiency for one 32-lane load of 4-byte values with 128-byte lines and 32-byte sectors.*

A few lines of Python reproduce the table and let you test any pattern:

```python
def coalesce(byte_addrs, line=128, sector=32, word=4):
    """Lines, sectors, bytes moved and efficiency for one warp-wide load."""
    lines = {a // line for a in byte_addrs}
    sectors = {a // sector for a in byte_addrs}
    moved = len(sectors) * sector
    useful = len(set(byte_addrs)) * word
    return len(lines), len(sectors), moved, round(useful / moved, 3)

lanes = range(32)
print(coalesce([4 * i for i in lanes]))          # unit stride, aligned  -> (1, 4, 128, 1.0)
print(coalesce([4 + 4 * i for i in lanes]))      # off by 4 bytes        -> (2, 5, 160, 0.8)
print(coalesce([8 * i for i in lanes]))          # stride 2 words        -> (2, 8, 256, 0.5)
print(coalesce([16 * i for i in lanes]))         # stride 4 words (AoS)  -> (4, 16, 512, 0.25)
print(coalesce([128 * i for i in lanes]))        # stride 32 words       -> (32, 32, 1024, 0.125)
print(coalesce([0 for i in lanes]))              # broadcast             -> (1, 1, 32, 0.125)
```

### What poor coalescing really costs

Efficiency multiplies straight into bandwidth. On a GPU with 1.5 TB/s of DRAM bandwidth, a kernel whose loads are 12.5% efficient gets at most about 190 GB/s of *useful* data. If it was memory-bound to begin with (most kernels are, per [Chapter 11](11-memory-hierarchy-overview.md)), it runs eight times slower.

Hitting in the L1 does not rescue a badly coalesced access either. The L1 typically performs one tag lookup per line per cycle, so a stride-32 load occupies it for 32 cycles even if every line is present, during which other warps' loads wait. Poor coalescing wastes cache bandwidth, interconnect bandwidth, MSHRs and DRAM bandwidth all at once.

## 13.4 Data layout: array of structs vs. struct of arrays

Coalescing depends on which thread reads which address, and that depends on how data is laid out. The most common example is a collection of records.

**Array of structs (AoS)** stores each record's fields together:

```c
struct Particle { float x, y, z, m; };   // 16 bytes
struct Particle p[N];                    // x0 y0 z0 m0 x1 y1 z1 m1 ...
```

**Struct of arrays (SoA)** stores each field in its own array:

```c
float x[N], y[N], z[N], m[N];            // x0 x1 x2 ... then y0 y1 y2 ...
```

On a CPU, AoS is natural: one core processes one particle and its fields share a cache line. On a GPU, consecutive *threads* process consecutive particles, so the question is what a warp touches when every lane reads the same field.

![Figure 13.3: Array of structs versus struct of arrays](images/ch13-aos-vs-soa.svg)

*Figure 13.3: With AoS, eight lanes reading `x` land 16 bytes apart and fetch four sectors for one sector's worth of data. With SoA, the same eight values are contiguous and fit in one sector.*

With AoS, lane $i$ reads `p[i].x` at byte $16i$: a stride of 4 words. For a 32-lane warp that is 4 lines and 16 sectors, 512 bytes moved for 128 used, 25% efficiency (Table 13.1). With SoA, lane $i$ reads `x[i]` at byte $4i$: one line, fully used.

The kernels are the same in any API. Here is the AoS version in CUDA and the SoA version in OpenCL C:

```cuda
// CUDA (HIP is the same): array of structs
struct Particle { float x, y, z, m; };

__global__ void scale_x_aos(Particle *p, float s, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i].x *= s;          // lanes 16 B apart: 25% of each fetched sector is used
}
```

```c
// OpenCL C: struct of arrays
__kernel void scale_x_soa(__global float *x, float s, int n) {
    int i = get_global_id(0);
    if (i < n) x[i] *= s;            // lanes 4 B apart: fully coalesced
}
```

Two refinements are worth knowing:

- If every thread uses *all* the fields of its record, AoS can be fine: loading the whole 16-byte struct with one vector load per lane makes the warp read 512 contiguous bytes, which is perfectly coalesced.
- **Array of structs of arrays (AoSoA)** groups records into blocks of, say, 32, and stores each block as SoA: `x[0..31], y[0..31], ...`, then the next block. Each warp's field access is contiguous, while all fields of a block stay close together in memory.

### Using shared memory to fix an unavoidable pattern

Sometimes the algorithm itself reads along one dimension and writes along the other. Transposing a matrix is the textbook case: if consecutive threads read consecutive elements of a row (coalesced), they write consecutive elements of a column (stride $N$, uncoalesced), and vice versa. The fix is to let shared memory absorb the strided half, because shared memory pays only for bank conflicts, not for lines:

```text
kernel transpose_tiled(in, out, N):              // 32 x 32 threads per workgroup; N divisible by 32
    shared tile[32][33]                          // one padding column: conflict-free columns (Chapter 12)
    tx, ty = thread index in the workgroup
    bx, by = workgroup index
    tile[ty][tx] = in[by*32 + ty][bx*32 + tx]    // coalesced read: consecutive tx, consecutive addresses
    barrier()
    out[bx*32 + ty][by*32 + tx] = tile[tx][ty]   // coalesced write; the column read hits 32 different banks
```

Both global accesses are now unit-stride. The strided access moved into shared memory, where the padding from [Chapter 12](12-shared-memory-and-caches.md) makes it conflict-free.

## 13.5 Stores and atomics

Stores travel the same path as loads, with three differences.

1. **No data comes back.** A store needs no register writeback, so the warp does not wait for it (aside from ordering rules, [Chapter 16](16-synchronization-and-consistency.md)). Stores are "fire and forget" from the warp's point of view, which makes them cheap in latency but not in bandwidth.
2. **Stores carry byte masks.** A coalesced store request names the line, the data, and which bytes of the line it writes. Lanes that are inactive, or that write only part of a line, leave the other bytes alone. With a write-through L1 the request continues to the L2, which merges it into its copy of the line.
3. **Write coalescing matters just as much.** A store pattern with stride 32 sends 32 partial-line writes, each costing a request on the interconnect and a partial-line update in the L2, and eventually a partial write to DRAM.

**Atomic operations** (atomic add, compare-and-swap, and so on) read, modify and write a location as one indivisible step. Because L1s are not coherent ([Chapter 12](12-shared-memory-and-caches.md)), global atomics are usually executed at the L2 slice that owns the address, by small ALUs next to the cache, so that all compute units agree on the result. A warp-wide atomic whose lanes hit the same address must be serialized there, one lane at a time (or combined in hardware where the operation allows). [Chapter 16](16-synchronization-and-consistency.md) covers atomics in detail.

## 13.6 Miss handling: MSHRs and non-blocking caches

### Blocking vs. non-blocking

The simplest cache handles one miss at a time. While it waits for the line, it accepts no other requests: it is **blocking**. On a CPU that might be tolerable for a while; on a GPU it is fatal at scale. Section 11.3 worked out that to keep DRAM busy, a large GPU needs hundreds of kilobytes of requests in flight, several kilobytes per compute unit. A blocking L1 allows one line, 128 bytes, per unit.

A **non-blocking** (or lockup-free) cache keeps serving hits, and accepting new misses, while earlier misses are outstanding. The idea goes back to David Kroft's 1981 design, which introduced the structure that makes it work: the **miss status holding register (MSHR)**.

### What an MSHR holds

Each MSHR entry tracks one line that has been requested from the next level but has not yet returned:

- a valid bit and the **line address**;
- for a sectored cache, which **sectors** were requested;
- a list of **targets**: every request waiting for this line, each recording the warp, the destination register, the lanes involved, and each lane's offset in the line.

When a miss arrives, the cache searches the MSHRs for its line address:

1. **Primary miss**: no entry matches. Allocate a free entry, record the target, and send a request to the next level.
2. **Secondary miss**: an entry for this line already exists, because another warp (or another pass of the same instruction) missed on it moments ago. Add a target to the existing entry and send **nothing** to the next level. This **merging** is common on GPUs, because neighbouring warps often read neighbouring data at nearly the same time.
3. **Structural stall**: no free entry exists, or the matching entry has no room for another target. The request cannot be accepted. The load/store unit stalls (or puts the instruction aside to replay later), and every warp that wants to use it waits.

When the line returns, the cache writes it into the L1 (if it allocates on misses), then walks the entry's target list, delivering each waiting lane's word to its warp's register. Then it frees the entry.

![Figure 13.4: MSHRs merging two misses to the same line](images/ch13-mshr.svg)

*Figure 13.4: Three misses arrive; two are for the same line and merge into one MSHR entry, so only two requests go to the L2. When line 0x1A80 returns, both waiting warps receive their data.*

### How many MSHRs?

Little's law gives the answer. Using the illustrative GPU from [Chapter 11](11-memory-hierarchy-overview.md), each compute unit's share of DRAM bandwidth is about 10 bytes per cycle, and a DRAM access takes about 600 cycles. To sustain that share, each unit needs

$$10 \text{ B/cycle} \times 600 \text{ cycles} = 6{,}000 \text{ bytes}$$

in flight: about 47 outstanding 128-byte lines, or nearly 190 outstanding 32-byte sectors. So a GPU L1 needs tens of MSHR entries, each able to hold several targets, plus enough resident warps to generate that many independent misses. Fewer, and the chip cannot reach its own memory bandwidth. Many more, and the MSHR search (a comparison against every entry on every miss) becomes slow and power-hungry. The L2 needs its own, larger set of MSHRs for its misses to DRAM.

### Returning data out of order

A warp instruction that touches several lines finishes only when *all* of them have arrived, and they can arrive in any order: one may hit in L2 while another goes to DRAM. The load/store unit therefore tracks, per outstanding instruction, how many line requests remain, and clears the destination register's scoreboard bit only when that count reaches zero. Writing the arriving words into the register file also needs a write port, which the load/store unit must share with the arithmetic units; designs either reserve register-file write slots for returning loads or buffer the data until a slot is free ([Chapter 10](10-register-file-design.md)).

## 13.7 A load from issue to writeback

Putting the pieces together, here is one warp's load that misses in both L1 and L2.

```mermaid
sequenceDiagram
    participant S as Warp scheduler
    participant LSU as Load/store unit
    participant L1 as L1 and MSHRs
    participant L2 as L2 slice
    participant D as DRAM
    S->>LSU: issue load into r8 for warp 3, mark r8 pending
    LSU->>LSU: generate 32 addresses, coalesce into 1 line
    LSU->>L1: request line 0x1A80
    L1->>L1: tag miss, allocate MSHR entry
    L1->>L2: read line 0x1A80
    L2->>D: L2 miss, read from DRAM
    Note over S: other warps keep issuing for hundreds of cycles
    D-->>L2: line data
    L2-->>L1: line 0x1A80
    L1-->>LSU: fill the L1 line, deliver 32 words
    LSU-->>S: write r8 for warp 3, clear its scoreboard bit
```

*Figure 13.5: A load that misses in L1 and L2. Only warp 3's instructions that read r8 wait; everything else on the compute unit continues.*

The structure is the same for every outcome. An L1 hit returns data straight from the L1 after the tag check. An L2 hit skips DRAM. A secondary miss joins an existing MSHR entry and sends nothing. A shared-memory load leaves the path right after address generation.

## 13.8 Design Notes for Ember

**Ember's coalescer.** It receives the 8 lane addresses of an `LDW` or `STW`, groups them by 64-byte line and sends one request per distinct line, one after another. It uses the leader-based loop of Section 13.3: compare bits [31:6] of every pending lane's address with those of the lowest pending lane, send one request for the matching lanes, clear them, repeat.

![Figure 13.6: Ember's coalescer splitting eight lane addresses into two line requests](images/ch13-ember-coalescer.svg)

*Figure 13.6: Eight lanes reading from 0x1030 upward straddle the line boundary at 0x1040, so the coalescer makes two passes and sends two requests.*

```mermaid
flowchart TD
    A["pending = active mask"] --> B{"pending empty?"}
    B -- yes --> Z["Instruction complete:<br/>for a load, write rd and clear its scoreboard bit"]
    B -- no --> C["leader = lowest pending lane"]
    C --> D["match = pending lanes with<br/>addr[31:6] equal to the leader's"]
    D --> E["One request for that line<br/>(a load that misses waits for DRAM)"]
    E --> F["Matched lanes are served<br/>pending = pending AND NOT match"]
    F --> B
```

*Figure 13.7: The coalescer loop as Ember implements it. A warp access costs one pass per distinct 64-byte line.*

A warp's unit-stride access covers 32 bytes, so if it starts on a 32-byte boundary it always fits in one line. In vector add with 64-byte-aligned arrays, consecutive warps read the two halves of one line of `A` (and of `B`), so the second warp's load can hit. Strided access is another matter:

```asm
; r4 = i (global thread index), r8 = base address of an array of 32-bit words
        SHLI  r11, r4, 2            ; byte offset = i * 4     (unit stride)
        ADD   r12, r8, r11
        LDW   r13, 0(r12)           ; 32 contiguous bytes: 1 line, 1 request
        SHLI  r11, r4, 6            ; byte offset = i * 64    (stride of 16 words)
        ADD   r12, r8, r11
        LDW   r14, 0(r12)           ; 8 different lines: 8 requests, one after another
```

A broadcast is one request; a misaligned word raises ERROR code 3 instead of being split. Stores are grouped the same way and sent on to memory, since the L1 is write-through. `ATOMADD` bypasses the L1, invalidating any cached copy, and runs in the atomic unit next to the memory controller one lane at a time.

**Ember's blocking L1.** Ember has no MSHRs: its L1 handles one miss at a time, and while it waits, the load/store unit is busy. The core keeps working, because issue only requires clear scoreboard bits and a free unit: other warps still issue ALU, FPU and branch instructions. Only their memory instructions, global or shared, wait.

The cost is bandwidth. With one 64-byte line in flight per core, Little's law caps each core at 64 bytes per miss latency. If a miss takes 40 cycles (400 ns at 100 MHz; [Chapter 32](32-verification-and-fpga.md) measures the real figure), a core can pull at most $64 / 40 = 1.6$ bytes per cycle, 160 MB/s, and four cores 640 MB/s: about half the board's 1.3 GB/s peak. A non-blocking L1 with a few MSHRs is one of the first upgrades discussed in [Chapter 33](33-toward-silicon.md).

## Key Takeaways

- A warp load passes through issue, register read, per-lane address generation, coalescing, L1 lookup, miss handling and register writeback; only the warp that needs the result waits.
- Address generation needs one adder per lane and checks alignment and address space; uniform addresses can use a scalar or constant path.
- The coalescer turns a warp's addresses into one request per distinct line or sector. Unit stride costs one 128-byte line per 32 lanes; stride 32 costs 32 transactions and wastes 87.5% of the bytes moved.
- Struct-of-arrays layouts make "every lane reads the same field" contiguous; array-of-structs layouts make it strided. Shared memory can absorb a strided access that the algorithm cannot avoid.
- Non-blocking caches track outstanding misses in MSHRs, merge misses to the same line, and stall only when MSHRs run out. Little's law sizes them: tens of entries per compute unit on a large GPU.
- Ember's coalescer sends one request per distinct 64-byte line, in sequence; its blocking L1 lets other warps compute during a miss but limits each core to one outstanding line.

## Check Your Understanding

1. A 32-lane warp loads 8-byte doubles `a[i]` from a 128-byte-aligned array. How many 128-byte lines and 32-byte sectors does it touch, and what is the efficiency?
   <details><summary>Answer</summary>

   The warp reads $32 \times 8 = 256$ contiguous bytes: 2 lines and 8 sectors, all bytes used, so 100% efficiency. Two transactions are the minimum for 256 bytes.

   </details>

2. A warp of 32 lanes reads 4-byte floats `a[3*i]` from a 128-byte-aligned array. How many lines and sectors are touched, and what is the efficiency?
   <details><summary>Answer</summary>

   Byte addresses are $12i$ for $i = 0$ to 31, from 0 to 372. They fall in lines 0, 1 and 2 (3 lines) and in sectors 0 to 11 (12 sectors, every sector in that range is hit). Bytes moved: $12 \times 32 = 384$; bytes used: 128; efficiency about 33%.

   </details>

3. What is the difference between a primary and a secondary miss, and why are secondary misses common on GPUs?
   <details><summary>Answer</summary>

   A primary miss is the first miss to a line: it allocates an MSHR entry and sends a request to the next level. A secondary miss is to a line that already has an outstanding request: it is added as a target to the existing entry and sends nothing new. On a GPU, neighbouring warps of a workgroup often access neighbouring or identical data within a few cycles of each other, so many misses find the line already on its way.

   </details>

4. A compute unit should sustain 20 bytes per cycle from DRAM with an average latency of 500 cycles. How many bytes must be in flight, and how many MSHR entries are needed if each tracks one 32-byte sector and no misses merge?
   <details><summary>Answer</summary>

   Little's law: $20 \times 500 = 10{,}000$ bytes in flight. At 32 bytes per entry that is $10{,}000 / 32 \approx 313$ entries. That is far too many to search on every miss, which is why real designs track 128-byte lines with sector masks (about 80 line entries here) and rely on merging and on L2 hits to shorten the average latency.

   </details>

5. On Ember, a warp's 8 lanes load words with a stride of 2 words. How many requests does the coalescer send if the base address is 0x1000? If it is 0x1020?
   <details><summary>Answer</summary>

   Lanes read base + 8i, a 64-byte span. From 0x1000 the addresses run 0x1000 to 0x1038, all within line 0x1000: 1 request. From 0x1020 they run 0x1020 to 0x1058: lanes 0 to 3 in line 0x1000 and lanes 4 to 7 in line 0x1040, so 2 requests.

   </details>

6. On Ember, warp 2 is waiting for an L1 miss. Warp 5's next instruction is `FFMA`, warp 6's is `LDS`, and warp 7's is `ADD` reading a register that warp 7 itself is still loading. Which of them can issue?
   <details><summary>Answer</summary>

   Warp 5 can issue: its `FFMA` needs the FPU, which is free, and its registers are ready. Warp 6 cannot: `LDS` needs the load/store unit, which is busy with warp 2's miss. Warp 7 cannot: its scoreboard shows a pending write to a source register. Only memory instructions and true dependencies wait; arithmetic from other warps keeps the core busy.

   </details>

## Further Reading

- David Kroft, "Lockup-Free Instruction Fetch/Prefetch Cache Organization", International Symposium on Computer Architecture (ISCA), 1981. The paper that introduced MSHRs.
- Tor M. Aamodt, Wilson Wai Lun Fung and Timothy G. Rogers, *General-Purpose Graphics Processor Architectures*, Morgan & Claypool, 2018. Chapter 4 covers the load/store unit, coalescing and the GPU memory system.
- Ali Bakhoda, George L. Yuan, Wilson W. L. Fung, Henry Wong and Tor M. Aamodt, "Analyzing CUDA Workloads Using a Detailed GPU Simulator", IEEE International Symposium on Performance Analysis of Systems and Software (ISPASS), 2009. Introduces GPGPU-Sim, whose memory model includes coalescing and MSHRs.
- NVIDIA, *CUDA C++ Best Practices Guide*, section on coalesced access to global memory. A vendor's practical rules for the patterns in Section 13.3.

---

[← Previous: Shared Memory and Caches](12-shared-memory-and-caches.md) · [Index](README.md) · [Next: Off-Chip Memory →](14-off-chip-memory.md)
