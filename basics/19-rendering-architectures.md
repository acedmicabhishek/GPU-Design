# Chapter 19: Rendering Architectures

> **Part V: The Graphics Pipeline** · [← Previous: Fixed-Function Graphics Hardware](18-fixed-function-graphics-hardware.md) · [Index](README.md) · [Next: Modern Graphics Features →](20-modern-graphics-features.md)

The logical pipeline of [Chapter 17](17-graphics-pipeline.md) says *what* must be computed, not in what order. Two very different hardware organizations implement it. An *immediate-mode renderer* pushes each triangle all the way through to the framebuffer in memory before (or while) the next one arrives. A *tile-based renderer* first sorts all of a frame's triangles by screen region, then renders each small region completely in on-chip memory and writes it out once. The choice decides how much DRAM bandwidth a frame costs, which in turn decides power, and it is the main reason phone GPUs and desktop GPUs look different inside. It also leaks into the APIs, so programmers who ignore it can lose much of a mobile GPU's performance.

**What you'll learn**
- How immediate-mode rendering spends memory bandwidth, and how tile-based rendering avoids most of it with a binning pass and on-chip tile memory
- The bandwidth difference worked out with numbers, including MSAA and deferred shading
- How tile-based deferred rendering removes hidden surfaces before shading
- Why mobile GPUs tile, and what desktop GPUs borrow from tiling
- What this means for programmers: render passes, load and store actions, transient attachments and subpasses

---

## 19.1 Immediate-mode rendering

In an *immediate-mode renderer* (IMR), triangles flow through the pipeline in submission order, and each fragment's depth test and color write go to render targets that live in DRAM. The top half of Figure 19.1 shows the flow. Many triangles are in flight at once, but there is no step that looks at the whole frame's geometry before shading starts. Desktop and console GPUs are built this way, at least logically.

The cost is memory traffic per fragment. For every fragment the ROP must:

- read the stored depth (and stencil) to test it;
- write the new depth if the test passes and depth writes are on;
- write the color if the test passes;
- read the old color first if blending is on.

With MSAA these happen per sample. *Overdraw* (several surfaces covering the same pixel) multiplies all of it. Caches in the ROPs and L2, compression and fast clears ([Chapter 18](18-fixed-function-graphics-hardware.md)) remove a large part, but the framebuffer is far bigger than any ROP cache: 1920×1080 with 32-bit color and 32-bit depth is 16.6 MB, and 66 MB with 4× MSAA.

The advantage is simplicity of the frame's data flow. Geometry is processed once, there is no intermediate buffer to manage, and very large numbers of triangles cost no more than their own processing. When memory bandwidth is plentiful, as on a desktop board with a wide GDDR or HBM interface ([Chapter 14](14-off-chip-memory.md)), that is a reasonable trade.

![Figure 19.1: Immediate-mode versus tile-based rendering](images/ch19-imr-vs-tbr.svg)

*Figure 19.1: Top, an immediate-mode renderer: each fragment's depth and color traffic goes to the framebuffer in DRAM. Bottom, a tile-based renderer: a binning pass sorts triangles into per-tile lists in DRAM, then each tile is rendered in on-chip tile memory and written out once.*

## 19.2 Tile-based rendering

A *tile-based renderer* (TBR) splits the screen into small rectangles called *tiles* (16×16 and 32×32 pixels are common sizes) and renders the frame in two passes.

### 19.2.1 Pass 1: binning

The GPU runs the geometry stages for every draw in the *render pass*: the sequence of draws that target the same set of render targets. It needs only positions at this point, so some designs run a position-only version of the vertex shader here and compute the other outputs later. After clipping and culling, a fixed-function *binning* unit (also called the tiler) finds which tiles each triangle touches and appends a reference to the triangle to each of those tiles' lists. The lists and the transformed vertex data are written to a DRAM region usually called the *parameter buffer* (or polygon list). Figure 19.2 shows the result for three triangles.

![Figure 19.2: Binning triangles into per-tile lists](images/ch19-binning.svg)

*Figure 19.2: Binning on a 6×4 grid of tiles. Each tile's list holds the triangles that overlap it, in submission order. A large triangle appears in many lists; tiles with empty lists cost almost nothing in pass 2.*

Two details matter. The lists keep submission order, so pass 2 can honor the API's ordering rules ([Chapter 17](17-graphics-pipeline.md)). And the binning test can be cheap and conservative (bounding box against tile) or exact (edge functions against the tile, as in hierarchical rasterization): a conservative test only adds a few useless list entries.

### 19.2.2 Pass 2: rendering each tile

The GPU then takes tiles one at a time (in fact many at once, one per group of compute units) and, for each:

1. **Loads** the tile's initial contents into *tile memory*, a small on-chip SRAM holding the tile's color, depth and stencil values; or, more often, fills it with a clear value without reading anything.
2. **Reads the tile's list** and rasterizes, shades, depth-tests and blends every triangle in it. All depth and color reads and writes go to tile memory, at on-chip speed and energy.
3. **Stores** the finished tile to the framebuffer in DRAM, once. For MSAA it first *resolves* the samples to one color per pixel, so the samples never reach DRAM.

How big is tile memory? A 32×32 tile with 4-byte color and 4-byte depth/stencil needs 8 KiB. With 4× MSAA it needs 32 KiB; with a 16-byte G-buffer (see 19.3) plus depth, 20 KiB, or 80 KiB with 4× MSAA. GPUs with a fixed tile memory size often shrink the tile when the per-pixel data grows, which adds tiles but keeps everything on chip.

### 19.2.3 What it costs

Tiling is not free:

- **The parameter buffer.** Binning writes transformed vertices and list entries to DRAM and pass 2 reads them back, so a TBR pays memory traffic per triangle that an IMR does not. A large triangle is listed in many tiles, and its vertices may be read once per tile.
- **Latency.** No pixel of a render pass can be finished until all its geometry has been binned. The binning of one frame overlaps the rendering of the previous one, which adds a frame of pipeline depth.
- **Overflow.** If a render pass has more geometry than the parameter buffer can hold, the GPU must render all tiles with what it has, store their color and depth to DRAM, and reload them later (a *partial render* or mid-pass flush). That puts back the traffic tiling was meant to save.
- **Breaking the pass.** Anything that needs the finished image in the middle of a render pass (reading it as a texture, copying it, reading pixels back to the CPU) forces the same kind of flush.

## 19.3 The bandwidth savings, worked out

Consider one 1920×1080 frame (2,073,600 pixels) at 60 frames per second with 4-byte RGBA8 color and 32-bit depth. Assume an average overdraw of 3, so 6.2 million fragments, and that triangles arrive in random depth order. Then the $k$-th fragment at a pixel passes the depth test only if it is the nearest so far, with probability $1/k$, so of the 3 fragments at a pixel, on average $1 + 1/2 + 1/3 \approx 1.83$ pass.

**Immediate mode, no MSAA**, counting framebuffer traffic only and assuming no cache hits or compression (the worst case):

| Traffic | Calculation | MB per frame |
|---|---|---|
| Depth reads | 2.07 M pixels × 3 fragments × 4 B | 24.9 |
| Depth writes | 2.07 M × 1.83 × 4 B | 15.2 |
| Color writes | 2.07 M × 1.83 × 4 B | 15.2 |
| **Total** | | **55.3** (3.3 GB/s at 60 fps) |

**Tile-based, no MSAA.** Depth never leaves the chip (it is cleared on load and not stored), and each pixel's final color is written once: $2.07\text{ M} \times 4\text{ B} = 8.3$ MB. Now add the binning cost for, say, 300,000 visible triangles sharing 150,000 vertices, with 48 bytes of transformed data per vertex and each triangle touching 1.5 tiles on average:

| Traffic | Calculation | MB per frame |
|---|---|---|
| Vertex data written | 150,000 × 48 B | 7.2 |
| Vertex data read back | 7.2 MB × 1.5 tiles | 10.8 |
| List entries written and read | 300,000 × 1.5 × 4 B × 2 | 3.6 |
| Final color store | 2.07 M × 4 B | 8.3 |
| **Total** | | **29.9** (1.8 GB/s) |

Now the two cases that favor tiling most:

- **4× MSAA.** The IMR's depth and color traffic is per sample, four times as much, plus a resolve pass that reads 4 samples and writes 1 color per pixel: about 263 MB per frame. The TBR resolves in tile memory; its traffic is unchanged at 29.9 MB.
- **Deferred shading.** Many engines first write a *G-buffer* (per-pixel surface data such as albedo, normal and roughness, here 16 bytes per pixel) and then run a lighting pass that reads it back. On an IMR the G-buffer goes to DRAM and back: about 151 MB per frame. On a TBR that keeps the G-buffer in tile memory (19.7), it never leaves the chip.

![Figure 19.3: DRAM traffic per frame for IMR and TBR](images/ch19-bandwidth.svg)

*Figure 19.3: Framebuffer and binning traffic per frame for the worked example. The TBR's 29.9 MB is mostly binning traffic, so it is the same in all three cases; the IMR's traffic grows with samples and G-buffer size.*

Two caveats keep this honest. The IMR figures are a worst case: real IMRs recover a good share with caches and compression. And the TBR's binning cost grows with geometry: with ten times as many triangles, or heavy tessellation, its 21.6 MB of binning traffic becomes 216 MB, and an IMR would win. Tiling trades per-pixel traffic for per-triangle traffic, which pays off when pixels (times samples, times overdraw) outnumber triangles by a wide margin, as they usually do.

## 19.4 Tile-based deferred rendering and hidden-surface removal

Once a tile's whole triangle list is available before shading starts, the GPU can do better than early-Z. A *tile-based deferred renderer* (TBDR) first rasterizes every opaque triangle in the tile for depth only, keeping in tile memory, for each pixel, the depth and the ID of the nearest triangle. Only then does it run fragment shaders, once per pixel, for the triangle that is actually visible. This is *hidden-surface removal* (HSR).

![Figure 19.4: Hidden-surface removal in one tile](images/ch19-tbdr-hsr.svg)

*Figure 19.4: Three opaque surfaces drawn back to front into an 8×8 tile. An immediate-mode GPU shades 125 fragments, because each nearer surface arrives after the farther ones; a TBDR resolves visibility first and shades each of the 64 pixels once.*

The effect is that opaque overdraw costs only depth tests, independent of draw order. An IMR gets the same result only if the application sorts draws front to back, or renders a depth-only *pre-pass* first and then shades with the depth test set to EQUAL, which costs a second geometry pass. On a TBDR a depth pre-pass gains nothing.

HSR has limits. Fragments whose visibility depends on the shader cannot be resolved in advance: alpha-tested geometry (which may `discard`), shaders that write depth, and blended geometry, which must be shaded even when covered. A TBDR handles these by flushing the deferred opaque work when they arrive, so the usual advice for these GPUs is to draw opaque geometry first, then alpha-tested, then blended.

Vendors differ here. PowerVR GPUs (Imagination Technologies) have used TBDR since the 1990s, and Apple describes its GPUs as TBDR in its Metal documentation. Arm's Mali GPUs are tile-based but use a different method, *Forward Pixel Kill*, in which a later opaque fragment that is known to cover a pixel can cancel earlier fragments for that pixel that are still queued or being shaded. The goal is the same: do not pay for shading pixels that will be overwritten.

## 19.5 Why mobile GPUs tile

A phone has a total power budget of a few watts, shared by CPU, GPU, display and radios, and no fan. Its memory is LPDDR, shared with the CPU, with a fraction of a desktop card's bandwidth ([Chapter 14](14-off-chip-memory.md)). Under those limits the decisive number is energy per byte. Moving a byte to or from external DRAM costs on the order of 10 to 100 times more energy than reading it from a small on-chip SRAM ([Chapter 24](24-power-clocks-thermals.md)).

Using an illustrative round figure of 100 pJ per byte of DRAM traffic, the worked example gives:

| Case | DRAM traffic | Power for that traffic |
|---|---|---|
| IMR, no MSAA (worst case) | 3.3 GB/s | 0.33 W |
| IMR, 4× MSAA (worst case) | 15.8 GB/s | 1.58 W |
| TBR, either case | 1.8 GB/s | 0.18 W |

Over a watt of a few-watt budget is the difference between a game that runs cool and one that throttles in minutes. Tiling also makes MSAA nearly free in bandwidth, which is why mobile APIs and games use it freely, and it makes deferred-shading G-buffers affordable when they stay in tile memory. The cost, extra per-triangle traffic and a binning unit, is acceptable because mobile content is designed with moderate triangle counts.

## 19.6 Hybrid approaches in desktop GPUs

Desktop GPUs are immediate-mode in their programming model and their worst-case behavior, but they have borrowed the idea of keeping pixel traffic on chip:

- **Tiled caching in the rasterizer.** In 2016, David Kanter of Real World Technologies showed with a small test program that NVIDIA GPUs since the Maxwell generation (2014) rasterize in a tiled order: they collect a batch of primitives on chip and then rasterize that batch tile by tile, so each tile's pixels stay in the L2 cache while the whole batch touches them. NVIDIA has not documented the details. Unlike a mobile TBR, there is no full-frame binning pass and no parameter buffer in DRAM; the batch is limited by on-chip buffers, and the framebuffer still lives in DRAM.
- **Binning rasterizers.** AMD introduced a similar batching and binning step, the *draw-stream binning rasterizer*, with its Vega architecture (2017).
- **Very large caches.** Some desktop GPUs simply hold most of the render targets in a large last-level cache: AMD's RDNA 2 desktop chips added up to 128 MB of "Infinity Cache", enough for a 4K color and depth buffer.

In the other direction, some mobile GPUs choose per render pass between binned rendering and direct immediate-mode rendering (Qualcomm's Adreno is the usual example), because for passes with few pixels and lots of geometry binning is not worth it. The architectures are converging on the same goal: make the common case's pixel traffic hit on-chip memory, without changing what the API promises.

## 19.7 Implications for programmers

Modern APIs expose the tile-based model directly, because telling the GPU your intentions costs nothing on an IMR and saves a lot on a TBR.

### 19.7.1 Render passes and load/store actions

A *render pass* is a group of draws to one set of render targets. At its start, each target has a *load action*: what to put in tile memory first. At its end, a *store action*: what to do with the result. On a TBR these map one-to-one onto per-tile hardware steps:

```mermaid
flowchart LR
    A["Begin render pass"] --> B{"Load action"}
    B -->|load| C["Read tile from DRAM"]
    B -->|clear| D["Fill tile memory<br/>with the clear value"]
    B -->|discard| E["Leave tile memory<br/>undefined"]
    C --> F["Draw every triangle<br/>binned to this tile"]
    D --> F
    E --> F
    F --> G{"Store action"}
    G -->|store| H["Write tile to DRAM"]
    G -->|resolve| I["Average MSAA samples,<br/>write one color per pixel"]
    G -->|discard| J["Write nothing"]
```

*Figure 19.5: What load and store actions mean for each tile on a tile-based GPU. "Load" and "store" cost DRAM traffic; "clear" and "discard" cost none.*

The names differ per API:

| Intent | Vulkan | Direct3D 12 render passes | Metal | WebGPU |
|---|---|---|---|---|
| Keep old contents | `LOAD_OP_LOAD` | `BEGINNING_ACCESS_TYPE_PRESERVE` | `MTLLoadActionLoad` | `loadOp: "load"` |
| Start from a clear value | `LOAD_OP_CLEAR` | `BEGINNING_ACCESS_TYPE_CLEAR` | `MTLLoadActionClear` | `loadOp: "clear"` |
| Old contents don't matter | `LOAD_OP_DONT_CARE` | `BEGINNING_ACCESS_TYPE_DISCARD` | `MTLLoadActionDontCare` | (use clear) |
| Write the result | `STORE_OP_STORE` | `ENDING_ACCESS_TYPE_PRESERVE` | `MTLStoreActionStore` | `storeOp: "store"` |
| Throw the result away | `STORE_OP_DONT_CARE` | `ENDING_ACCESS_TYPE_DISCARD` | `MTLStoreActionDontCare` | `storeOp: "discard"` |
| Resolve MSAA on the way out | resolve attachment | `ENDING_ACCESS_TYPE_RESOLVE` | `MTLStoreActionMultisampleResolve` | `resolveTarget` |

(Vulkan names are abbreviated from `VK_ATTACHMENT_LOAD_OP_...`; Direct3D names from `D3D12_RENDER_PASS_...`. OpenGL ES has no render pass object; `glInvalidateFramebuffer` and clearing at the start of a frame give the driver the same hints.)

The rules of thumb follow directly:

- **Clear, don't load,** unless you really need the previous contents. A load reads the whole target from DRAM.
- **Discard depth at the end** of the pass if no later pass reads it. Storing a 1080p depth buffer costs 8.3 MB per frame for nothing.
- **Resolve MSAA in the store action,** not in a separate pass, so samples never reach DRAM. Then the multisampled image need not exist in DRAM at all: mark it *transient* (`VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT` with lazily allocated memory in Vulkan, `MTLStorageModeMemoryless` in Metal), and the driver may never allocate memory for it.
- **Don't break passes.** Switching render targets back and forth, or reading a target before its pass ends, forces stores and reloads.

On an IMR the same information still helps: a clear load action allows a fast clear, and a discard store action lets the hardware skip compression bookkeeping.

### 19.7.2 Keeping intermediate data in tile memory

Deferred shading writes a G-buffer and then reads it, at the same pixel, in a lighting pass. On a TBR both steps can happen in tile memory if the API lets the second step read the current pixel's data without a store and reload:

- **Vulkan subpasses.** A render pass can contain several *subpasses*; one subpass's outputs can be another's *input attachments*, read in GLSL with `subpassLoad()` at the same pixel only. Newer Vulkan extensions provide the same capability without the full subpass machinery.
- **Metal.** On Apple GPUs a fragment shader can read the current values of the color attachments (*programmable blending*), and *tile shaders* and *imageblocks* give compute-style access to tile memory.
- **OpenGL ES.** Framebuffer fetch extensions (`EXT_shader_framebuffer_fetch` and relatives) expose the same idea.
- **Direct3D 12.** Render passes carry load/store intent, but there is no general way for a shader to read tile memory.

The "same pixel only" restriction is not arbitrary: a neighbor pixel may lie in another tile that has not been rendered yet, or has already been stored. Effects that need neighbors (blur, screen-space ambient occlusion) must end the pass and read the stored image as a texture.

### 19.7.3 Geometry on tilers

Because binning traffic scales with triangles and with the tiles each triangle touches, the expensive cases on a TBR are very dense meshes, heavy tessellation and geometry that spans many tiles while drawing few pixels. Levels of detail (simpler meshes far away) and culling small or hidden objects on the CPU or in compute help both architectures but help tilers more.

## 19.8 Design Notes for Ember

A software renderer on Ember (Chapters [17](17-graphics-pipeline.md) and [18](18-fixed-function-graphics-hardware.md)) should be tile-based, for the same reason a phone is: bandwidth. Ember has about 1.3 GB/s of DRAM bandwidth and a blocking L1 with one miss outstanding. Rendering 640×480 IMR-style, with depth and color in DRAM, at overdraw 3 and about 12 bytes per fragment, moves 11 MB per frame, 663 MB/s at 60 frames per second: half of the board's bandwidth, each access a cache-missing load. Tiled, the frame costs one 1.2 MB color store, about 74 MB/s.

The mapping onto Ember v1 needs no new hardware:

1. **Vertex kernel**, one thread per vertex (Chapter 17).
2. **Binning kernel**, one thread per triangle. It computes the triangle's tile bounding box and appends its index to each tile's list using `ATOMADD` on a per-tile counter: the returned old value is the free slot. `ATOMADD` is the only correct choice here, since the v1 coherence rules allow cross-workgroup communication only through it. One catch: atomics hand out slots in arbitrary order, so each list must be sorted by triangle index afterwards (or built with a count, prefix-sum and scatter sequence) to keep API order.
3. **Tile kernel**, launched with `NUM_WG` = number of tiles (300 for 640×480 in 32×32 tiles). Each workgroup clears a 32×32 color and depth tile in shared memory (8 KiB of its 16 KiB), renders its list there, and stores the colors once.

Shared memory plays the role of tile memory, and the workgroup that owns a tile is its ROP. Moving binning and tile memory into hardware is a natural v2 step, discussed in [Chapter 33](33-toward-silicon.md); the software version shows first how much time each pass takes.

## Key Takeaways

- An immediate-mode renderer sends each fragment's depth and color traffic to render targets in DRAM; caches and compression reduce it, but overdraw and MSAA multiply it.
- A tile-based renderer bins all of a render pass's triangles into per-tile lists in a parameter buffer, then renders each tile in on-chip tile memory and stores it once.
- In the worked example (1080p, overdraw 3) worst-case IMR framebuffer traffic is 55 MB per frame without MSAA and 263 MB with 4× MSAA; the TBR needs about 30 MB in every case, most of it binning.
- Tiling trades per-pixel traffic for per-triangle traffic; it wins when pixels, samples and overdraw dominate, and can lose with extreme geometry.
- Tile-based deferred renderers resolve visibility per tile before shading, so opaque overdraw costs only depth tests.
- Mobile GPUs tile because DRAM energy per byte is far higher than on-chip SRAM's and phones have a few watts in total. Desktop GPUs borrow the idea through tiled rasterization in batches and large caches.
- Programmers should clear instead of load, discard what is not needed, resolve in the store action, use transient attachments, keep passes unbroken and read same-pixel data through subpasses or framebuffer fetch.

## Check Your Understanding

1. List the four parts of a TBR's DRAM traffic in the worked example and say which one stays constant when MSAA is enabled.
   <details><summary>Answer</summary>

   Writing transformed vertices (7.2 MB), reading them back per tile (10.8 MB), writing and reading list entries (3.6 MB), and storing the final colors (8.3 MB). All four stay constant with MSAA: samples live and are resolved in tile memory, so only one color per pixel is stored. That is why the TBR total stays at 29.9 MB.

   </details>

2. How much tile memory does a 32×32 tile need with 4× MSAA, 8-byte RGBA16F color and 4-byte depth/stencil? What might the hardware do if it has only 32 KiB?
   <details><summary>Answer</summary>

   $32 \times 32 \times 4 \times (8 + 4) = 49{,}152$ bytes = 48 KiB. With 32 KiB the GPU could halve the tile to 32×16 pixels (24 KiB), which keeps everything on chip at the cost of twice as many tiles and slightly more binning work.

   </details>

3. Why does a depth pre-pass help an immediate-mode GPU but not a tile-based deferred one?
   <details><summary>Answer</summary>

   On an IMR, the pre-pass fills the depth buffer so that in the main pass early-Z rejects every hidden fragment and each pixel is shaded once, at the cost of processing geometry twice. A TBDR already resolves visibility per tile before shading, so the pre-pass only adds a second geometry and binning pass.

   </details>

4. A render pass draws 3 million small triangles, each touching 2 tiles, with 64 bytes of transformed data per triangle (no vertex sharing). Estimate the binning traffic and compare it with the 8.3 MB color store.
   <details><summary>Answer</summary>

   Vertex data written: 3 M × 64 B = 192 MB; read back: 2 × 192 = 384 MB; lists: 3 M × 2 × 4 B × 2 = 48 MB. About 624 MB per frame, 75 times the color store. For this geometry-heavy pass an immediate-mode approach (or a GPU that switches to direct rendering) would move far less data.

   </details>

5. Why can a Vulkan subpass input attachment, or Metal programmable blending, read only the current pixel's value?
   <details><summary>Answer</summary>

   On a tile-based GPU the data lives in tile memory, which holds only the current tile. A neighboring pixel may belong to a tile that has not been rendered yet or has already been stored and evicted. Restricting reads to the same pixel guarantees the value is in tile memory, so no store and reload is needed.

   </details>

## Further Reading

- Tomas Akenine-Möller et al., *Real-Time Rendering*, 4th edition, CRC Press, 2018, chapter 23 (graphics hardware), including tiling architectures.
- David Kanter, "Tile-based Rasterization in Nvidia GPUs", Real World Technologies, 2016.
- Apple, *Metal Best Practices Guide* and the Metal documentation on tile-based deferred rendering.
- Arm, *Mali GPU Best Practices Developer Guide*, on render passes, load/store operations and tile memory.

---

[← Previous: Fixed-Function Graphics Hardware](18-fixed-function-graphics-hardware.md) · [Index](README.md) · [Next: Modern Graphics Features →](20-modern-graphics-features.md)
