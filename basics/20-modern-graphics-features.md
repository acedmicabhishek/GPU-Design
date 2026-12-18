# Chapter 20: Modern Graphics Features

> **Part V: The Graphics Pipeline** · [← Previous: Rendering Architectures](19-rendering-architectures.md) · [Index](README.md) · [Next: Chip-Level Organization →](21-chip-level-organization.md)

The pipeline of [Chapter 17](17-graphics-pipeline.md) was settled by the late 2000s. Since then the big changes in graphics hardware have come from four directions. Mesh and task shaders replace the fixed-function geometry front end with compute-style workgroups. Ray tracing hardware adds a second way to find visible surfaces, built around a tree search instead of a rasterizer. Variable-rate shading spends fragment shading where the eye will notice it. Bindless resources let shaders pick textures and buffers by index from a big table, instead of having the CPU bind them before every draw. Each one moves the boundary between programmable and fixed-function hardware, and each one shows the same design pattern: keep the SIMT cores general, and add a narrow fixed-function unit only where a tight inner loop dominates.

**What you'll learn**
- How task and mesh shaders replace input assembly, vertex, tessellation and geometry shaders, and why meshlets make culling cheaper
- What a bounding volume hierarchy is, how traversal and ray-box and ray-triangle tests work, and how shaders and fixed-function traversal units divide the work
- Why incoherent rays waste SIMT lanes, with numbers, and what hardware does about it
- How variable-rate shading reduces fragment shader runs without blurring edges
- What descriptors and descriptor heaps are, how bindless access works in hardware, and what non-uniform indexing costs
- Where matrix units fit into rendering, through upscaling

---

## 20.1 Mesh and task shaders

### 20.1.1 What is wrong with the classic front end

In the classic pipeline, geometry enters through a fixed-function input assembler that reads an index buffer in order, deduplicates vertices in a small reuse buffer and launches one vertex shader thread per vertex ([Chapter 17](17-graphics-pipeline.md)). That design has three weaknesses on a modern GPU:

- **It is serial at the start.** Index processing is a sequential stream, and a single input assembler can become the bottleneck for dense meshes when the compute units are idle.
- **It culls too late.** A vertex shader thread sees one vertex, so it cannot decide that a whole group of triangles is off screen or facing away. Every vertex is transformed, and only afterwards does primitive assembly cull triangles one by one.
- **Its amplification stages are awkward.** Tessellation and geometry shaders were bolted on with fixed rules about outputs, and geometry shaders in particular are slow ([Chapter 17](17-graphics-pipeline.md)).

### 20.1.2 Meshlets and mesh shaders

*Mesh shading* replaces everything before the rasterizer with compute-style workgroups. A mesh is cut offline into *meshlets*: small clusters of neighboring triangles, each with its own short list of vertices and with triangle indices that are small local numbers into that list. A common choice is at most 64 vertices and 126 triangles per meshlet (a size recommended by NVIDIA when it introduced mesh shaders), so local indices fit in 8 bits.

A *mesh shader* is a workgroup that produces one small indexed mesh. Its threads cooperate like a compute workgroup: they read meshlet data from ordinary buffers in any layout the application chose, transform vertices, and write the output vertices and triangles into on-chip output memory. The rasterizer then reads triangles straight from there. Direct3D 12 caps one mesh shader workgroup at 128 threads and 256 output vertices and 256 output primitives.

A *task shader* (*amplification shader* in Direct3D 12, *object shader* in Metal) is an optional earlier stage. Each task workgroup looks at a batch of meshlets, decides which are worth drawing and launches between 0 and N mesh workgroups for them, passing a small payload. This is where cluster culling happens: a meshlet carries a precomputed bounding sphere and a *normal cone* (the range of directions its triangles face), so one test can discard 126 triangles that are off screen or all back-facing, before any vertex is transformed. A task shader can also choose a coarser or finer version of an object (level of detail) on the GPU.

![Figure 20.1: Classic front end versus task and mesh shaders](images/ch20-mesh-pipeline.svg)

*Figure 20.1: Top, the classic front end. Bottom, mesh shading: task workgroups cull and launch mesh workgroups, which read meshlet data directly and hand triangles to the rasterizer from on-chip memory.*

The same mesh shader in HLSL (Direct3D 12) and GLSL (Vulkan, `VK_EXT_mesh_shader`); Metal's mesh functions follow the same model. Each workgroup draws one meshlet:

```hlsl
struct Meshlet   { uint vertexCount; uint vertexOffset; uint triangleCount; uint triangleOffset; };
struct VertexOut { float4 pos : SV_Position; };

StructuredBuffer<Meshlet> meshlets        : register(t0);
StructuredBuffer<float4>  positions       : register(t1);
StructuredBuffer<uint>    meshletVertices : register(t2);
StructuredBuffer<uint>    meshletTris     : register(t3);  // three 8-bit local indices per uint
cbuffer Camera : register(b0) { float4x4 viewProj; };

[numthreads(64, 1, 1)]
[outputtopology("triangle")]
void main(uint tid : SV_GroupThreadID, uint gid : SV_GroupID,
          out vertices VertexOut verts[64],
          out indices uint3 tris[126])
{
    Meshlet m = meshlets[gid];
    SetMeshOutputCounts(m.vertexCount, m.triangleCount);
    if (tid < m.vertexCount) {
        float4 p = positions[meshletVertices[m.vertexOffset + tid]];
        verts[tid].pos = mul(viewProj, float4(p.xyz, 1.0));
    }
    for (uint t = tid; t < m.triangleCount; t += 64) {
        uint packed = meshletTris[m.triangleOffset + t];
        tris[t] = uint3(packed & 0xFF, (packed >> 8) & 0xFF, (packed >> 16) & 0xFF);
    }
}
```

```glsl
#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 64) in;
layout(triangles, max_vertices = 64, max_primitives = 126) out;

struct Meshlet { uint vertexCount; uint vertexOffset; uint triangleCount; uint triangleOffset; };
layout(set = 0, binding = 0) readonly buffer Meshlets  { Meshlet meshlets[]; };
layout(set = 0, binding = 1) readonly buffer Positions { vec4 positions[]; };
layout(set = 0, binding = 2) readonly buffer MVerts    { uint meshletVertices[]; };
layout(set = 0, binding = 3) readonly buffer MTris     { uint meshletTris[]; };
layout(set = 0, binding = 4) uniform Camera { mat4 viewProj; };

void main() {
    uint gid = gl_WorkGroupID.x;
    uint tid = gl_LocalInvocationID.x;
    Meshlet m = meshlets[gid];
    SetMeshOutputsEXT(m.vertexCount, m.triangleCount);
    if (tid < m.vertexCount) {
        vec4 p = positions[meshletVertices[m.vertexOffset + tid]];
        gl_MeshVerticesEXT[tid].gl_Position = viewProj * vec4(p.xyz, 1.0);
    }
    for (uint t = tid; t < m.triangleCount; t += 64) {
        uint packed = meshletTris[m.triangleOffset + t];
        gl_PrimitiveTriangleIndicesEXT[t] = uvec3(packed & 0xFFu, (packed >> 8) & 0xFFu, (packed >> 16) & 0xFFu);
    }
}
```

### 20.1.3 What changes in hardware

Mesh shading removes work from fixed-function hardware rather than adding it. The input assembler and its reuse buffer are bypassed (vertex reuse is now decided offline, when meshlets are built). Mesh and task workgroups are scheduled like compute workgroups, with their outputs in on-chip memory, close to what shared memory already provides ([Chapter 12](12-shared-memory-and-caches.md)). What the hardware must still provide is a path from that output memory into primitive assembly and the rasterizer, and a way for task workgroups to launch mesh workgroups without a round trip to the CPU. Mesh shaders appeared in NVIDIA's Turing GPUs (2018), became standard in Direct3D 12 in 2020, in Vulkan as `VK_EXT_mesh_shader` in 2022, and in Metal 3 in 2022.

## 20.2 Ray tracing hardware

### 20.2.1 Why ray tracing needs special help

Rasterization answers one question very efficiently: what is visible from one point through a regular grid of pixels? Shadows from many lights, reflections, refraction and indirect light need a different question: what does this ray, from this arbitrary point in this arbitrary direction, hit first? Answering it naively means testing the ray against every triangle. With 2 million rays (one per pixel at 1080p) and a scene of 1 million triangles, that is $2 \times 10^{12}$ ray-triangle tests per frame for a single ray per pixel, far beyond any GPU.

The answer is an acceleration structure that lets each ray skip almost all triangles, and hardware that walks it fast.

### 20.2.2 Bounding volume hierarchies

A *bounding volume hierarchy* (BVH) is a tree of boxes. Each leaf holds a few triangles and the smallest *axis-aligned bounding box* (AABB) around them. Each inner node holds the box around all its children. If a ray misses a node's box, it misses everything inside, so the whole subtree is skipped.

![Figure 20.2: A BVH and one ray's traversal](images/ch20-bvh.svg)

*Figure 20.2: A 2D scene with eight triangles in four leaf boxes, grouped under two inner boxes. The ray misses box A, hits box B and triangle t3; box R is entered only beyond that hit, so its subtree is skipped. Five box tests and two triangle tests replace eight triangle tests.*

A balanced binary BVH over 1 million triangles is about 20 levels deep, so a ray typically does a few dozen box tests and a handful of triangle tests instead of a million. Hardware-oriented BVHs are usually *wide*, with 4 to 8 children per node: one node fetch then feeds several box tests in parallel, the tree is shallower, and node boxes are often stored with reduced precision (quantized relative to the parent's box) to save memory and bandwidth.

APIs (DirectX Raytracing, Vulkan ray tracing, Metal ray tracing) split the structure in two levels. A *bottom-level acceleration structure* (BLAS) is a BVH over one mesh's triangles. A *top-level acceleration structure* (TLAS) is a BVH over *instances*, each a reference to a BLAS plus a transform. Moving an object only updates its transform and the small TLAS, instead of rebuilding the mesh's tree. The structure's memory layout is opaque, chosen by the driver to match its hardware. Building it is done by the driver, usually with compute shaders; good builds use the *surface area heuristic*, which places splits so that the expected cost of traversal is low.

### 20.2.3 Traversal and the two intersection tests

Traversal is a loop with a stack:

```text
push(root, 0)
closest = infinity
while stack not empty:
    (node, t_enter) = pop()
    if t_enter >= closest: continue                  # a nearer hit was found meanwhile
    if node is inner:
        for each child c:                            # 2 to 8 children
            (hit, t_c) = ray_box(ray, c.box)
            if hit and t_c < closest: push(c, t_c)   # push nearer children last
    else:
        for each triangle tri in node:
            (hit, t) = ray_triangle(ray, tri)
            if hit and t < closest: closest = t; remember tri
```

**Ray-box test (slab test).** For a ray $o + t\,d$ and a box with corners $b_{min}$, $b_{max}$, compute where the ray crosses the two planes of each axis, $t = (b - o) \cdot (1/d)$, using the precomputed reciprocal direction. That is 6 multiply-adds. The ray is inside the box between the largest of the three entry values and the smallest of the three exit values; it hits if that interval is non-empty and in front of the ray. About a dozen min/max and compare operations finish the test. All of it is short, fixed and easy to replicate: a unit that tests 4 children at once is about 24 multiply-adds and 50 compares.

**Ray-triangle test.** The classic method, by Möller and Trumbore (1997), solves for the hit distance and two barycentric coordinates with cross and dot products: a few dozen multiplies and adds and one division, which can be postponed until a hit is confirmed. Hardware usually prefers a *watertight* formulation (Woop, Benthin and Wald, 2013), which guarantees that a ray hitting the shared edge of two triangles hits exactly one of them, the ray-tracing counterpart of the rasterizer's fill rule.

### 20.2.4 How shaders and traversal hardware divide the work

The ray tracing APIs define new shader stages, all running on the ordinary compute units:

| Stage | Runs when | Typical job |
|---|---|---|
| Ray generation | once per launched thread (usually per pixel) | build a ray, call trace, write the result |
| Intersection | a ray hits the box of a custom primitive | test a sphere, curve or other non-triangle shape |
| Any-hit | a candidate hit is found | alpha test: ignore hits on transparent texels |
| Closest-hit | traversal finishes with a hit | shade the surface, maybe trace more rays |
| Miss | traversal finishes with no hit | return sky color, or "lit" for a shadow ray |

A *shader binding table* tells the hardware which hit shader to run for which object. *Inline ray tracing* (ray queries) is the alternative: any shader, including a compute or fragment shader, runs the traversal as a loop it controls, with no separate shader stages.

![Figure 20.3: Shaders and a ray tracing unit](images/ch20-rt-unit.svg)

*Figure 20.3: Shaders on the compute unit hand rays to a fixed-function traversal unit, which fetches BVH nodes through its own cache and runs box and triangle tests. It calls back into shaders only for optional any-hit or custom-intersection work, and returns the closest hit or a miss.*

Vendors draw the hardware line in different places:

- **Traversal in hardware.** NVIDIA's RT cores (since Turing, 2018) and Intel's ray tracing units (Arc, 2022) run the whole traversal loop in fixed function, next to each compute unit. The shader issues one "trace" operation and its warp can be switched out until the result comes back.
- **Intersection in hardware, traversal in the shader.** AMD's RDNA 2 and RDNA 3 GPUs provide instructions that run the box tests for one node, or the triangle test, in the texture-unit path; the traversal loop and its stack are ordinary shader code. This costs less silicon and is more flexible, but the loop's control flow and stack traffic run on the SIMT core.

By 2023 mobile GPUs from Apple, Arm and Qualcomm also included ray tracing hardware.

### 20.2.5 Incoherent rays and SIMT efficiency

Ray tracing is the hardest workload in this book for SIMT hardware. Camera rays from neighboring pixels are *coherent*: similar origins and directions, so the lanes of a warp visit nearly the same nodes and finish at nearly the same time. Rays that bounce off rough surfaces are *incoherent*: each goes in its own direction, visits different nodes and needs a different number of steps.

![Figure 20.4: Lane utilization for coherent and incoherent rays](images/ch20-rt-divergence.svg)

*Figure 20.4: One 8-lane warp tracing 8 rays. With coherent rays the warp is busy for 22 steps and lanes do useful work 91% of the time. With incoherent rays the slowest ray takes 40 steps, and lanes are useful only 48% of the time.*

Incoherence costs in three ways:

1. **Control divergence.** The warp loops until its slowest lane finishes (Figure 20.4). In the incoherent example, 155 lane-steps of useful work occupy $8 \times 40 = 320$ lane-step slots. This matters most when the traversal loop runs on the SIMT core; a fixed-function unit that handles each ray independently avoids it, which is one argument for traversal in hardware.
2. **Memory divergence.** Each lane fetches a different node, so one step of an 8-lane warp can touch 8 different cache lines, where coherent rays touch one or two ([Chapter 13](13-load-store-path.md)).
3. **Shader divergence.** When the rays of a warp hit different materials, their closest-hit shaders are different programs, and a warp runs them one after another.

Hardware and software fight back by regrouping work. Rays can be sorted or binned by direction and origin before tracing. Hits can be regrouped so that a warp runs one hit shader for many rays: NVIDIA added *shader execution reordering* with its Ada generation (2022), and Intel's Arc GPUs include a thread sorting unit for the same purpose. Aila and Laine's 2009 study of traversal on GPUs is the classic analysis of these effects.

## 20.3 Variable-rate shading

Not every pixel deserves its own fragment shader run. Regions in motion blur, in deep shadow, behind a heavy post-process blur, or at the edge of a headset's lens can be shaded more coarsely with no visible loss. *Variable-rate shading* (VRS) lets the application set a *shading rate*: one fragment shader run per 1×1, 1×2, 2×1, 2×2 and, on most hardware, up to 4×4 pixels.

![Figure 20.5: Variable-rate shading](images/ch20-vrs.svg)

*Figure 20.5: A foveated shading-rate image: full rate in the middle, 2×2 and 4×4 toward the edges. With these proportions the fragment shader runs 34% as often as at full rate.*

The key point is that only *shading* is coarse. Coverage and depth are still computed per pixel (or per sample), so triangle edges stay sharp; one shader result is simply written to every covered pixel of the coarse block. For the image in Figure 20.5, 22% of tiles at 1×1, 35% at 2×2 and 43% at 4×4 give a shading cost of $0.22 + 0.35/4 + 0.43/16 \approx 0.34$ of full rate.

The rate can come from three sources, combined with rules the application selects (for example "take the coarser"):

- **per draw**, for whole objects such as distant scenery;
- **per triangle**, written by the vertex or mesh shader;
- **per screen tile**, from a small *shading-rate image* with one entry per tile (typically 8 to 32 pixels square), which a compute pass can generate from the previous frame's contrast or motion.

In hardware, the rasterizer groups covered pixels into coarse pixels and coarse quads before launching fragment warps, scales the derivative calculations accordingly, and the ROP replicates each result to the covered pixels. The cost is modest because the rasterizer already works on blocks of pixels. The APIs: VRS in Direct3D 12 (2019) and `VK_KHR_fragment_shading_rate` in Vulkan (2020). Metal offers a different mechanism, *rasterization rate maps*, which render some screen regions at lower resolution and stretch them back.

## 20.4 Bindless resources and descriptor heaps

### 20.4.1 Descriptors

When a shader samples a texture, the texture unit needs to know where the texture is and how to read it: base address, width, height, number of mip levels, pixel format, memory layout and so on. That information is packed into a small record called a *descriptor*, typically 16 to 64 bytes. Sampler settings (filter modes, address modes) go in a similar sampler descriptor. Buffers have descriptors too, with an address and a size, so that out-of-range accesses can be clamped safely.

### 20.4.2 From bound slots to heaps

The classic model gives each shader stage a few numbered *slots*. Before each draw, the CPU binds descriptors to slots ("slot t1 is the rock normal map"), and the shader names slots in its code. For a scene with ten thousand objects and different materials, the CPU spends much of its time rebinding, and a shader can see only the handful of textures bound for its draw.

In the *bindless* model, all descriptors live in one large array in GPU memory, a *descriptor heap*, possibly with a million entries. The CPU writes each descriptor once, when the resource is created. Shaders select resources by integer index, taken from constants, from per-object data, or computed at run time:

| API | Mechanism |
|---|---|
| Direct3D 12 | descriptor heaps; Shader Model 6.6 lets shaders index `ResourceDescriptorHeap[]` directly |
| Vulkan | descriptor indexing (core since 1.2), and `VK_EXT_descriptor_buffer` for descriptors in plain buffers |
| Metal | argument buffers, which can hold references to textures and buffers |

![Figure 20.6: Bound slots versus a bindless descriptor heap](images/ch20-bindless.svg)

*Figure 20.6: Left, the CPU binds four slots before each draw. Right, shaders read an index (here from the material) and fetch the descriptor from a heap the CPU filled once.*

Bindless access is what makes *GPU-driven rendering* practical: a compute pass can decide which objects to draw and with which materials, and issue the draws indirectly, with no CPU involvement per object.

### 20.4.3 What the hardware does with an index

There are two common hardware styles. In one, the shader itself loads the descriptor from the heap into registers (on some designs, the per-warp scalar registers described in [Chapter 8](08-instruction-set-architecture.md)) and hands it to the texture unit along with the coordinates. In the other, the shader passes only the index, and the texture unit fetches the descriptor through a small *descriptor cache*. Either way, a heap lookup is an extra dependent memory access before the texture fetch can start, so caching descriptors matters.

The catch is *non-uniform indexing*. If all lanes of a warp use the same index, one descriptor serves the whole instruction. If lanes use different indices (for example a fragment warp straddling two objects with different materials), hardware that needs one descriptor per instruction must run the instruction once per distinct index, masking the other lanes each time. Compilers generate this loop, often called a *waterfall loop*, but only if told the index may vary, with `NonUniformResourceIndex()` in HLSL or `nonuniformEXT()` in GLSL. Without the annotation the result is undefined. A warp whose lanes touch three different materials pays roughly three times for that texture instruction.

## 20.5 Upscaling with matrix units

Rendering fewer pixels and reconstructing the rest is now a standard part of real-time graphics. A game renders at, say, 2560×1440 and outputs 3840×2160: $3.69\text{ M} / 8.29\text{ M} \approx 44\%$ of the pixels are shaded. A *temporal upscaler* combines the current low-resolution frame with previous frames, using per-pixel *motion vectors* from the renderer to line up the history, and reconstructs detail that no single frame contains. Some upscalers use hand-written heuristics; others, including NVIDIA's DLSS, Intel's XeSS and AMD's FSR 4, use a neural network. The network runs as compute work on the GPU's matrix units ([Chapter 9](09-execution-units-and-number-formats.md)), the same hardware used for machine learning, which is one reason matrix units appear even in gaming GPUs. The same machinery can also generate whole intermediate frames. For a hardware designer the lesson is that these features need no new graphics-specific blocks: they are ordinary kernels whose cost is set by matrix throughput and memory bandwidth.

## 20.6 Design Notes for Ember

Ember v1 has none of these features, and its compute-first design makes several of them natural software first steps before any hardware (see [Chapter 33](33-toward-silicon.md)):

- **Mesh shading is the right front end for a compute GPU.** The software vertex stage of Chapter 17 becomes a kernel with one workgroup per meshlet: 64 threads transform up to 64 vertices into the core's shared memory, cull the meshlet as a whole, and append surviving triangles to the tile lists of [Chapter 19](19-rendering-architectures.md). No input assembler is ever needed.
- **Ray tracing in software** is a traversal loop per thread, using Ember's loop pattern (`SSY`, then `BNZ` back to the loop head, then `SYNC`). Each thread needs a stack, and v1 has only registers and shared memory, so the stacks go in shared memory: 64 threads × 24 entries × 4 bytes = 6 KiB of the 16 KiB. The slab test wants $1/d$, and v1 has no divide, so each ray computes its reciprocal direction once with Newton-Raphson steps. Ember's 8-lane warps lose less to divergence than 32-lane warps would, at the cost of more control hardware per lane. A ray-box unit of 6 multiply-adds per child plus compares is a plausible first fixed-function block.
- **Variable-rate shading** costs nothing in a software rasterizer: shade once per 2×2 block and store the color four times.
- **Bindless is already Ember's model.** Kernels receive raw 32-bit pointers in the argument block. A "texture descriptor" would be a pointer plus a word of format and size, which a future texture unit could read directly.
- **Upscaling** needs the matrix units that v1 leaves out.

## Key Takeaways

- Task and mesh shaders replace the input assembler and the vertex, tessellation and geometry stages with compute-style workgroups that output small meshes on chip; meshlets let a task shader cull up to about a hundred triangles with one test.
- A BVH turns "which triangle does this ray hit?" from millions of tests into a few dozen box tests and a few triangle tests. Wide BVHs and two levels (BLAS and TLAS) are the norm.
- Ray-box (slab) and ray-triangle tests are short, fixed arithmetic, ideal for fixed function; vendors differ on whether the traversal loop itself is also fixed function or runs as shader code.
- Incoherent rays waste SIMT lanes through control, memory and shader divergence; in the example, utilization fell from 91% to 48%. Sorting and reordering work are the main remedies.
- Variable-rate shading reduces fragment shader runs while keeping coverage and depth per pixel, so edges stay sharp.
- Bindless access puts all descriptors in a heap indexed by shaders. It removes per-draw CPU binding but makes non-uniform indices cost one pass per distinct index.
- Neural upscaling uses the general matrix units, not graphics-specific hardware.

## Check Your Understanding

1. A 1080p frame traces one ray per pixel into a scene of 1 million triangles. Compare brute force with a BVH where each ray does about 40 box tests and 4 triangle tests.
   <details><summary>Answer</summary>

   Brute force: $2.07 \times 10^6 \times 10^6 \approx 2 \times 10^{12}$ triangle tests. With the BVH: $2.07 \times 10^6 \times 44 \approx 9.1 \times 10^7$ tests, about 22,000 times fewer, and box tests are cheaper than triangle tests.

   </details>

2. A 32-lane warp traces rays where 31 lanes finish in 10 steps and one lane needs 50. What fraction of lane-steps is useful? Would fixed-function traversal help?
   <details><summary>Answer</summary>

   Useful work is $31 \times 10 + 50 = 360$ lane-steps; the warp occupies $32 \times 50 = 1600$, so 22.5% is useful. A traversal unit that processes each ray independently, letting finished rays leave and new work enter, avoids holding 31 idle lanes, which is one argument for putting the loop in fixed function.

   </details>

3. A shading-rate image puts 25% of tiles at 1×1, 50% at 2×2 and 25% at 4×4. How often does the fragment shader run compared with full rate, and what stays at full resolution?
   <details><summary>Answer</summary>

   $0.25 + 0.50/4 + 0.25/16 = 0.25 + 0.125 + 0.016 \approx 0.39$, so 39% of the shader runs. Coverage and depth are still evaluated per pixel (or per sample), so triangle edges and depth-test results keep full resolution.

   </details>

4. Why can a task shader cull geometry more cheaply than the classic pipeline?
   <details><summary>Answer</summary>

   It tests a whole meshlet (for example 64 vertices and 126 triangles) against a precomputed bounding sphere and normal cone with one test, before any vertex is transformed. The classic pipeline transforms every vertex and then culls triangles one at a time in primitive assembly.

   </details>

5. A fragment warp samples `textures[materialId]`, and its lanes use three distinct material IDs. What does the hardware do, and what must the programmer write?
   <details><summary>Answer</summary>

   On hardware that needs one descriptor per instruction, the compiler emits a waterfall loop: pick one remaining index, run the sample for the lanes using it, mask them off, repeat, so three iterations here. The programmer must mark the index as non-uniform (`NonUniformResourceIndex()` in HLSL, `nonuniformEXT()` in GLSL); otherwise the compiler may assume it is uniform and the result is undefined.

   </details>

6. A game renders at 1920×1080 and upscales to 3840×2160. What fraction of the output pixels is shaded, and which hardware runs the neural upscaler?
   <details><summary>Answer</summary>

   $2.07\text{ M} / 8.29\text{ M} = 25\%$. The upscaler is a neural network run as compute work, mostly on the matrix (tensor) units, plus ordinary memory traffic for the history and motion-vector buffers.

   </details>

## Further Reading

- Christoph Kubisch, "Introduction to Turing Mesh Shaders", NVIDIA Developer Blog, 2018.
- Tomas Möller and Ben Trumbore, "Fast, Minimum Storage Ray-Triangle Intersection", *Journal of Graphics Tools*, 1997.
- Sven Woop, Carsten Benthin and Ingo Wald, "Watertight Ray/Triangle Intersection", *Journal of Computer Graphics Techniques*, 2013.
- Timo Aila and Samuli Laine, "Understanding the Efficiency of Ray Traversal on GPUs", *High Performance Graphics*, 2009.
- Matt Pharr, Wenzel Jakob and Greg Humphreys, *Physically Based Rendering: From Theory to Implementation*, 4th edition, MIT Press, 2023, the chapter on BVHs.

---

[← Previous: Rendering Architectures](19-rendering-architectures.md) · [Index](README.md) · [Next: Chip-Level Organization →](21-chip-level-organization.md)
