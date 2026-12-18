# Chapter 17: The Graphics Pipeline End to End

> **Part V: The Graphics Pipeline** · [← Previous: Synchronization and Memory Consistency](16-synchronization-and-consistency.md) · [Index](README.md) · [Next: Fixed-Function Graphics Hardware →](18-fixed-function-graphics-hardware.md)

GPUs were invented to turn lists of triangles into pixels, and that job still shapes the hardware. Every graphics API describes the same sequence of steps, the *graphics pipeline*: fetch vertices, transform them, assemble triangles, find the pixels each triangle covers, compute a color for each of those pixels, and merge the colors into an image. Some steps are programs you write (shaders); others are fixed rules the hardware applies at very high speed. This chapter walks one draw call through the whole pipeline, with real numbers, and then shows how a modern GPU runs the programmable steps on the same compute units you met in Parts II–IV while dedicated hardware handles the rest. If you want to add graphics to a compute GPU, this is the map of what you would have to build.

**What you'll learn**
- What each pipeline stage does, what goes in and what comes out, and how the stages are named in Direct3D, Vulkan, OpenGL, Metal and WebGPU
- The transform chain from model coordinates to a pixel, including clip space, the perspective divide and the viewport transform, worked through for one vertex
- What clipping and culling remove, and why the guard band saves work
- How depth testing and blending produce the final color, and the ordering rules the hardware must honor
- How a unified-shader GPU maps logical stages onto one pool of compute units surrounded by fixed-function blocks

---

## 17.1 What the pipeline computes

A 3D scene reaches the GPU as *meshes*: lists of points called *vertices* and lists of *triangles* that connect them. A triangle's three corners always lie in one plane, and any surface can be approximated by enough triangles. The GPU's job is to answer, for every pixel, "which triangle is nearest the camera here, and what color is it?"

The application asks for this work with a *draw call*: "draw these 10,000 triangles, using this vertex buffer, these shaders, these textures, into this image." Before the call it sets *pipeline state*: which shader programs to run, how to blend, whether to test depth, and so on. The images being drawn into are *render targets* (or *attachments*): usually one or more color images plus a *depth buffer* that stores, per pixel, how far away the nearest surface drawn so far is.

The graphics pipeline is a *logical* model. The API promises a result as if every triangle went through these stages one after another, in submission order. The hardware may work in any order and in parallel as long as you cannot tell the difference, and most of the interesting hardware lives in that gap.

![Figure 17.1: The logical graphics pipeline](images/ch17-pipeline-overview.svg)

*Figure 17.1: The logical graphics pipeline for one draw call. Blue stages are programs (shaders) that run on the compute units; orange stages are fixed-function hardware; green boxes are memory. The small text in each box says how often the stage runs. The top row processes geometry; the bottom row, which flows right to left, processes pixels.*

The stages have different names in different APIs. This book uses the generic names in the first column.

| Generic stage | Direct3D 12 | Vulkan / OpenGL | Metal | WebGPU |
|---|---|---|---|---|
| Input assembly | Input assembler | Vertex input + input assembly | Vertex fetch (vertex descriptor) | Vertex buffer layout + primitive state |
| Vertex shader | Vertex shader | Vertex shader | Vertex function | Vertex shader |
| Tessellation control | Hull shader | Tessellation control shader | A compute kernel writes tessellation factors | (none) |
| Tessellator | Tessellator | Tessellation primitive generator | Tessellator | (none) |
| Tessellation evaluation | Domain shader | Tessellation evaluation shader | Post-tessellation vertex function | (none) |
| Geometry shader | Geometry shader | Geometry shader | (none) | (none) |
| Rasterization | Rasterizer | Rasterization | Rasterization | Rasterization |
| Fragment shader | Pixel shader | Fragment shader | Fragment function | Fragment shader |
| Output merge | Output merger | Per-fragment operations: depth/stencil tests, color blending | Depth/stencil and blend state | Depth/stencil and blend state |

A *fragment* is a candidate pixel: one triangle's contribution to one pixel position, carrying interpolated values, that has not yet passed the depth test or been blended. Direct3D calls fragments "pixels" and the fragment shader a "pixel shader", which is why the two names are used interchangeably.

## 17.2 Input assembly

The first stage reads the raw geometry from memory. A *vertex buffer* holds per-vertex data: a position, and usually other *attributes* such as a normal vector (which way the surface faces), texture coordinates and a color. An *index buffer* holds small integers that say which vertices form each triangle.

```text
vertex buffer:  v0 (0,0,0)  v1 (1,0,0)  v2 (1,1,0)  v3 (0,1,0)
index buffer:   0 1 2   0 2 3          <- two triangles forming a square
```

Indices let triangles share vertices. A large regular grid mesh has about half as many vertices as triangles, so 10,000 triangles need 30,000 vertex shader runs without indices but only about 5,000 with perfect reuse. That factor of six is why the input assembler keeps a small table of recently shaded vertices (a *vertex reuse* buffer, or post-transform cache): when an index repeats within a batch, it reuses the earlier result.

The *primitive topology* says how to group the indices: a *triangle list* (every three indices form a triangle), a *triangle strip* (each new index forms a triangle with the previous two), lines, or points. *Primitive restart* (a special index such as 0xFFFF or 0xFFFFFFFF) starts a new strip without a new draw call.

The input assembler is fixed-function. It reads indices, checks the reuse table, and packs new vertices into batches that fill a *warp* (threads run in lockstep: wavefront on AMD, SIMD-group in Metal, subgroup in Vulkan; see [Chapter 5](05-simt-execution.md)). Attribute data is gathered according to a *vertex layout* (format and byte offset of each attribute), either by fixed-function fetch hardware or, on many modern GPUs, by ordinary load instructions the driver adds to the vertex shader.

## 17.3 Vertex shading and the transform chain

The *vertex shader* runs once per unique vertex. Its one mandatory job is to output the vertex's position in *clip space* (defined below). It can also output any other values, called *varyings* or *interpolants*, which later stages interpolate across the triangle: texture coordinates, normals, colors.

### 17.3.1 Homogeneous coordinates

Positions are written as four numbers $(x, y, z, w)$. A point has $w = 1$. The extra coordinate lets one 4×4 matrix multiply express rotation, scaling, translation and perspective. Translation works because the last column of the matrix gets multiplied by $w = 1$ and added in. Perspective works because the projection matrix copies the depth into $w$, and the hardware later divides by $w$.

The standard chain of spaces is shown in Figure 17.2:

1. **Object space**: the coordinates the model was built in.
2. **World space**: the model placed in the scene by the *model matrix* $M$.
3. **View space** (eye space): the scene moved so the camera sits at the origin, by the *view matrix* $V$. Here the camera looks down $-z$.
4. **Clip space**: after the *projection matrix* $P$; still four numbers.
5. **NDC** (*normalized device coordinates*): $x$, $y$, $z$ divided by $w$; the visible region is now a box.
6. **Window space**: after the *viewport transform*, pixels plus a depth value.

The vertex shader does steps 1–4 (in practice it multiplies by one precomputed matrix $PVM$, which costs 16 multiply-adds per vertex). The hardware does the rest.

![Figure 17.2: The chain of coordinate spaces with a worked example](images/ch17-coordinate-spaces.svg)

*Figure 17.2: One vertex on its way from model coordinates to a pixel. The first three steps are matrix multiplies in the vertex shader; the divide and the viewport transform are fixed-function.*

### 17.3.2 The projection matrix

A common perspective projection matrix, for a camera looking down $-z$, vertical field of view $\theta$, aspect ratio $a$ = width / height, near plane distance $n$ and far plane distance $f$, with depth mapped to $[0, 1]$ (the Direct3D, Vulkan, Metal and WebGPU convention), is

$$
P = \begin{pmatrix} s/a & 0 & 0 & 0 \\ 0 & s & 0 & 0 \\ 0 & 0 & \frac{f}{n-f} & \frac{nf}{n-f} \\ 0 & 0 & -1 & 0 \end{pmatrix}, \qquad s = \frac{1}{\tan(\theta/2)}
$$

The bottom row makes $w_{clip} = -z_{view}$, the distance in front of the camera. The third row is chosen so that a point on the near plane ends up at depth 0 and a point on the far plane at depth 1. OpenGL's default convention clips depth to $-w \le z \le w$ instead (NDC depth in $[-1, 1]$), with a slightly different third row.

### 17.3.3 A worked example

Take a window of 800 × 600 pixels, $\theta = 90°$ (so $s = 1$), $a = 4/3$, $n = 1$, $f = 100$. The model matrix moves the model 4 units away from the camera, and the camera sits at the origin (the view matrix is the identity).

1. Object space: a corner of the model at $(1, 1, 0, 1)$.
2. World space: $M$ translates by $(0, 0, -4)$, giving $(1, 1, -4, 1)$.
3. View space: unchanged, $(1, 1, -4, 1)$.
4. Clip space: $x = 0.75 \cdot 1 = 0.75$; $y = 1$; $z = \frac{100}{-99}\cdot(-4) + \frac{100}{-99} = 4.0404 - 1.0101 = 3.0303$; $w = 4$. So $(0.75, 1, 3.0303, 4)$.
5. Clip test: the point is inside the view volume if $-w \le x \le w$, $-w \le y \le w$ and $0 \le z \le w$. All hold.
6. Perspective divide: NDC $= (0.75/4,\ 1/4,\ 3.0303/4) = (0.1875,\ 0.25,\ 0.7576)$.
7. Viewport transform: $x_{win} = (0.1875 + 1) \cdot 800/2 = 475$; $y_{win} = (1 - 0.25) \cdot 600/2 = 225$ (y flipped so row 0 is at the top); depth $= 0.7576$.

The vertex lands at pixel coordinate (475, 225). APIs differ in the y direction: Direct3D, Metal and WebGPU have NDC $+y$ pointing up and flip it in the viewport transform as above; Vulkan's NDC $+y$ points down; OpenGL keeps $+y$ up and puts the window origin at the bottom-left. These are conventions, not hardware differences: a GPU supports all of them with a sign bit in the viewport state.

### 17.3.4 Depth is not linear

Running other view distances through the same matrix gives:

| Distance from camera | 1 | 2 | 4 | 10 | 50 | 100 |
|---|---|---|---|---|---|---|
| Stored depth | 0.000 | 0.505 | 0.758 | 0.909 | 0.990 | 1.000 |

Half of the depth range is spent between distances 1 and 2. Far away, many distances map to nearly the same depth value, which causes *z-fighting* (two surfaces flickering through each other) if depth is stored with too few bits. This is why depth buffers are 24-bit fixed-point or 32-bit floating-point, why you should push the near plane as far out as you can, and why many engines use *reversed Z* (near at 1, far at 0) with a floating-point depth buffer, which spreads precision more evenly.

### 17.3.5 What a vertex shader looks like

The same vertex shader in GLSL (for Vulkan) and HLSL (for Direct3D 12):

```glsl
#version 450
layout(set = 0, binding = 0) uniform Camera {
    mat4 model;
    mat4 view;
    mat4 proj;
} cam;

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec2 inUV;
layout(location = 0) out vec2 outUV;

void main() {
    gl_Position = cam.proj * cam.view * cam.model * vec4(inPosition, 1.0);
    outUV = inUV;
}
```

```hlsl
cbuffer Camera : register(b0) {
    float4x4 model;
    float4x4 view;
    float4x4 proj;
};

struct VSIn  { float3 pos : POSITION;    float2 uv : TEXCOORD0; };
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };

VSOut main(VSIn v) {
    VSOut o;
    float4 p = mul(model, float4(v.pos, 1.0));
    p = mul(view, p);
    o.pos = mul(proj, p);
    o.uv = v.uv;
    return o;
}
```

Each invocation is one thread. Nothing in it refers to neighbors: vertices are independent, which is exactly the kind of work a SIMT core is built for.

## 17.4 Tessellation and geometry shaders

These stages are optional. Many renderers never use them, and [Chapter 20](20-modern-graphics-features.md) describes mesh shaders, which replace them on recent hardware. They are still worth knowing, because they show the cost of letting a shader create geometry.

**Tessellation** takes a coarse *patch* (for example 16 control points of a curved surface) and generates many small triangles from it on the chip, so the detailed mesh never has to be stored in or read from memory. It has three parts:

1. The **tessellation control shader** (hull shader in Direct3D) runs per patch. It decides the *tessellation factors*: how finely to subdivide each edge and the interior, for example more finely when the patch is close to the camera.
2. The **tessellator** is fixed-function. Given the factors, it generates a regular pattern of new points inside a unit triangle or square and the triangles connecting them. It does not know the surface; it only outputs coordinates such as $(u, v)$.
3. The **tessellation evaluation shader** (domain shader) runs once per generated point. It evaluates the surface at $(u, v)$ using the control points and outputs a clip-space position, like a vertex shader.

A tessellation factor of 64 on a triangle patch produces thousands of triangles from one input, so this stage is an *amplifier*. Metal achieves the same effect differently: a compute kernel (or any shader) writes the tessellation factors to a buffer, the fixed-function tessellator reads them, and a "post-tessellation vertex function" plays the evaluation role.

The **geometry shader** runs once per primitive and can output zero or more new primitives, up to a declared maximum, for tasks like expanding points into camera-facing quads. It is often slow for a hardware reason: the output count varies and must stay in submission order, so the hardware allocates output space for the worst case and serializes the results. Metal and WebGPU do not include it.

## 17.5 Primitive assembly, clipping and culling

After the last geometry stage, fixed-function hardware groups the shaded vertices back into triangles (*primitive assembly*) and decides which to keep. A triangle removed here costs no rasterization and no fragment shading, so this is the cheapest optimization in the pipeline.

![Figure 17.3: Clipping and culling](images/ch17-clip-cull.svg)

*Figure 17.3: Left, a side view of the view volume (frustum): A is kept, B is culled, C crosses the near plane and is clipped. Right, the screen: D extends past the viewport but stays inside the guard band, so it is not clipped; E faces away from the camera (front faces are counter-clockwise here) and F covers no pixel center, so both are culled.*

**View-volume culling.** In clip space the six planes of the view volume are simple inequalities ($-w \le x \le w$, and so on). If all three vertices fail the same one (B in Figure 17.3), the triangle is dropped, for a few comparisons per vertex.

**Clipping.** A triangle that crosses a plane must be cut. Cutting a triangle with one plane can produce a quadrilateral (C in Figure 17.3), which is split back into two triangles, and new vertices are created at the crossing points with interpolated attributes. Clipping is expensive and irregular, so hardware avoids it whenever possible:

- **The guard band.** The rasterizer works in fixed-point coordinates with more range than the screen needs, for example several times the maximum viewport size. A triangle that sticks out past the screen edge but stays inside this range (D) is simply rasterized; pixels outside the viewport are skipped. Only triangles that exceed the guard band, or cross the near plane, need true clipping.
- **The near plane is special.** A vertex behind the camera has $w \le 0$; dividing by it would flip the vertex to the wrong side of the screen. Triangles crossing $w = 0$ must be clipped (or handled by rasterizing in homogeneous coordinates, which some designs do).

**Back-face culling.** On a closed object, triangles facing away from the camera are hidden behind front-facing ones. After projection, the sign of a triangle's area tells which way it faces: the application declares whether front faces run clockwise or counter-clockwise on screen, and the others (E) are dropped, about half of a closed mesh. The signed area is

$$
A = \tfrac{1}{2}\big[(x_1 - x_0)(y_2 - y_0) - (x_2 - x_0)(y_1 - y_0)\big]
$$

which costs two multiplies and a few subtractions; triangle setup needs the same value later.

**Small-primitive culling.** A triangle that covers no sample point (F) produces no fragments; a quick bounding-box test drops it before it wastes rasterizer cycles, which matters for dense meshes.

Finally the hardware performs the **perspective divide** and the **viewport transform** described in 17.3, converting positions to window coordinates, usually in fixed point with a few fractional bits (*sub-pixel precision*) so that edges are placed consistently.

## 17.6 Rasterization

*Rasterization* finds which pixels a triangle covers. The rule is defined on sample points: by default each pixel has one sample at its center, at $(x + 0.5, y + 0.5)$, and a pixel is covered if its center is inside the triangle. When a center falls exactly on an edge shared by two triangles, a *fill rule* (Direct3D's "top-left rule", and equivalent tie-breaking rules in the other APIs) gives it to exactly one of them, so shared edges are never drawn twice or left with gaps.

For each covered pixel the rasterizer emits a fragment with:

- its pixel position and coverage (which sample points inside the pixel are covered, if there are several, see multisampling in [Chapter 18](18-fixed-function-graphics-hardware.md));
- its depth, interpolated across the triangle;
- what is needed to compute its varyings, such as barycentric coordinates or per-triangle plane equations.

Rasterizers emit fragments in groups of 2×2 pixels called *quads*. The fragment shader needs quads to compute derivatives (how fast a value changes from one pixel to the next), which texture filtering depends on. [Chapter 18](18-fixed-function-graphics-hardware.md) explains the edge-function math, hierarchical rasterization and quads in detail.

The rasterizer is fixed-function because its inner loop is tiny and regular (add a constant, check a sign) and runs billions of times per second.

## 17.7 Fragment shading

The *fragment shader* (pixel shader) runs once per fragment. It receives the interpolated varyings and computes a color, usually by sampling textures and evaluating a lighting model. It may also write several colors (*multiple render targets*), write its own depth, *discard* the fragment so nothing is written, or write storage buffers directly (side effects).

The same simple fragment shader in WGSL (WebGPU) and the Metal Shading Language:

```wgsl
@group(0) @binding(1) var albedo: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let c = textureSample(albedo, samp, uv);
    if (c.a < 0.5) {
        discard;
    }
    return c;
}
```

```metal
#include <metal_stdlib>
using namespace metal;

struct VSOut {
    float4 position [[position]];
    float2 uv;
};

fragment float4 fs_main(VSOut in [[stage_in]],
                        texture2d<float> albedo [[texture(0)]],
                        sampler samp [[sampler(0)]]) {
    float4 c = albedo.sample(samp, in.uv);
    if (c.a < 0.5) {
        discard_fragment();
    }
    return c;
}
```

Fragment shading is usually where most of a frame's arithmetic goes. A 1920 × 1080 frame has about 2.07 million pixels; with each pixel covered on average 2.5 times (*overdraw*), a shader of 200 instructions costs about $2.07 \times 10^6 \times 2.5 \times 200 \approx 1.0 \times 10^9$ thread-instructions per frame, or about 62 billion per second at 60 frames per second. That is why the rest of the pipeline works so hard to avoid shading fragments that will not be seen.

## 17.8 Depth and stencil tests

The *depth test* implements the *z-buffer algorithm*: keep, per pixel, the depth of the nearest surface drawn so far. Each new fragment's depth is compared with the stored one (usually with LESS: keep it if nearer). If it passes, its color goes on to blending and its depth replaces the stored one; if not, it is thrown away. Triangles can therefore arrive in any order and the nearest wins, with no sorting.

The *stencil test* is a programmable mask. A stencil buffer stores a small integer (usually 8 bits) per pixel; each fragment compares a reference value with it and, depending on the stencil and depth results, can keep, zero, replace, increment, decrement or invert it. Uses include drawing only inside a mirror and marking pixels for later passes.

Logically, these tests come after the fragment shader, because the shader may change the depth or discard the fragment. But shading a fragment that is then thrown away is pure waste, so hardware runs the tests **before** the shader (*early depth test*, or early-Z) whenever the result cannot differ: the shader does not write depth, does not discard, and has no side effects. Otherwise it uses the *late* test (both appear in Figure 17.1). [Chapter 18](18-fixed-function-graphics-hardware.md) covers early-Z and hierarchical Z.

## 17.9 Blending and the output merge

The last stage combines the fragment's color (the *source*) with the color already in the render target (the *destination*). With blending disabled, the source simply replaces the destination. With blending enabled, the hardware computes, per channel,

$$
C_{out} = C_{src} \cdot F_{src} \ \text{op}\ C_{dst} \cdot F_{dst}
$$

where the factors $F$ are chosen from a fixed menu (zero, one, source alpha, one minus source alpha, destination color, a constant, and so on) and the operation is add, subtract, reverse subtract, min or max. Common settings:

| Effect | $F_{src}$ | $F_{dst}$ | op |
|---|---|---|---|
| Opaque (no blending) | 1 | 0 | add |
| Alpha transparency ("over") | $\alpha_{src}$ | $1 - \alpha_{src}$ | add |
| Premultiplied-alpha over | 1 | $1 - \alpha_{src}$ | add |
| Additive (glow, particles) | 1 | 1 | add |
| Multiply (tinting) | $C_{dst}$ | 0 | add |

For example, a half-transparent red fragment $(1, 0, 0)$ with $\alpha = 0.5$ over a blue pixel $(0, 0, 1)$ gives $(1,0,0)\cdot 0.5 + (0,0,1)\cdot 0.5 = (0.5, 0, 0.5)$, purple.

Blending is a *read-modify-write* of memory, done by fixed-function units near the memory system called *ROPs* (render output units; AMD calls them render back-ends). ROPs also do the depth/stencil read-modify-write, convert colors to the target's format, handle multisampling and compress what they write ([Chapter 18](18-fixed-function-graphics-hardware.md)).

## 17.10 Ordering guarantees

The pipeline is massively parallel, but the API defines the result in terms of a sequential order: primitives are processed in the order they were submitted (draw calls in command order, and triangles within a draw in index order). For any one pixel, the depth test, stencil updates and blending must take effect in that order.

Blending is not commutative: red glass over blue glass differs from blue over red. Depth tests with ties also depend on order. Without the guarantee, transparent objects would flicker as timing changed from frame to frame.

Hardware keeps the guarantee without serializing everything:

- **Different pixels are independent.** Order matters only among fragments at the same pixel.
- **Screen space is partitioned.** Each pixel belongs to exactly one ROP (the screen is cut into small tiles interleaved across the ROPs), so all writes to a pixel pass through one unit, which can apply them in order.
- **Shading runs out of order, merging runs in order.** Fragment warps for consecutive triangles finish in any order. Fragments carry their position in the primitive stream, and the hardware holds back a fragment while an earlier one for the same pixel (or small tile) is still being shaded, using a scoreboard keyed by screen position, much like the register scoreboard of [Chapter 6](06-latency-hiding-and-scheduling.md).

The guarantee covers only writes through the ROPs. A fragment shader's direct writes to storage buffers or images are unordered and may race. Shaders that need ordered read-modify-write of their own pixel data can opt in with *rasterizer ordered views* (Direct3D 12), *raster order groups* (Metal) or fragment shader interlock extensions (Vulkan, OpenGL), which hold each fragment's critical section until earlier fragments at that pixel have finished it, at some cost in parallelism.

## 17.11 Mapping the pipeline onto unified compute units

Early programmable GPUs had separate hardware for each shader type: a few vertex processors and a larger number of pixel processors. That split wastes hardware whenever the workload does not match the ratio. Consider a hypothetical split design with 8 vertex processors and 24 pixel processors (illustrative numbers):

- In a *shadow map* pass (rendering depth only, from the light's point of view), the pixel shader is empty and the work is almost all vertices. 24 of 32 processors sit idle: 25% utilization.
- In a full-screen post-processing pass (two triangles, millions of pixels), the vertex processors sit idle: 75% utilization.

*Unified shader architectures*, introduced in the Xbox 360's GPU (2005) and NVIDIA's GeForce 8800 (2006) and universal since, use one pool of identical compute units for every shader stage. Any compute unit can run vertex, fragment or compute warps, and the mix follows the load from moment to moment. Everything in Parts II–IV about warps, scheduling, registers and caches applies directly to graphics shaders.

![Figure 17.4: Logical stages mapped onto unified compute units](images/ch17-unified-shaders.svg)

*Figure 17.4: A unified-shader GPU. Fixed-function blocks (orange) surround one pool of compute units. The input assembler launches vertex warps, the rasterizer launches fragment warps, and the command processor launches compute warps; a compute unit runs all three kinds side by side.*

Following one draw call through Figure 17.4:

1. The **command processor** reads the draw from a command buffer ([Chapter 22](22-host-interface-and-software-stack.md)) and sets up pipeline state.
2. The **input assembler** deduplicates indices and launches **vertex warps**, one vertex per lane, onto compute units with free warp slots and registers, just like compute workgroups ([Chapter 21](21-chip-level-organization.md)).
3. Vertex outputs go to an on-chip buffer, not DRAM. **Primitive assembly, clip and cull** reads the positions there; the varyings wait until the fragments that need them have been shaded.
4. The **rasterizer** turns each surviving triangle into quads, runs the early depth test when allowed, and packs quads into **fragment warps** (a 32-lane warp holds 8 quads). Varyings are interpolated by fixed-function interpolators or, on many recent designs, by shader instructions using per-triangle data from setup.
5. Fragment shaders sample textures through the **texture units** attached to each compute unit ([Chapter 18](18-fixed-function-graphics-hardware.md)).
6. Colors and depths go to the **ROPs**, which test, blend and write through the L2 cache.

Making this work takes more than sharing ALUs:

- **Prioritize later stages.** If fragment work falls behind, vertex warps fill the buffers between stages and must be throttled. Favoring later stages drains the pipeline and frees buffer space.
- **Avoid deadlock.** Vertex outputs occupy on-chip space until their fragments are shaded. If vertex warps took every warp slot and every byte of that space, no fragment warp could start and nothing would ever free, so hardware reserves resources per stage.
- **Scale the fixed-function rates.** Setup and rasterization handle on the order of one triangle per clock per raster engine, so large GPUs replicate the front end and rasterizer per cluster of compute units and divide the screen among them ([Chapter 21](21-chip-level-organization.md)).

The result is a hybrid: programmable work runs on general SIMT cores, and the jobs with tiny, regular inner loops and enormous rates (vertex fetch, clipping, rasterization, texture filtering, depth testing and blending) run on fixed-function hardware placed around them.

## 17.12 Design Notes for Ember

Ember v1, the GPU we build in Part VII, is compute-only. It has none of the orange blocks in Figure 17.4, and its dispatcher launches only compute workgroups. Building the whole pipeline in hardware at once would more than double the design, and every block would need verifying against API rules (fill rules, clipping precision, blend formats) before the first pixel appeared.

The sensible first step is the one a unified-shader GPU makes natural: run the whole pipeline in software as Ember compute kernels. A "vertex shader" kernel, one thread per vertex, multiplies each position by a 4×4 matrix (16 `FFMA` instructions) and writes clip-space positions to a buffer. Two details of the v1 spec shape that kernel. Ember has no divide instruction and no special-function unit, so the perspective divide needs $1/w$ computed with a few Newton-Raphson steps (each one is two `FFMA`s, from an integer bit-trick first guess), or the host can do it. And the transform is memory-bound: with 16 bytes read and 16 written per vertex, Ember's roughly 1.3 GB/s of DRAM bandwidth caps it near 40 million vertices per second, while its 3.2 billion lane-instructions per second could do several times that.

Chapters [18](18-fixed-function-graphics-hardware.md) and [19](19-rendering-architectures.md) continue the plan with a tile-based software rasterizer, and [Chapter 33](33-toward-silicon.md) discusses which blocks to move into hardware first, once the software version shows where the time goes. Whatever is added later, Ember's cores stay the "unified compute units": fixed-function blocks would feed them warps, not replace them.

## Key Takeaways

- The graphics pipeline turns triangles into pixels through a fixed sequence: input assembly, vertex shading, optional tessellation and geometry shading, clipping and culling, rasterization, fragment shading, depth/stencil testing and blending.
- The vertex shader moves positions through model, view and projection matrices into clip space; fixed-function hardware then clips, divides by $w$ and applies the viewport transform. Depth after projection is strongly non-linear.
- Culling and the guard band remove or simplify triangles before they cost any pixel work; true clipping is needed mainly at the near plane.
- Fragment shading is usually the largest cost; early depth testing skips it for hidden fragments whenever the shader allows.
- APIs promise that per-pixel depth, stencil and blend results follow submission order. Hardware keeps this promise with screen-space ownership and in-order retirement in the ROPs while shading out of order.
- Unified-shader GPUs run every shader stage on the same compute units, which balances load automatically and is why the same chip runs compute kernels; fixed-function units handle the high-rate, regular jobs around them.

## Check Your Understanding

1. Why does the GPU use four coordinates $(x, y, z, w)$ for 3D positions?
   <details><summary>Answer</summary>

   With $w = 1$ for points, a single 4×4 matrix multiply can express translation (the last matrix column is multiplied by $w$ and added) as well as rotation and scaling, so the whole model-view-projection chain collapses into one matrix. The projection matrix also copies the view-space distance into $w$; dividing by $w$ afterwards produces perspective (far things get smaller), which no 3×3 linear map can do.

   </details>

2. Using the projection in 17.3 ($n = 1$, $f = 100$, depth in $[0, 1]$), what depth value does a point 2 units in front of the camera get, and what does that tell you about depth precision?
   <details><summary>Answer</summary>

   $z_{clip} = \frac{100}{-99}(-2) + \frac{100}{-99} = 2.0202 - 1.0101 = 1.0101$, $w = 2$, so depth $= 0.505$. Half of the depth range covers distances 1 to 2, and only the other half covers 2 to 100. Precision is concentrated near the camera, so distant surfaces can z-fight; moving the near plane out, or using reversed Z with a floating-point depth buffer, helps.

   </details>

3. A large regular grid mesh has 10,000 triangles. How many vertex shader invocations does it need as an unindexed triangle list, and with an index buffer and perfect vertex reuse?
   <details><summary>Answer</summary>

   Unindexed: 3 per triangle, 30,000 invocations. In a large grid there are about half as many vertices as triangles, so with perfect reuse about 5,000 invocations, six times fewer. Real reuse buffers are finite, so the real number lands between, which is why tools reorder indices for locality.

   </details>

4. Fragments from two overlapping transparent triangles are shaded on different warps, and the second triangle's warp finishes first. How does the hardware still produce the result the API requires?
   <details><summary>Answer</summary>

   The pixel belongs to exactly one ROP, and fragments carry their order in the primitive stream. The ROP (with a screen-position scoreboard) will not retire the second triangle's fragment for that pixel until the first triangle's fragment has been blended, so blending happens in submission order. Fragments at other pixels are unaffected and proceed in any order.

   </details>

5. A split-shader GPU has 8 vertex and 24 pixel processors; a unified GPU has 32 identical compute units. A shadow-map pass is entirely vertex-bound. Roughly how much faster can the unified GPU run it?
   <details><summary>Answer</summary>

   The split design can use only its 8 vertex processors, 8 of 32 (25%). The unified design can put all 32 to work on vertices, so up to 4× faster, assuming fixed-function limits such as triangle setup rate or memory bandwidth do not become the bottleneck first.

   </details>

6. Why does a guard band reduce work, and which triangles still need true clipping?
   <details><summary>Answer</summary>

   Clipping creates new vertices and new triangles, and is irregular, branchy work. With a guard band, a triangle that only extends past the screen edges is rasterized as is and the off-screen pixels are skipped, which costs almost nothing. Only triangles that cross the near plane ($w \le 0$ for some vertex) or extend beyond the guard band's fixed-point range must be clipped geometrically.

   </details>

## Further Reading

- Tomas Akenine-Möller, Eric Haines, Naty Hoffman, Angelo Pesce, Michał Iwanicki and Sébastien Hillaire, *Real-Time Rendering*, 4th edition, CRC Press, 2018. Chapters 2–3 cover the pipeline and the GPU.
- Fabian Giesen, "A Trip Through the Graphics Pipeline 2011", a blog series that follows a draw call through real hardware.
- Erik Lindholm, John Nickolls, Stuart Oberman and John Montrym, "NVIDIA Tesla: A Unified Graphics and Computing Architecture", *IEEE Micro*, 2008.
- The Khronos Group, *Vulkan Specification*, chapters on fixed-function vertex processing, rasterization and fragment operations.

---

[← Previous: Synchronization and Memory Consistency](16-synchronization-and-consistency.md) · [Index](README.md) · [Next: Fixed-Function Graphics Hardware →](18-fixed-function-graphics-hardware.md)
