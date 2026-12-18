# Chapter 18: Fixed-Function Graphics Hardware

> **Part V: The Graphics Pipeline** · [← Previous: The Graphics Pipeline End to End](17-graphics-pipeline.md) · [Index](README.md) · [Next: Rendering Architectures →](19-rendering-architectures.md)

[Chapter 17](17-graphics-pipeline.md) showed that the programmable stages run on general compute units, while a few jobs are left to dedicated hardware. This chapter opens those boxes. They are the rasterizer, which turns triangles into pixels; the texture unit, which reads and filters images; and the render output unit (ROP), which tests depth, blends and writes pixels. Each does a small, fixed calculation billions of times per second, and each would cost many instructions per pixel if done in shader code. Knowing exactly what they compute, and why it is shaped the way it is, is what lets a designer decide which to build in hardware and which to leave to software.

**What you'll learn**
- How triangle setup and edge functions decide which pixels a triangle covers, worked through on a small triangle
- How hierarchical rasterization and 2×2 quads work, and why derivatives need quads
- How attributes are interpolated, and why perspective-correct interpolation divides by $w$
- What a texture unit does: addressing modes, bilinear, trilinear and anisotropic filtering, mip level selection, texture caches and block-compressed formats
- What ROPs do: early and late depth tests, hierarchical Z, stencil, blending, multisampling and framebuffer compression

---

## 18.1 Triangle setup

After clipping and the viewport transform, each triangle arrives as three vertices in window coordinates, $(x_i, y_i)$ in pixels plus a depth $z_i$ and a $w_i$. *Triangle setup* is a short fixed-function step, run once per triangle, that converts the vertices into the form the rasterizer needs:

1. **Snap to fixed point.** Positions are rounded to a fixed-point grid with a few fractional bits (*sub-pixel precision*; 8 fractional bits is typical). After this, every edge test is exact integer arithmetic, so two triangles sharing an edge agree perfectly about which side each pixel is on. With floating point, rounding could leave a crack or cover a pixel twice.
2. **Compute the signed area** (Chapter 17), used for back-face culling and to normalize interpolation.
3. **Compute three edge functions**, one per edge (next section).
4. **Compute a bounding box**, clamped to the viewport or scissor rectangle, so the rasterizer knows where to look.
5. **Compute plane equations** for depth and (on many designs) for $1/w$ and the varyings, so that any value at any pixel is $A x + B y + C$.

Setup costs a few dozen multiplies and adds per triangle. That is nothing for a large triangle, but setup rate (triangles per clock) becomes the limit when triangles are tiny, which is common in modern dense meshes.

## 18.2 Edge functions: the coverage test

For an edge from vertex $a$ to vertex $b$, the *edge function* of a point $p$ is

$$
E_{ab}(p) = (b_x - a_x)(p_y - a_y) - (b_y - a_y)(p_x - a_x)
$$

It is zero on the line through $a$ and $b$, positive on one side and negative on the other. For a triangle with vertices listed in a consistent winding order, the inside is where all three edge functions have the same sign. This formulation is due to Juan Pineda (1988), and nearly every hardware rasterizer uses it, because it has two very useful properties:

- **It is linear in $x$ and $y$.** Expanding it gives $E(x, y) = A x + B y + C$. Moving one pixel to the right adds $A$; moving one pixel down adds $B$. Each new pixel costs three additions and three sign checks.
- **Every pixel is independent.** There is no "walk along the edge" state, so hardware can evaluate many pixels in parallel, each with its own adder.

![Figure 18.1: Edge functions at pixel centers for a small triangle](images/ch18-edge-functions.svg)

*Figure 18.1: A triangle with vertices (1, 1), (7, 1) and (3, 6). Pixels whose centers are inside all three edges (dark dots) are covered: 15 pixels, matching the triangle's area of 15 square pixels.*

### 18.2.1 Worked example

Take the triangle in Figure 18.1: $V_0 = (1, 1)$, $V_1 = (7, 1)$, $V_2 = (3, 6)$, in pixel units with $y$ pointing down. The three edge functions are:

| Edge | $E = A x + B y + C$ | $A$ | $B$ | $C$ |
|---|---|---|---|---|
| $V_0 \to V_1$ | $E_{01} = 0x + 6y - 6$ | 0 | 6 | −6 |
| $V_1 \to V_2$ | $E_{12} = -5x - 4y + 39$ | −5 | −4 | 39 |
| $V_2 \to V_0$ | $E_{20} = 5x - 2y - 3$ | 5 | −2 | −3 |

Test pixel (3, 3), whose center is (3.5, 3.5):

- $E_{01} = 6 \cdot 3.5 - 6 = 15$
- $E_{12} = -5 \cdot 3.5 - 4 \cdot 3.5 + 39 = 7.5$
- $E_{20} = 5 \cdot 3.5 - 2 \cdot 3.5 - 3 = 7.5$

All three are non-negative, so the pixel is covered. Now pixel (5, 3), center (5.5, 3.5): $E_{12} = -27.5 - 14 + 39 = -2.5$, which is negative, so it is outside. Stepping from pixel (3, 3) to (4, 3) adds $A$ to each function: $(15 + 0,\ 7.5 - 5,\ 7.5 + 5) = (15, 2.5, 12.5)$, all non-negative, so (4, 3) is covered too.

Two checks are worth knowing. First, the three edge functions always sum to twice the triangle's area (here 30) at every point. Second, divided by that sum they give the *barycentric coordinates* of the point, which are exactly the interpolation weights needed in 18.5.

### 18.2.2 Ties and the fill rule

When a pixel center lies exactly on an edge ($E = 0$), and that edge is shared by two triangles, the pixel must be given to exactly one of them. Direct3D specifies the *top-left rule*: a center on an edge counts as inside only if the edge is a "top" edge (exactly horizontal, with the triangle below it) or a "left" edge. Other APIs require an equivalent consistent rule. In hardware this is a one-bit bias per edge: for edges that are not top or left, the test becomes $E > 0$ instead of $E \ge 0$, which in integer arithmetic is just $E - 1 \ge 0$. The triangle in Figure 18.1 was chosen so that no center lies exactly on an edge.

## 18.3 Hierarchical rasterization

Testing every pixel in a triangle's bounding box wastes work on large triangles and on long thin ones, whose bounding box is mostly empty. Rasterizers therefore work hierarchically:

1. Divide the screen into tiles, for example 8×8 pixels.
2. For each tile in the bounding box, evaluate each edge function at the tile's corners. Because $E$ is linear, its extreme values over the tile are at corners. If all corners are outside any one edge, the tile is *rejected*. If all corners are inside all three edges, the tile is *accepted whole*: every pixel is covered, with no per-pixel tests. Otherwise the tile is *partial*.
3. Only partial tiles go down to per-pixel (or per-quad) testing, often through a further level such as 4×4 blocks.

![Figure 18.2: Hierarchical rasterization over 8×8 tiles](images/ch18-hierarchical-raster.svg)

*Figure 18.2: A triangle over a 64×48-pixel area. Tile tests reject 19 tiles and accept 8 whole; only the 21 partial tiles are tested pixel by pixel, 1,344 pixel tests instead of 3,072.*

The hardware for one level is an array of edge-function evaluators, one per pixel of a *stamp*, plus adders that step the stamp across the tile. A rasterizer that covers a 4×4-pixel stamp per clock evaluates 3 edges × 16 positions = 48 small integer additions and sign checks per clock. That is small, which is why rasterizers are cheap; the expensive part is feeding them triangles and draining the fragments fast enough.

The same tiles serve *hierarchical Z* (18.7): if the tile's stored depth shows the triangle is hidden there, the whole tile is rejected before any pixel test or shading.

## 18.4 Quads and derivatives

Rasterizers emit covered pixels in 2×2 groups called *quads*, and fragment shaders always run a whole quad: four lanes of a warp, laid out as in Figure 18.3. The reason is *derivatives*.

To choose how blurry a texture should look (18.6), the texture unit must know how fast the texture coordinate changes from one pixel to the next, $\partial u/\partial x$ and $\partial u/\partial y$. A shader thread knows only its own pixel. But if the four pixels of a quad sit in four adjacent lanes, the derivative is just a subtraction between lanes: $\partial u/\partial x \approx u_{\text{lane }1} - u_{\text{lane }0}$. GPUs provide cross-lane instructions for exactly this, and expose them to shaders as `dFdx`/`dFdy` (GLSL), `ddx`/`ddy` (HLSL), `dfdx`/`dfdy` (Metal) and `dpdx`/`dpdy` (WGSL). *Coarse* derivatives use one difference per quad; *fine* derivatives use the difference within each row or column.

![Figure 18.3: Quads, helper lanes and derivatives](images/ch18-quads.svg)

*Figure 18.3: A triangle covering 16 pixels touches 7 quads, so 28 lanes run; the 12 uncovered pixels in those quads run as helper lanes. Right: derivatives are differences between the lanes of a quad.*

If a quad is only partly covered, the uncovered pixels still run the shader as *helper lanes* (helper invocations). They compute values so their neighbors can take differences, but their outputs are never written. This has a real cost for small triangles:

| Pixels covered per quad | Useful lanes |
|---|---|
| 4 | 100% |
| 2 | 50% |
| 1 (for example a pixel-sized triangle) | 25% |

In Figure 18.3 only 16 of 28 lanes are useful (57%). When meshes are dense enough that most triangles cover a pixel or two, fragment shading efficiency can fall toward 25%, which is one reason modern engines manage triangle density carefully and some render tiny triangles with compute shaders instead.

Helper lanes also interact with control flow. If a lane executes `discard` and stops, its neighbors lose their derivative partner. Shading languages therefore keep discarded lanes alive as helpers until the end of the shader, or define derivatives after `discard` carefully.

## 18.5 Attribute interpolation and perspective correction

Each fragment needs its varyings (texture coordinates, normals, colors) at its own position. Within a triangle these come from the vertex values weighted by barycentric coordinates $\lambda_0, \lambda_1, \lambda_2$, which the rasterizer already has: $\lambda_0 = E_{12}/2A$, $\lambda_1 = E_{20}/2A$, $\lambda_2 = E_{01}/2A$. For pixel (3, 3) in Figure 18.1 they are $7.5/30$, $7.5/30$, $15/30$ = 0.25, 0.25, 0.5, and indeed $0.25 \cdot (1,1) + 0.25 \cdot (7,1) + 0.5 \cdot (3,6) = (3.5, 3.5)$, the pixel center.

But screen-space barycentrics are wrong for anything that was linear in 3D. Perspective squeezes far parts of a triangle, so equal steps on screen are not equal steps on the surface. The fix uses the fact that $a/w$ and $1/w$ *are* linear in screen space for any attribute $a$:

$$
a = \frac{\sum_i \lambda_i \, a_i / w_i}{\sum_i \lambda_i / w_i}
$$

A one-dimensional example shows the size of the error. A line goes from vertex A ($w = 1$, $u = 0$) to vertex B ($w = 4$, $u = 1$, four times farther away). At the screen-space midpoint:

- Naive: $u = 0.5$.
- Perspective-correct: $u/w$ averages $(0 + 0.25)/2 = 0.125$; $1/w$ averages $(1 + 0.25)/2 = 0.625$; $u = 0.125 / 0.625 = 0.2$.

The true value is 0.2: the screen midpoint is much closer to the near end of the line. A naive interpolation makes textures visibly swim and bend.

Hardware cost per fragment is one reciprocal (of $\sum \lambda_i/w_i$) plus a multiply-add per attribute component. Older GPUs had fixed-function interpolators for this. On many current designs, setup stores per-triangle data (vertex attributes or plane equations) in on-chip memory near the compute unit, and the fragment shader's first instructions do the interpolation using barycentrics supplied by the rasterizer. That turns another fixed-function block into ordinary ALU work, which is the general trend: fixed function survives only where it wins clearly.

## 18.6 Texture units

A *texture* is an image stored in memory and read by shaders; its pixels are called *texels*. A shader asks for a texture *sample* at coordinates $(u, v)$, normalized so that $[0, 1]$ spans the image. Turning that into a color involves address arithmetic, several memory reads and a weighted average, all of which a texture unit does in fixed-function hardware next to each compute unit (Figure 18.4).

![Figure 18.4: The stages of a texture unit](images/ch18-texture-unit.svg)

*Figure 18.4: Inside a texture unit. A quad's sample request flows through LOD selection, address generation, a cache, decompression and filtering, and the result returns to the shader's registers tens to hundreds of cycles later.*

### 18.6.1 Addressing

The unit first converts normalized coordinates to texel space: $x = u \cdot \text{width} - 0.5$ (texel centers are at half-integers), likewise for $y$. For coordinates outside the image, the sampler's *address mode* decides what happens:

| Mode | Effect for $u = 1.25$ | Typical use |
|---|---|---|
| Wrap (repeat) | same as 0.25 | tiling patterns: bricks, grass |
| Mirror | same as 0.75 | seamless patterns |
| Clamp to edge | same as 1.0 (edge texel) | UI elements, sky boxes |
| Clamp to border | a fixed border color | shadow maps, projected decals |

Wrap on a power-of-two texture is just dropping high bits, which is why power-of-two sizes were once required. Then the unit computes the memory address of each texel, which depends on the texture's layout.

### 18.6.2 Filtering

Taking the single nearest texel (*point sampling*) looks blocky when magnified and shimmers when minified. The standard filters, shown in Figure 18.5, are:

**Bilinear filtering.** Read the 2×2 texels around the sample point and average them, weighted by distance. With fractional position $(f_x, f_y)$ inside the 2×2 square, the weights are $(1-f_x)(1-f_y)$, $f_x(1-f_y)$, $(1-f_x)f_y$ and $f_x f_y$. That is three linear interpolations (*lerps*) per channel: two horizontal and one vertical.

**Mipmaps.** When a texture is minified (many texels fall inside one pixel), bilinear filtering of 4 texels skips most of them, which causes aliasing: sparkling and moiré patterns. The fix, from Lance Williams (1983), is to precompute a *mip chain*: the image at full size, half size, quarter size and so on down to 1×1, each level a filtered copy of the one above. The whole chain adds only $1/4 + 1/16 + \dots = 1/3$ to the memory.

**Level of detail.** The unit picks the level whose texels are about the size of a pixel. From the quad derivatives (in texels per pixel), it computes

$$
\rho = \max\left(\sqrt{\left(\tfrac{\partial u}{\partial x}\right)^2 + \left(\tfrac{\partial v}{\partial x}\right)^2},\ \sqrt{\left(\tfrac{\partial u}{\partial y}\right)^2 + \left(\tfrac{\partial v}{\partial y}\right)^2}\right), \qquad \lambda = \log_2 \rho
$$

For example, if a 256-texel-wide texture has $\partial u/\partial x = 0.02$ and $\partial u/\partial y = 0.04$ in normalized units (the quad in Figure 18.3, with $v$ constant), that is 5.12 and 10.24 texels per pixel, so $\rho = 10.24$ and $\lambda \approx 3.36$: between level 3 (32×32) and level 4 (16×16).

**Trilinear filtering.** Bilinear-sample the two nearest levels and blend them by the fractional part of $\lambda$: here 64% of level 3 and 36% of level 4. That is 8 texel reads and 7 lerps per channel, and it removes the visible seams where the level changes.

**Anisotropic filtering.** When a surface is seen at a grazing angle, a square pixel covers a long thin area in the texture. Choosing $\lambda$ from the long axis blurs the image; choosing it from the short axis would alias along the long axis. Anisotropic filtering picks $\lambda$ from the short axis and takes several trilinear *probes* spaced along the long axis, typically up to 16. A 4:1 footprint takes 4 probes, 32 texel reads for one pixel.

![Figure 18.5: Bilinear, trilinear and anisotropic filtering](images/ch18-texture-filtering.svg)

*Figure 18.5: Left, bilinear weights for a sample point 0.3 across and 0.6 down between four texel centers. Middle, a mip chain and a trilinear sample blending two levels. Right, a pixel footprint stretched by a grazing view, sampled with four probes.*

The arithmetic is cheap per lerp, but the volume is large. A common design point is about four bilinear samples per clock per compute unit, one quad's worth; trilinear and anisotropic samples take proportionally more clocks.

### 18.6.3 Texture caches and memory layout

Texture reads have strong 2D locality: the four pixels of a quad read overlapping 2×2 footprints. For a texture mapped about one texel per pixel, a quad's 16 bilinear texel reads touch only 9 distinct texels (a 3×3 block). Neighboring quads share texels too.

To exploit this, textures are not stored row by row. A row-major layout puts vertically adjacent texels a whole row apart, so a 2×2 footprint can touch two cache lines and pages far apart. GPUs store textures *tiled* or *swizzled* instead, so that each cache line holds a small square block. One classic layout is *Morton order* (Z-order), which interleaves the bits of $x$ and $y$: texel (5, 3) has $x = 101_2$ and $y = 011_2$, interleaved as $y_2 x_2 y_1 x_1 y_0 x_0 = 011011_2 = 27$. Vendors use their own variations, which is why drivers convert textures into an opaque layout when you upload them.

Texture caches are small (tens of kilobytes per compute unit, often shared with the L1 data cache) and optimized for throughput rather than latency. A texture fetch takes tens to hundreds of cycles; the warp issuing it simply waits while others run ([Chapter 6](06-latency-hiding-and-scheduling.md)). The texture unit keeps many requests in a FIFO so that misses overlap.

### 18.6.4 Block-compressed formats

Textures are the largest consumers of memory and bandwidth in most games, so they are stored compressed, in formats the texture unit decompresses on the fly. Unlike JPEG, these are *fixed-rate block* formats: every 4×4 block (or larger, for ASTC) compresses to the same number of bits. That keeps random access cheap: the address of the block holding texel $(x, y)$ is computed directly, with no index or decoding of earlier data.

The simplest is BC1 (also called DXT1). Each 4×4 block is 64 bits:

```text
bits  0..15   color0, RGB 5:6:5
bits 16..31   color1, RGB 5:6:5
bits 32..63   16 texels x 2-bit index
              index 0 = color0, 1 = color1,
              2 = (2*color0 + color1)/3, 3 = (color0 + 2*color1)/3
              (when color0 <= color1: index 2 = average, index 3 = transparent black)
```

That is 4 bits per texel instead of 32 for RGBA8, an 8:1 saving, at the cost of only four distinct colors per block, which works surprisingly well for natural images.

| Format family | Block | Bits per texel | Typical use |
|---|---|---|---|
| BC1 | 4×4 → 64 bits | 4 | RGB, optional 1-bit alpha |
| BC3 | 4×4 → 128 bits | 8 | RGBA |
| BC4 / BC5 | 4×4 → 64 / 128 bits | 4 / 8 | one / two channels (masks, normal maps) |
| BC6H | 4×4 → 128 bits | 8 | HDR color (half-float range) |
| BC7 | 4×4 → 128 bits | 8 | high-quality RGB or RGBA |
| ETC2 (RGB / with EAC alpha) | 4×4 → 64 / 128 bits | 4 / 8 | mobile; required by OpenGL ES 3.0 |
| ASTC | 4×4 up to 12×12 → always 128 bits | 8 down to 0.89 | mobile and beyond; rate chosen per texture |

The BC formats come from the desktop and Direct3D world; ETC2 and ASTC from mobile, and many GPUs support all three families. Decompression is a small amount of logic (endpoint expansion, a few interpolations) placed between the cache and the filter, or before the cache on some designs, which trades cache capacity for decode work.

## 18.7 ROPs: depth, stencil and blending

The *ROP* (render output unit; AMD's term is render back-end) performs every operation that reads and writes the render targets. ROPs are usually grouped with L2 slices or memory controllers, because their work is mostly memory traffic, and each owns a fixed share of screen pixels (Chapter 17 explains how this keeps API order).

### 18.7.1 Early Z, late Z and hierarchical Z

The depth test logically follows the fragment shader. The hardware moves it earlier whenever the result cannot change, as in this decision flow:

```mermaid
flowchart TD
    A["Quad from the rasterizer"] --> B{"Hierarchical Z:<br/>whole tile hidden?"}
    B -->|yes| X["Reject: no shading"]
    B -->|no| C{"Shader writes depth,<br/>discards or has<br/>side effects?"}
    C -->|no| D["Early depth/stencil test<br/>per sample"]
    D -->|all samples fail| X
    D -->|some pass| E["Fragment shader"]
    E --> G["Blend and write color"]
    C -->|yes| F["Fragment shader"]
    F --> H["Late depth/stencil test"]
    H -->|pass| G
    H -->|fail| Y["Drop: shading was wasted"]
```

*Figure 18.6: Where the depth test runs. The early path avoids shading hidden fragments; the late path is used when the shader can change the outcome.*

The cases that force the late path:

- **The shader writes depth** (`gl_FragDepth`, `SV_Depth`, `[[depth(any)]]`). The real depth is unknown until the shader runs. *Conservative depth* declarations (for example "the depth I write will only be greater than the interpolated one") let the hardware still reject early when the answer is certain.
- **The shader may discard** (alpha test, `discard`, alpha-to-coverage). The test can still run early to *reject*, but the depth *write* must wait until the shader decides the fragment survives. Many GPUs split it this way.
- **The shader has side effects** (stores to buffers or images, atomics). Skipping the shader for hidden fragments would skip those writes. The programmer can force early tests anyway (`layout(early_fragment_tests) in;` in GLSL, `[earlydepthstencil]` in HLSL, `[[early_fragment_tests]]` in Metal).

*Hierarchical Z* (from the 1993 paper by Greene, Kass and Miller) keeps a coarse summary of the depth buffer, for example the farthest stored depth in each 8×8 tile, in a small on-chip memory. When the rasterizer starts a tile, it compares the triangle's nearest depth over that tile against the tile's farthest stored depth. If the triangle is behind, the whole tile is rejected without reading the depth buffer at all. In a scene with high overdraw drawn roughly front to back, most hidden fragments die here.

### 18.7.2 Stencil and blending hardware

Stencil is an 8-bit compare and a small integer operation per sample, cheap in logic but another read-modify-write of memory. Blending ([Chapter 17](17-graphics-pipeline.md) gives the equation) needs, per channel, two multiplies and an add, plus format conversion: the ROP reads the destination in its stored format (8-bit unsigned normalized, 16-bit float, 10:10:10:2 and others), converts to a working precision, blends, and converts back. For *sRGB* render targets it also converts from the gamma-encoded sRGB curve to linear values before blending and back after, because blending gamma-encoded values gives the wrong result.

Throughput is quoted in pixels per clock per ROP partition, and the limit is often memory bandwidth rather than logic. Blending a 4-byte pixel costs a 4-byte read and a 4-byte write; at 1920×1080 with 3× overdraw of transparent particles at 60 frames per second, that is $2.07 \times 10^6 \times 3 \times 8 \times 60 \approx 3$ GB/s for color alone, before depth. This is why ROPs cache and compress (18.9), and why [Chapter 19](19-rendering-architectures.md) exists.

## 18.8 Multisample anti-aliasing (MSAA)

With one sample per pixel, triangle edges form visible stair steps (*aliasing*). Rendering at a higher resolution and averaging (*supersampling*) fixes it but multiplies the shading cost. *Multisample anti-aliasing* separates the two costs:

- **Coverage and depth per sample.** Each pixel has $N$ sample positions (commonly 4, in a rotated pattern so that near-horizontal and near-vertical edges both get several distinct positions). The rasterizer tests coverage at each sample, and depth is interpolated and tested per sample.
- **Shading per pixel.** The fragment shader runs once per pixel per triangle, at the pixel center (or, with *centroid* interpolation, at a point guaranteed to be inside the triangle). The ROP writes the resulting color to every covered sample that passes the depth test.
- **Resolve.** At the end, the samples of each pixel are averaged into a normal single-sample image.

![Figure 18.7: Multisample anti-aliasing](images/ch18-msaa.svg)

*Figure 18.7: 4× MSAA. The triangle covers samples S1 and S3; the shader runs once and its color is stored in those two samples; the resolve averages all four, giving a pixel halfway between the triangle and the background.*

Interior pixels, where all samples are covered by one triangle, cost the same shading as without MSAA. Only edge pixels get blended colors, and only they need distinct sample values. Storage, however, grows by $N$: at 1920×1080 with RGBA8 color and 32-bit depth, 4× MSAA needs 32 bytes per pixel, 66 MB instead of 16.6 MB. Compression (next section) and tile-based rendering ([Chapter 19](19-rendering-architectures.md)) both attack that cost. Variants exist: *sample-rate shading* runs the shader per sample (supersampling, for high-contrast content), *alpha-to-coverage* converts a shader's alpha into a coverage mask (for foliage), and some GPUs store more coverage samples than color samples.

## 18.9 Color and depth compression

ROPs compress render targets on the fly, losslessly, to save bandwidth. The common techniques:

- **Fast clear.** Each block of the render target (for example 8×8 pixels) has a few bits of *metadata* stored separately. Clearing a target sets every block's metadata to "cleared" instead of writing the pixels; reads of a cleared block return the clear color with no memory access.
- **Color compression.** A block is stored as a base color plus small differences (*deltas*). Flat areas and smooth gradients, common in rendered images, compress 2:1 to 8:1. If a block does not compress (noise), it is stored raw. AMD calls its scheme delta color compression; Arm's AFBC (Arm Frame Buffer Compression) is shared by its GPUs and many display controllers.
- **Depth compression.** Depth inside a triangle is a plane, $z = Ax + By + C$. A block covered by one or two triangles can be stored as one or two plane equations plus a per-pixel selector, instead of 64 separate depths.

These schemes save **bandwidth, not memory**. The full-size buffer is still allocated, because a block may turn out uncompressible and its address must stay computable. Before the data is read by something that does not understand the format (a display engine without support, a copy, a shader reading it as a plain texture), the driver may have to *decompress in place*, which is one of the hidden costs of switching how an image is used.

## 18.10 Design Notes for Ember

Ember v1 has no rasterizer, texture unit or ROP, but everything in this chapter can run first as a compute kernel, and Ember's design suggests how. Give each workgroup one screen tile, say 32×32 pixels. Its color and depth (4 KiB each) live in the core's 16 KiB shared memory, so depth tests and blending never touch DRAM, and because one workgroup owns the tile, there is no cross-core ordering problem. Each thread owns a fixed set of pixels and loops over the tile's triangles in submission order, which gives API ordering for free. Edge functions step with `FADD`, and the coverage test maps directly onto `FSLT` and Ember's divergence pattern:

```asm
; r20, r21, r22 = E01, E12, E20 at this lane's pixel center (FP32)
        FSLT  r23, r20, r0      ; r23 = (E01 < 0.0); r0 reads 0, the bits of +0.0
        FSLT  r24, r21, r0      ; r24 = (E12 < 0.0)
        OR    r23, r23, r24
        FSLT  r24, r22, r0      ; r24 = (E20 < 0.0)
        OR    r23, r23, r24     ; r23 = 1 if the center is outside any edge
        SSY   next
        BNZ   r23, skip         ; outside lanes skip the body
        ; covered lanes: depth test, shade, write color and depth with STS
        SYNC
skip:   SYNC
next:   FADD  r20, r20, r25     ; step one pixel right: E01 += A01 (same for E12, E20)
```

This ignores the fill rule's tie-break, which a real version handles with a per-edge bias. Note also that Ember v1 cannot load single bytes, so RGBA8 texels and pixels are loaded as 32-bit words and unpacked with `SHRI` and `ANDI`.

Moving these jobs into hardware is the subject of [Chapter 33](33-toward-silicon.md). The rasterizer is the cheapest: a 2×2 stamp is 12 adders and sign checks. A texture unit is the most expensive: a tiled cache that returns four texels per clock, address multipliers, and about 12 lerps per bilinear RGBA sample. On the Artix-7 XC7A100T, which has 240 DSP slices, a filter per core would compete with the FPUs, so a first texture unit would be shared or LUT-based.

## Key Takeaways

- Triangle setup snaps vertices to fixed point and computes edge functions, a bounding box and plane equations; after that, coverage is exact integer arithmetic.
- An edge function is linear, so stepping one pixel costs one addition per edge and every pixel can be tested in parallel. A fill rule breaks ties on shared edges.
- Hierarchical rasterization rejects and accepts whole tiles, and hierarchical Z rejects hidden tiles, before any per-pixel work.
- Fragments run in 2×2 quads so derivatives are lane differences; partly covered quads run helper lanes, so tiny triangles waste up to 75% of the lanes.
- Perspective-correct interpolation interpolates $a/w$ and $1/w$ linearly in screen space and divides.
- Texture units do LOD selection from derivatives, address wrapping, tiled-layout addressing, caching, block decompression and bilinear, trilinear and anisotropic filtering in fixed function.
- ROPs do depth, stencil, blending, MSAA and lossless compression. Early-Z and hierarchical Z avoid shading hidden fragments; MSAA shades once per pixel but stores per sample; compression saves bandwidth, not memory.

## Check Your Understanding

1. For the triangle in Figure 18.1, use the edge functions to decide whether pixel (2, 4) is covered.
   <details><summary>Answer</summary>

   The center is (2.5, 4.5). $E_{01} = 6 \cdot 4.5 - 6 = 21$; $E_{12} = -12.5 - 18 + 39 = 8.5$; $E_{20} = 12.5 - 9 - 3 = 0.5$. All three are positive, so it is covered (just barely, by edge $V_2V_0$), which matches the figure.

   </details>

2. Why do fragment shaders run in 2×2 quads, and what fraction of lanes is useful when a mesh consists of triangles that each cover exactly one pixel?
   <details><summary>Answer</summary>

   Quads let the hardware compute derivatives (used for mip level selection and by `dFdx`/`ddx`) as differences between neighboring lanes. A one-pixel triangle still occupies a full quad, with three helper lanes, so only 25% of lanes do useful work.

   </details>

3. A line goes from a vertex with $w = 2$, $u = 0$ to a vertex with $w = 6$, $u = 1$. What is the perspective-correct $u$ at the screen-space midpoint?
   <details><summary>Answer</summary>

   $u/w$ averages $(0 + 1/6)/2 = 0.0833$; $1/w$ averages $(0.5 + 0.1667)/2 = 0.3333$; $u = 0.0833 / 0.3333 = 0.25$. Naive interpolation would give 0.5.

   </details>

4. A 1024×1024 RGBA8 texture with a full mip chain is stored uncompressed and as BC1. How large is each?
   <details><summary>Answer</summary>

   Level 0 uncompressed is $1024 \times 1024 \times 4 = 4$ MiB; the chain adds a third, about 5.33 MiB. BC1 uses 4 bits per texel, one eighth of that: 0.5 MiB for level 0 and about 0.67 MiB with mips (the smallest levels still use whole 4×4 blocks, which adds a few bytes).

   </details>

5. A fragment shader contains `discard` for alpha-tested leaves. Can the depth test still run before the shader? What about the depth write?
   <details><summary>Answer</summary>

   The test can run early to reject fragments that are already hidden, because discarding cannot make a hidden fragment visible. The depth write must wait until after the shader, since only then is it known whether the fragment survived. Hardware often splits the test and the write this way.

   </details>

6. Why does lossless color compression not reduce the memory allocated for a render target?
   <details><summary>Answer</summary>

   Any block might be uncompressible (for example noise), so the worst case needs the full size, and block addresses must remain directly computable for random access. Compression reduces the bytes moved per block (bandwidth) and is tracked by per-block metadata, but the allocation stays full size.

   </details>

## Further Reading

- Juan Pineda, "A Parallel Algorithm for Polygon Rasterization", *SIGGRAPH* 1988.
- Ned Greene, Michael Kass and Gavin Miller, "Hierarchical Z-Buffer Visibility", *SIGGRAPH* 1993.
- Lance Williams, "Pyramidal Parametrics", *SIGGRAPH* 1983 (the origin of mipmapping).
- Tomas Akenine-Möller et al., *Real-Time Rendering*, 4th edition, CRC Press, 2018: chapters on texturing, anti-aliasing and graphics hardware.
- Fabian Giesen, "A Trip Through the Graphics Pipeline 2011", parts on rasterization, texture samplers and depth processing.

---

[← Previous: The Graphics Pipeline End to End](17-graphics-pipeline.md) · [Index](README.md) · [Next: Rendering Architectures →](19-rendering-architectures.md)
