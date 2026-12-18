# Chapter 4: GPU Programming Models

> **Part II: The Programming and Execution Model** · [← Previous: Hardware Foundations Refresher](03-hardware-foundations.md) · [Index](README.md) · [Next: SIMT Execution →](05-simt-execution.md)

A GPU is only useful if programmers can describe millions of small, independent pieces of work in a way the hardware can spread across thousands of lanes. Every GPU API solves this with the same basic idea: write the code for one element, then ask the GPU to run it once per element, grouped in a fixed hierarchy. The names change from vendor to vendor, but the shape is the same in CUDA, HIP, OpenCL, SYCL, Vulkan, Direct3D, Metal and WebGPU. This chapter teaches that shape. It is also the contract a hardware designer must honour: when we build Ember in Part VII, the dispatcher, the warp scheduler and the special registers exist to implement exactly this model.

**What you'll learn**
- What a kernel is, and how the host (CPU) and device (GPU) cooperate to run one
- The thread hierarchy (thread, warp, workgroup, grid) and why each level exists
- How each thread computes its own index, and why the bounds check is needed
- The same vector-add kernel in CUDA, HIP, OpenCL C, SYCL, GLSL for Vulkan, HLSL, Metal and WGSL
- The memory spaces (registers, shared, global) and the "local memory" naming trap
- A terminology map you can use to read any vendor's documentation

---

## 4.1 Write the work for one element

Start with a loop every programmer has written:

```c
for (int i = 0; i < n; i++)
    c[i] = a[i] + b[i];
```

On a CPU, one core walks through the iterations one after another. But no iteration depends on any other: iteration 7 does not need the result of iteration 6. The order is only there because the C language needs one.

A GPU program removes the loop. You write only the *body*, as a function that handles one value of `i`, and you tell the GPU how many values of `i` there are. That function is a **kernel** (the word used by CUDA, HIP, OpenCL, SYCL and Metal). Graphics APIs call the same thing a **compute shader** (Vulkan, Direct3D, WebGPU), because it runs on the same hardware as vertex and pixel shaders. Each running instance of the kernel is a **thread** (OpenCL and SYCL say *work-item*, Vulkan says *invocation*). A GPU thread is far lighter than an operating-system thread: it has no operating-system state, it starts with nothing but its registers and its IDs, and the hardware creates it without any software involvement.

Because the iterations are independent, the hardware is free to run them in any order and on any number of lanes at once. This is the property that makes the model scale. The same compiled kernel runs on a laptop GPU with a handful of compute units and on a data-centre GPU with more than a hundred. The programmer never states how many lanes exist.

The model has one cost: the programmer must actually find work that splits this way. [Chapter 2](02-parallel-computing-fundamentals.md) covered when that is possible (data parallelism) and how much speedup to expect (Amdahl's law).

## 4.2 Host and device

A GPU program has two halves.

- The **host** program runs on the CPU. It decides what work to do, prepares data, and issues commands.
- The **device** code (the kernels) runs on the GPU.

On a discrete graphics card the GPU has its own memory, called **device memory** or **global memory**, connected to the CPU through PCIe. Data must be copied across before a kernel can read it. On integrated GPUs (Apple silicon, most laptop and phone GPUs) the CPU and GPU share the same physical DRAM, so the copy can often be skipped, but the API steps are mostly the same. [Chapter 15](15-virtual-memory.md) covers how a GPU can share virtual addresses with the CPU, and [Chapter 22](22-host-interface-and-software-stack.md) covers the driver and command queues underneath these calls.

Every API, whatever it is called, makes the host do the same steps:

1. **Pick a device and create a queue.** A queue (CUDA and HIP call it a *stream*) is an ordered list of commands for the GPU.
2. **Allocate device buffers** for inputs and outputs.
3. **Copy inputs** from host memory into the device buffers.
4. **Get the kernel into GPU machine code.** Some APIs compile ahead of time, others compile at run time.
5. **Bind the arguments**: tell the kernel which buffers and values it should use.
6. **Launch**: say how many threads to run and how to group them.
7. **Synchronize**: wait until the GPU has finished.
8. **Copy results back** and free the buffers.

The key detail is step 6: **a launch is asynchronous**. The host call returns as soon as the command is queued, long before the GPU has run it. The host can queue more work, or do its own computing, while the GPU runs. In CUDA and HIP streams and in OpenCL's default queues, commands run in the order they were queued, so a copy queued after a kernel waits for the kernel; SYCL and the graphics-family APIs instead have you state dependencies explicitly (events, barriers, fences). The host only blocks when it explicitly synchronizes (or performs an operation, such as a blocking copy, that implies it).

```mermaid
sequenceDiagram
    participant H as Host program (CPU)
    participant Q as Queue / driver
    participant G as GPU
    H->>Q: allocate device buffers
    H->>Q: copy inputs host to device
    Q->>G: DMA transfer
    H->>Q: launch kernel(grid size, workgroup size, args)
    Note over H: call returns at once, host keeps working
    Q->>G: start kernel
    G->>G: run all workgroups
    H->>Q: synchronize (wait)
    G-->>Q: completion signal
    Q-->>H: wait returns
    H->>Q: copy results device to host
```

*Figure 4.1: The host-device conversation. The launch only queues work; the host blocks when it synchronizes.*

Here is a complete host program in CUDA. The HIP version (AMD's CUDA-like API) is the same program with `cuda` replaced by `hip` and `<cuda_runtime.h>` replaced by `<hip/hip_runtime.h>`; the kernel source does not change at all. Error checks are omitted to keep it short.

```cuda
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

__global__ void vadd(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // this thread's global index
    if (i < n) c[i] = a[i] + b[i];                    // bounds check (Section 4.4)
}

int main() {
    const int n = 1000000;
    const size_t bytes = n * sizeof(float);
    float* h_a = (float*)malloc(bytes);
    float* h_b = (float*)malloc(bytes);
    float* h_c = (float*)malloc(bytes);
    for (int i = 0; i < n; i++) { h_a[i] = (float)i; h_b[i] = 2.0f * i; }

    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, bytes);                                  // allocate
    cudaMalloc(&d_b, bytes);
    cudaMalloc(&d_c, bytes);
    cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice);      // copy in
    cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice);

    int wg = 256;                                             // threads per workgroup
    int groups = (n + wg - 1) / wg;                           // 3907 workgroups (rounded up)
    vadd<<<groups, wg>>>(d_a, d_b, d_c, n);                   // launch (asynchronous)
    cudaDeviceSynchronize();                                  // wait

    cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost);      // copy out
    printf("c[123] = %.1f\n", h_c[123]);                      // prints 369.0
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    free(h_a); free(h_b); free(h_c);
    return 0;
}
```

The same program in SYCL (a Khronos standard for single-source C++; Intel's oneAPI DPC++ and AdaptiveCpp implement it) looks like this. The kernel is a C++ lambda passed to `parallel_for`:

```cpp
#include <sycl/sycl.hpp>
#include <cstdio>
#include <vector>

int main() {
    const size_t n = 1000000, wg = 256;
    std::vector<float> a(n), b(n), c(n);
    for (size_t i = 0; i < n; i++) { a[i] = float(i); b[i] = 2.0f * float(i); }

    sycl::queue q{sycl::gpu_selector_v};                      // device + queue
    float* d_a = sycl::malloc_device<float>(n, q);            // allocate
    float* d_b = sycl::malloc_device<float>(n, q);
    float* d_c = sycl::malloc_device<float>(n, q);
    q.memcpy(d_a, a.data(), n * sizeof(float));               // copy in
    q.memcpy(d_b, b.data(), n * sizeof(float));
    q.wait();                                                 // SYCL queues are not in-order by default

    size_t global = (n + wg - 1) / wg * wg;                   // total threads, rounded up
    q.parallel_for(sycl::nd_range<1>{sycl::range<1>{global}, sycl::range<1>{wg}},
                   [=](sycl::nd_item<1> it) {
        size_t i = it.get_global_id(0);
        if (i < n) d_c[i] = d_a[i] + d_b[i];
    }).wait();                                                // launch + wait

    q.memcpy(c.data(), d_c, n * sizeof(float)).wait();        // copy out
    std::printf("c[123] = %.1f\n", c[123]);
    sycl::free(d_a, q); sycl::free(d_b, q); sycl::free(d_c, q);
    return 0;
}
```

The other APIs need more lines but the same steps. The two tables below map each step to the calls you would look up. The first group are "compute" APIs, where a launch looks like a function call. The second group are graphics-family APIs, where you **record** commands into a command buffer and then **submit** the whole buffer to a queue. That record-then-submit style costs more code but lets the driver validate and optimize a batch of work once.

| Step | CUDA | HIP | OpenCL | SYCL |
|---|---|---|---|---|
| Device, queue | `cudaSetDevice`, streams | `hipSetDevice`, streams | `clGetDeviceIDs`, `clCreateContext`, `clCreateCommandQueueWithProperties` | `sycl::queue` |
| Allocate | `cudaMalloc` | `hipMalloc` | `clCreateBuffer` | `sycl::malloc_device` |
| Copy in | `cudaMemcpy` | `hipMemcpy` | `clEnqueueWriteBuffer` | `q.memcpy` |
| Build kernel | offline (`nvcc`) | offline (`hipcc`) | `clCreateProgramWithSource`, `clBuildProgram`, `clCreateKernel` | offline (SYCL compiler) |
| Arguments | in the launch | in the launch | `clSetKernelArg` | lambda captures |
| Launch | `vadd<<<groups, wg>>>(...)` | same, or `hipLaunchKernelGGL` | `clEnqueueNDRangeKernel` | `q.parallel_for` |
| Wait | `cudaDeviceSynchronize` | `hipDeviceSynchronize` | `clFinish` | `.wait()` |
| Free | `cudaFree` | `hipFree` | `clReleaseMemObject` | `sycl::free` |

| Step | Vulkan | Direct3D 12 | Metal (Swift) | WebGPU (JavaScript) |
|---|---|---|---|---|
| Device, queue | `vkCreateDevice`, `vkGetDeviceQueue` | `D3D12CreateDevice`, `CreateCommandQueue` | `MTLCreateSystemDefaultDevice()`, `makeCommandQueue()` | `requestAdapter()`, `requestDevice()` |
| Allocate | `vkCreateBuffer`, `vkAllocateMemory`, `vkBindBufferMemory` | `CreateCommittedResource` | `makeBuffer(length:options:)` | `createBuffer` |
| Copy in | `vkMapMemory`, or a staging buffer and `vkCmdCopyBuffer` | upload heap and `CopyBufferRegion` | write through `contents()` | `queue.writeBuffer` |
| Build kernel | SPIR-V: `vkCreateShaderModule`, `vkCreateComputePipelines` | DXIL: `CreateComputePipelineState` | `makeDefaultLibrary()`, `makeFunction(name:)`, `makeComputePipelineState` | `createShaderModule`, `createComputePipeline` |
| Arguments | descriptor sets, `vkCmdBindDescriptorSets` | root signature, `SetComputeRootUnorderedAccessView` | `setBuffer(_:offset:index:)` | `createBindGroup`, `setBindGroup` |
| Launch | record `vkCmdDispatch`, then `vkQueueSubmit` | `Dispatch`, then `ExecuteCommandLists` | `dispatchThreadgroups`, then `commit()` | `dispatchWorkgroups`, then `queue.submit` |
| Wait | `vkWaitForFences` | fence: `Signal`, `SetEventOnCompletion` | `waitUntilCompleted()` | `await onSubmittedWorkDone()` or `mapAsync` |

## 4.3 The thread hierarchy

If the GPU ran a million threads as one flat set, there would be no way to let some threads cooperate cheaply while keeping the rest independent. So every API arranges threads in a fixed hierarchy of four levels. Three of them are in the programming model; one (the warp) comes from the hardware and shows through.

![Figure 4.2: The thread hierarchy and where each level runs](images/ch04-thread-hierarchy.svg)

*Figure 4.2: The thread hierarchy. A grid is made of workgroups, a workgroup of warps, a warp of threads. Warps are drawn 8 lanes wide, as in Ember; most commercial GPUs use 32 or 64. The bottom row shows the hardware each level maps to.*

### 4.3.1 Thread

A **thread** is one instance of the kernel. It has its own registers and its own position in the hierarchy (its IDs). It shares everything else.

### 4.3.2 Warp

The hardware does not run threads one at a time. It runs a fixed-size bundle of threads together, all executing the same instruction in the same cycle on neighbouring **lanes** (SIMD slots). This book calls that bundle a **warp**, the academic term taken from NVIDIA. AMD calls it a *wavefront* (or *wave*), Vulkan a *subgroup*, OpenCL and Intel a *sub-group*, Metal a *SIMD-group*. Typical sizes:

| Vendor | Warp size |
|---|---|
| NVIDIA | 32 |
| AMD GCN and CDNA | 64 |
| AMD RDNA | 32 or 64 (compiler's choice) |
| Intel | 8, 16 or 32 (compiler's choice per kernel) |
| Apple | 32 |
| Ember (this book) | 8 |

Early APIs hid the warp entirely, and you can still write correct code without knowing it exists. But it decides performance. When threads in one warp take different branches, the warp must run both paths ([Chapter 5](05-simt-execution.md)). When the threads of one warp access neighbouring addresses, the hardware merges them into a few wide memory transactions ([Chapter 13](13-load-store-path.md)). Modern APIs expose warps through *subgroup* or *wave* operations, such as a sum across all lanes of a warp without touching memory.

### 4.3.3 Workgroup

A **workgroup** (CUDA: *thread block*; Metal: *threadgroup*; OpenCL: *work-group*) is a set of threads, chosen by the programmer, that are guaranteed to run at the same time **on the same compute unit**. That guarantee buys two things:

- **Shared memory**: a small, fast on-chip memory visible to all threads of the workgroup (Section 4.6).
- **Barriers**: an instruction that makes every thread of the workgroup wait until all of them have reached it. A barrier is how one thread knows another has finished writing shared memory.

The workgroup is the unit the hardware **dispatcher** hands to a compute unit. Once a workgroup starts on a compute unit, it stays there until all its threads finish, because its shared memory lives there.

Workgroup sizes are bounded. CUDA allows up to 1,024 threads per block, WebGPU guarantees 256 by default, and Ember allows 8 to 64. The size should be a **multiple of the warp size**: a 100-thread workgroup on a 32-wide GPU occupies 4 warps (128 lanes), and the last warp runs with only 4 of its 32 lanes doing anything, so 28 of 128 lanes (22%) are wasted for the whole life of the workgroup.

### 4.3.4 Grid

The **grid** is all the workgroups of one launch (OpenCL: *NDRange*; Vulkan: the *dispatch*). Grids and workgroups can be one-, two- or three-dimensional, which is only a convenience for indexing images and volumes; the hardware flattens them.

The most important rule of the model is about this level: **workgroups are independent**. The API promises nothing about the order in which workgroups run, or about how many run at once. A GPU with 4 compute units might run 4 workgroups at a time; one with 100 compute units might run 800. This is what lets the same kernel scale across chips, and it has a sharp consequence: a workgroup must never wait for another workgroup of the same launch. Suppose workgroup 0 spins until workgroup 7 sets a flag. If the GPU can only hold 4 workgroups at once and workgroup 0 occupies one of the slots forever, workgroup 7 may never start, and the kernel hangs. Threads in different workgroups can still communicate through global memory and atomic operations ([Chapter 16](16-synchronization-and-consistency.md)), but not by waiting on each other; the usual way to get a global synchronization point is to end the kernel and launch another.

## 4.4 Computing indices

Every thread runs the same code, so it must work out for itself which element it owns. The hardware gives each thread a few built-in values:

- its **local id**: its position inside its workgroup, from 0 to workgroup size − 1;
- its **workgroup id**: which workgroup it belongs to;
- the **workgroup size** and the number of workgroups.

From these, in one dimension:

$$\text{global id} = \text{workgroup id} \times \text{workgroup size} + \text{local id}$$

![Figure 4.3: Computing global indices for four workgroups of eight threads](images/ch04-global-index.svg)

*Figure 4.3: Four workgroups of 8 threads cover the indices 0 to 31. With n = 29, threads 29 to 31 exist but have no element, so the kernel's bounds check turns them off.*

Figure 4.3 also shows why every kernel above starts with `if (i < n)`. You can only launch a whole number of workgroups, so the launch is rounded up: for n = 1,000,000 and workgroups of 256, the host launches ⌈1,000,000 / 256⌉ = 3,907 workgroups, which is 1,000,192 threads. The last 192 threads have no element. Without the check they would read and write past the end of the arrays. The rounding is the integer expression `(n + wg - 1) / wg` seen in the host code.

In two dimensions the formula is applied per axis. A kernel that processes a 1920 × 1080 image with 16 × 16 workgroups launches 120 × 68 = 8,160 workgroups. Each thread computes

```c
x = workgroup_id.x * 16 + local_id.x;
y = workgroup_id.y * 16 + local_id.y;
if (x < width && y < height) { /* process pixel (x, y) */ }
```

Because 1080 / 16 = 67.5, the last row of workgroups hangs 8 pixels off the bottom of the image; 15,360 threads (0.7%) fail the check and do nothing.

How do 2D threads map onto warps? The hardware numbers the threads of a workgroup with x varying fastest (linear id = y × 16 + x here), then cuts that sequence into warps. With 32-wide warps, warp 0 is rows 0 and 1 of the tile, warp 1 is rows 2 and 3, and so on. This matters for memory: lanes next to each other in a warp then read pixels next to each other in memory, which the load/store unit can combine ([Chapter 13](13-load-store-path.md)).

The built-in names differ by API but carry the same meaning:

| API | Local id | Workgroup id | Workgroup size | Global id | Workgroups in grid | Lane in warp |
|---|---|---|---|---|---|---|
| CUDA / HIP | `threadIdx.x` | `blockIdx.x` | `blockDim.x` | computed | `gridDim.x` | `threadIdx.x % warpSize` (1D) |
| OpenCL C | `get_local_id(0)` | `get_group_id(0)` | `get_local_size(0)` | `get_global_id(0)` | `get_num_groups(0)` | `get_sub_group_local_id()` |
| SYCL | `it.get_local_id(0)` | `it.get_group(0)` | `it.get_local_range(0)` | `it.get_global_id(0)` | `it.get_group_range(0)` | `it.get_sub_group().get_local_id()` |
| GLSL (Vulkan) | `gl_LocalInvocationID.x` | `gl_WorkGroupID.x` | `gl_WorkGroupSize.x` | `gl_GlobalInvocationID.x` | `gl_NumWorkGroups.x` | `gl_SubgroupInvocationID` |
| HLSL (Direct3D) | `SV_GroupThreadID` | `SV_GroupID` | from `[numthreads]` | `SV_DispatchThreadID` | pass it yourself | `WaveGetLaneIndex()` |
| Metal | `thread_position_in_threadgroup` | `threadgroup_position_in_grid` | `threads_per_threadgroup` | `thread_position_in_grid` | `threadgroups_per_grid` | `thread_index_in_simdgroup` |
| WGSL | `local_invocation_id` | `workgroup_id` | from `@workgroup_size` | `global_invocation_id` | `num_workgroups` | `subgroup_invocation_id` (subgroups feature) |

One more pattern is worth knowing. Instead of one thread per element, a kernel can launch a fixed, hardware-sized grid and let each thread loop over elements with a stride equal to the total thread count (`for (i = gid; i < n; i += total_threads)`). This *grid-stride loop* decouples the launch size from the problem size and amortizes per-thread setup.

## 4.5 One kernel, many APIs

The APIs differ in who backs them and where they run, not in what a kernel is.

| API | Kernel language | Backed by | Runs on |
|---|---|---|---|
| CUDA | CUDA C++ | NVIDIA | NVIDIA GPUs |
| HIP | HIP C++ (CUDA-like) | AMD | AMD GPUs; can also target NVIDIA |
| OpenCL | OpenCL C (and C++ for OpenCL) | Khronos | many vendors' GPUs, CPUs, FPGAs |
| SYCL | standard C++ with lambdas | Khronos | several back ends (Intel, NVIDIA, AMD) |
| Vulkan | GLSL or HLSL compiled to SPIR-V | Khronos | most desktop and mobile GPUs |
| Direct3D 12 | HLSL compiled to DXIL | Microsoft | Windows and Xbox GPUs |
| Metal | Metal Shading Language (C++-based) | Apple | Apple GPUs |
| WebGPU | WGSL | W3C | browsers, mapped onto Vulkan, Metal or Direct3D 12 |

Here is the vector-add kernel in each. Read them side by side and find the same four parts every time: declare the buffers, find the global id, check the bound, add.

**CUDA and HIP** (identical source):

```cuda
__global__ void vadd(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
// launch: vadd<<<(n + 255) / 256, 256>>>(d_a, d_b, d_c, n);
// HIP alternative: hipLaunchKernelGGL(vadd, dim3((n + 255) / 256), dim3(256), 0, 0, d_a, d_b, d_c, n);
```

**OpenCL C:**

```c
__kernel void vadd(__global const float* a,
                   __global const float* b,
                   __global float* c,
                   const int n)
{
    int i = get_global_id(0);
    if (i < n) c[i] = a[i] + b[i];
}
```

```c
/* host: OpenCL takes the TOTAL number of threads, not the number of workgroups */
size_t local  = 256;
size_t global = ((n + local - 1) / local) * local;
clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &global, &local, 0, NULL, NULL);
```

**SYCL:** the lambda in the `parallel_for` of Section 4.2 is the kernel.

**GLSL compute shader for Vulkan:**

```glsl
#version 450
layout(local_size_x = 256) in;                       // workgroup size, fixed in the shader

layout(std430, set = 0, binding = 0) readonly  buffer BufA { float a[]; };
layout(std430, set = 0, binding = 1) readonly  buffer BufB { float b[]; };
layout(std430, set = 0, binding = 2) writeonly buffer BufC { float c[]; };
layout(push_constant) uniform Params { uint n; } p;

void main() {
    uint i = gl_GlobalInvocationID.x;   // = gl_WorkGroupID.x * 256 + gl_LocalInvocationID.x
    if (i < p.n) c[i] = a[i] + b[i];
}
// host: vkCmdDispatch(cmd, (n + 255) / 256, 1, 1);
```

**HLSL compute shader for Direct3D 12:**

```hlsl
StructuredBuffer<float>   a : register(t0);
StructuredBuffer<float>   b : register(t1);
RWStructuredBuffer<float> c : register(u0);
cbuffer Params : register(b0) { uint n; };

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x < n) c[id.x] = a[id.x] + b[id.x];
}
// host: cmdList->Dispatch((n + 255) / 256, 1, 1);
```

**Metal Shading Language:**

```metal
#include <metal_stdlib>
using namespace metal;

kernel void vadd(device const float* a [[buffer(0)]],
                 device const float* b [[buffer(1)]],
                 device float*       c [[buffer(2)]],
                 constant uint&      n [[buffer(3)]],
                 uint i [[thread_position_in_grid]])
{
    if (i < n) c[i] = a[i] + b[i];
}
```

```swift
// host (Swift): number of threadgroups and threads per threadgroup
let groups   = MTLSize(width: (n + 255) / 256, height: 1, depth: 1)
let perGroup = MTLSize(width: 256, height: 1, depth: 1)
encoder.dispatchThreadgroups(groups, threadsPerThreadgroup: perGroup)
```

**WGSL for WebGPU:**

```wgsl
@group(0) @binding(0) var<storage, read>       a : array<f32>;
@group(0) @binding(1) var<storage, read>       b : array<f32>;
@group(0) @binding(2) var<storage, read_write> c : array<f32>;
@group(0) @binding(3) var<uniform>             n : u32;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let i = gid.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}
// host (JavaScript): pass.dispatchWorkgroups(Math.ceil(n / 256));
```

Three differences are worth noticing, because they affect how a driver and hardware must be built:

- **Who fixes the workgroup size.** CUDA, HIP, OpenCL, SYCL and Metal choose it at launch time. GLSL, HLSL and WGSL bake it into the shader (`local_size_x`, `numthreads`, `@workgroup_size`), so the compiler knows it when it allocates registers and shared memory. (Vulkan can still change it at pipeline-creation time through specialization constants.)
- **What the launch counts.** CUDA, HIP, Vulkan, Direct3D, WebGPU and Metal's `dispatchThreadgroups` take the number of *workgroups*. OpenCL, SYCL's `nd_range` and Metal's `dispatchThreads` take the total number of *threads*. Both describe the same grid.
- **How arguments arrive.** CUDA-style APIs pass arguments like a function call. Graphics-family APIs bind buffers to numbered slots (descriptor sets, root signatures, `[[buffer(n)]]`, `@group/@binding`). Either way the hardware ends up with a small block of pointers and constants it can read; Ember uses exactly that, an argument block in memory (Section 4.9).

None of these source languages is what the GPU executes. Each goes through a compiler, often in two stages: first to a portable intermediate form, then, usually inside the driver, to the vendor's native instruction set.

```mermaid
flowchart LR
    CU["CUDA C++"] --> PTX["PTX<br/>(virtual ISA)"] --> SASS["NVIDIA native ISA"]
    HIP["HIP C++"] --> LLVM["LLVM IR"] --> AMD["AMD native ISA"]
    CL["OpenCL C / SYCL"] --> SPV["SPIR-V"]
    GLSL["GLSL / HLSL<br/>(Vulkan)"] --> SPV
    SPV --> DRV["driver compiler"] --> NAT["vendor native ISA"]
    HLSL["HLSL<br/>(Direct3D)"] --> DXIL["DXIL"] --> DRV
    MSL["Metal SL"] --> AIR["AIR"] --> APL["Apple GPU ISA"]
    WGSL["WGSL"] --> BR["browser translates to<br/>SPIR-V, MSL or HLSL"]
```

*Figure 4.4: Typical compilation paths from kernel language to native machine code (simplified; most toolchains offer more than one route).*

[Chapter 8](08-instruction-set-architecture.md) explains why this two-stage design exists: a portable intermediate form lets vendors change their native ISA every generation without breaking shipped programs.

Graphics shaders use the same machinery with one change: nobody writes the launch. When a draw call is issued, the hardware itself creates one thread per vertex, and later one thread per pixel (grouped in 2 × 2 *quads*), and packs them into warps. Vertex and pixel shaders are kernels whose grid is built by fixed-function hardware. Part V, starting with [Chapter 17](17-graphics-pipeline.md), covers that path.

## 4.6 Memory spaces

The hierarchy of threads comes with a matching hierarchy of memory, ordered by who can see it.

![Figure 4.5: Memory spaces by scope, with their names in each API](images/ch04-memory-spaces.svg)

*Figure 4.5: Registers are private to a thread, shared memory is shared by one workgroup, global memory is visible to the whole grid (and to later kernels and the host).*

- **Registers** (OpenCL: *private memory*; Metal: *thread* address space). Each thread's local variables. They live in the compute unit's register file, the fastest storage on the chip. [Chapter 10](10-register-file-design.md) explains why GPUs have enormous register files (hundreds of KiB per compute unit).
- **Shared memory** (AMD: *LDS*, Local Data Share; Intel: *SLM*, shared local memory; Metal: *threadgroup memory*; OpenCL: *local memory*; GLSL: `shared`; WGSL: `var<workgroup>`). A software-managed on-chip memory, typically tens of KiB per compute unit, split among the workgroups running there. It starts uninitialized for each workgroup and disappears when the workgroup ends. [Chapter 12](12-shared-memory-and-caches.md) covers how it is built.
- **Global memory** (Metal: *device* memory; Vulkan: *storage buffers*). The large off-chip DRAM, cached on the way. Everything the host allocates lives here, and it persists across kernel launches.
- **Constant memory** (CUDA `__constant__`, OpenCL `__constant`, Metal `constant`, uniform buffers in graphics APIs). Read-only data that every thread reads, such as `n` in the examples above. Hardware often gives it a small dedicated cache that is fast when all lanes of a warp read the same address.

**A naming trap.** OpenCL's "local memory" is shared memory: fast, on-chip, per-workgroup. CUDA's "local memory" is something completely different: per-thread storage that lives in off-chip DRAM (cached), used when the compiler runs out of registers and has to *spill* variables, or for per-thread arrays it cannot keep in registers. One is the fastest memory a programmer controls and the other is among the slowest. When reading any document, check which "local" it means. This book uses *shared memory* for the first and *spill memory* for the second.

The model also says who may see whose writes and when, which is the subject of memory consistency ([Chapter 16](16-synchronization-and-consistency.md)). For now, two rules cover most kernels: threads of one workgroup see each other's shared-memory writes after a barrier, and the host sees a kernel's global-memory writes after it synchronizes with the kernel's completion.

## 4.7 Cooperation inside a workgroup

The barrier is what turns a workgroup from a bag of threads into a team. The classic use is a two-phase computation through shared memory: every thread writes something, all wait, then every thread reads what others wrote. The barrier goes by many names:

| API | Workgroup barrier |
|---|---|
| CUDA / HIP | `__syncthreads()` |
| OpenCL C | `barrier(CLK_LOCAL_MEM_FENCE)` |
| SYCL | `sycl::group_barrier(it.get_group())` |
| GLSL | `barrier()` |
| HLSL | `GroupMemoryBarrierWithGroupSync()` |
| Metal | `threadgroup_barrier(mem_flags::mem_threadgroup)` |
| WGSL | `workgroupBarrier()` |

As an example, here is the core of a sum of 256 values by one workgroup of 256 threads, written in neutral pseudo-code:

```c
shared float s[256];
s[lid] = x[gid];                       // phase 1: each thread loads one value
barrier();
for (int stride = 128; stride > 0; stride /= 2) {
    if (lid < stride) s[lid] += s[lid + stride];   // pairwise adds
    barrier();                          // wait before the next round reads the results
}
if (lid == 0) out[wgid] = s[0];         // one partial sum per workgroup
```

After 8 rounds (log₂ 256), `s[0]` holds the sum. Note that the barrier sits *outside* the `if`. Every thread of the workgroup must reach every barrier; a barrier that only some threads reach can hang the workgroup. [Chapter 5](05-simt-execution.md) shows why the hardware imposes that rule, and [Chapter 16](16-synchronization-and-consistency.md) covers barriers and atomics in depth. The partial sums from different workgroups are combined by a second kernel launch or with atomic additions, never by having one workgroup wait for another.

## 4.8 The terminology map

You now have every concept in the model. Here is how each vendor names them. This book uses the generic term in the first column; [Appendix A](appendix-a-glossary.md) repeats the table with more entries.

| Generic term (this book) | NVIDIA / CUDA | AMD | Intel | Apple / Metal | OpenCL | Vulkan / SPIR-V |
|---|---|---|---|---|---|---|
| thread | thread | work-item | work-item | thread | work-item | invocation |
| lane (one SIMD slot) | lane | lane | channel | lane / SIMD lane | — | — |
| warp (threads executed in lockstep) | warp | wavefront (wave) | sub-group (EU thread in hardware) | SIMD-group | sub-group | subgroup |
| workgroup | thread block (CTA) | workgroup | work-group | threadgroup | work-group | workgroup |
| grid (all workgroups of one launch) | grid | grid / NDRange | NDRange | grid | NDRange | dispatch |
| compute unit (generic hardware core) | Streaming Multiprocessor (SM) | Compute Unit (CU) / WGP | Xe-core (older: subslice of EUs) | GPU core | compute unit | — |
| shared memory | shared memory | LDS (Local Data Share) | SLM (shared local memory) | threadgroup memory | local memory | shared / Workgroup storage |
| global memory | global memory | global memory | global memory | device memory | global memory | storage buffer |
| kernel (compute) / shader (graphics) | kernel | kernel | kernel | kernel / function | kernel | shader |

Direct3D and WebGPU, which the table leaves out, use: *thread* and *invocation*; *wave* (HLSL) and *subgroup* (WGSL); *thread group* and *workgroup*; *groupshared* memory and the *workgroup* address space; *compute shader* for the kernel. "CTA" stands for *cooperative thread array*, NVIDIA's hardware name for a thread block. AMD's *WGP* (workgroup processor, in RDNA) pairs two compute units.

## 4.9 Design Notes for Ember

Ember implements this model with as little machinery as possible.

- **Hierarchy.** Warps are 8 threads wide. A workgroup has 8 to 64 threads, a multiple of 8, so it is 1 to 8 warps. The grid is one-dimensional: workgroups 0 to NUM_WG − 1. There are no 2D or 3D built-ins; a 2D kernel computes x and y from the linear index, which is a shift and a mask when the width is a power of two (v1 has no integer divide).
- **Built-in values.** A thread reads its IDs with `S2R`: `%tid` (local id), `%ntid` (workgroup size), `%wgid` (workgroup id), `%nwg` (number of workgroups), plus `%lane` and `%warp`.
- **Arguments.** There is no binding model. The host writes the kernel's arguments as consecutive 32-bit words in DRAM and puts their address in the ARGS_PTR register; the kernel reads it with `S2R rd, %args`.
- **Host steps.** Allocation is the host's own bookkeeping of DRAM addresses. The host writes input data and the kernel's machine code into DRAM through the AXI interface, sets KERNEL_PC, ARGS_PTR, NUM_WG and WG_SIZE, writes START to CTRL, and polls STATUS until DONE (or ERROR) is set. A WG_SIZE outside 8–64 or not a multiple of 8 is a bad launch configuration (ERROR_CODE 4). There is no queue: one kernel at a time. [Chapter 31](31-software-for-our-gpu.md) wraps these steps in `ember_rt.py`.
- **Memory spaces.** 32 registers per thread, 16 KiB of shared memory per core (`LDS`/`STS`), global memory (`LDW`/`STW`, `ATOMADD`). There is no separate per-thread spill space.
- **Independence.** The dispatcher hands workgroups to idle cores one at a time and v1 runs one workgroup per core, so at most 4 workgroups are resident. A workgroup that waits for a later one would hang, exactly as Section 4.3.4 warns.

The reference vector-add kernel shows the model in Ember assembly. Compare its first four instructions with the CUDA line `blockIdx.x * blockDim.x + threadIdx.x`:

```asm
; vadd: C[i] = A[i] + B[i] for i < n        args = [A, B, C, n]
        S2R   r1, %wgid
        S2R   r2, %ntid
        S2R   r3, %tid
        MAD   r4, r1, r2, r3        ; i = wgid * ntid + tid
        S2R   r5, %args
        LDW   r6, 12(r5)            ; n
        SLT   r7, r4, r6            ; r7 = (i < n)
        SSY   done
        BZ    r7, skip              ; lanes with i >= n skip the body
        LDW   r8, 0(r5)             ; A
        LDW   r9, 4(r5)             ; B
        LDW   r10, 8(r5)            ; C
        SHLI  r11, r4, 2            ; byte offset = i * 4
        ADD   r12, r8, r11
        LDW   r13, 0(r12)           ; A[i]
        ADD   r12, r9, r11
        LDW   r14, 0(r12)           ; B[i]
        FADD  r15, r13, r14
        ADD   r12, r10, r11
        STW   r15, 0(r12)           ; C[i] = A[i] + B[i]
        SYNC
skip:   SYNC
done:   EXIT
```

The `SSY`/`BZ`/`SYNC` lines are the bounds check, compiled into Ember's divergence instructions; [Chapter 5](05-simt-execution.md) explains them line by line.

## Key Takeaways

- A kernel is the body of a parallel loop; the launch replaces the loop and creates one thread per element.
- The host allocates, copies, launches, synchronizes and copies back. Launches are asynchronous and queued in order.
- Threads form warps (hardware, lockstep), workgroups (programmer-chosen, same compute unit, shared memory and barriers) and grids (independent workgroups, any order).
- Each thread computes global id = workgroup id × workgroup size + local id, and must check it against n because grids are rounded up to whole workgroups.
- Workgroups must never wait for each other; that independence is what lets one kernel scale from 4 to 100+ compute units.
- CUDA, HIP, OpenCL, SYCL, GLSL, HLSL, Metal and WGSL express the same model; they differ in syntax, in how arguments are bound and in whether the launch counts workgroups or threads.
- OpenCL "local memory" is shared memory; CUDA "local memory" is per-thread spill space in DRAM.

## Check Your Understanding

1. A kernel processes n = 5,000 elements with workgroups of 128 threads. How many workgroups do you launch, how many threads run, and how many fail the bounds check?
   <details><summary>Answer</summary>

   ⌈5,000 / 128⌉ = 40 workgroups (39 would cover only 4,992). That is 40 × 128 = 5,120 threads, of which 5,120 − 5,000 = 120 fail `i < n` and do nothing.

   </details>

2. A thread has workgroup id 37, local id 19, and the workgroup size is 64. What is its global id? Which warp of its workgroup is it in if warps are 32 wide, and which lane?
   <details><summary>Answer</summary>

   Global id = 37 × 64 + 19 = 2,387. Within the workgroup, local id 19 is in warp 19 / 32 = 0 (integer division), lane 19 % 32 = 19.

   </details>

3. Why can't a workgroup safely spin-wait on a flag written by another workgroup of the same launch, while threads inside one workgroup can safely wait for each other at a barrier?
   <details><summary>Answer</summary>

   All threads of one workgroup are guaranteed to be resident on the same compute unit at the same time, so every thread that the barrier waits for will eventually run and arrive. Different workgroups have no such guarantee: if the waiting workgroup holds a slot and the GPU has no free slot for the writer, the writer never starts and the waiter spins forever.

   </details>

4. You choose a workgroup of 48 threads on a GPU with 32-wide warps. What fraction of lanes is wasted, and what would you choose instead?
   <details><summary>Answer</summary>

   48 threads need 2 warps = 64 lanes, so 16 of 64 lanes (25%) are idle for the whole life of the workgroup. Choose a multiple of 32, such as 32, 64 or 128.

   </details>

5. A colleague's OpenCL kernel is "slow because it uses too much local memory", and a CUDA profiler reports that your kernel "uses local memory". Are these the same problem?
   <details><summary>Answer</summary>

   No. In OpenCL, local memory is on-chip shared memory; using too much of it limits how many workgroups fit on a compute unit ([Chapter 6](06-latency-hiding-and-scheduling.md)). In CUDA, local memory is per-thread spill space in DRAM; it appears when the kernel needs more registers than it has, and its cost is extra memory traffic.

   </details>

6. In CUDA you launch `k<<<100, 256>>>`. Write the equivalent OpenCL global and local sizes, and the Vulkan `vkCmdDispatch` arguments (assume the shader declares `local_size_x = 256`).
   <details><summary>Answer</summary>

   OpenCL counts threads: global = 100 × 256 = 25,600, local = 256. Vulkan counts workgroups: `vkCmdDispatch(cmd, 100, 1, 1)`.

   </details>

## Further Reading

- David B. Kirk, Wen-mei W. Hwu and Izzat El Hajj, *Programming Massively Parallel Processors: A Hands-on Approach*, 4th edition, Morgan Kaufmann, 2022. The standard textbook on the GPU programming model, with CUDA examples.
- John Nickolls, Ian Buck, Michael Garland and Kevin Skadron, "Scalable Parallel Programming with CUDA," *ACM Queue*, 2008. The original explanation of the grid, block and thread model and why it scales.
- Khronos Group, *The OpenCL Specification* and *SYCL 2020 Specification*. The definitions of NDRange, work-groups and sub-groups.
- Khronos Group, *Vulkan Specification* (chapter on dispatching commands); Apple, *Metal Shading Language Specification*; W3C, *WebGPU* and *WGSL* specifications.

---

[← Previous: Hardware Foundations Refresher](03-hardware-foundations.md) · [Index](README.md) · [Next: SIMT Execution →](05-simt-execution.md)
