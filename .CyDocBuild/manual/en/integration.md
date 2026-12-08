---
id: integration
title: Integrate a renderer
description: Supply the G-buffer, run a session and manage Vulkan synchronization.
section: Manual
parent: overview
order: 2
revision: 2
---

## Link the library {#link}

Add Cy3DGNE as a CMake subdirectory and link `cy3dgne::core` for CPU use,
`cy3dgne::vk` for Vulkan, or `cy3dgne::train` for distillation. Set options before
`add_subdirectory`; disable tests and benchmarks when embedding the library.
CyNNL is consumed directly, without copying its sources into Cy3DGNE.

```cmake
set(CY3DGNE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(CY3DGNE_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
set(CY3DGNE_ENABLE_VULKAN OFF CACHE BOOL "" FORCE)
add_subdirectory(external/Cy3DGNE)
target_link_libraries(my_renderer PRIVATE cy3dgne::core)
```

Set `CYNNL_DIR` to the matching checkout if it is not adjacent to Cy3DGNE.
Alternatively, `CY3DGNE_USE_INSTALLED_CYNNL=ON` uses
`find_package(CyNNL 0.4 CONFIG REQUIRED)`.

## Supply the input buffers {#buffers}

`GbufferView` is a non-owning view of row-major arrays. Each array must contain
exactly `width * height` entries and remain alive for the CPU call.

| Field | Element and meaning |
| --- | --- |
| `baseColorHDR` | `Float4`: linear HDR RGB; alpha is the geometry validity mask |
| `albedoRoughness` | `Float4`: linear albedo RGB and roughness in [0,1] |
| `normalMetallic` | `Float4`: unit view-space normal XYZ (only the absolute z, the facing ratio, and neighbour differences are used) and metallic in [0,1] |
| `depth` | `float`: linear view-space depth in host units; `depthToMeters` converts it |
| `motionVectors` | `Float2`: previous UV minus current UV, in normalized UV units |
| `materialClassId` | `uint32_t`: Dielectric=0, Metal=1, Skin=2, Foliage=3, Fabric=4 |

Models are trained on depth in meters. Set `depthToMeters` to the size of one
host depth unit in meters: 1 for meters (the default), 0.01 for centimetres.
The same field exists on `VkGbufferViews`. Provide consistent spaces and units
across frames. Skin and Foliage enable the
SSS residual; other classes receive zero SSS residual. Output is `Float4` HDR
with the same pixel count.

## CPU session {#cpu-session}

With a valid `GbufferView gbuf` and an output span named `output`:

```cpp
#include "cy3dgne/core/session_cpu.hpp"

cy3dgne::CpuEnhancerSession session;
cy3dgne::EnhanceParams params;
params.backend = cy3dgne::EnhancerBackend::Analytical;
auto status = session.enhance(gbuf, output, params);
if (!status.ok()) {
    // Handle status.message in the host application.
}
```

Load a `.cy3dgne` file with `Cy3dgneModel::load`, check its `Result`, then move
the model into `session.setModel(slot, model)`. Check the returned `Status`.
Select that slot with `params.modelA` and use `Auto` or `CpuRef` for neural
evaluation. See [the controls guide](doc:controls) before enabling blending.

## Vulkan ownership and lifetime {#vulkan-session}

`VkEnhancerSession` uses a CyNNL `VkContext`; the host owns the Vulkan instance,
device and queue. `create(ctx, info)` returns a `Result<VkEnhancerSession>`.
Set maximum dimensions in `VkEnhancerCreateInfo`.

Load a model in two steps, without any submission or wait inside a frame:

1. `prepareModel(slot, model)` creates the model's GPU objects and returns the
   number of staging bytes it needs.
2. `recordLoadModel(cmd, slot, model, staging)` writes the weights into the
   host's mapped staging range, records the copies and a barrier to the compute
   passes, and installs the model for every command recorded afterwards.

Keep the staging range alive until `cmd` completes. Replacing a loaded slot
this way needs frame tracking (`maxFramesInFlight > 0`). Tools and tests can
use the synchronous `loadModel(slot, queue, cmdPool, model)` instead.

The compute programs are compiled to SPIR-V when Cy3DGNE is built. To supply
them yourself, for example from files, load a `cy3dgne::vk::SpirvLibrary` and
set `VkEnhancerCreateInfo::shaderSource`.

Supply `VkGbufferViews` using storage-buffer slices with the same layouts as the
CPU view. Offsets must satisfy `minStorageBufferOffsetAlignment`; buffers must
cover all pixels. Keep resources alive until GPU work completes.

`recordEnhance(cmd, gbuf, outputHDR, params)` records the full pipeline into the
host command buffer. Check every recording `Status`: validation failure records
no commands for that call. The host must make G-buffer writes visible before
compute reads, and add an output barrier from compute shader writes to its
next consumer. Recording does not submit work or wait for completion.

When `maxFramesInFlight > 0`, call `beginFrame(frameIndex)` once per frame after
waiting for work from `frameIndex - maxFramesInFlight`; indices must increase
monotonically. This allows descriptor and replaced-model retirement. Without
frame tracking, replacing a model waits for the queue to become idle.

Call `resetHistory()` after cuts or incompatible input changes. For custom pass
scheduling and signatures, see [the API map](doc:api#vulkan).
