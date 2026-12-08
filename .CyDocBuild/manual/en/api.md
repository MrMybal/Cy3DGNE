---
id: api
title: Public API map
description: Find the public headers, parameters, return values and model format.
section: Reference
parent: integration
order: 5
revision: 2
---

## CPU enhancement {#cpu}

Include `cy3dgne/core/session_cpu.hpp`. The namespace is `cy3dgne`.

```cpp
Status CpuEnhancerSession::setModel(uint32_t slot, Cy3dgneModel model);
Status CpuEnhancerSession::enhance(
    const GbufferView& gbuf, std::span<Float4> outputHDR,
    const EnhanceParams& params,
    cynnl::CpuPrecisionMode cpuPrecision = cynnl::CpuPrecisionMode::Fp32);
void CpuEnhancerSession::resetHistory() noexcept;
```

`slot` is 0–7. `setModel` transfers a model into the session. `enhance` validates
the input/output views and computes a frame; check `Status::ok()` and handle
`message` on failure. `takeModel` removes a model and returns an optional value;
`hasModel` and `model` inspect a slot. The last pyramid and raw/stabilized
residuals are available through the session's inspection accessors.

## Vulkan recording {#vulkan}

Include `cy3dgne/vk/session_vk.hpp`; use namespace `cy3dgne::vk`.

```cpp
static Result<VkEnhancerSession> VkEnhancerSession::create(
    const cynnl::vk::VkContext& ctx, const VkEnhancerCreateInfo& info);
Result<uint64_t> VkEnhancerSession::prepareModel(uint32_t slot, const Cy3dgneModel& model);
Status VkEnhancerSession::recordLoadModel(
    VkCommandBuffer cmd, uint32_t slot, const Cy3dgneModel& model,
    const cynnl::vk::StagingRange& staging);
Status VkEnhancerSession::recordEnhance(
    VkCommandBuffer cmd, const VkGbufferViews& gbuf, BufferSlice outputHDR,
    const EnhanceParams& params, const VkEnhanceTimestamps* timestamps = nullptr);
```

`ctx` refers to the host Vulkan context. `cmd` belongs to the host; `gbuf` and
`outputHDR` contain storage-buffer slices. The optional timestamps use a CyNNL
profiler and a base query index. Recording returns `Status` and does not submit.

Separate recording methods are `recordBuildGbufferPyramid`,
`recordPredictResiduals`, `recordTemporalStabilizeResiduals` and
`recordCompositeEnhanced`, in that order. GPU distillation helpers include
`recordExtractFeatures` and `recordComputePseudoTargets`; build the matching
pyramid first. Follow the [lifetime and barriers contract](doc:integration#vulkan-session).

## Distillation {#training}

Include `cy3dgne/train/distiller.hpp`; link `cy3dgne::train`.

```cpp
Result<DistillReport> distillModel(
    const DistillConfig& cfg,
    const std::vector<SceneFrame>* precomputedFrames = nullptr);
```

`cfg` selects backend, preset, look, resolution, teacher samples, views,
optimizer steps, learning rate, seed, residual bounds and loss. A null frame
pointer renders the demonstration scene. Otherwise, each `SceneFrame` supplies
the input G-buffer and a matching teacher HDR image. Use `validateDistillConfig`
and `validateTrainingFrames` to diagnose invalid inputs. `distillOnCpu` and
`distillOnGpu` request an explicit path. A successful `DistillReport` contains
the model, quality measures, losses, elapsed time and active backend name.

## Model files {#models}

Include `cy3dgne/core/model.hpp`. `Cy3dgneModel::load(path)` returns
`Result<Cy3dgneModel>`; `model.save(path)` returns `Status`. In-memory alternatives
are `serializeModel` and `deserializeModel`. Check every result before use.

The `.cy3dgne` format version is 1, distinct from the library version. It has a
64-byte header (`CY3DGNE\0`), CRC32 checks and 64-byte-aligned sections: `META`
for model identity and dimensions, `BNDS` for bounds, `METR` for metrics and
`CNNL` for the embedded network. Use the public loader rather than assuming a
raw structure dump is a valid file.
