# Cy3DGNE build manifest

What an engine that compiles Cy3DGNE's sources itself (Cyngine does: it does not read Cy3DGNE's
CMake) needs to know. Kept up to date with every change of the build; this one describes
**Cy3DGNE 0.1.0 on CyNNL 0.4.0**. French version: `BuildManifest.fr.md`.

## Libraries and sources

| Library | Sources | Needs |
|---|---|---|
| `cy3dgne_core` | `src/core/residual.cpp`, `pyramid.cpp`, `loss.cpp`, `temporal.cpp`, `model.cpp`, `session_cpu.cpp`, `scene.cpp` | `cynnl_core` (CyNNL 0.4.0); C++20 standard library |
| `cy3dgne_vk` | `src/vk/session_vk.cpp`, `src/vk/shader_programs.cpp` | `cy3dgne_core`, `cynnl_vk`; the SPIR-V of section 3 |
| `cy3dgne_train` (tools only) | `src/train/distiller_cpu.cpp`, `src/train/distiller_gpu.cpp` (the latter with Vulkan only) | `cy3dgne_core`, `cy3dgne_vk`; `distiller_gpu.cpp` (offline distillation) creates its own `VkInstance` / `VkDevice`: keep it out of the runtime the engine ships |
| `cy3dgne-train` (tool) | `src/train/cli_main.cpp` | `cy3dgne_train` |

Include directory: `include/`. `src/vk/shader_programs.cpp` also includes `src/vk/programs.inc`
(same folder) and, when SPIR-V is embedded, the generated `cy3dgne_builtin_spirv.hpp` (section 2).
No other file is generated.

Runtime for the engine: `cy3dgne_core` + `cy3dgne_vk`. `scene.cpp` (the procedural showcase scene and
the quality metrics) is only used by tools, tests and benchmarks; it has no state and no Vulkan, so
it may stay in `cy3dgne_core` or move to the tool side.

Tests: `tests/cpu/*.cpp` (`cy3dgne-tests-cpu`, 12 cases, no GPU) and `tests/vulkan/*.cpp`
(`cy3dgne-tests-vulkan`, 7 cases; needs a Vulkan device and CyNNL's `cynnl_vk_headless`).
Benchmarks: `bench/` (optional).

## 1. Files compiled with options of their own

None. No SIMD kernel, no C source, nothing excluded per platform.

## 2. Definitions

| Definition | Where | Value |
|---|---|---|
| `CY3DGNE_EMBEDDED_SPIRV` | `src/vk/shader_programs.cpp` only | `0` (default when undefined): the host gives the SPIR-V (`cy3dgne::vk::SpirvLibrary`, `VkEnhancerCreateInfo::shaderSource` or `ExternalVkContext::shaderSource`). `1`: Cy3DGNE's CMake embeds every program (generated `<name>_spv.hpp` headers and `cy3dgne_builtin_spirv.hpp`, not needed by the engine) |
| `CY3DGNE_HAS_VULKAN` | public of `cy3dgne_train` | `1` when `distiller_gpu.cpp` is compiled, `0` otherwise |
| `NOMINMAX`, `_CRT_SECURE_NO_WARNINGS` | Windows, Cy3DGNE's own sources | always (private) |
| `CYNGINE_BUILD_<TIER>`, `CYNGINE_ASSERTS`, `NDEBUG` | set by the engine | Cy3DGNE reads none of them; `assert` follows `NDEBUG` |

Cy3DGNE has no trace macro (`CYINSIGHTLIB_ENABLED` changes nothing) and no `#pragma warning`.
Everything else comes from CyNNL (`VK_NO_PROTOTYPES`, volk), see CyNNL's `docs/BuildManifest.md`.

## 3. Shader programs

Compiled at build time by `slangc` 2026.23.1; nothing is compiled at run time. The list lives in
`src/vk/programs.inc` (`cy3dgne::vk::spirvPrograms()` gives it at run time, with CyNNL's record type
`cynnl::vk::SpirvProgramInfo`). Every program:

```
slangc shaders/kernels/<source> -target spirv -stage compute -entry <entry point>
       -profile spirv_1_6 [-capability <c>]... [-D<define>]...
       -fvk-use-entrypoint-name -emit-spirv-directly -O2
       -I shaders/public -I shaders/kernels -I <CyNNL>/shaders/public -o <name>.spv
```

Every name starts with `cy3dgne_`, so one host `IShaderBinarySource` can serve CyNNL's programs and
Cy3DGNE's. The session looks a program up in `VkEnhancerCreateInfo::shaderSource`, then in the
context's `ExternalVkContext::shaderSource`, then in the embedded copy; a missing required program
fails `VkEnhancerSession::create` with its name, a missing optional one (DP4a, CoopMat, CoopVec)
disables that backend. Load them from a folder with
`cy3dgne::vk::SpirvLibrary::loadDirectory(dir, /*requireAll=*/true)` or from memory with `add` /
`addBytes`. The offline tools take a folder too: `DistillConfig::spirvDirectory`, `cy3dgne-train
--spirv-dir <dir>`. Every SPIR-V is checked (`cynnl::vk::validateSpirv`) before it becomes a pipeline;
pipelines use the context's pipeline cache (`ExternalVkContext::pipelineCache`).

| SPIR-V | Source (`shaders/kernels/`) | Entry point | Options | Needed |
|---|---|---|---|---|
| `cy3dgne_pyramid_level0.spv` | `pyramid_build.slang` | `mainPyramidLevel0` | — | always |
| `cy3dgne_pyramid_level1.spv` | `pyramid_build.slang` | `mainPyramidLevel1` | — | always |
| `cy3dgne_pyramid_downsample.spv` | `pyramid_build.slang` | `mainPyramidDownsample` | `-DCY3DGNE_PYR_DOWNSAMPLE=1` | always |
| `cy3dgne_predict_fp16.spv` | `predict_residuals.slang` | `mainPredictResidualsFp16` | `-DCY3DGNE_MODE_FP16=1` | always (path without cooperative vectors) |
| `cy3dgne_predict_dp4a.spv` | `predict_residuals.slang` | `mainPredictResidualsDp4a` | `-capability sm_6_4` `-DCY3DGNE_MODE_DP4A=1` | DP4a backend |
| `cy3dgne_predict_dp4a48_w16.spv` | `predict_residuals.slang` | `mainPredictResidualsDp4a48` | `-capability sm_6_4` `-DCY3DGNE_MODE_DP4A=1` `-DCY3DGNE_DP4A_W=16` | DP4a, hidden width 16 |
| `cy3dgne_predict_dp4a48_w32.spv` | `predict_residuals.slang` | `mainPredictResidualsDp4a48` | `-capability sm_6_4` `-DCY3DGNE_MODE_DP4A=1` `-DCY3DGNE_DP4A_W=32` | DP4a, hidden width 32 |
| `cy3dgne_predict_dp4a48_w64.spv` | `predict_residuals.slang` | `mainPredictResidualsDp4a48` | `-capability sm_6_4` `-DCY3DGNE_MODE_DP4A=1` `-DCY3DGNE_DP4A_W=64` | DP4a, hidden width 64 |
| `cy3dgne_predict_coopmat.spv` | `predict_residuals.slang` | `mainPredictResidualsCoopMat` | `-capability spvCooperativeMatrixKHR` `-DCY3DGNE_ENABLE_COOPMAT=1` | CoopMat backend (subgroup size 32) |
| `cy3dgne_predict_coopvec.spv` | `predict_residuals.slang` | `mainPredictResidualsCoopVec` | `-capability spvCooperativeVectorNV` `-DCY3DGNE_ENABLE_COOPVEC=1` | CoopVec backend |
| `cy3dgne_predict_analytical.spv` | `predict_residuals.slang` | `mainPredictResidualsAnalytical` | `-DCY3DGNE_MODE_ANALYTICAL=1` | always |
| `cy3dgne_extract_features.spv` | `predict_residuals.slang` | `mainExtractFeaturesOnly` | `-DCY3DGNE_MODE_EXTRACT=1` | always |
| `cy3dgne_blend_residuals.spv` | `predict_residuals.slang` | `mainBlendResiduals` | `-DCY3DGNE_MODE_BLEND=1` | always |
| `cy3dgne_temporal_stabilize.spv` | `temporal_stabilize.slang` | `mainTemporalStabilize` | — | always |
| `cy3dgne_composite_enhanced.spv` | `composite_enhanced.slang` | `mainCompositeEnhanced` | — | always |
| `cy3dgne_train_pseudo_targets.spv` | `train_pseudo_targets.slang` | `mainComputePseudoTargets` | — | always |

The kernels import CyNNL's public modules (`import cynnl;` and the inline evaluators), hence
`-I <CyNNL>/shaders/public`; the SPIR-V must be rebuilt when CyNNL's public modules change.

### Two paths

The backend is chosen from what the device has **enabled** (`VkContext` capabilities), never from
the vendor: `Auto` = CoopVec > CoopMat > DP4a > FP16. The host forces the path without cooperative
vectors by not enabling the extension, or with `EnhanceParams::backend` / `VkEnhancerCreateInfo::
defaultBackend` (`GpuCoopMat`, `GpuDp4a`, `GpuFp16`); `VkEnhancerSession::resolveBackend(requested,
slot)` says which one runs. A `.cy3dgne` model loads on every path (same file). Tolerances against
the CPU reference are in `tests/vulkan/test_vk_parity.cpp`.

### Public module (imported by host shaders)

`shaders/public/cy3dgne.slang` (`import cy3dgne;`): constants, residual packets, feature
extraction and composite formulas. Add `shaders/public` and `<CyNNL>/shaders/public` to the host's
`-I`. It declares no global binding (every value is a parameter) and compiles when imported with
Cyveyl's options (`-profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name`). Its
functions take depth in meters: a host shader scales its own depth first (Cyngine: `* 0.01`).

## 4. System libraries

None of Cy3DGNE's own; CyNNL's (Linux: `pthread`, `dl`).

## 5. Dependencies

CyNNL **0.4.0** (`cynnl_core`, `cynnl_vk`; checked at compile time by
`static_assert(CYNNL_VERSION >= 400)` in `cy3dgne/core/types.hpp`). No other Cy* library.
Third-party code, in `third_party/` with its licence (see `third_party/README.md`): doctest 2.4.11
(tests only). Configuring downloads nothing (`FETCHCONTENT_FULLY_DISCONNECTED=ON` works).

## 6. Unity (grouped) builds

Supported: `cy3dgne_core` and `cy3dgne_vk` build with `CMAKE_UNITY_BUILD=ON` (checked with Clang
23.1.7 on Windows, Development tier). No source needs to stay alone.

## Engine conditions (what the code follows)

- **Threads**: none. Cy3DGNE creates no thread; its CPU path runs on the caller's thread (CyNNL's
  CPU evaluation may use CyNNL's executor or pool, see CyNNL's manifest).
- **No submission, no wait** in the per-frame path: every `record…` call records into the host's
  command buffer. Model loading has a two-step form, `prepareModel` (creates the GPU objects,
  returns the staging size) then `recordLoadModel(cmd, slot, model, staging)` (records the copies
  and the barrier to the compute kernels). `loadModel(queue, cmdPool, …)` is the synchronous form
  for tools and tests.
- **Units**: depth is in host units, `VkGbufferViews::depthToMeters` (and
  `GbufferView::depthToMeters`) converts it (Cyngine: `0.01`). The other conventions (view-space
  normals, `mv = prevUV - currUV` in UV units, material classes) are written in
  `cy3dgne/vk/session_vk.hpp`.
- **Memory**: nothing is kept after the session is destroyed (no singleton, no static container).
  GPU memory per session: `VkEnhancerSession::allocatedDeviceMemoryBytes()` (plus each model's
  `VkNetwork`, see CyNNL); models replaced while frames are in flight are released
  `maxFramesInFlight` frames later.
- **Determinism**: the session only runs inference (`VkNetwork` created with
  `enableTraining = false`, weights frozen); the output of a frame depends on its inputs and on the
  temporal history, which `resetHistory()` clears.
- **Vulkan**: the engine's headers and volk replace CyNNL's (see CyNNL's manifest). Vulkan 1.3.

## Checking a build with the engine's toolchain

`python scripts/validate_cyngine.py` builds and tests the four tiers (Debug, Development, Test,
Shipping) with the engine's Clang 23.1.7, CMake, Ninja, slangc and toolchain file, and the engine's
options (`CY3DGNE_CYNGINE_TIER` sets `CY3DGNE_CYNGINE_STRICT` here and `CYNNL_CYNGINE_STRICT` for
the CyNNL it builds: `/W4 /WX`, `/utf-8 /EHsc /Zi`, `-ffp-contract=off -fno-fast-math`, `/MD`,
`_ITERATOR_DEBUG_LEVEL=0`, position-independent code; `-Wall -Wextra -Wpedantic -Werror`,
`-fuse-ld=lld`, static libstdc++ on Linux). `--wsl` runs the same on Linux from Windows;
`--no-embed-spirv` builds with `CY3DGNE_EMBED_SPIRV=OFF` (the tests then load the build's SPIR-V
files).
