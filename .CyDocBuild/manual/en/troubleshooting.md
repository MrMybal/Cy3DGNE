---
id: troubleshooting
title: Troubleshooting
description: Diagnose configuration, model, input-buffer and GPU selection problems.
section: Manual
parent: overview
order: 6
revision: 1
---

## CyNNL is not found {#dependency}

Check that `CYNNL_DIR` contains CyNNL's CMakeLists.txt and version 0.3 or newer.
The default is `../CyNNL` relative to the project. For installed packages, enable
`CY3DGNE_USE_INSTALLED_CYNNL` and set `CMAKE_PREFIX_PATH` to the installation.
Successful configuration creates `cynnl::core` and the selected Cy3DGNE targets.

## CMake cannot find Ninja or a C++ compiler {#toolchain}

The supplied presets use Ninja. Install it and a C++20 toolchain. On Windows,
open the MSVC x64 developer shell first. `cpu-release` is the smallest path
when you do not need Vulkan or Slang.

## Vulkan uses an unexpected backend {#gpu}

Inspect `resolveBackend(requested, slot)` and the selected device features.
CoopVec, CoopMat and DP4a are optional and depend on both device support and
features enabled by the host. A model may require a lower path than another.
Use the benchmark's `--list-devices` to inspect devices.

For standalone tests and tools using CyNNL's HeadlessHost,
`CYNNL_VK_DEVICE` selects a GPU by name and `CYNNL_VK_DISABLE` can disable paths
such as `coopvec,coopmat,dp4a`. `CYNNL_VK_VALIDATION=1` enables the installed
Khronos validation layer. These variables configure that host, not an external
renderer that owns its own context. Cold pipeline compilation may make first
use much slower than subsequent frames.

## Enhancement fails or looks wrong {#inputs}

Handle each returned status before reading output. Verify pixel counts, slice
alignment, dimensions, material IDs, linear HDR values and normalized normals.
Check that motion vectors use previous UV minus current UV. Turn temporal
stabilization off to isolate history issues; reset history after a camera cut.
For Vulkan, check the host's input/output memory barriers and resource lifetime.

## A model does not load {#model}

Use a `.cy3dgne` file produced by the public writer. Truncated or corrupted
files fail validation. A `.cynnl` file is not interchangeable with the container.
Check `Result::ok()` and display its status message. Do not ignore a load failure
and assume that a requested neural path has a valid model.

## Quality differs on a new view {#quality}

The CLI summary evaluates a training view. Evaluate unseen views and scene
changes independently, and inspect teacher sampling noise. Increase appropriate
training data before increasing network size. Read [metric definitions](doc:training#metrics)
before comparing measurements with other renderers or publications.
