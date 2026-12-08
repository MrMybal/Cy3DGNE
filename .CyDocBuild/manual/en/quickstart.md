---
id: quickstart
title: Build and run
description: Build the CPU tools and produce your first model.
section: Manual
parent: overview
order: 1
revision: 2
---

## Requirements {#requirements}

Use a C++20 compiler, CMake 3.23+, Ninja, and a CyNNL source checkout containing
version 0.4 or newer. Put CyNNL next to Cy3DGNE or pass `-DCYNNL_DIR` when
configuring. The CPU build needs neither Vulkan nor Slang. Tests use the copy
of doctest 2.4.11 in `third_party/`; nothing is downloaded.

On Windows, run from an x64 MSVC developer shell with CMake and Ninja on PATH.
On Linux, use a C++20-capable GCC or Clang toolchain.

## CPU build {#cpu}

From the Cy3DGNE source root:

```sh
cmake --preset cpu-release
cmake --build --preset cpu-release --parallel
ctest --preset cpu-release --output-on-failure
```

If CyNNL is elsewhere, configure with
`cmake --preset cpu-release -DCYNNL_DIR=/path/to/CyNNL` instead.
The output contains the training CLI and CPU test executable.

## First model {#first-model}

```sh
./build/cpu-release/cy3dgne-train --backend cpu --preset tiny --look photoreal --width 48 --height 36 --spp 16 --views 3 --steps 40 --out model.cy3dgne
```

On Windows, use `./build/cpu-release/cy3dgne-train.exe`. The program renders the
included demonstration scene, trains a small model and writes `model.cy3dgne`.
It prints the backend, loss and quality metrics. This short run demonstrates
the workflow; increase samples and training effort for a quality study.

## Optional Vulkan build {#vulkan}

CyNNL supplies the shader compiler integration and Vulkan headers/loader.
Its Vulkan build also needs the Slang toolchain selected by CyNNL. A compatible
Vulkan 1.3 device and driver are required to run the GPU programs.

```sh
cmake --preset vk-release
cmake --build --preset vk-release --parallel
ctest --test-dir build/vk-release --output-on-failure
```

The benchmark lives under `build/vk-release/bench/`. GPU tests live under
`build/vk-release/tests/vulkan/`. These targets require CyNNL's source-provided
`cynnl::vk_headless`; an installed package without that target omits them.
For application integration, follow [the renderer guide](doc:integration).
