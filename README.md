<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/en/overview">Manual (local HTML)</a><br>
      <a href="https://github.com/MrMybal/Cy3DGNE">GitHub</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>Cy 3D-Guided Neural Enhancement</strong><br>
      <sub>C++20 · CPU · Vulkan 1.3 · Slang</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Library license</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Source version</sub><br><a href="VERSION.md"><strong>0.1.0</strong></a><br><strong>SOURCE DISTRIBUTION</strong></p>
      <p><sub>CyNNL 0.4+ · CyDoc 0.2.0</sub></p>
    </td>
  </tr>
</table>

<h1 align="center">Cy3DGNE</h1>

A rendering library for developers who want to enhance an existing HDR image
with compact, G-buffer-guided neural corrections. Cy3DGNE provides a C++20 CPU
reference, an optional Vulkan/Slang runtime and CPU/GPU model distillation.

> **0.1.0 · Source distribution**
>
> Build from source using CyNNL 0.4 or newer. Read the
> [version notes and known limitations](VERSION.md) before integrating.

[![Included scene: raster input, Balanced neural output and path-traced teacher, from left to right](assets/screenshots/demo-comparison.png)](assets/screenshots/demo-comparison.png)

Left to right: raster input, neural enhancement and path-traced teacher, exported
by the real benchmark after ACES tone mapping. The model was trained on this
scene; the image illustrates its fit to that scene.

## How it works

The host supplies HDR color, albedo/roughness, normals/metallicity, linear depth,
motion vectors and material classes. Cy3DGNE builds a four-level pyramid,
extracts 48 features per pixel, predicts 13 bounded residual channels, stabilizes
the residuals over time and composites them over the original HDR image.

Structure and tone have independent controls. Setting both intensities to zero
returns the base image bit for bit. Temporal filtering acts on residuals. The
library does not generate geometry; lighting quality depends on the model,
training data and supplied buffers.

- **CPU and optional Vulkan:** the GPU session records into the host's command
  buffer; the host retains device, queue and synchronization ownership.
- **Small models:** Tiny (2×16), Balanced (2×32), Ultra (3×64), eight model slots
  and live blending between two selected models.
- **Backend selection:** optional CoopVec, CoopMat, DP4a and FP16 paths according
  to enabled device features and model compatibility; analytical mode needs no model.
- **Distillation:** a built-in path-traced demonstration scene, three teacher
  looks and a C++ API accepting custom paired frames.
- **Model container:** versioned `.cy3dgne` files include bounds, metrics and a
  CyNNL payload with CRC32 checks.

Read the [manual](Documentation/Documentation.html#/en/overview) for buffer
conventions, integration, controls, training and the public API. After cloning,
open `Documentation/Documentation.html` locally with the complete `DocData/`
folder beside it. Reading requires no server or Node.js.

---

## Installation

This version provides sources. Use a C++20 compiler, CMake 3.23+, Ninja and
[CyNNL 0.4+](https://github.com/MrMybal/CyNNL) (private repository; access required).
Windows builds use an x64 MSVC
developer shell; Linux builds use a suitable GCC or Clang toolchain. Vulkan
execution additionally needs a compatible Vulkan 1.3 device/driver and the Slang
compiler selected by CyNNL. No CUDA, Python or PyTorch is required by the runtime
or distillation tools.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/Cy3DGNE.git
cd Cy3DGNE
cmake --preset cpu-release
cmake --build --preset cpu-release --parallel
ctest --preset cpu-release --output-on-failure
```

Keep the two checkouts adjacent, or pass `-DCYNNL_DIR=/path/to/CyNNL` when
configuring. Ensure the CyNNL revision contains version 0.4 or newer.

### Train a first model

```sh
./build/cpu-release/cy3dgne-train --backend cpu --preset tiny --look photoreal --width 48 --height 36 --spp 16 --views 3 --steps 40 --out model.cy3dgne
```

On Windows, append `.exe` to executable names. This CLI trains the included scene;
custom datasets use `distillModel` with precomputed `SceneFrame` data in C++.
Quality metrics in the CLI summary evaluate the first training view. Its SSIM
variant uses 4×4 luminance tiles and is not standard SSIM. Evaluate unseen views
separately before drawing conclusions about generalization.

<details>
<summary>Vulkan build, benchmarks and CMake integration</summary>

```sh
cmake --preset vk-release
cmake --build --preset vk-release --parallel
ctest --test-dir build/vk-release --output-on-failure
./build/vk-release/bench/cy3dgne-bench --list-devices
./build/vk-release/bench/cy3dgne-bench --device 0 --iters 20 --dump-images dump_images
```

CyNNL supplies Vulkan headers, volk and shader compilation helpers. Its Slang
resolver uses `CYNNL_SLANGC_PATH`, a system compiler or a pinned download.
GPU tests and benchmarks need the source-provided `cynnl::vk_headless` target.

For CMake embedding, link `cy3dgne::core`, `cy3dgne::vk` or `cy3dgne::train` as
needed. Disable tests and benchmarks before adding Cy3DGNE as a subdirectory.
`CY3DGNE_USE_INSTALLED_CYNNL=ON` selects `find_package(CyNNL 0.4)` instead of
source integration. See the [integration guide](Documentation/Documentation.html#/en/integration).

The CPU GitHub Actions workflow uses repository variable `CYNNL_REPOSITORY`
(`owner/CyNNL`), optional `CYNNL_REF` and, for private sources, `CYNNL_TOKEN`.
The selected revision must contain CyNNL 0.4+. See [.github/workflows/ci.yml](.github/workflows/ci.yml).

An engine that compiles the sources itself finds the source list, definitions and
SPIR-V programs in [docs/BuildManifest.md](docs/BuildManifest.md).
`python scripts/validate_cyngine.py` builds and tests the four Cyngine tiers with
the engine's Clang 23.1.7 toolchain (`--wsl` adds Linux).

</details>

---

## License

Cy3DGNE uses the [MIT License](LICENSE). Preserve the complete notices from
redistributed components. The table identifies their roles and is not a
replacement for their terms.

| Library · source | License · terms | Use / scope |
| --- | --- | --- |
| [CyNNL](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/LICENSE) | CPU runtime and optional Vulkan integration |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | [MIT OR Apache-2.0](https://github.com/KhronosGroup/Vulkan-Headers/blob/main/LICENSE.md) | Optional GPU API headers through CyNNL |
| [volk](https://github.com/zeux/volk) | [MIT](https://github.com/zeux/volk/blob/master/LICENSE.md) | Optional Vulkan loader through CyNNL |
| [Slang](https://github.com/shader-slang/slang) | [Apache-2.0 WITH LLVM-exception](https://github.com/shader-slang/slang/blob/master/LICENSE) and bundled component notices | GPU shader compiler at build time |
| [doctest 2.4.11](https://github.com/doctest/doctest/tree/v2.4.11) | [MIT](https://github.com/doctest/doctest/blob/v2.4.11/LICENSE.txt) | Development tests |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/notices/CyDoc-LICENSE.txt) | Documentation generation and reader |
| [Marked](https://github.com/markedjs/marked) | [MIT](Documentation/DocData/notices/marked-LICENSE.txt) | Markdown compilation at documentation build time |
| [Prism](https://github.com/PrismJS/prism) | [MIT](Documentation/DocData/notices/Prism-LICENSE.txt) | Documentation syntax highlighting |
| [esbuild](https://github.com/evanw/esbuild) | [MIT](Documentation/DocData/notices/esbuild-LICENSE.txt) | Documentation bundling at build time |

## References

- [English manual](Documentation/Documentation.html#/en/overview) · [Manuel français](Documentation/Documentation.html#/fr/overview)
- [Version notes](VERSION.md) · [Notes de version](VERSION.fr.md)
- [Source repository](https://github.com/MrMybal/Cy3DGNE) · [Issues](https://github.com/MrMybal/Cy3DGNE/issues)
