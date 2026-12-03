---
id: training
title: Train and evaluate models
description: Use the CLI or C++ distillers and interpret the quality metrics.
section: Manual
parent: overview
order: 4
revision: 1
---

## Train the included scene {#cli}

```sh
./build/vk-release/cy3dgne-train --backend auto --preset balanced --look photoreal --width 128 --height 96 --spp 128 --views 3 --steps 250 --out photoreal.cy3dgne
```

Use the CPU executable with `--backend cpu` for a headless workflow. In a Vulkan
build, `auto` attempts GPU distillation and can fall back to CPU. `gpu` requests
the GPU path explicitly. The CLI trains the built-in showcase scene; it has no
command-line dataset importer. For your own data, provide paired frames through
the [C++ distillation API](doc:api#training).

| Option | Default | Meaning |
| --- | --- | --- |
| `--backend` | `auto` | `auto`, `gpu` or `cpu` |
| `--preset` | `balanced` | `tiny` (2×16), `balanced` (2×32), `ultra` (3×64) |
| `--look` | `photoreal` | `photoreal`, `cinematic` or `noir` |
| `--width`, `--height` | 128, 96 | Training resolution; each 1–16384 |
| `--spp` | 128 | Teacher samples per pixel; 1–65536 |
| `--views` | 3 | Camera views; 1–64 |
| `--steps` | 250 | Optimizer steps; 1–10000000 |
| `--lr` | 0.004 | Finite learning rate in (0,1] |
| `--device` | -1 | GPU index; -1 selects automatically |
| `--out` | `model.cy3dgne` | Model destination |
| `--quiet` | off | Suppress per-step logging |
| `--help` | | Show the current CLI options |

## Learning signal {#loss}

The distillers fit bounded enhancement residuals using an image-domain loss
with log-luminance, gradient, albedo, SSS/contact and residual regularization
terms. CPU and GPU training use output gradients; the alternative
`TrainSignal::L2PseudoTargets` remains available for comparison. Models store
their residual bounds, look, training metrics and embedded CyNNL payload.

## Judge quality {#metrics}

The summary reports raster, analytical and neural results against the teacher.
Reported metrics are computed on the first training view. They describe the fit
to that view, not generalization. Evaluate separate views and representative
content before deciding whether a model is useful in a renderer.

PSNR uses Reinhard-tonemapped RGB (`x / (1 + x)`) over valid teacher pixels.
SSIM is a simplified nonstandard measure using non-overlapping 4×4 luminance
tiles without Gaussian windowing; it is not comparable to published standard
SSIM values. SSS/contact columns restrict evaluation to the respective masks.
Checker sharpness compares high-frequency output energy with the base image
inside the checkerboard mask.

## Export comparisons {#benchmark}

```sh
./build/vk-release/bench/cy3dgne-bench --list-devices
./build/vk-release/bench/cy3dgne-bench --device 0 --iters 20 --dump-images dump_images
```

The benchmark exports ACES-tonemapped PPM files for raster, teacher, analytical,
full neural, structure-only, tone-only, model B and residual visualization.
Measure on your own GPU and driver: training quality, cold-start pipeline
compilation and frame costs are distinct concerns.
