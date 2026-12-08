---
id: overview
title: Cy3DGNE
description: Enhance a renderer using bounded residuals guided by its G-buffer.
section: Manual
order: 0
revision: 2
---

## What Cy3DGNE does {#purpose}

Cy3DGNE (Cy 3D-Guided Neural Enhancement) is a C++20 library for rendering
developers. It learns a compact correction to an existing HDR image from a
path-traced teacher. Depth, normals, materials and motion vectors guide that
correction. It provides a CPU reference, an optional Vulkan 1.3/Slang runtime
and a distillation command-line program.

The library changes image lighting through bounded residuals. It does not
generate geometry or replace the host renderer. Its quality depends on the
training data, model capacity and input buffers. A model fitted to the included
demonstration scene is not a general-purpose lighting model for arbitrary games.

## Choose a workflow {#workflows}

```image
{"id":"demo-comparison","src":"assets/demo-comparison.png","alt":"Included scene: raster input on the left, neural enhancement in the middle, path-traced teacher on the right.","controls":"minimal"}
```

Left to right: raster input, Balanced neural output and the path-traced teacher.
These are real benchmark exports of the included scene after ACES tone mapping.
The neural model was trained on this scene; this comparison illustrates that fit.

- [Build and train a first model](doc:quickstart).
- [Connect your renderer](doc:integration).
- [Choose controls and models](doc:controls).
- [Train and evaluate](doc:training).
- [Find public API entry points](doc:api).
- [Diagnose common problems](doc:troubleshooting).

## Pipeline {#pipeline}

The four passes build a four-level G-buffer pyramid, predict a 13-channel
residual from 48 features, stabilize residuals using valid history, then compose
the output over the original HDR image. Temporal filtering applies to residuals;
the base image is not spatially blurred by that filtering.

Structure and tone controls are independent. Setting both to zero provides
bit-for-bit passthrough. An analytical backend can run without a neural model.
Neural models use Tiny (2 × 16), Balanced (2 × 32) or Ultra (3 × 64) presets.

## Distribution and license {#distribution}

The current source version is 0.1.0, using CyNNL 0.4 or newer. This repository
provides sources; build the tools for your platform. Cy3DGNE is MIT licensed.
See the repository's `LICENSE` and [component notices](doc:licenses).
Keep this entire Documentation folder together when copying the manual.
