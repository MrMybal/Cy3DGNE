---
id: licenses
title: License and components
description: Distinguish the library, optional GPU components and documentation tools.
section: Reference
parent: overview
order: 7
revision: 2
---

## Cy3DGNE {#project}

Cy3DGNE uses the MIT License. Retain the copyright and permission notice from
the repository's `LICENSE` when redistributing the software.

## Components {#components}

| Component | License and scope |
| --- | --- |
| CyNNL 0.4+ | MIT; CPU runtime and optional Vulkan integration |
| Vulkan-Headers | MIT OR Apache-2.0; optional GPU API headers supplied through CyNNL |
| volk | MIT; optional Vulkan loader supplied through CyNNL |
| Slang | Apache-2.0 WITH LLVM-exception; GPU shader compiler used at build time; its distribution contains additional component notices |
| doctest 2.4.11 | MIT; development tests only |
| CyDoc 0.2.0 | MIT; documentation generator and bundled reader |
| Marked | MIT; Markdown compilation at documentation build time |
| Prism | MIT; documentation syntax highlighting |
| esbuild | MIT; documentation bundling at build time |

This index does not replace complete notices. Preserve the terms included by
your selected CyNNL and Slang distributions. Documentation reader/tool notices
are distributed in `DocData/notices/`. The manual enables the image reader;
it does not enable optional Three.js, mesh, video or gallery modules.
