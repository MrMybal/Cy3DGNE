---
id: controls
title: Controls and residuals
description: Tune structure, tone, model blending and temporal history.
section: Manual
parent: integration
order: 3
revision: 1
---

## Artist controls {#intensities}

`EnhanceParams::structureIntensity` and `toneIntensity` range from 0 to 1.
Structure adjusts contact occlusion and local structural residuals. Tone adjusts
tonal gain, albedo-weighted indirect bounce and material-gated SSS.

```text
output = base * lerp(1, cAo, structure) * lerp(1, gTone, tone)
       + structure * dStruct + tone * (albedo * dBounce + dSss)
```

Both zero returns the original HDR pixel bit for bit. Intermediate values are
useful for comparing structure-only, tone-only and full enhancement.

## Bounds {#bounds}

`ResidualBounds` defaults to AO gain 0.25–1.25, tone gain 0.8–1.2 and absolute
per-channel limits of 0.5 for structure, 1.5 for bounce and 1.5 for SSS. The
decoder maps a zero network output to identity. Call `validateResidualBounds`
when constructing custom bounds: all values must be finite, gain ranges must
contain 1 strictly and delta limits must be nonnegative.

Residual constraints restrict corrections, but do not establish that the
predicted lighting is physically exact. Evaluate the result for your content.

## Blend models {#blending}

Sessions have eight model slots, indexed 0–7. Choose `modelA`, `modelB` and
`modelBlendAlpha` in [0,1]. Zero selects A; one selects B. The blend operates on
decoded residual packets. Use compatible bounds across models for predictable
art direction. `useEmaWeights` selects exponential-moving-average weights.

## Temporal settings {#temporal}

`TemporalConfig` controls history blending, relative depth rejection, normal
rejection and neighborhood variance clamping. Default `historyAlpha` is 0.85.
Motion vectors must use previous UV minus current UV. Reject invalid history
and reset it after camera cuts, resolution changes or unrelated scene changes.
Use `temporal.enabled = false` to compare a frame without stabilization.

## Backend selection {#backends}

On GPU, `Auto` prefers available CoopVec, CoopMat, DP4a and FP16 paths. Actual
selection also depends on device features, enabled kernels and model
compatibility. `resolveBackend(requested, slot)` reports the chosen backend for
a loaded Vulkan model. The analytical backend does not need a model. CPU
sessions provide the reference path and CyNNL precision modes.

Floating-point GPU paths have different precision; deterministic processing
does not imply bitwise equality between different GPUs or precision modes.
