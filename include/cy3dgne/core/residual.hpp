// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cy3dgne/core/types.hpp"

#include <span>

namespace cy3dgne {

// Checks that every bound is finite, cAoMin < 1 < cAoMax, gToneMin < 1 < gToneMax and the deltas are
// >= 0 (the decoders map z = 0 to the identity residual, which must lie inside the bounds).
[[nodiscard]] Status validateResidualBounds(const ResidualBounds& bounds) noexcept;

// HDR perceptual log compression used consistently in pyramid & feature extraction
[[nodiscard]] float hdrLogCompress(float x) noexcept;
[[nodiscard]] float rgbLuma(float r, float g, float b) noexcept;

// Decode raw 13-D MLP output z -> physically bounded ResidualPacket
// Guarantees:
//   cAo      in (bounds.cAoMin, bounds.cAoMax), cAo(0) == 1.0
//   dStruct  in (-maxStructDelta, +maxStructDelta)^3
//   dBounce  in (-maxBounceDelta, +maxBounceDelta)^3
//   dSss     in (-maxSssDelta, +maxSssDelta)^3 if isSssMaterial(matId), else (0,0,0)
//   gTone    in (bounds.gToneMin, bounds.gToneMax)^3, gTone(0) == (1,1,1)
[[nodiscard]] ResidualPacket decodeBoundedResiduals(
    const float rawZ[kResidualDim],
    uint32_t materialClassId,
    float validMask,
    const ResidualBounds& bounds) noexcept;

// Blend two bounded ResidualPackets linearly (preserves convex physical bounds)
[[nodiscard]] ResidualPacket blendResiduals(
    const ResidualPacket& a,
    const ResidualPacket& b,
    float alpha) noexcept;

// Exact deterministic composition:
//   I_out = I_base * lerp(1, c_ao, s) * lerp(1, g_tone, tau)
//         + s * dS_struct + tau * (Albedo * dL_bounce + dL_sss)
// Guaranteed bit-for-bit identical to baseColorHDR when (s == 0.0f && tau == 0.0f).
[[nodiscard]] Float4 composeEnhancedPixel(
    const Float4& baseColorHDR,
    const Float4& albedoRoughness,
    const ResidualPacket& res,
    float structureIntensity,
    float toneIntensity) noexcept;

void composeEnhancedImage(
    const GbufferView& gbuf,
    std::span<const ResidualPacket> residuals,
    std::span<Float4> outputHDR,
    float structureIntensity,
    float toneIntensity);

// Analytical fallback (zero MLP): computes bounded residuals directly from the 48-D 3D-guided feature vector
[[nodiscard]] ResidualPacket computeAnalyticalResiduals(
    const float features[kFeatureDim],
    const Float4& baseColorHDR,
    const Float4& albedoRoughness,
    const Float4& normalMetallic,
    uint32_t materialClassId,
    const ResidualBounds& bounds) noexcept;

} // namespace cy3dgne
