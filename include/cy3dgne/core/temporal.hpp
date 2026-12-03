// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cy3dgne/core/types.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace cy3dgne {

// Persistent temporal history state (stores ONLY stabilized residuals + prev geometry for disocclusion)
struct TemporalHistoryCpu {
    uint32_t width = 0u;
    uint32_t height = 0u;
    bool hasHistory = false;
    std::vector<ResidualPacket> prevResiduals;
    std::vector<float> prevDepth;
    std::vector<Float4> prevNormalMetallic;
    std::vector<uint32_t> prevMaterialClassId;

    void resize(uint32_t w, uint32_t h) {
        width = w;
        height = h;
        hasHistory = false;
        const size_t n = static_cast<size_t>(w) * h;
        prevResiduals.assign(n, ResidualPacket::identity());
        prevDepth.assign(n, 0.0f);
        prevNormalMetallic.assign(n, Float4{0.0f, 1.0f, 0.0f, 0.0f});
        prevMaterialClassId.assign(n, 0u);
    }

    void reset() noexcept { hasHistory = false; }
};

// Temporal stabilization of predicted residuals ONLY (Catmull-Rom reprojection +
// depth/normal/material disocclusion rejection + 3x3 variance clamp).
// Never blurs baseColorHDR!
void temporalStabilizeResidualsCpu(
    const GbufferView& gbuf,
    std::span<const ResidualPacket> rawResiduals,
    const TemporalHistoryCpu& history,
    std::span<ResidualPacket> stabilizedOut,
    const TemporalConfig& cfg);

// Commit current frame's stabilized residuals & geometry into history for next frame
void updateTemporalHistoryCpu(
    const GbufferView& gbuf,
    std::span<const ResidualPacket> stabilizedResiduals,
    TemporalHistoryCpu& history);

} // namespace cy3dgne
