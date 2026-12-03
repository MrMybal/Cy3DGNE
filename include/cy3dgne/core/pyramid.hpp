// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cy3dgne/core/types.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace cy3dgne {

// Per-texel payload for pyramid levels 1 (2x), 2 (4x), 3 (8x)
// Exact 48-byte layout shared with Slang shaders
struct alignas(16) PyramidTexel {
    Float4 meanColorDepth{0.0f, 0.0f, 0.0f, 0.0f}; // .rgb = mean linear HDR, .w = mean depth
    Float4 sssColorWeight{0.0f, 0.0f, 0.0f, 0.0f}; // .rgb = weighted SSS sum, .w = SSS weight sum
    Float4 meanNormalGrad{0.0f, 0.0f, 0.0f, 0.0f}; // .xyz = mean normal (length <= 1 => var = 1-len), .w = depthGrad
};
static_assert(sizeof(PyramidTexel) == 48);

// 4-level 3D-aware spatial pyramid (1x, 2x, 4x, 8x)
struct PyramidCpu {
    uint32_t width0 = 0u, height0 = 0u;
    uint32_t width1 = 0u, height1 = 0u;
    uint32_t width2 = 0u, height2 = 0u;
    uint32_t width3 = 0u, height3 = 0u;

    // Level 0 (1x): (depthGrad0, normalVar0, cavity0, localLuma0)
    std::vector<Float4> level0;
    // Levels 1 (2x), 2 (4x), 3 (8x)
    std::vector<PyramidTexel> level1;
    std::vector<PyramidTexel> level2;
    std::vector<PyramidTexel> level3;

    void resize(uint32_t w, uint32_t h);
};

// Build 4-level 3D-aware spatial pyramid (1x, 2x, 4x, 8x) on CPU (exact parity with GPU shader)
void buildGbufferPyramidCpu(const GbufferView& gbuf, PyramidCpu& dst);

// Extract 48-D 3D-guided feature vector for pixel (x, y) (exact parity with GPU PredictResiduals)
void extractPixelFeaturesCpu(
    const GbufferView& gbuf,
    const PyramidCpu& pyr,
    uint32_t x,
    uint32_t y,
    float outFeatures[kFeatureDim]) noexcept;

// Extract full-image feature matrix [width * height * kFeatureDim]
void extractImageFeaturesCpu(
    const GbufferView& gbuf,
    const PyramidCpu& pyr,
    std::span<float> outFeatures);

} // namespace cy3dgne
