// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

// Internal helpers shared by residual.cpp and loss.cpp (one definition: unity builds group them).

#pragma once

#include "cy3dgne/core/types.hpp"

#include <algorithm>
#include <cmath>

namespace cy3dgne::detail {

[[nodiscard]] inline float safeSigmoid(float x) noexcept {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

// Logit that makes sigmoid(0) land on cAo = 1 inside [cAoMin, cAoMax].
[[nodiscard]] inline float computeAoBias(const ResidualBounds& b) noexcept {
    const float span = std::max(b.cAoMax - b.cAoMin, 1e-5f);
    const float p = std::clamp((1.0f - b.cAoMin) / span, 1e-4f, 1.0f - 1e-4f);
    return std::log(p / (1.0f - p));
}

} // namespace cy3dgne::detail
