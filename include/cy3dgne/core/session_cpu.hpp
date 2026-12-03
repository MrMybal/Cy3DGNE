// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cy3dgne/core/model.hpp"
#include "cy3dgne/core/pyramid.hpp"
#include "cy3dgne/core/temporal.hpp"
#include "cy3dgne/core/types.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace cy3dgne {

// Standalone CPU reference enhancer session (zero Vulkan).
// Supports:
//   - Neural inference (FP32 / FP16-emu / INT8-DP4a-emu via CyNNL)
//   - Analytical fallback (zero MLP)
//   - Multi-Model A / B / C slots with real-time residual blending (modelBlendAlpha)
//   - Temporal residual stabilization (never blurs baseColorHDR)
//   - Bit-for-bit passthrough at (structureIntensity == 0, toneIntensity == 0)
class CpuEnhancerSession {
public:
    CpuEnhancerSession() = default;

    // Load or extract a model in slot [0..kMaxModelSlots-1]
    Status setModel(uint32_t slot, Cy3dgneModel model);
    [[nodiscard]] std::optional<Cy3dgneModel> takeModel(uint32_t slot);
    [[nodiscard]] bool hasModel(uint32_t slot) const noexcept;
    [[nodiscard]] const Cy3dgneModel* model(uint32_t slot) const noexcept;

    void resetHistory() noexcept { history_.reset(); }

    // Execute full 4-stage pipeline:
    //   1. BuildGbufferPyramid (1x, 2x, 4x, 8x)
    //   2. PredictResiduals (Neural / Multi-Model blend / Analytical)
    //   3. TemporalStabilizeResiduals (optional, residuals only)
    //   4. CompositeEnhanced (exact deterministic formula)
    Status enhance(
        const GbufferView& gbuf,
        std::span<Float4> outputHDR,
        const EnhanceParams& params,
        cynnl::CpuPrecisionMode cpuPrecision = cynnl::CpuPrecisionMode::Fp32);

    // Inspect intermediate buffers (for parity tests & residual visualization)
    [[nodiscard]] const PyramidCpu& lastPyramid() const noexcept { return pyramid_; }
    [[nodiscard]] const std::vector<ResidualPacket>& lastRawResiduals() const noexcept { return rawResiduals_; }
    [[nodiscard]] const std::vector<ResidualPacket>& lastStabilizedResiduals() const noexcept { return stabResiduals_; }

private:
    std::array<std::optional<Cy3dgneModel>, kMaxModelSlots> models_{};
    ResidualBounds analyticalBounds_{};

    PyramidCpu pyramid_{};
    TemporalHistoryCpu history_{};
    std::vector<float> features_; // one chunk of 48-D features (never the whole image)
    std::vector<float> rawOutA_;  // one chunk of raw network outputs
    std::vector<float> rawOutB_;
    std::vector<ResidualPacket> rawResiduals_;
    std::vector<ResidualPacket> stabResiduals_;
};

} // namespace cy3dgne
